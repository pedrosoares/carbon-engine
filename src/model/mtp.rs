// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

//! Qwen3.8-Flash-Next multi-token prediction head (`mtp.*`), after vLLM's
//! `vllm/models/qwen4_exp/nvidia/mtp.py`.
//!
//! At position `i` it takes the main model's last-layer state before the final mixer `H_i`
//! (`[T, hc * H]`) and the embedding of token `i + 1`, runs one QSA decoder layer (hyper
//! connections, attention with an indexer, MoE; no PLE) and mixes the streams for the shared LM
//! head, which then predicts token `i + 2`:
//!
//! ```text
//! e = fc_embedding(norm_e(embed(tok[i+1])))                     [T, H]
//! h = fc_hidden(norm_h(H_i) viewed [T, hc, H])                  [T, hc*H]   (fc shared per stream)
//! h = h + e in every stream; attention and MoE blocks as in the main layers
//! single = hyper_connection_mixer.mix(h)                        [T, H] -> LM head
//! ```
//!
//! Its attention keeps its own KV (and indexer key) pool, addressed with the main model's KV
//! slots: position `i` of a sequence lives in the same slot in both, so it runs over every
//! position the main model computes, prompt included.
//!
//! Phase 1 (shadow mode): the routed experts (bf16, stacked, 9.8 MB each) stay in the mapped
//! checkpoint; each step uploads the experts it routes to.

use super::attention::{Attention, DeviceBatch};
use super::hyper::GatedResidual;
use super::layers::{load_linear, Mlp, Placement, RmsNorm, Rotary};
use crate::batch::BatchMeta;
use crate::config::ModelConfig;
use crate::kvcache::LayerKv;
use crate::weights::{RowReader, WeightSource};
use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::Linear;
use parking_lot::RwLock;

/// Where the head's routed experts live.
enum MtpExperts {
    /// HF checkpoints: `[E * 2I, H]` (gate rows then up rows per expert) and `[E * H, I]`,
    /// mapped; uploaded per step until `attach_bank`.
    Mapped { gate_up: RowReader, down: RowReader },
    /// Per-expert tensors (GGUF): a MoE block resident on the head's device, as a main layer's.
    Resident(Box<super::moe::MoeBlock>),
}

pub struct FlashMtp {
    norm_e: RmsNorm,
    fc_e: Linear,
    norm_h: RmsNorm,
    fc_h: Linear,
    attn_hc: GatedResidual,
    mlp_hc: GatedResidual,
    attn: Attention,
    gate: Linear,
    shared: Mlp,
    shared_gate: Linear,
    experts: MtpExperts,
    num_experts: usize,
    inter: usize,
    top_k: usize,
    norm_topk: bool,
    mixer: GatedResidual,
    /// The routed experts in the stage's slot cache (`attach_bank`), NVFP4-quantized.
    #[cfg(feature = "cuda")]
    banked: Option<super::moe::MoeBlock>,
    rotary: Rotary,
    kv: RwLock<Option<LayerKv>>,
    kv_width: usize,
    index_dim: usize,
    head_dim: usize,
    hidden: usize,
    hc: usize,
    device: Device,
    dtype: DType,
    /// Captured draft steps (`draft_graphed`).
    #[cfg(feature = "cuda")]
    graphs: parking_lot::Mutex<graphs::MtpGraphs>,
}

impl FlashMtp {
    /// The checkpoint's MTP head, or `None` when it has none (or it is not a Qwen3.8 model).
    pub fn load(src: &dyn WeightSource, cfg: &ModelConfig, max_seq_len: usize, p: &Placement) -> Result<Option<Self>> {
        let (Some(q), Some(moe)) = (cfg.qwen38.as_ref(), cfg.moe.as_ref()) else {
            return Ok(None);
        };
        if !src.contains("mtp.fc_embedding.weight") {
            return Ok(None);
        }
        if p.world != 1 {
            bail!("the MTP head runs on one device");
        }
        let l = "mtp.layers.0";
        let reader = |name: &str| -> Result<RowReader> {
            src.row_reader(name)
                .with_context(|| format!("{name}: the MTP experts must be memory-mapped"))?
        };
        let (e, i, h) = (moe.num_experts, moe.intermediate_size, cfg.hidden_size);
        let experts = if src.contains(&format!("{l}.mlp.experts.gate_up_proj")) {
            let gate_up = reader(&format!("{l}.mlp.experts.gate_up_proj"))?;
            let down = reader(&format!("{l}.mlp.experts.down_proj"))?;
            if gate_up.shape != [e * 2 * i, h] || down.shape != [e * h, i] {
                bail!("unexpected MTP expert shapes {:?} / {:?}", gate_up.shape, down.shape);
            }
            MtpExperts::Mapped { gate_up, down }
        } else {
            let m = super::moe::MoeBlock::load_resident(src, cfg, &format!("{l}.mlp"), p, true).context("loading the MTP head's experts")?;
            MtpExperts::Resident(Box::new(m))
        };
        let mlp_names = ["gate_proj", "up_proj", "down_proj"];
        Ok(Some(Self {
            norm_e: RmsNorm::load_model(src, "mtp.pre_fc_norm_embedding.weight", cfg, p)?,
            fc_e: load_linear(src, "mtp.fc_embedding", p)?,
            norm_h: RmsNorm::load_model(src, "mtp.pre_fc_norm_hidden.weight", cfg, p)?,
            fc_h: load_linear(src, "mtp.fc_hidden", p)?,
            attn_hc: {
                let mut g = GatedResidual::load(src, &format!("{l}.attn_hyper_connection"), cfg, p, true)?;
                g.requant_q8(p)?;
                g
            },
            mlp_hc: {
                let mut g = GatedResidual::load(src, &format!("{l}.mlp_hyper_connection"), cfg, p, true)?;
                g.requant_q8(p)?;
                g
            },
            attn: Attention::load(src, cfg, &format!("{l}.self_attn"), p)?,
            gate: load_linear(src, &format!("{l}.mlp.gate"), p)?,
            shared: Mlp::load(src, &format!("{l}.mlp.shared_expert"), mlp_names, &cfg.hidden_act, p)?,
            shared_gate: load_linear(src, &format!("{l}.mlp.shared_expert_gate"), p)?,
            experts,
            num_experts: e,
            inter: i,
            top_k: moe.top_k,
            norm_topk: moe.norm_topk_prob,
            mixer: {
                let mut g = GatedResidual::load(src, "mtp.hyper_connection_mixer", cfg, p, false)?;
                g.requant_q8(p)?;
                g
            },
            #[cfg(feature = "cuda")]
            banked: None,
            rotary: Rotary::new(cfg, max_seq_len, p)?,
            kv: RwLock::new(None),
            kv_width: cfg.num_kv_heads * cfg.head_dim,
            index_dim: q.index_head_dim,
            head_dim: cfg.head_dim,
            hidden: h,
            hc: q.hc_count,
            device: p.device.clone(),
            dtype: p.dtype,
            #[cfg(feature = "cuda")]
            graphs: Default::default(),
        }))
    }

    /// (Re)allocate the KV and indexer-key pools; `num_slots` = the main model's KV slots.
    pub fn alloc_kv(&self, num_slots: usize) -> Result<()> {
        #[cfg(feature = "cuda")]
        self.clear_graphs();
        let mut kv = self.kv.write();
        *kv = None;
        *kv = Some(
            LayerKv::new(num_slots, self.kv_width / self.head_dim, self.head_dim, self.dtype, &self.device)?
                .with_index(self.index_dim)?,
        );
        Ok(())
    }

    /// Bytes the KV pools take per token.
    pub fn kv_bytes_per_token(&self) -> usize {
        (2 * self.kv_width + self.index_dim) * self.dtype.size_in_bytes()
    }

    /// Run the head over every token of `meta`: `hidden [T, hc*H]` is the main model's
    /// pre-mixer output for those tokens (or the head's own, for a further draft step) and
    /// `next_emb [T, H]` the embeddings of each token's successor. Writes the head's KV for every
    /// token and returns, for `rows`, the mixed state `[R, H]` (for the LM head) and the
    /// pre-mixer streams `[R, hc*H]` (the next draft step's input).
    pub fn forward(&self, meta: &BatchMeta, hidden: &Tensor, next_emb: &Tensor, rows: &[u32]) -> Result<(Tensor, Tensor)> {
        let kv = self.kv.read();
        let kv = kv.as_ref().context("MTP KV pool not allocated")?;
        let b = DeviceBatch::build(meta, &self.rotary, self.kv_width, &self.device)?;
        let idx = (!rows.is_empty()).then(|| Tensor::from_slice(rows, rows.len(), &self.device)).transpose()?;
        self.forward_b(hidden, next_emb, &b, kv, idx.as_ref())
    }

    /// [`FlashMtp::forward`] on a built batch, for the rows `rows` (u32 on the head's device;
    /// `None`: none, only the KV).
    fn forward_b(&self, hidden: &Tensor, next_emb: &Tensor, b: &DeviceBatch, kv: &LayerKv, rows: Option<&Tensor>) -> Result<(Tensor, Tensor)> {
        let dev = &self.device;
        let t = hidden.dim(0)?;
        let hidden = hidden.to_device(dev)?.to_dtype(self.dtype)?;
        let e = self.fc_e.forward(&self.norm_e.forward(&next_emb.to_device(dev)?.to_dtype(self.dtype)?)?).context("fc_e")?;
        let h = self.norm_h.forward(&hidden).context("norm_h")?.reshape((t, self.hc, self.hidden))?;
        let h = self.fc_h.forward(&h).context("fc_h")?; // [T, hc, H], shared across streams
        // the embedding branch enters as the previous block's output: added to every stream
        let mut x = h.broadcast_add(&e.unsqueeze(1)?).context("add")?.reshape((t, self.hc * self.hidden))?;
        let (_, blk, inj) = self.attn_hc.read(&x, None).context("attn hc")?;
        let a = self.attn.forward(&blk, b, kv).context("attention")?;
        let (streams, blk, inj) = self.mlp_hc.read(&x, Some((a, inj.context("MTP attention injection")?))).context("mlp hc")?;
        x = streams;
        let m = self.moe(&blk).context("moe")?;
        x = self.mlp_hc.combine(&x, &m, &inj.context("MTP MoE injection")?).context("combine")?;
        let Some(idx) = rows else {
            // a prompt chunk that samples nothing: only the KV mattered
            let w = self.hc * self.hidden;
            return Ok((Tensor::zeros((0, self.hidden), self.dtype, dev)?, Tensor::zeros((0, w), self.dtype, dev)?));
        };
        let multi = x.index_select(idx, 0)?;
        Ok((self.mixer.mix(&multi)?.0, multi))
    }

    /// A draft step through a CUDA graph: [`FlashMtp::forward`] for `rows`, then `post` on the
    /// mixed state (the LM head and the pick, on the device). Returns `post`'s output and the
    /// streams; `None` when the step is not captured (run [`FlashMtp::forward`]).
    #[cfg(feature = "cuda")]
    pub fn draft_graphed(
        &self,
        meta: &BatchMeta,
        hidden: &Tensor,
        next_emb: &Tensor,
        rows: &[u32],
        post: &dyn Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let Device::Cuda(dev) = &self.device else {
            return Ok(None);
        };
        let q = meta.seqs.first().map_or(0, |s| s.q_len);
        if rows.is_empty()
            || !graphs::enabled()
            || q == 0
            || q > super::attention::MULTI_DECODE_MAX
            || !meta.seqs.iter().all(|s| s.q_len == q)
            || !meta.mrope_layout.is_empty()
            || matches!(self.experts, MtpExperts::Mapped { .. }) && self.banked.is_none()
        {
            return Ok(None);
        }
        let mut g = self.graphs.lock();
        if g.disabled {
            return Ok(None);
        }
        let kvg = self.kv.read();
        let kv = kvg.as_ref().context("MTP KV pool not allocated")?;
        let key = (meta.seqs.len(), q, rows.len());
        if let Some(e) = g.entries.get_mut(&key).filter(|e| e.inputs_ready) {
            // the inputs are in place (chain_inputs): the tables too, or upload them
            let t0 = std::time::Instant::now();
            let ready = e.prepared.take().is_some_and(|sig| sig == batch_sig(meta));
            if !ready {
                let h = DeviceBatch::build_host(meta, &self.rotary, self.kv_width, &self.device)?;
                if !packed_batches() || !e.batch.graph_fits(&h) || e.batch.upload_packed(&h).is_err() {
                    // the caller runs the step eagerly with its real inputs
                    e.inputs_ready = false;
                    return Ok(None);
                }
            }
            e.inputs_ready = false;
            crate::hostprof::add("d.build", t0);
            let t0 = std::time::Instant::now();
            e.graph.launch()?;
            crate::hostprof::add("d.launch", t0);
            let t0 = std::time::Instant::now();
            let r = (e.picks.copy()?, e.multi.copy()?);
            crate::hostprof::add("d.out", t0);
            return Ok(Some(r));
        }
        let rows_t = Tensor::from_slice(rows, rows.len(), &self.device)?;
        let hidden = hidden.to_device(&self.device)?.to_dtype(self.dtype)?.contiguous()?;
        let emb = next_emb.to_device(&self.device)?.to_dtype(self.dtype)?.contiguous()?;
        if let Some(e) = g.entries.get_mut(&key) {
            // replay: the tables in one packed upload (the device batch only if that fails), or
            // already there (`prepare_graphed` while the step before ran)
            let t0 = std::time::Instant::now();
            let ready = e.prepared.take().is_some_and(|sig| sig == batch_sig(meta));
            if ready {
                crate::hostprof::add("d.ready", t0);
            }
            let packed = ready
                || packed_batches()
                    && DeviceBatch::build_host(meta, &self.rotary, self.kv_width, &self.device)
                        .and_then(|h| if e.batch.graph_fits(&h) { e.batch.upload_packed(&h).map(|_| true) } else { Ok(false) })
                        .unwrap_or(false);
            crate::hostprof::add("d.build", t0);
            let t0 = std::time::Instant::now();
            if !packed {
                let b = DeviceBatch::build(meta, &self.rotary, self.kv_width, &self.device)?;
                if !e.batch.graph_fits(&b) {
                    return Ok(None);
                }
                e.batch.copy_from(&b)?;
            }
            e.h_in.slice_set(&hidden, 0, 0)?;
            e.e_in.slice_set(&emb, 0, 0)?;
            e.r_in.slice_set(&rows_t, 0, 0)?;
            crate::hostprof::add("d.copy_in", t0);
            let t0 = std::time::Instant::now();
            e.graph.launch()?;
            crate::hostprof::add("d.launch", t0);
            let t0 = std::time::Instant::now();
            let r = (e.picks.copy()?, e.multi.copy()?);
            crate::hostprof::add("d.out", t0);
            return Ok(Some(r));
        }
        let b = DeviceBatch::build(meta, &self.rotary, self.kv_width, &self.device)?;
        // as for the main graphs: candle's operand uploads come from a device cache while captured
        let _htod = dev.enable_cuda_graph_htod_cache();
        let seen = g.seen.entry(key).or_insert(0);
        *seen += 1;
        let eager = |hh: &Tensor, ee: &Tensor, bb: &DeviceBatch, rr: &Tensor| -> Result<(Tensor, Tensor)> {
            let (mixed, multi) = self.forward_b(hh, ee, bb, kv, Some(rr))?;
            Ok((post(&mixed)?, multi))
        };
        let (picks, multi) = eager(&hidden, &emb, &b, &rows_t)?;
        if *seen < 2 {
            return Ok(Some((picks, multi)))
        }
        // the step is already computed (`picks`); the capture re-runs it (same KV writes) to check
        let captured = (|| -> Result<graphs::Entry> {
            let batch = b.graph_static(kv.k.dim(0)?).context("static batch")?;
            let (h_in, e_in, r_in) = (hidden.copy().context("h_in")?, emb.copy()?, rows_t.copy()?);
            let (picks_out, multi_out) = (picks.zeros_like()?, multi.zeros_like()?);
            let stream = dev.cuda_stream();
            crate::kernels::step::clear_prepared();
            stream.synchronize().context("sync")?;
            stream.begin_capture(candle_core::cuda_backend::cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).context("begin capture")?;
            let rec = self
                .forward_b(&h_in, &e_in, &batch, kv, Some(&r_in))
                .context("captured MTP block")
                .and_then(|(mixed, m)| Ok((post(&mixed).context("captured draft head")?, m)))
                .and_then(|(p, m)| {
                    picks_out.slice_set(&p, 0, 0).context("captured picks copy")?;
                    multi_out.slice_set(&m, 0, 0).context("captured streams copy")?;
                    // the graph's own buffers are freed inside it (as run_layers does)
                    crate::kernels::step::clear_prepared();
                    Ok(())
                });
            let graph = stream.end_capture(candle_core::cuda_backend::cudarc::driver::sys::CUgraphInstantiate_flags(0));
            crate::kernels::step::clear_prepared();
            rec?;
            let graph = graph.context("end capture")?.context("empty MTP capture")?;
            graph.launch().context("launch")?;
            let (want, got) = (picks.to_vec2::<f32>().context("want")?, picks_out.to_vec2::<f32>().context("got")?);
            if want.iter().zip(&got).any(|(a, b)| a[0].to_bits() != b[0].to_bits()) {
                anyhow::bail!("the captured MTP step picks other drafts than the eager one");
            }
            Ok(graphs::Entry { graph, h_in, e_in, r_in, batch, picks: picks_out, multi: multi_out, prepared: None, inputs_ready: false })
        })();
        match captured {
            Ok(e) => {
                tracing::info!("captured a cuda graph for MTP draft steps {key:?}");
                g.entries.insert(key, e);
            }
            Err(err) => {
                tracing::warn!("MTP draft steps stay eager: {err:#}");
                g.disabled = true;
                g.entries.clear();
            }
        }
        Ok(Some((picks, multi)))
    }

    /// Upload the tables of the draft step `meta` (one token per sequence, drafted from `rows`
    /// rows) into its captured graph's batch ahead of time: queued behind the step running now,
    /// so the host builds them while the GPU works. The step's replay checks `meta` is the one
    /// prepared.
    #[cfg(feature = "cuda")]
    pub fn prepare_graphed(&self, meta: &BatchMeta, rows: usize) -> Result<()> {
        if !packed_batches() || !graphs::enabled() || meta.seqs.iter().any(|s| s.q_len != 1) || !meta.mrope_layout.is_empty() {
            return Ok(());
        }
        let mut g = self.graphs.lock();
        let key = (meta.seqs.len(), 1, rows);
        let Some(e) = g.entries.get_mut(&key) else {
            return Ok(());
        };
        e.prepared = None;
        let t0 = std::time::Instant::now();
        let h = DeviceBatch::build_host(meta, &self.rotary, self.kv_width, &self.device)?;
        if e.batch.graph_fits(&h) && e.batch.upload_packed(&h).is_ok() {
            e.prepared = Some(batch_sig(meta));
        }
        crate::hostprof::add("d.prepare", t0);
        Ok(())
    }

    /// Queue the inputs of the draft step after the one just launched (its streams `multi`, the
    /// embeddings of its picks `emb`, made on the device) into that step's captured graph: the
    /// replay then only launches. `rows` sequences, one token each.
    #[cfg(feature = "cuda")]
    pub fn chain_inputs(&self, rows: usize, multi: &Tensor, emb: &Tensor) -> Result<bool> {
        let mut g = self.graphs.lock();
        let key = (rows, 1, rows);
        let Some(e) = g.entries.get_mut(&key) else {
            return Ok(false);
        };
        e.inputs_ready = false;
        if e.h_in.dims() != multi.dims() || e.e_in.dims() != emb.dims() || e.r_in.dim(0)? != rows {
            return Ok(false);
        }
        let r: Vec<u32> = (0..rows as u32).collect();
        e.h_in.slice_set(&multi.to_dtype(e.h_in.dtype())?, 0, 0)?;
        e.e_in.slice_set(&emb.to_dtype(e.e_in.dtype())?, 0, 0)?;
        e.r_in.slice_set(&Tensor::from_slice(&r, rows, e.r_in.device())?, 0, 0)?;
        e.inputs_ready = true;
        Ok(true)
    }

    /// Whether the draft step of `rows` sequences (one token each) has its inputs queued.
    #[cfg(feature = "cuda")]
    pub fn inputs_ready(&self, rows: usize) -> bool {
        self.graphs.lock().entries.get(&(rows, 1, rows)).is_some_and(|e| e.inputs_ready)
    }

    /// Forget inputs queued by [`FlashMtp::chain_inputs`] (the step they were for did not run).
    #[cfg(feature = "cuda")]
    pub fn unchain(&self) {
        for e in self.graphs.lock().entries.values_mut() {
            e.inputs_ready = false;
            e.prepared = None;
        }
    }

    /// Drop the captured draft steps (they point into the KV pool about to be freed).
    #[cfg(feature = "cuda")]
    pub fn clear_graphs(&self) {
        let mut g = self.graphs.lock();
        g.entries.clear();
        g.seen.clear();
    }

    /// Quantize the routed experts to NVFP4 into `bank` (the main stage's slot cache, which then
    /// serves them like a 49th layer: routing, caching and the fused kernels on the GPU).
    /// Returns whether it did: resident experts stay where they are.
    #[cfg(feature = "cuda")]
    pub fn attach_bank(&mut self, bank: super::moe::Bank, moe: &crate::config::MoeConfig, act: &str) -> Result<bool> {
        use super::layers::QLinear;
        use crate::weights::{quantize_nvfp4, Nvfp4};
        use rayon::prelude::*;
        let MtpExperts::Mapped { gate_up, down } = &self.experts else {
            return Ok(false);
        };
        let (i, h) = (self.inter, self.hidden);
        // the head's experts take the bank's format
        let (fmt, dense_dtype) = bank.format().context("the expert slot cache is empty")?;
        if fmt != "nvfp4" && fmt != "dense" {
            tracing::warn!("mtp: experts stay in the mapped checkpoint ({fmt} expert cache)");
            return Ok(false);
        }
        let q = |w: Tensor| -> Result<QLinear> {
            if fmt == "dense" {
                return Ok(QLinear::Dense(Linear::new(w.to_dtype(dense_dtype)?.contiguous()?, None)));
            }
            let (n, k) = w.dims2()?;
            let v = w.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let (packed, scale, global) = quantize_nvfp4(&v, n, k);
            Ok(QLinear::Nvfp4(Nvfp4 {
                packed: Tensor::from_vec(packed, (n, k / 2), &Device::Cpu)?,
                scale: Tensor::from_vec(scale, (n, k / 16), &Device::Cpu)?,
                global,
            }))
        };
        let list: Vec<Option<std::sync::Arc<Mlp>>> = (0..self.num_experts)
            .into_par_iter()
            .map(|e| -> Result<_> {
                let gu = gate_up.rows_tensor(e * 2 * i, 2 * i)?;
                let dn = down.rows_tensor(e * h, h)?;
                let mlp = Mlp::new_q(q(gu.narrow(0, 0, i)?)?, q(gu.narrow(0, i, i)?)?, q(dn)?, act);
                Ok(Some(std::sync::Arc::new(mlp)))
            })
            .collect::<Result<_>>()?;
        let (row, table) = bank.register(&list)?;
        self.banked = Some(super::moe::MoeBlock::from_bank(
            usize::MAX,
            self.gate.clone(),
            Some((self.shared.clone(), self.shared_gate.clone())),
            bank,
            row,
            table,
            moe,
            act,
            &self.device,
            self.dtype,
        ));
        Ok(true)
    }

    /// Only the head's KV for every token of `meta` (same inputs as `forward`): the attention
    /// block's input and its K/V/indexer projections, no attention, MoE or mixer. Keeps later
    /// drafts' context intact while the head cannot speculate.
    pub fn fill_kv(&self, meta: &BatchMeta, hidden: &Tensor, next_emb: &Tensor) -> Result<()> {
        let kv = self.kv.read();
        let kv = kv.as_ref().context("MTP KV pool not allocated")?;
        let dev = &self.device;
        let t = hidden.dim(0)?;
        let hidden = hidden.to_device(dev)?.to_dtype(self.dtype)?;
        let e = self.fc_e.forward(&self.norm_e.forward(&next_emb.to_device(dev)?.to_dtype(self.dtype)?)?)?;
        let h = self.fc_h.forward(&self.norm_h.forward(&hidden)?.reshape((t, self.hc, self.hidden))?)?;
        let x = h.broadcast_add(&e.unsqueeze(1)?)?.reshape((t, self.hc * self.hidden))?;
        let b = DeviceBatch::build(meta, &self.rotary, self.kv_width, dev)?;
        let (blk, _) = self.attn_hc.mix(&x)?;
        self.attn.write_kv(&blk, &b, kv)
    }

    /// Routed experts + shared expert: through the slot cache once attached, else the experts
    /// are uploaded from the mapping per step (host routing).
    fn moe(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let Some(m) = &self.banked {
            return m.forward(x);
        }
        let (gate_up, down) = match &self.experts {
            MtpExperts::Resident(m) => return m.forward(x),
            MtpExperts::Mapped { gate_up, down } => (gate_up, down),
        };
        let (t, h) = x.dims2()?;
        let i = self.inter;
        let logits = self.gate.forward(x)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let mut per_expert: Vec<Vec<(u32, f32)>> = vec![vec![]; self.num_experts];
        let mut order: Vec<usize> = (0..self.num_experts).collect();
        for (tok, row) in logits.iter().enumerate() {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
            order.sort_unstable_by(|&a, &b| exp[b].total_cmp(&exp[a]).then(a.cmp(&b)));
            let top = &order[..self.top_k];
            let denom = if self.norm_topk {
                top.iter().map(|&e| exp[e]).sum::<f32>()
            } else {
                exp.iter().sum()
            };
            for &e in top {
                per_expert[e].push((tok as u32, exp[e] / denom));
            }
        }
        let dev = &self.device;
        let mut out = Tensor::zeros((t, h), self.dtype, dev)?;
        for (e, r) in per_expert.iter().enumerate() {
            if r.is_empty() {
                continue;
            }
            let gu = gate_up.rows_tensor(e * 2 * i, 2 * i)?.to_device(dev)?.to_dtype(self.dtype)?;
            let dn = down.rows_tensor(e * h, h)?.to_device(dev)?.to_dtype(self.dtype)?;
            let n = r.len();
            let idx = Tensor::from_vec(r.iter().map(|(t, _)| *t).collect::<Vec<_>>(), n, dev)?;
            let w = Tensor::from_vec(r.iter().map(|(_, w)| *w).collect::<Vec<_>>(), (n, 1), dev)?.to_dtype(self.dtype)?;
            let xs = x.index_select(&idx, 0)?;
            let gu_out = xs.matmul(&gu.t()?)?; // [n, 2I]
            let act = (candle_nn::ops::silu(&gu_out.narrow(1, 0, i)?)? * gu_out.narrow(1, i, i)?)?;
            let y = act.matmul(&dn.t()?)?.broadcast_mul(&w)?;
            out = out.index_add(&idx, &y, 0)?;
        }
        let g = candle_nn::ops::sigmoid(&self.shared_gate.forward(x)?)?;
        Ok((out + self.shared.forward(x)?.broadcast_mul(&g)?)?)
    }
}

/// The MTP head of dense Qwen3.5 / 3.6 / 3.8 checkpoints (`mtp.*`; GGUF `blk.N.nextn.*`), after
/// llama.cpp's `graph_mtp` (`src/models/qwen35.cpp`): one full-attention decoder block.
///
/// ```text
/// h = norm(H_i)                       the main model's final norm (a further draft step passes
///                                     the head's own output, already normed)
/// x = fc([norm_e(embed(tok[i+1])), norm_h(h)])
/// x = x + attn(ln1(x));  x = x + mlp(ln2(x))
/// out = mtp.norm(x)  -> LM head -> token i + 2;  `out` is the next draft step's h
/// ```
///
/// Its KV pool is addressed with the main model's slots, as in [`FlashMtp`].
pub struct DenseMtp {
    final_norm: RmsNorm,
    norm_e: RmsNorm,
    norm_h: RmsNorm,
    fc: super::layers::QLinear,
    ln1: RmsNorm,
    attn: Attention,
    ln2: RmsNorm,
    mlp: Mlp,
    norm: RmsNorm,
    rotary: Rotary,
    kv: RwLock<Option<LayerKv>>,
    kv_width: usize,
    head_dim: usize,
    hidden: usize,
    device: Device,
    dtype: DType,
}

impl DenseMtp {
    fn load(src: &dyn WeightSource, cfg: &ModelConfig, max_seq_len: usize, p: &Placement) -> Result<Self> {
        if p.world != 1 {
            bail!("the MTP head runs on one device");
        }
        let l = "mtp.layers.0";
        let norm = |name: &str| RmsNorm::load_model(src, name, cfg, p);
        Ok(Self {
            final_norm: norm(&format!("{}norm.weight", cfg.prefix))?,
            norm_e: norm("mtp.pre_fc_norm_embedding.weight")?,
            norm_h: norm("mtp.pre_fc_norm_hidden.weight")?,
            fc: super::layers::QLinear::load(src, "mtp.fc", true, p)?,
            ln1: norm(&format!("{l}.input_layernorm.weight"))?,
            attn: Attention::load(src, cfg, &format!("{l}.self_attn"), p)?,
            ln2: norm(&format!("{l}.post_attention_layernorm.weight"))?,
            mlp: Mlp::load(src, &format!("{l}.mlp"), ["gate_proj", "up_proj", "down_proj"], &cfg.hidden_act, p)?,
            norm: if src.contains("mtp.norm.weight") {
                norm("mtp.norm.weight")?
            } else {
                norm(&format!("{}norm.weight", cfg.prefix))?
            },
            rotary: Rotary::new(cfg, max_seq_len, p)?,
            kv: RwLock::new(None),
            kv_width: cfg.num_kv_heads * cfg.head_dim,
            head_dim: cfg.head_dim,
            hidden: cfg.hidden_size,
            device: p.device.clone(),
            dtype: p.dtype,
        })
    }

    /// The attention block's input for every token of the step.
    fn block_input(&self, hidden: &Tensor, next_emb: &Tensor, chained: bool) -> Result<Tensor> {
        let dev = &self.device;
        let hidden = hidden.to_device(dev)?.to_dtype(self.dtype)?;
        let h = if chained { hidden } else { self.final_norm.forward(&hidden)? };
        let e = self.norm_e.forward(&next_emb.to_device(dev)?.to_dtype(self.dtype)?)?;
        self.fc.forward(&Tensor::cat(&[&e, &self.norm_h.forward(&h)?], 1)?)
    }

    fn forward(&self, meta: &BatchMeta, hidden: &Tensor, next_emb: &Tensor, rows: &[u32], chained: bool) -> Result<(Tensor, Tensor)> {
        let kv = self.kv.read();
        let kv = kv.as_ref().context("MTP KV pool not allocated")?;
        let dev = &self.device;
        let x = self.block_input(hidden, next_emb, chained)?;
        let b = DeviceBatch::build(meta, &self.rotary, self.kv_width, dev)?;
        let a = self.attn.forward(&self.ln1.forward(&x)?, &b, kv)?;
        if rows.is_empty() {
            // a prompt chunk that samples nothing: only the KV mattered
            let z = Tensor::zeros((0, self.hidden), self.dtype, dev)?;
            return Ok((z.clone(), z));
        }
        // only the drafting rows need the rest of the block
        let idx = Tensor::from_slice(rows, rows.len(), dev)?;
        let x = (x.index_select(&idx, 0)? + a.index_select(&idx, 0)?)?;
        let x = (&x + self.mlp.forward(&self.ln2.forward(&x)?)?)?;
        let out = self.norm.forward(&x)?;
        Ok((out.clone(), out))
    }

    fn fill_kv(&self, meta: &BatchMeta, hidden: &Tensor, next_emb: &Tensor) -> Result<()> {
        let kv = self.kv.read();
        let kv = kv.as_ref().context("MTP KV pool not allocated")?;
        let x = self.block_input(hidden, next_emb, false)?;
        let b = DeviceBatch::build(meta, &self.rotary, self.kv_width, &self.device)?;
        self.attn.write_kv(&self.ln1.forward(&x)?, &b, kv)
    }
}

/// A checkpoint's multi-token-prediction head.
pub enum MtpHead {
    /// Qwen3.8-Flash-Next (`qwen4_exp`).
    Flash(Box<FlashMtp>),
    /// Dense Qwen3.5 / 3.6 / 3.8.
    Dense(Box<DenseMtp>),
}

impl MtpHead {
    /// The checkpoint's MTP head, or `None` when it has none this engine runs.
    pub fn load(src: &dyn WeightSource, cfg: &ModelConfig, max_seq_len: usize, p: &Placement) -> Result<Option<Self>> {
        if let Some(f) = FlashMtp::load(src, cfg, max_seq_len, p)? {
            return Ok(Some(Self::Flash(Box::new(f))));
        }
        if cfg.qwen38.is_none() && cfg.moe.is_none() && src.contains("mtp.fc.weight") {
            return Ok(Some(Self::Dense(Box::new(DenseMtp::load(src, cfg, max_seq_len, p)?))));
        }
        Ok(None)
    }

    /// (Re)allocate the head's KV pool; `num_slots` = the main model's KV slots.
    pub fn alloc_kv(&self, num_slots: usize) -> Result<()> {
        match self {
            Self::Flash(f) => f.alloc_kv(num_slots),
            Self::Dense(d) => {
                let mut kv = d.kv.write();
                *kv = None;
                *kv = Some(LayerKv::new(num_slots, d.kv_width / d.head_dim, d.head_dim, d.dtype, &d.device)?);
                Ok(())
            }
        }
    }

    /// Bytes the KV pools take per token.
    pub fn kv_bytes_per_token(&self) -> usize {
        match self {
            Self::Flash(f) => f.kv_bytes_per_token(),
            Self::Dense(d) => crate::kvcache::kv_layer_bytes(d.kv_width / d.head_dim, d.head_dim, d.dtype, &d.device),
        }
    }

    /// Run the head over every token of `meta` and return, for `rows`, the state the LM head
    /// reads and the input of a further draft step (see the two heads). `chained`: `hidden` is
    /// that second output of an earlier call rather than the main model's last-layer state.
    pub fn forward(&self, meta: &BatchMeta, hidden: &Tensor, next_emb: &Tensor, rows: &[u32], chained: bool) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Flash(f) => f.forward(meta, hidden, next_emb, rows),
            Self::Dense(d) => d.forward(meta, hidden, next_emb, rows, chained),
        }
    }

    /// The Qwen3.8-Flash-Next head (whose draft steps can be captured).
    pub fn flash(&self) -> Option<&FlashMtp> {
        match self {
            Self::Flash(f) => Some(f),
            Self::Dense(_) => None,
        }
    }

    /// Only the head's KV for every token of `meta` (same inputs as an unchained `forward`).
    pub fn fill_kv(&self, meta: &BatchMeta, hidden: &Tensor, next_emb: &Tensor) -> Result<()> {
        match self {
            Self::Flash(f) => f.fill_kv(meta, hidden, next_emb),
            Self::Dense(d) => d.fill_kv(meta, hidden, next_emb),
        }
    }

    /// Flash-Next: move the head's routed experts into the stage's expert slot cache.
    #[cfg(feature = "cuda")]
    pub fn attach_bank(&mut self, bank: super::moe::Bank, moe: &crate::config::MoeConfig, act: &str) -> Result<bool> {
        match self {
            Self::Flash(f) => f.attach_bank(bank, moe, act),
            Self::Dense(_) => Ok(false),
        }
    }
}

#[cfg(feature = "cuda")]
/// What a draft step's device tables depend on: positions, output slots and each sequence's
/// KV slots (a step prepared ahead must be the step that runs).
fn batch_sig(meta: &BatchMeta) -> Vec<u64> {
    let mut v: Vec<u64> = Vec::with_capacity(4 * meta.seqs.len() + 2 * meta.positions.len());
    v.extend(meta.positions.iter().map(|&x| u64::from(x)));
    v.extend(meta.out_loc.iter().map(|&x| u64::from(x) | 1 << 40));
    for s in &meta.seqs {
        v.push(s.kv_len as u64 | (s.q_len as u64) << 40);
        v.push(u64::from(s.state_slot) | 2 << 40);
        v.push(std::sync::Arc::as_ptr(&s.slots) as u64);
        v.push(s.slots.len() as u64);
        // and the slots themselves at both ends (an Arc's address can come back)
        v.extend(s.slots.iter().take(4).chain(s.slots.iter().rev().take(8)).map(|&x| u64::from(x) | 3 << 40));
    }
    v
}

#[cfg(feature = "cuda")]
mod graphs {
    use super::super::attention::DeviceBatch;
    use candle_core::cuda_backend::cudarc::driver::CudaGraph;
    use candle_core::Tensor;
    use std::collections::HashMap;

    /// `CARBON_MTP_GRAPHS` (default on): capture MTP draft steps.
    pub fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("CARBON_MTP_GRAPHS").map_or(true, |v| v != "0"))
    }

    pub struct Entry {
        pub graph: CudaGraph,
        pub h_in: Tensor,
        pub e_in: Tensor,
        pub r_in: Tensor,
        pub batch: DeviceBatch,
        pub picks: Tensor,
        pub multi: Tensor,
        /// The step whose tables `batch` already holds (`prepare`), by [`super::batch_sig`].
        pub prepared: Option<Vec<u64>>,
        /// `h_in`, `e_in` and `r_in` already hold the next replay's inputs (`chain_inputs`).
        pub inputs_ready: bool,
    }

    /// Keyed by (sequences, tokens per sequence, rows drafted from).
    #[derive(Default)]
    pub struct MtpGraphs {
        pub disabled: bool,
        pub seen: HashMap<(usize, usize, usize), u32>,
        pub entries: HashMap<(usize, usize, usize), Entry>,
    }

    // CudaGraph holds raw driver handles; every use goes through the mutex.
    unsafe impl Send for MtpGraphs {}
}

/// Replayed steps upload their batch tables packed (`CARBON_PACKED_BATCH=0`: one copy each).
#[cfg(feature = "cuda")]
pub(crate) fn packed_batches() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CARBON_PACKED_BATCH").map_or(true, |v| v != "0"))
}
