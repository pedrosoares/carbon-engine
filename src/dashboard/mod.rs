// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

//! `carbon dashboard`: a web dashboard for a running `carbon serve`. It only talks to the
//! engine over its HTTP API, so it attaches to an engine that is already serving (and can be
//! restarted on its own) without disturbing it.
//!
//! - **Monitor**: one sampler polls `/health`, `/v1/stats` and `/v1/requests` every couple of
//!   seconds (however many browsers are open) and keeps two hours of history: decode/prefill
//!   throughput, scheduler queue, KV / prefix cache / recurrent-state use, MTP acceptance,
//!   expert-cache hit rate, plus GPU (`nvidia-smi`) and host memory figures.
//! - **Chat** with the served model: streamed answers and reasoning, image input, video input
//!   (the browser samples frames), per-user long-term memory (`memory_save` / `memory_update`
//!   / `memory_delete` tools, memories in the system prompt), and MCP servers' tools.
//!
//! State lives in the data directory (default `~/.carbon/dashboard`): `mcp.json`,
//! `users/<user>/memory.json`, `users/<user>/chats/*.json`.

pub mod agent;
pub mod mcp;
pub mod store;

use anyhow::{Context, Result};
use axum::extract::{Path as AxPath, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const INDEX_HTML: &str = include_str!("index.html");
const HISTORY_POINTS: usize = 3600;
const REQUEST_RING: usize = 5000;

pub struct DashboardConfig {
    pub engine: String,
    pub listen: SocketAddr,
    pub data_dir: PathBuf,
    pub token: Option<String>,
    pub interval: Duration,
}

/// The latest engine snapshot plus history, filled by the sampler thread.
#[derive(Default)]
struct Monitor {
    health: Value,
    stats: Value,
    models: Value,
    gpus: Value,
    host: Value,
    error: Option<String>,
    last_ok: Option<f64>,
    history: VecDeque<Value>,
    requests: VecDeque<(u64, Value)>,
    next_request: u64,
}

struct AppState {
    cfg: DashboardConfig,
    monitor: Mutex<Monitor>,
    ctx: Arc<agent::Ctx>,
}

type Shared = Arc<AppState>;

fn now_s() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn api_err(code: StatusCode, msg: impl std::fmt::Display) -> Response {
    (code, Json(json!({"error": {"message": msg.to_string()}}))).into_response()
}

fn bad(e: anyhow::Error) -> Response {
    api_err(StatusCode::BAD_REQUEST, format!("{e:#}"))
}

// ------------------------------------------------------------------- sampler

fn nvidia_smi() -> Value {
    let q = "index,name,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,fan.speed,pstate,pcie.link.gen.current,pcie.link.width.current";
    let Ok(out) = std::process::Command::new("nvidia-smi")
        .args([&format!("--query-gpu={q}"), "--format=csv,noheader,nounits"])
        .output()
    else {
        return json!([]);
    };
    if !out.status.success() {
        return json!([]);
    }
    let keys: Vec<&str> = q.split(',').collect();
    let num = |s: &str| s.trim().parse::<f64>().map(Value::from).unwrap_or(Value::Null);
    let mut gpus: Vec<Value> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| {
            let mut o = serde_json::Map::new();
            for (k, v) in keys.iter().zip(l.split(',')) {
                let v = v.trim();
                let val = match *k {
                    "name" | "uuid" | "pstate" => json!(v),
                    _ => num(v),
                };
                o.insert(k.replace('.', "_"), val);
            }
            o.insert("processes".into(), json!([]));
            Value::Object(o)
        })
        .collect();
    // per-process memory, matched by GPU uuid
    if let Ok(p) = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"])
        .output()
    {
        for l in String::from_utf8_lossy(&p.stdout).lines() {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            if f.len() < 4 {
                continue;
            }
            if let Some(g) = gpus.iter_mut().find(|g| g["uuid"] == f[0]) {
                g["processes"].as_array_mut().unwrap().push(json!({
                    "pid": f[1].parse::<u64>().ok(), "name": f[2], "used_mib": f[3].parse::<f64>().ok(),
                }));
            }
        }
    }
    json!(gpus)
}

fn host_info() -> Value {
    let mut mem = serde_json::Map::new();
    if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
        for l in s.lines() {
            let mut it = l.split_whitespace();
            let (Some(k), Some(v)) = (it.next(), it.next()) else { continue };
            let k = k.trim_end_matches(':');
            if matches!(k, "MemTotal" | "MemAvailable" | "Cached" | "SwapTotal" | "SwapFree" | "Shmem") {
                if let Ok(kb) = v.parse::<u64>() {
                    mem.insert(k.into(), json!(kb * 1024));
                }
            }
        }
    }
    let load = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .map(|s| s.split_whitespace().take(3).filter_map(|x| x.parse::<f64>().ok()).collect::<Vec<_>>())
        .unwrap_or_default();
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0);
    json!({"mem": mem, "load": load, "cpus": cpus})
}

/// Cumulative counters from the last stats, to turn into rates.
#[derive(Default)]
struct Prev {
    t: f64,
    generated: f64,
    prompt: f64,
    mtp_drafts: f64,
    mtp_accepted: f64,
    hits: f64,
    misses: f64,
    instance: String,
    /// (time, completed) over the last minute, for a smooth requests-per-minute line
    window: VecDeque<(f64, f64)>,
}

fn history_point(stats: &Value, gpus: &Value, host: &Value, prev: &mut Prev) -> Value {
    let t = now_s();
    let s = &stats["scheduler"];
    let f = |v: &Value| v.as_f64().unwrap_or(0.0);
    let generated = f(&s["total_generated_tokens"]);
    let prompt = f(&s["total_prompt_tokens"]);
    let completed = f(&stats["requests"]["completed"]);
    let (drafts, accepted) = (f(&s["mtp_drafts"]), f(&s["mtp_accepted"]));
    let (mut hits, mut misses) = (0.0, 0.0);
    for st in s["stages"].as_array().into_iter().flatten() {
        hits += f(&st["experts"]["hits"]);
        misses += f(&st["experts"]["misses"]);
    }
    let inst = stats["instance_id"].as_str().unwrap_or("").to_string();
    let fresh = prev.t == 0.0 || inst != prev.instance;
    if fresh {
        prev.window.clear();
    }
    prev.window.push_back((t, completed));
    while prev.window.front().is_some_and(|(t0, _)| t - t0 > 60.0) {
        prev.window.pop_front();
    }
    let req_per_min = match prev.window.front() {
        Some(&(t0, c0)) if t - t0 >= 10.0 && completed >= c0 => json!((completed - c0) / (t - t0) * 60.0),
        _ => Value::Null,
    };
    let dt = (t - prev.t).max(1e-3);
    let rate = |now: f64, before: f64| if fresh || now < before { Value::Null } else { json!((now - before) / dt) };
    let ratio = |a: f64, b: f64| if fresh || b <= 0.0 { Value::Null } else { json!(a / b) };
    let g0 = &gpus[0];
    let cap = f(&s["kv_capacity"]);
    let point = json!({
        "t": (t * 1000.0).round() / 1000.0,
        "decode_tps": stats["throughput"]["decode_tps"],
        "prefill_tps": stats["throughput"]["prefill_tps"],
        "gen_tps": rate(generated, prev.generated),
        "prompt_tps": rate(prompt, prev.prompt),
        "req_per_min": req_per_min,
        "running": s["running"], "waiting": s["waiting"],
        "active": stats["requests"]["active"],
        "kv_used": if cap > 0.0 { json!(cap - f(&s["kv_free"])) } else { Value::Null },
        "kv_capacity": s["kv_capacity"],
        "prefix_cached": s["prefix_cached_tokens"],
        "state_used": stats["mamba"]["used_slots"],
        "host_gap_us": stats["throughput"]["host_gap_us"],
        "mtp_accept": ratio(accepted - prev.mtp_accepted, drafts - prev.mtp_drafts),
        "expert_hit": ratio(hits - prev.hits, (hits - prev.hits) + (misses - prev.misses)),
        "gpu_util": g0["utilization_gpu"], "gpu_mem": g0["memory_used"],
        "gpu_temp": g0["temperature_gpu"], "gpu_power": g0["power_draw"],
        "host_avail": host["mem"]["MemAvailable"],
    });
    let window = std::mem::take(&mut prev.window);
    *prev = Prev { t, generated, prompt, mtp_drafts: drafts, mtp_accepted: accepted, hits, misses, instance: inst, window };
    point
}

fn sampler(state: Shared) {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(3))
        .timeout(Duration::from_secs(10))
        .build();
    let base = state.cfg.engine.clone();
    let get = |path: &str| -> Result<Value> {
        Ok(agent.get(&format!("{base}{path}")).call()?.into_json()?)
    };
    let mut prev = Prev::default();
    let mut last_models = Instant::now() - Duration::from_secs(3600);
    let mut req_cursor: u64 = 0;
    let mut instance = String::new();
    loop {
        let t0 = Instant::now();
        let gpus = nvidia_smi();
        let host = host_info();
        let r = (|| -> Result<(Value, Value)> { Ok((get("/health")?, get("/v1/stats")?)) })();
        let models = if last_models.elapsed() > Duration::from_secs(30) {
            get("/v1/models").ok()
        } else {
            None
        };
        let mut new_reqs = vec![];
        if let Ok((_, stats)) = &r {
            let inst = stats["instance_id"].as_str().unwrap_or("").to_string();
            if inst != instance {
                instance = inst; // a restarted engine starts its cursor over
                req_cursor = 0;
            }
            if let Ok(v) = get(&format!("/v1/requests?since={req_cursor}&limit=1000")) {
                req_cursor = v["next_cursor"].as_u64().unwrap_or(req_cursor);
                new_reqs = v["requests"].as_array().cloned().unwrap_or_default();
            }
        }
        {
            let mut m = state.monitor.lock();
            m.gpus = gpus.clone();
            m.host = host.clone();
            if let Some(mo) = models {
                m.models = mo;
                last_models = Instant::now();
            }
            match r {
                Ok((health, stats)) => {
                    let p = history_point(&stats, &gpus, &host, &mut prev);
                    m.health = health;
                    m.stats = stats;
                    m.error = None;
                    m.last_ok = Some(now_s());
                    if m.history.len() == HISTORY_POINTS {
                        m.history.pop_front();
                    }
                    m.history.push_back(p);
                }
                Err(e) => {
                    m.error = Some(format!("engine unreachable at {base}: {e:#}"));
                    // keep the GPU line going while the engine is away
                    if m.history.len() == HISTORY_POINTS {
                        m.history.pop_front();
                    }
                    let g0 = &gpus[0];
                    m.history.push_back(json!({"t": now_s(), "gpu_util": g0["utilization_gpu"], "gpu_mem": g0["memory_used"], "gpu_temp": g0["temperature_gpu"], "gpu_power": g0["power_draw"], "host_avail": host["mem"]["MemAvailable"]}));
                }
            }
            for rq in new_reqs {
                let id = m.next_request;
                m.next_request += 1;
                if m.requests.len() == REQUEST_RING {
                    m.requests.pop_front();
                }
                m.requests.push_back((id, rq));
            }
        }
        std::thread::sleep(state.cfg.interval.saturating_sub(t0.elapsed()));
    }
}

// -------------------------------------------------------------------- routes

async fn index() -> impl IntoResponse {
    (
        [(header::CACHE_CONTROL, "no-store"), (header::CONTENT_SECURITY_POLICY, "default-src 'self' 'unsafe-inline' data: blob:; img-src 'self' data: blob:; media-src 'self' data: blob:")],
        Html(INDEX_HTML),
    )
}

async fn overview(State(s): State<Shared>) -> Json<Value> {
    let m = s.monitor.lock();
    Json(json!({
        "engine_url": s.cfg.engine, "ok": m.error.is_none() && m.last_ok.is_some(),
        "error": m.error, "last_ok": m.last_ok, "ts": now_s(),
        "health": m.health, "stats": m.stats, "models": m.models,
        "gpus": m.gpus, "host": m.host, "data_dir": s.cfg.data_dir.display().to_string(),
        "interval_ms": s.cfg.interval.as_millis() as u64,
    }))
}

#[derive(Deserialize)]
struct SinceQuery {
    #[serde(default)]
    since: f64,
    #[serde(default)]
    limit: Option<usize>,
}

async fn history(State(s): State<Shared>, Query(q): Query<SinceQuery>) -> Json<Value> {
    let m = s.monitor.lock();
    let pts: Vec<&Value> = m.history.iter().filter(|p| p["t"].as_f64().unwrap_or(0.0) > q.since).collect();
    Json(json!({"points": pts}))
}

async fn requests(State(s): State<Shared>, Query(q): Query<SinceQuery>) -> Json<Value> {
    let m = s.monitor.lock();
    let since = q.since as u64;
    let limit = q.limit.unwrap_or(1000).clamp(1, REQUEST_RING);
    let list: Vec<&Value> = m.requests.iter().filter(|(id, _)| *id >= since).take(limit).map(|(_, r)| r).collect();
    let next = m.requests.iter().filter(|(id, _)| *id >= since).nth(limit).map(|(id, _)| *id).unwrap_or(m.next_request);
    Json(json!({"requests": list, "next_cursor": next}))
}

#[derive(Deserialize)]
struct UserQuery {
    user: String,
}

#[derive(Deserialize)]
struct MemoryBody {
    user: String,
    text: String,
}

async fn users(State(s): State<Shared>) -> Json<Value> {
    Json(json!({"users": s.ctx.store.users()}))
}

async fn memory_list(State(s): State<Shared>, Query(q): Query<UserQuery>) -> Response {
    match s.ctx.store.memories(&q.user) {
        Ok(m) => Json(json!({"memories": m})).into_response(),
        Err(e) => bad(e),
    }
}

async fn memory_add(State(s): State<Shared>, Json(b): Json<MemoryBody>) -> Response {
    match s.ctx.store.add_memory(&b.user, &b.text, "user") {
        Ok(m) => Json(json!(m)).into_response(),
        Err(e) => bad(e),
    }
}

async fn memory_update(State(s): State<Shared>, AxPath(id): AxPath<String>, Json(b): Json<MemoryBody>) -> Response {
    match s.ctx.store.update_memory(&b.user, &id, &b.text) {
        Ok(m) => Json(json!(m)).into_response(),
        Err(e) => bad(e),
    }
}

async fn memory_delete(State(s): State<Shared>, AxPath(id): AxPath<String>, Query(q): Query<UserQuery>) -> Response {
    match s.ctx.store.delete_memory(&q.user, &id) {
        Ok(true) => Json(json!({"deleted": id})).into_response(),
        Ok(false) => api_err(StatusCode::NOT_FOUND, format!("no memory {id}")),
        Err(e) => bad(e),
    }
}

async fn chats_list(State(s): State<Shared>, Query(q): Query<UserQuery>) -> Response {
    match s.ctx.store.chats(&q.user) {
        Ok(c) => Json(json!({"chats": c})).into_response(),
        Err(e) => bad(e),
    }
}

async fn chat_get(State(s): State<Shared>, AxPath(id): AxPath<String>, Query(q): Query<UserQuery>) -> Response {
    match s.ctx.store.chat(&q.user, &id) {
        Ok(Some(c)) => Json(c).into_response(),
        Ok(None) => api_err(StatusCode::NOT_FOUND, "no such conversation"),
        Err(e) => bad(e),
    }
}

async fn chat_put(State(s): State<Shared>, AxPath(id): AxPath<String>, Query(q): Query<UserQuery>, Json(b): Json<Value>) -> Response {
    let st = s.clone();
    match tokio::task::spawn_blocking(move || st.ctx.store.save_chat(&q.user, &id, b)).await {
        Ok(Ok(())) => Json(json!({"ok": true})).into_response(),
        Ok(Err(e)) => bad(e),
        Err(e) => api_err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn chat_delete(State(s): State<Shared>, AxPath(id): AxPath<String>, Query(q): Query<UserQuery>) -> Response {
    match s.ctx.store.delete_chat(&q.user, &id) {
        Ok(_) => Json(json!({"ok": true})).into_response(),
        Err(e) => bad(e),
    }
}

async fn mcp_status(State(s): State<Shared>) -> Json<Value> {
    let st = s.clone();
    Json(tokio::task::spawn_blocking(move || st.ctx.mcp.status()).await.unwrap_or(Value::Null))
}

#[derive(Deserialize)]
struct McpBody {
    name: String,
    config: Value,
}

async fn mcp_upsert(State(s): State<Shared>, Json(b): Json<McpBody>) -> Response {
    let st = s.clone();
    match tokio::task::spawn_blocking(move || st.ctx.mcp.upsert(&b.name, b.config).map(|_| st.ctx.mcp.status())).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => bad(e),
        Err(e) => api_err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn mcp_delete(State(s): State<Shared>, AxPath(name): AxPath<String>) -> Response {
    let st = s.clone();
    match tokio::task::spawn_blocking(move || st.ctx.mcp.remove(&name)).await {
        Ok(Ok(_)) => Json(json!({"ok": true})).into_response(),
        Ok(Err(e)) => bad(e),
        Err(e) => api_err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn mcp_reconnect(State(s): State<Shared>, AxPath(name): AxPath<String>) -> Response {
    let st = s.clone();
    let _ = tokio::task::spawn_blocking(move || st.ctx.mcp.connect(&name)).await;
    mcp_status(State(s)).await.into_response()
}

#[derive(Deserialize)]
struct EnabledBody {
    enabled: bool,
}

async fn mcp_enabled(State(s): State<Shared>, AxPath(name): AxPath<String>, Json(b): Json<EnabledBody>) -> Response {
    let st = s.clone();
    match tokio::task::spawn_blocking(move || st.ctx.mcp.set_enabled(&name, b.enabled)).await {
        Ok(Ok(())) => mcp_status(State(s)).await.into_response(),
        Ok(Err(e)) => bad(e),
        Err(e) => api_err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn chat(State(s): State<Shared>, Json(req): Json<agent::ChatRequest>) -> Response {
    if !store::valid_user(&req.user) {
        return api_err(StatusCode::BAD_REQUEST, "invalid user name");
    }
    if req.messages.is_empty() {
        return api_err(StatusCode::BAD_REQUEST, "no messages");
    }
    let model = s.monitor.lock().models["data"][0]["id"].as_str().unwrap_or("default").to_string();
    let (tx, rx) = tokio::sync::mpsc::channel::<Value>(256);
    let ctx = s.ctx.clone();
    tokio::task::spawn_blocking(move || agent::run(ctx, req, model, tx));
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx)
        .map(|v| Ok::<_, std::convert::Infallible>(Event::default().data(v.to_string())));
    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(10))).into_response()
}

use tokio_stream::StreamExt as _;

/// With `--token`, every request needs it (header, `?token=` once, or the cookie it sets).
async fn auth(State(s): State<Shared>, headers: HeaderMap, req: Request, next: Next) -> Response {
    let Some(tok) = s.cfg.token.as_deref() else {
        return next.run(req).await;
    };
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.strip_prefix("Bearer "))
        .is_some_and(|t| t == tok);
    let cookie = headers
        .get(header::COOKIE)
        .and_then(|h| h.to_str().ok())
        .is_some_and(|c| c.split(';').any(|kv| kv.trim() == format!("carbon_dash={tok}")));
    let query = req
        .uri()
        .query()
        .is_some_and(|q| q.split('&').any(|kv| kv == format!("token={tok}")));
    if bearer || cookie {
        return next.run(req).await;
    }
    if query {
        let mut r = next.run(req).await;
        if let Ok(v) = format!("carbon_dash={tok}; Path=/; HttpOnly; SameSite=Strict").parse() {
            r.headers_mut().insert(header::SET_COOKIE, v);
        }
        return r;
    }
    api_err(StatusCode::UNAUTHORIZED, "dashboard token required: open the URL with ?token=...")
}

fn router(state: Shared) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/api/overview", get(overview))
        .route("/api/history", get(history))
        .route("/api/requests", get(requests))
        .route("/api/users", get(users))
        .route("/api/memory", get(memory_list).post(memory_add))
        .route("/api/memory/{id}", put(memory_update).delete(memory_delete))
        .route("/api/chats", get(chats_list))
        .route("/api/chats/{id}", get(chat_get).put(chat_put).delete(chat_delete))
        .route("/api/mcp", get(mcp_status).post(mcp_upsert))
        .route("/api/mcp/{name}", axum::routing::delete(mcp_delete))
        .route("/api/mcp/{name}/reconnect", post(mcp_reconnect))
        .route("/api/mcp/{name}/enabled", post(mcp_enabled))
        .route("/api/chat", post(chat))
        .layer(axum::extract::DefaultBodyLimit::max(256 << 20))
        .layer(middleware::from_fn_with_state(state.clone(), auth))
        .with_state(state)
}

pub fn default_data_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".carbon")
        .join("dashboard")
}

/// Run the dashboard until interrupted.
pub fn run(cfg: DashboardConfig) -> Result<()> {
    if !cfg.listen.ip().is_loopback() && cfg.token.is_none() {
        anyhow::bail!(
            "--listen {} is reachable from other machines: give --token (MCP servers run commands on this host)",
            cfg.listen
        );
    }
    let store = Arc::new(store::Store::new(cfg.data_dir.clone())?);
    let mcp = mcp::Manager::load(cfg.data_dir.join("mcp.json"))?;
    let ctx = Arc::new(agent::Ctx { engine: cfg.engine.clone(), store, mcp });
    let state = Arc::new(AppState { cfg, monitor: Mutex::new(Monitor::default()), ctx });
    {
        let st = state.clone();
        std::thread::Builder::new().name("dash-sampler".into()).spawn(move || sampler(st))?;
    }
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    rt.block_on(async move {
        let addr = state.cfg.listen;
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("binding {addr}"))?;
        tracing::info!(
            "dashboard on http://{addr}{} for engine {} (data in {})",
            state.cfg.token.as_ref().map(|t| format!("/?token={t}")).unwrap_or_default(),
            state.cfg.engine,
            state.cfg.data_dir.display()
        );
        axum::serve(listener, router(state)).await?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_from_counters() {
        let mut prev = Prev::default();
        let stats = |gen: u64, inst: &str| json!({
            "instance_id": inst, "requests": {"completed": 1, "active": 2},
            "throughput": {"decode_tps": 10.0},
            "scheduler": {"total_generated_tokens": gen, "total_prompt_tokens": 0, "kv_capacity": 100, "kv_free": 40,
                          "mtp_drafts": 0, "mtp_accepted": 0, "stages": [{"experts": {"hits": 3, "misses": 1}}]},
        });
        let p = history_point(&stats(100, "a"), &json!([]), &json!({}), &mut prev);
        assert!(p["gen_tps"].is_null()); // first point: no rate yet
        assert_eq!(p["kv_used"], 60.0);
        prev.t -= 2.0;
        let p = history_point(&stats(300, "a"), &json!([]), &json!({}), &mut prev);
        let r = p["gen_tps"].as_f64().unwrap();
        assert!((r - 100.0).abs() < 1.0, "{r}");
        // a restarted engine (new instance id) does not produce a bogus rate
        let p = history_point(&stats(5, "b"), &json!([]), &json!({}), &mut prev);
        assert!(p["gen_tps"].is_null());
    }
}
