// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

//! The dashboard chat turn: send the conversation to the engine's `/v1/chat/completions`
//! (streamed) with the user's memories in the system prompt and the memory + MCP tools
//! attached, run the tool calls the model makes, feed the results back, and repeat until the
//! model answers without calling a tool. Everything that happens is sent to the browser as
//! events; when the browser goes away the engine request is dropped, which aborts it.

use super::mcp::Manager;
use super::store::Store;
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::Sender;

#[derive(Deserialize, Default, Clone)]
#[serde(default)]
pub struct Settings {
    /// System prompt; empty for none (memory and MCP notes are still added).
    pub system: String,
    pub max_tokens: Option<u64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u64>,
    pub min_p: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub seed: Option<u64>,
    /// "default", "on", "off" or one of the model's reasoning efforts.
    pub thinking: String,
    /// Put memories in the prompt and give the model the memory tools.
    pub memory: Option<bool>,
    /// Give the model the MCP tools.
    pub mcp: Option<bool>,
    /// Only these MCP servers (all connected ones when absent).
    pub mcp_servers: Option<Vec<String>>,
    /// Model calls per turn before giving up on tools (default 10).
    pub max_steps: Option<usize>,
    /// Tool output kept for the model, in characters (default 12000).
    pub tool_result_chars: Option<usize>,
}

#[derive(Deserialize)]
pub struct ChatRequest {
    pub user: String,
    /// The conversation so far in OpenAI chat format, ending with the new user message.
    pub messages: Vec<Value>,
    #[serde(default)]
    pub settings: Settings,
}

pub struct Ctx {
    pub engine: String,
    pub store: Arc<Store>,
    pub mcp: Arc<Manager>,
}

/// Request-body tag: the dashboard's requests are kept out of a teacher dataset by engines
/// that honour it, and are recognisable in the ones recorded by older engines.
pub fn request_metadata() -> Value {
    json!({"source": "carbon-dashboard", "teacher_capture": false})
}

struct Emitter(Sender<Value>);

impl Emitter {
    /// False once the browser is gone.
    fn send(&self, v: Value) -> bool {
        self.0.blocking_send(v).is_ok()
    }
}

fn builtin_tools() -> Vec<Value> {
    vec![
        json!({"type": "function", "function": {
            "name": "memory_save",
            "description": "Save a durable fact about the user (preferences, background, ongoing projects, how they like answers) to long-term memory, so future conversations know it. One short self-contained sentence per call. Do not save secrets or one-off details.",
            "parameters": {"type": "object", "properties": {
                "text": {"type": "string", "description": "The fact, e.g. 'Prefers answers in Portuguese.'"}
            }, "required": ["text"]},
        }}),
        json!({"type": "function", "function": {
            "name": "memory_delete",
            "description": "Delete a memory that is wrong or outdated, by its id (shown in brackets in the memory list).",
            "parameters": {"type": "object", "properties": {
                "id": {"type": "string", "description": "Memory id, e.g. 'm3'."}
            }, "required": ["id"]},
        }}),
        json!({"type": "function", "function": {
            "name": "memory_update",
            "description": "Replace the text of an existing memory, by its id.",
            "parameters": {"type": "object", "properties": {
                "id": {"type": "string"}, "text": {"type": "string"}
            }, "required": ["id", "text"]},
        }}),
    ]
}

fn system_prompt(ctx: &Ctx, req: &ChatRequest, memory: bool, mcp: bool) -> Result<String> {
    let mut s = req.settings.system.trim().to_string();
    let today = crate::server::metrics::utc_timestamp();
    let today = today.get(..10).unwrap_or(&today);
    if !s.is_empty() {
        s.push_str("\n\n");
    }
    s.push_str(&format!("Today's date is {today}. You are talking with the user \"{}\".", req.user));
    if memory {
        let mems = ctx.store.memories(&req.user)?;
        s.push_str("\n\n# Memory\nYou have a long-term memory about this user that persists across conversations. ");
        s.push_str("When they tell you something worth remembering (preferences, background, projects, corrections), save it with `memory_save`; fix or remove outdated entries with `memory_update` / `memory_delete`. Don't mention the memory system unless asked.\n");
        if mems.is_empty() {
            s.push_str("\nNothing is saved yet.");
        } else {
            s.push_str("\nWhat you remember:\n");
            for m in &mems {
                s.push_str(&format!("- [{}] {}\n", m.id, m.text));
            }
        }
    }
    if mcp {
        for (name, ins) in ctx.mcp.instructions() {
            s.push_str(&format!("\n\n# Tools from MCP server \"{name}\"\n{}", ins.trim()));
        }
    }
    Ok(s)
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max).collect();
    out.push_str(&format!("\n… [truncated: {} characters in all]", s.chars().count()));
    out
}

/// An MCP tools/call result as (text for display, content for the tool message, is_error).
fn mcp_content(result: &Value, max: usize) -> (String, Value, bool) {
    let mut text = String::new();
    let mut images = vec![];
    for part in result["content"].as_array().into_iter().flatten() {
        match part["type"].as_str() {
            Some("text") => {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(part["text"].as_str().unwrap_or(""));
            }
            Some("image") => {
                let mime = part["mimeType"].as_str().unwrap_or("image/png");
                images.push(format!("data:{mime};base64,{}", part["data"].as_str().unwrap_or("")));
            }
            Some("resource") => {
                let r = &part["resource"];
                if let Some(t) = r["text"].as_str() {
                    text.push_str(&format!("\n[resource {}]\n{t}", r["uri"].as_str().unwrap_or("")));
                } else {
                    text.push_str(&format!("\n[binary resource {}]", r["uri"].as_str().unwrap_or("")));
                }
            }
            Some("resource_link") => {
                text.push_str(&format!("\n[resource link {} {}]", part["name"].as_str().unwrap_or(""), part["uri"].as_str().unwrap_or("")));
            }
            Some("audio") => text.push_str("\n[audio content omitted]"),
            _ => {}
        }
    }
    if text.is_empty() && images.is_empty() {
        if let Some(sc) = result.get("structuredContent") {
            text = sc.to_string();
        }
    }
    let is_error = result["isError"].as_bool().unwrap_or(false);
    let text = truncate_chars(&text, max);
    let content = if images.is_empty() {
        json!(text)
    } else {
        let mut parts = vec![json!({"type": "text", "text": text})];
        parts.extend(images.iter().map(|u| json!({"type": "image_url", "image_url": {"url": u}})));
        json!(parts)
    };
    let display = if images.is_empty() { text } else { format!("{text}\n[{} image(s)]", images.len()) };
    (display, content, is_error)
}

/// Run one tool call; returns (display text, tool message content, is_error).
fn run_tool(ctx: &Ctx, req: &ChatRequest, name: &str, args: &str, max: usize, em: &Emitter) -> (String, Value, bool) {
    let parsed: Result<Value> = if args.trim().is_empty() {
        Ok(json!({}))
    } else {
        serde_json::from_str(args).context("the arguments are not valid JSON")
    };
    let args = match parsed {
        Ok(a) => a,
        Err(e) => {
            let t = format!("Error: {e:#}");
            return (t.clone(), json!(t), true);
        }
    };
    let builtin = |r: Result<String>| match r {
        Ok(t) => (t.clone(), json!(t), false),
        Err(e) => {
            let t = format!("Error: {e:#}");
            (t.clone(), json!(t), true)
        }
    };
    let s = |k: &str| args[k].as_str().map(str::to_string).with_context(|| format!("missing `{k}`"));
    let mem_changed = || {
        if let Ok(m) = ctx.store.memories(&req.user) {
            em.send(json!({"type": "memory", "memories": m}));
        }
    };
    match name {
        "memory_save" => {
            let r = builtin(s("text").and_then(|t| ctx.store.add_memory(&req.user, &t, "model")).map(|m| format!("Saved as [{}].", m.id)));
            mem_changed();
            r
        }
        "memory_delete" => {
            let r = builtin(s("id").and_then(|id| {
                Ok(if ctx.store.delete_memory(&req.user, &id)? { format!("Deleted [{id}].") } else { bail!("no memory [{id}]") })
            }));
            mem_changed();
            r
        }
        "memory_update" => {
            let r = builtin(s("id").and_then(|id| ctx.store.update_memory(&req.user, &id, &s("text")?)).map(|m| format!("Updated [{}].", m.id)));
            mem_changed();
            r
        }
        _ => match ctx.mcp.resolve(name) {
            None => {
                let t = format!("Error: there is no tool named `{name}`.");
                (t.clone(), json!(t), true)
            }
            Some((_server, tool, client)) => {
                let r = client.lock().call_tool(&tool, args);
                match r {
                    Ok(v) => mcp_content(&v, max),
                    Err(e) => {
                        let t = format!("Error: {e:#}");
                        (t.clone(), json!(t), true)
                    }
                }
            }
        },
    }
}

#[derive(Default)]
struct Step {
    content: String,
    reasoning: String,
    /// (id, name, arguments) by stream index
    calls: Vec<(String, String, String)>,
    finish: Option<String>,
    prompt: u64,
    completion: u64,
    cached: u64,
    ttft: Option<Duration>,
    aborted: bool,
}

fn stream_step(agent: &ureq::Agent, ctx: &Ctx, body: &Value, em: &Emitter) -> Result<Step> {
    let t0 = Instant::now();
    let resp = match agent.post(&format!("{}/v1/chat/completions", ctx.engine)).send_json(body.clone()) {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => {
            let v: Value = r.into_json().unwrap_or(Value::Null);
            bail!("engine refused the request (HTTP {code}): {}", v["error"]["message"].as_str().unwrap_or(""));
        }
        Err(e) => bail!("engine unreachable at {}: {e}", ctx.engine),
    };
    let mut st = Step::default();
    for line in BufReader::new(resp.into_reader()).lines() {
        let line = line.context("reading the engine's stream")?;
        let Some(data) = line.strip_prefix("data:").map(str::trim) else { continue };
        if data == "[DONE]" {
            break;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
        if let Some(e) = v.get("error") {
            bail!("{}", e["message"].as_str().unwrap_or("engine error"));
        }
        if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
            st.prompt = u["prompt_tokens"].as_u64().unwrap_or(0);
            st.completion = u["completion_tokens"].as_u64().unwrap_or(0);
            st.cached = u.pointer("/prompt_tokens_details/cached_tokens").and_then(|c| c.as_u64()).unwrap_or(0);
        }
        let Some(c) = v["choices"].get(0) else { continue };
        let d = &c["delta"];
        let mut ok = true;
        for k in ["reasoning_content", "reasoning"] {
            if let Some(r) = d[k].as_str().filter(|r| !r.is_empty()) {
                st.ttft.get_or_insert_with(|| t0.elapsed());
                st.reasoning.push_str(r);
                ok &= em.send(json!({"type": "reasoning", "text": r}));
            }
        }
        if let Some(t) = d["content"].as_str().filter(|t| !t.is_empty()) {
            st.ttft.get_or_insert_with(|| t0.elapsed());
            st.content.push_str(t);
            ok &= em.send(json!({"type": "content", "text": t}));
        }
        for tc in d["tool_calls"].as_array().into_iter().flatten() {
            st.ttft.get_or_insert_with(|| t0.elapsed());
            let idx = tc["index"].as_u64().unwrap_or(st.calls.len() as u64) as usize;
            while st.calls.len() <= idx {
                st.calls.push(Default::default());
            }
            let slot = &mut st.calls[idx];
            if let Some(id) = tc["id"].as_str() {
                slot.0 = id.into();
            }
            if let Some(n) = tc.pointer("/function/name").and_then(|n| n.as_str()) {
                slot.1.push_str(n);
            }
            match tc.pointer("/function/arguments") {
                Some(Value::String(a)) => slot.2.push_str(a),
                Some(Value::Object(_)) => slot.2 = tc["function"]["arguments"].to_string(),
                _ => {}
            }
        }
        if let Some(f) = c["finish_reason"].as_str() {
            st.finish = Some(f.into());
        }
        if !ok {
            st.aborted = true; // dropping the response aborts the request on the engine
            return Ok(st);
        }
    }
    let decode = st.ttft.map(|t| t0.elapsed().saturating_sub(t).as_secs_f64()).unwrap_or(0.0);
    em.send(json!({
        "type": "usage", "prompt_tokens": st.prompt, "completion_tokens": st.completion,
        "cached_tokens": st.cached, "finish_reason": st.finish,
        "ttft_ms": st.ttft.map(|t| t.as_millis() as u64),
        "total_ms": t0.elapsed().as_millis() as u64,
        "decode_tps": if decode > 0.05 && st.completion > 1 { st.completion.saturating_sub(1) as f64 / decode } else { 0.0 },
    }));
    Ok(st)
}

/// Run a chat turn, sending events to `tx` until done (or the receiver is dropped).
pub fn run(ctx: Arc<Ctx>, req: ChatRequest, model: String, tx: Sender<Value>) {
    let em = Emitter(tx);
    if let Err(e) = run_inner(&ctx, &req, &model, &em) {
        em.send(json!({"type": "error", "message": format!("{e:#}")}));
    }
    em.send(json!({"type": "done"}));
}

fn run_inner(ctx: &Ctx, req: &ChatRequest, model: &str, em: &Emitter) -> Result<()> {
    let st = &req.settings;
    let memory = st.memory.unwrap_or(true);
    let use_mcp = st.mcp.unwrap_or(true);
    let mut tools = vec![];
    if memory {
        tools.extend(builtin_tools());
    }
    if use_mcp {
        tools.extend(ctx.mcp.openai_tools(st.mcp_servers.as_deref()));
    }
    let system = system_prompt(ctx, req, memory, use_mcp)?;
    let mut convo: Vec<Value> = vec![json!({"role": "system", "content": system})];
    convo.extend(req.messages.iter().filter(|m| m["role"] != "system").cloned());
    em.send(json!({"type": "start", "tools": tools.iter().map(|t| t["function"]["name"].clone()).collect::<Vec<_>>(), "system": system}));

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(1800))
        .build();
    let max_steps = st.max_steps.unwrap_or(10).clamp(1, 50);
    let max_chars = st.tool_result_chars.unwrap_or(12000).clamp(500, 1_000_000);
    for step in 0..max_steps {
        let mut body = json!({
            "model": model, "messages": convo, "stream": true,
            "stream_options": {"include_usage": true},
            "metadata": request_metadata(),
        });
        if let Some(m) = st.max_tokens {
            body["max_tokens"] = json!(m);
        }
        for (k, v) in [("temperature", st.temperature), ("top_p", st.top_p), ("min_p", st.min_p), ("presence_penalty", st.presence_penalty), ("repetition_penalty", st.repetition_penalty)] {
            if let Some(v) = v {
                body[k] = json!(v);
            }
        }
        if let Some(k) = st.top_k {
            body["top_k"] = json!(k);
        }
        if let Some(s) = st.seed {
            body["seed"] = json!(s);
        }
        match st.thinking.as_str() {
            "" | "default" => {}
            "on" => body["chat_template_kwargs"] = json!({"enable_thinking": true}),
            "off" => body["chat_template_kwargs"] = json!({"enable_thinking": false}),
            effort => body["reasoning_effort"] = json!(effort),
        }
        // the last step gets no tools, so the model has to answer
        if !tools.is_empty() && step + 1 < max_steps {
            body["tools"] = json!(tools);
        }
        em.send(json!({"type": "step", "step": step}));
        let s = stream_step(&agent, ctx, &body, em)?;
        if s.aborted {
            return Ok(());
        }
        let mut msg = json!({"role": "assistant", "content": s.content});
        if !s.reasoning.is_empty() {
            msg["reasoning_content"] = json!(s.reasoning);
        }
        let calls: Vec<(String, String, String)> = s
            .calls
            .into_iter()
            .enumerate()
            .filter(|(_, c)| !c.1.is_empty())
            .map(|(i, (id, n, a))| (if id.is_empty() { format!("call_{step}_{i}") } else { id }, n, a))
            .collect();
        if !calls.is_empty() {
            msg["tool_calls"] = json!(calls
                .iter()
                .map(|(id, n, a)| json!({"id": id, "type": "function", "function": {"name": n, "arguments": a}}))
                .collect::<Vec<_>>());
        }
        convo.push(msg.clone());
        if !em.send(json!({"type": "message", "message": msg})) {
            return Ok(());
        }
        if calls.is_empty() {
            return Ok(());
        }
        for (id, name, args) in calls {
            em.send(json!({"type": "tool_call", "id": id, "name": name, "arguments": args}));
            let t0 = Instant::now();
            let (display, content, is_error) = run_tool(ctx, req, &name, &args, max_chars, em);
            let tmsg = json!({"role": "tool", "tool_call_id": id, "name": name, "content": content});
            convo.push(tmsg.clone());
            let ok = em.send(json!({
                "type": "tool_result", "id": id, "name": name, "text": display,
                "is_error": is_error, "ms": t0.elapsed().as_millis() as u64,
            })) && em.send(json!({"type": "message", "message": tmsg}));
            if !ok {
                return Ok(());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_results() {
        let (d, c, e) = mcp_content(&json!({"content": [{"type": "text", "text": "hello"}]}), 100);
        assert_eq!((d.as_str(), c, e), ("hello", json!("hello"), false));
        let (_, c, e) = mcp_content(
            &json!({"isError": true, "content": [{"type": "text", "text": "a"}, {"type": "image", "mimeType": "image/png", "data": "QUJD"}]}),
            100,
        );
        assert!(e);
        assert_eq!(c[1]["image_url"]["url"], "data:image/png;base64,QUJD");
        let (d, _, _) = mcp_content(&json!({"content": [{"type": "text", "text": "x".repeat(50)}]}), 10);
        assert!(d.starts_with("xxxxxxxxxx\n… [truncated"));
    }
}
