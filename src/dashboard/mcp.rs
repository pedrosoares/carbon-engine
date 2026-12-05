// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

//! A small Model Context Protocol client for the dashboard chat: it starts or connects to the
//! servers listed in `<data dir>/mcp.json` (the `mcpServers` layout Claude Desktop and Claude
//! Code use), lists their tools and calls them when the model asks.
//!
//! Transports: **stdio** (`{"command": ..., "args": [...], "env": {...}}`, newline-delimited
//! JSON-RPC on the child's stdin/stdout) and **streamable HTTP** (`{"url": ..., "headers":
//! {...}}`, POST per message, answered with JSON or an SSE stream, `Mcp-Session-Id` kept).
//! Calls block; the chat loop runs them on its own thread.

use anyhow::{anyhow, bail, Context, Result};
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

const PROTOCOL_VERSION: &str = "2025-06-18";
const CALL_TIMEOUT: Duration = Duration::from_secs(300);
const INIT_TIMEOUT: Duration = Duration::from_secs(60);
/// Keep the last lines of a stdio server's stderr for the dashboard.
const STDERR_LINES: usize = 40;

type Pending = Arc<Mutex<HashMap<u64, mpsc::Sender<Value>>>>;

enum Transport {
    Stdio {
        child: Child,
        stdin: Arc<Mutex<ChildStdin>>,
        pending: Pending,
        stderr: Arc<Mutex<Vec<String>>>,
    },
    Http {
        url: String,
        headers: Vec<(String, String)>,
        session: Mutex<Option<String>>,
        agent: ureq::Agent,
    },
}

/// One connected server.
pub struct Client {
    transport: Transport,
    next_id: AtomicU64,
    pub server_info: Value,
    pub instructions: Option<String>,
}

impl Drop for Client {
    fn drop(&mut self) {
        match &mut self.transport {
            Transport::Stdio { child, .. } => {
                let _ = child.kill();
                let _ = child.wait();
            }
            Transport::Http { url, headers, session, agent } => {
                // tell the server the session is over (best effort)
                if let Some(s) = session.lock().clone() {
                    let mut r = agent.delete(url).set("Mcp-Session-Id", &s);
                    for (k, v) in headers.iter() {
                        r = r.set(k, v);
                    }
                    let _ = r.timeout(Duration::from_secs(2)).call();
                }
            }
        }
    }
}

fn expand_env(s: &str) -> String {
    // ${VAR} from the dashboard's environment, like Claude Code's .mcp.json
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find("${") {
        out.push_str(&rest[..i]);
        match rest[i + 2..].find('}') {
            Some(j) => {
                let name = &rest[i + 2..i + 2 + j];
                let (name, default) = match name.split_once(":-") {
                    Some((n, d)) => (n, Some(d)),
                    None => (name, None),
                };
                out.push_str(&std::env::var(name).unwrap_or_else(|_| default.unwrap_or("").into()));
                rest = &rest[i + 3 + j..];
            }
            None => {
                out.push_str(&rest[i..]);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

fn str_map(v: &Value) -> Vec<(String, String)> {
    v.as_object()
        .map(|o| {
            o.iter()
                .map(|(k, v)| (k.clone(), expand_env(v.as_str().unwrap_or(&v.to_string()))))
                .collect()
        })
        .unwrap_or_default()
}

/// Parse an SSE body, returning the JSON-RPC messages it carries in order.
fn sse_messages(body: &str) -> Vec<Value> {
    let mut out = vec![];
    let mut data = String::new();
    for line in body.lines().chain(std::iter::once("")) {
        if line.is_empty() {
            if !data.is_empty() {
                if let Ok(v) = serde_json::from_str(&data) {
                    out.push(v);
                }
                data.clear();
            }
        } else if let Some(d) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(d.strip_prefix(' ').unwrap_or(d));
        }
    }
    out
}

impl Client {
    /// Start / connect to the server `cfg` describes and run the initialize handshake.
    pub fn connect(cfg: &Value) -> Result<Client> {
        let transport = if let Some(cmd) = cfg.get("command").and_then(|c| c.as_str()) {
            let args: Vec<String> = cfg["args"]
                .as_array()
                .map(|a| a.iter().map(|x| expand_env(x.as_str().unwrap_or(""))).collect())
                .unwrap_or_default();
            let mut c = Command::new(expand_env(cmd));
            c.args(&args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            for (k, v) in str_map(&cfg["env"]) {
                c.env(k, v);
            }
            if let Some(dir) = cfg.get("cwd").and_then(|d| d.as_str()) {
                c.current_dir(expand_env(dir));
            }
            let mut child = c.spawn().with_context(|| format!("starting MCP server `{cmd}`"))?;
            let stdin = child.stdin.take().unwrap();
            let stdout = child.stdout.take().unwrap();
            let stderr_pipe = child.stderr.take().unwrap();
            let pending: Pending = Arc::default();
            let stderr: Arc<Mutex<Vec<String>>> = Arc::default();
            let stdin = Arc::new(Mutex::new(stdin));
            {
                let (pending, stdin) = (pending.clone(), stdin.clone());
                std::thread::spawn(move || stdio_reader(stdout, pending, stdin));
            }
            {
                let stderr = stderr.clone();
                std::thread::spawn(move || {
                    for line in BufReader::new(stderr_pipe).lines().map_while(|l| l.ok()) {
                        let mut g = stderr.lock();
                        if g.len() == STDERR_LINES {
                            g.remove(0);
                        }
                        g.push(line);
                    }
                });
            }
            Transport::Stdio { child, stdin, pending, stderr }
        } else if let Some(url) = cfg.get("url").and_then(|u| u.as_str()) {
            if cfg.get("type").and_then(|t| t.as_str()) == Some("sse") {
                bail!("the legacy HTTP+SSE transport is not supported; use the server's streamable HTTP endpoint");
            }
            Transport::Http {
                url: expand_env(url),
                headers: str_map(&cfg["headers"]),
                session: Mutex::new(None),
                agent: ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).build(),
            }
        } else {
            bail!("an MCP server needs `command` (stdio) or `url` (streamable HTTP)");
        };
        let client = Client {
            transport,
            next_id: AtomicU64::new(1),
            server_info: Value::Null,
            instructions: None,
        };
        let init = client.request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "carbon-dashboard", "version": env!("CARGO_PKG_VERSION")},
            }),
            INIT_TIMEOUT,
        )?;
        let mut client = client;
        client.server_info = init["serverInfo"].clone();
        client.instructions = init["instructions"].as_str().map(String::from);
        client.notify("notifications/initialized", json!({}))?;
        Ok(client)
    }

    pub fn stderr_tail(&self) -> Vec<String> {
        match &self.transport {
            Transport::Stdio { stderr, .. } => stderr.lock().clone(),
            _ => vec![],
        }
    }

    pub fn alive(&mut self) -> bool {
        match &mut self.transport {
            Transport::Stdio { child, .. } => matches!(child.try_wait(), Ok(None)),
            Transport::Http { .. } => true,
        }
    }

    fn notify(&self, method: &str, params: Value) -> Result<()> {
        let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
        match &self.transport {
            Transport::Stdio { stdin, .. } => write_line(stdin, &msg),
            Transport::Http { .. } => self.http_post(&msg, None).map(|_| ()),
        }
    }

    /// Send a request and wait for its result (a JSON-RPC error becomes an Err).
    pub fn request(&self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let resp = match &self.transport {
            Transport::Stdio { stdin, pending, .. } => {
                let (tx, rx) = mpsc::channel();
                pending.lock().insert(id, tx);
                if let Err(e) = write_line(stdin, &msg) {
                    pending.lock().remove(&id);
                    return Err(e);
                }
                let r = rx.recv_timeout(timeout);
                pending.lock().remove(&id);
                r.map_err(|_| anyhow!("MCP server did not answer `{method}` within {}s (or exited)", timeout.as_secs()))?
            }
            Transport::Http { .. } => self
                .http_post(&msg, Some(timeout))?
                .into_iter()
                .find(|m| m.get("id").and_then(|i| i.as_u64()) == Some(id))
                .with_context(|| format!("MCP server sent no answer to `{method}`"))?,
        };
        if let Some(e) = resp.get("error") {
            bail!(
                "{} (code {})",
                e["message"].as_str().unwrap_or("MCP error"),
                e["code"]
            );
        }
        Ok(resp["result"].clone())
    }

    fn http_post(&self, msg: &Value, timeout: Option<Duration>) -> Result<Vec<Value>> {
        let Transport::Http { url, headers, session, agent } = &self.transport else {
            unreachable!()
        };
        let mut r = agent
            .post(url)
            .set("Accept", "application/json, text/event-stream")
            .set("Content-Type", "application/json")
            .set("MCP-Protocol-Version", PROTOCOL_VERSION)
            .timeout(timeout.unwrap_or(Duration::from_secs(30)));
        if let Some(s) = session.lock().as_deref() {
            r = r.set("Mcp-Session-Id", s);
        }
        for (k, v) in headers {
            r = r.set(k, v);
        }
        let resp = match r.send_string(&msg.to_string()) {
            Ok(resp) => resp,
            Err(ureq::Error::Status(code, resp)) => {
                let body = resp.into_string().unwrap_or_default();
                bail!("MCP server answered HTTP {code}: {}", body.chars().take(300).collect::<String>());
            }
            Err(e) => return Err(e.into()),
        };
        if let Some(s) = resp.header("Mcp-Session-Id") {
            *session.lock() = Some(s.to_string());
        }
        let ctype = resp.content_type().to_string();
        if resp.status() == 202 {
            return Ok(vec![]);
        }
        if ctype.starts_with("text/event-stream") {
            // read events until the answer to this request arrives (servers may keep the stream open)
            let want = msg.get("id").and_then(|i| i.as_u64());
            let mut out = vec![];
            let mut data = String::new();
            for line in BufReader::new(resp.into_reader()).lines() {
                let line = line?;
                if line.is_empty() {
                    if !data.is_empty() {
                        if let Ok(v) = serde_json::from_str::<Value>(&data) {
                            let done = want.is_some() && v.get("id").and_then(|i| i.as_u64()) == want && v.get("method").is_none();
                            out.push(v);
                            if done {
                                break;
                            }
                        }
                        data.clear();
                    }
                } else if let Some(d) = line.strip_prefix("data:") {
                    if !data.is_empty() {
                        data.push('\n');
                    }
                    data.push_str(d.strip_prefix(' ').unwrap_or(d));
                }
            }
            if !data.is_empty() {
                out.extend(sse_messages(&format!("data: {data}\n\n")));
            }
            Ok(out)
        } else {
            let mut body = String::new();
            resp.into_reader().take(64 << 20).read_to_string(&mut body)?;
            if body.trim().is_empty() {
                return Ok(vec![]);
            }
            let v: Value = serde_json::from_str(&body).context("MCP server sent invalid JSON")?;
            Ok(match v {
                Value::Array(a) => a,
                v => vec![v],
            })
        }
    }

    /// Every tool the server offers (following pagination).
    pub fn list_tools(&self) -> Result<Vec<Value>> {
        let mut tools = vec![];
        let mut cursor: Option<String> = None;
        for _ in 0..50 {
            let params = match &cursor {
                Some(c) => json!({"cursor": c}),
                None => json!({}),
            };
            let r = self.request("tools/list", params, INIT_TIMEOUT)?;
            tools.extend(r["tools"].as_array().cloned().unwrap_or_default());
            cursor = r["nextCursor"].as_str().map(String::from);
            if cursor.is_none() {
                break;
            }
        }
        Ok(tools)
    }

    pub fn call_tool(&self, name: &str, arguments: Value) -> Result<Value> {
        self.request("tools/call", json!({"name": name, "arguments": arguments}), CALL_TIMEOUT)
    }
}

fn write_line(stdin: &Mutex<ChildStdin>, msg: &Value) -> Result<()> {
    let mut s = msg.to_string();
    s.push('\n');
    let mut g = stdin.lock();
    g.write_all(s.as_bytes()).context("MCP server's stdin closed")?;
    g.flush()?;
    Ok(())
}

/// Read a stdio server's stdout: answers go to the waiting request, requests from the server
/// (ping, roots/list, ...) are answered so the server never stalls, notifications are dropped.
fn stdio_reader(stdout: std::process::ChildStdout, pending: Pending, stdin: Arc<Mutex<ChildStdin>>) {
    for line in BufReader::new(stdout).lines().map_while(|l| l.ok()) {
        let Ok(v) = serde_json::from_str::<Value>(line.trim()) else {
            continue; // servers sometimes log to stdout
        };
        let has_method = v.get("method").is_some();
        match (v.get("id"), has_method) {
            (Some(id), false) => {
                if let Some(tx) = id.as_u64().and_then(|i| pending.lock().remove(&i)) {
                    let _ = tx.send(v);
                }
            }
            (Some(id), true) => {
                let reply = match v["method"].as_str() {
                    Some("ping") => json!({"jsonrpc": "2.0", "id": id, "result": {}}),
                    Some("roots/list") => json!({"jsonrpc": "2.0", "id": id, "result": {"roots": []}}),
                    _ => json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": "not supported by carbon-dashboard"}}),
                };
                let mut s = reply.to_string();
                s.push('\n');
                let mut g = stdin.lock();
                let _ = g.write_all(s.as_bytes());
                let _ = g.flush();
            }
            _ => {}
        }
    }
    // the server exited: wake everyone still waiting
    pending.lock().clear();
}

// ------------------------------------------------------------------- manager

/// What the dashboard shows for one configured server.
struct Entry {
    config: Value,
    enabled: bool,
    client: Option<Arc<Mutex<Client>>>,
    tools: Vec<Value>,
    error: Option<String>,
    /// Copied from the client at connect time, so status never waits on a running tool call.
    info: Value,
    instructions: Option<String>,
}

/// All configured servers, persisted in `mcp.json`.
pub struct Manager {
    path: PathBuf,
    entries: Mutex<HashMap<String, Entry>>,
}

/// Tool names the model sees: `<server>__<tool>`, limited to what OpenAI-style APIs accept.
pub fn exposed_name(server: &str, tool: &str) -> String {
    let clean = |s: &str| -> String {
        s.chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect()
    };
    let mut n = format!("{}__{}", clean(server), clean(tool));
    n.truncate(64);
    n
}

pub fn valid_server_name(n: &str) -> bool {
    !n.is_empty() && n.len() <= 40 && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

impl Manager {
    pub fn load(path: PathBuf) -> Result<Arc<Manager>> {
        let mut entries = HashMap::new();
        if let Ok(b) = std::fs::read(&path) {
            let v: Value = serde_json::from_slice(&b).with_context(|| format!("parsing {}", path.display()))?;
            if let Some(o) = v["mcpServers"].as_object() {
                for (name, cfg) in o {
                    let enabled = !cfg.get("disabled").and_then(|d| d.as_bool()).unwrap_or(false);
                    entries.insert(
                        name.clone(),
                        Entry { config: cfg.clone(), enabled, client: None, tools: vec![], error: None, info: Value::Null, instructions: None },
                    );
                }
            }
        }
        let m = Arc::new(Manager { path, entries: Mutex::new(entries) });
        // connect in the background: a slow server must not hold up the dashboard
        let names: Vec<String> = m.entries.lock().iter().filter(|(_, e)| e.enabled).map(|(n, _)| n.clone()).collect();
        for n in names {
            let m = m.clone();
            std::thread::spawn(move || m.connect(&n));
        }
        Ok(m)
    }

    fn save(&self) -> Result<()> {
        let g = self.entries.lock();
        let mut servers = Map::new();
        let mut names: Vec<&String> = g.keys().collect();
        names.sort();
        for n in names {
            let e = &g[n];
            let mut cfg = e.config.clone();
            if let Some(o) = cfg.as_object_mut() {
                if e.enabled {
                    o.remove("disabled");
                } else {
                    o.insert("disabled".into(), json!(true));
                }
            }
            servers.insert(n.clone(), cfg);
        }
        drop(g);
        super::store::write_private(
            &self.path,
            &serde_json::to_vec_pretty(&json!({"mcpServers": servers}))?,
        )
    }

    /// (Re)connect `name` and refresh its tool list. Blocking.
    pub fn connect(&self, name: &str) {
        let cfg = {
            let mut g = self.entries.lock();
            let Some(e) = g.get_mut(name) else { return };
            e.client = None; // drops (stops) the old connection
            e.tools.clear();
            e.error = None;
            e.config.clone()
        };
        let result = Client::connect(&cfg).and_then(|c| {
            let tools = c.list_tools()?;
            Ok((c, tools))
        });
        let mut g = self.entries.lock();
        let Some(e) = g.get_mut(name) else { return };
        match result {
            Ok((c, tools)) => {
                tracing::info!("mcp: {name} connected, {} tools", tools.len());
                e.info = c.server_info.clone();
                e.instructions = c.instructions.clone();
                e.client = Some(Arc::new(Mutex::new(c)));
                e.tools = tools;
            }
            Err(err) => {
                tracing::warn!("mcp: {name}: {err:#}");
                e.error = Some(format!("{err:#}"));
            }
        }
    }

    pub fn upsert(&self, name: &str, config: Value) -> Result<()> {
        if !valid_server_name(name) {
            bail!("server names use letters, digits, '-' and '_' (max 40)");
        }
        if config.get("command").and_then(|c| c.as_str()).is_none() && config.get("url").and_then(|c| c.as_str()).is_none() {
            bail!("config needs `command` (stdio) or `url` (streamable HTTP)");
        }
        self.entries.lock().insert(
            name.into(),
            Entry { config, enabled: true, client: None, tools: vec![], error: None, info: Value::Null, instructions: None },
        );
        self.save()?;
        self.connect(name);
        Ok(())
    }

    pub fn remove(&self, name: &str) -> Result<bool> {
        let removed = self.entries.lock().remove(name).is_some();
        if removed {
            self.save()?;
        }
        Ok(removed)
    }

    pub fn set_enabled(&self, name: &str, enabled: bool) -> Result<()> {
        {
            let mut g = self.entries.lock();
            let e = g.get_mut(name).with_context(|| format!("no MCP server {name}"))?;
            e.enabled = enabled;
            if !enabled {
                e.client = None;
                e.tools.clear();
                e.error = None;
            }
        }
        self.save()?;
        if enabled {
            self.connect(name);
        }
        Ok(())
    }

    /// Status for the dashboard.
    pub fn status(&self) -> Value {
        let mut g = self.entries.lock();
        let mut names: Vec<String> = g.keys().cloned().collect();
        names.sort();
        let list: Vec<Value> = names
            .iter()
            .map(|n| {
                let e = g.get_mut(n).unwrap();
                let (connected, stderr) = match &e.client {
                    // busy with a tool call: it is alive
                    Some(c) => c.try_lock().map(|mut c| (c.alive(), c.stderr_tail())).unwrap_or((true, vec![])),
                    None => (false, vec![]),
                };
                let (info, instructions) = (e.info.clone(), e.instructions.clone());
                json!({
                    "name": n, "config": e.config, "enabled": e.enabled, "connected": connected,
                    "server_info": info, "instructions": instructions, "error": e.error,
                    "stderr": stderr,
                    "tools": e.tools.iter().map(|t| json!({
                        "name": t["name"], "exposed": exposed_name(n, t["name"].as_str().unwrap_or("")),
                        "description": t["description"], "input_schema": t["inputSchema"],
                    })).collect::<Vec<_>>(),
                })
            })
            .collect();
        json!({"servers": list, "config_path": self.path.display().to_string()})
    }

    /// OpenAI function tools for every connected, enabled server (optionally only `only`).
    pub fn openai_tools(&self, only: Option<&[String]>) -> Vec<Value> {
        let g = self.entries.lock();
        let mut out = vec![];
        let mut names: Vec<&String> = g.keys().collect();
        names.sort();
        for n in names {
            let e = &g[n];
            if !e.enabled || e.client.is_none() || only.is_some_and(|o| !o.iter().any(|x| x == n)) {
                continue;
            }
            for t in &e.tools {
                let tname = t["name"].as_str().unwrap_or("");
                let mut params = t["inputSchema"].clone();
                if !params.is_object() {
                    params = json!({"type": "object", "properties": {}});
                }
                out.push(json!({"type": "function", "function": {
                    "name": exposed_name(n, tname),
                    "description": t["description"].as_str().unwrap_or(""),
                    "parameters": params,
                }}));
            }
        }
        out
    }

    /// The server and tool behind an exposed name.
    pub fn resolve(&self, exposed: &str) -> Option<(String, String, Arc<Mutex<Client>>)> {
        let g = self.entries.lock();
        for (n, e) in g.iter() {
            let Some(c) = &e.client else { continue };
            if !e.enabled {
                continue;
            }
            for t in &e.tools {
                let tname = t["name"].as_str().unwrap_or("");
                if exposed_name(n, tname) == exposed {
                    return Some((n.clone(), tname.to_string(), c.clone()));
                }
            }
        }
        None
    }

    /// Server instructions to add to the system prompt.
    pub fn instructions(&self) -> Vec<(String, String)> {
        let g = self.entries.lock();
        let mut out: Vec<(String, String)> = g
            .iter()
            .filter(|(_, e)| e.enabled)
            .filter(|(_, e)| e.client.is_some())
            .filter_map(|(n, e)| Some((n.clone(), e.instructions.clone()?)))
            .collect();
        out.sort();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_env() {
        assert_eq!(exposed_name("fs", "read_file"), "fs__read_file");
        assert_eq!(exposed_name("my server", "a.b"), "my_server__a_b");
        assert!(exposed_name("x", &"y".repeat(100)).len() <= 64);
        std::env::set_var("CARBON_MCP_TEST_VAR", "abc");
        assert_eq!(expand_env("k=${CARBON_MCP_TEST_VAR}/x"), "k=abc/x");
        assert_eq!(expand_env("${CARBON_MCP_UNSET_VAR:-d}"), "d");
        assert_eq!(expand_env("${open"), "${open");
    }

    #[test]
    fn sse_parse() {
        let m = sse_messages("event: message\ndata: {\"id\":1}\n\ndata: {\"id\":\n data: 2}\n");
        assert_eq!(m.len(), 1);
        assert_eq!(m[0]["id"], 1);
    }

    /// A stdio "server" written in shell: answers initialize, tools/list and tools/call.
    #[test]
    #[cfg(unix)]
    fn stdio_roundtrip() {
        if std::process::Command::new("python3").arg("-c").arg("1").output().is_err() {
            return;
        }
        let script = r#"
import json, sys
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m: continue
    if m["method"] == "initialize":
        r = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "t", "version": "1"}}
    elif m["method"] == "tools/list":
        r = {"tools": [{"name": "echo", "description": "Echo", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]}
    elif m["method"] == "tools/call":
        r = {"content": [{"type": "text", "text": m["params"]["arguments"]["text"].upper()}]}
    print("log line, not json", flush=True)
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
"#;
        let c = Client::connect(&json!({"command": "python3", "args": ["-c", script]})).unwrap();
        assert_eq!(c.server_info["name"], "t");
        let tools = c.list_tools().unwrap();
        assert_eq!(tools[0]["name"], "echo");
        let r = c.call_tool("echo", json!({"text": "hi"})).unwrap();
        assert_eq!(r["content"][0]["text"], "HI");
    }
}
