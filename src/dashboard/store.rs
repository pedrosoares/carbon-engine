// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0

//! The dashboard's files: per-user memories and saved conversations under the data directory
//! (`<dir>/users/<user>/memory.json`, `<dir>/users/<user>/chats/<id>.json`). Every file is
//! written to a temporary name and renamed, so a crash never leaves half a file; files are
//! mode 0600 because they hold what users told the model.

use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Memory {
    pub id: String,
    pub text: String,
    /// "user" when typed in the dashboard, "model" when the model saved it with a tool call.
    pub source: String,
    pub created: String,
    #[serde(default)]
    pub updated: Option<String>,
}

pub struct Store {
    dir: PathBuf,
    lock: Mutex<()>,
}

/// User names are used as folder names: letters, digits, `-`, `_`, `.` (not leading), 1..64.
pub fn valid_user(u: &str) -> bool {
    !u.is_empty()
        && u.len() <= 64
        && !u.starts_with('.')
        && u.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 80 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
}

pub fn write_private(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).with_context(|| format!("creating {}", p.display()))?;
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    o.mode(0o600);
    let mut f = o.open(&tmp).with_context(|| format!("writing {}", tmp.display()))?;
    f.write_all(bytes)?;
    f.sync_all()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

impl Store {
    pub fn new(dir: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(dir.join("users"))
            .with_context(|| format!("creating {}", dir.display()))?;
        Ok(Self { dir, lock: Mutex::new(()) })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn user_dir(&self, user: &str) -> Result<PathBuf> {
        if !valid_user(user) {
            bail!("invalid user name '{user}' (letters, digits, '-', '_', '.')");
        }
        Ok(self.dir.join("users").join(user))
    }

    pub fn users(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(self.dir.join("users"))
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.path().is_dir())
                    .filter_map(|e| e.file_name().into_string().ok())
                    .filter(|n| valid_user(n))
                    .collect()
            })
            .unwrap_or_default();
        v.sort();
        v
    }

    // ---------------------------------------------------------------- memories

    pub fn memories(&self, user: &str) -> Result<Vec<Memory>> {
        let path = self.user_dir(user)?.join("memory.json");
        match std::fs::read(&path) {
            Ok(b) => Ok(serde_json::from_slice(&b)
                .with_context(|| format!("parsing {}", path.display()))?),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(vec![]),
            Err(e) => Err(e.into()),
        }
    }

    fn save_memories(&self, user: &str, m: &[Memory]) -> Result<()> {
        let path = self.user_dir(user)?.join("memory.json");
        write_private(&path, &serde_json::to_vec_pretty(m)?)
    }

    pub fn add_memory(&self, user: &str, text: &str, source: &str) -> Result<Memory> {
        let text = text.trim();
        if text.is_empty() {
            bail!("empty memory");
        }
        if text.len() > 4000 {
            bail!("memory too long (max 4000 bytes)");
        }
        let _g = self.lock.lock();
        let mut all = self.memories(user)?;
        if let Some(m) = all.iter().find(|m| m.text == text) {
            return Ok(m.clone()); // already known
        }
        let mut n = all.len() + 1;
        let id = loop {
            let id = format!("m{n}");
            if !all.iter().any(|m| m.id == id) {
                break id;
            }
            n += 1;
        };
        let m = Memory {
            id,
            text: text.into(),
            source: source.into(),
            created: crate::server::metrics::utc_timestamp(),
            updated: None,
        };
        all.push(m.clone());
        self.save_memories(user, &all)?;
        Ok(m)
    }

    pub fn update_memory(&self, user: &str, id: &str, text: &str) -> Result<Memory> {
        let text = text.trim();
        if text.is_empty() {
            bail!("empty memory");
        }
        let _g = self.lock.lock();
        let mut all = self.memories(user)?;
        let m = all
            .iter_mut()
            .find(|m| m.id == id)
            .with_context(|| format!("no memory {id}"))?;
        m.text = text.into();
        m.updated = Some(crate::server::metrics::utc_timestamp());
        let out = m.clone();
        self.save_memories(user, &all)?;
        Ok(out)
    }

    pub fn delete_memory(&self, user: &str, id: &str) -> Result<bool> {
        let _g = self.lock.lock();
        let mut all = self.memories(user)?;
        let before = all.len();
        all.retain(|m| m.id != id);
        if all.len() == before {
            return Ok(false);
        }
        self.save_memories(user, &all)?;
        Ok(true)
    }

    // ----------------------------------------------------------- conversations

    /// Saved conversations, newest first, as `{id, title, updated, messages: count}`.
    pub fn chats(&self, user: &str) -> Result<Vec<Value>> {
        let dir = self.user_dir(user)?.join("chats");
        let mut out = vec![];
        let Ok(rd) = std::fs::read_dir(&dir) else {
            return Ok(out);
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) != Some("json") {
                continue;
            }
            let Ok(b) = std::fs::read(&p) else { continue };
            let Ok(v) = serde_json::from_slice::<Value>(&b) else { continue };
            out.push(json!({
                "id": v["id"], "title": v["title"], "updated": v["updated"],
                "messages": v["messages"].as_array().map(|a| a.len()).unwrap_or(0),
            }));
        }
        out.sort_by(|a, b| b["updated"].as_str().cmp(&a["updated"].as_str()));
        Ok(out)
    }

    pub fn chat(&self, user: &str, id: &str) -> Result<Option<Value>> {
        if !valid_id(id) {
            bail!("invalid conversation id");
        }
        let p = self.user_dir(user)?.join("chats").join(format!("{id}.json"));
        match std::fs::read(&p) {
            Ok(b) => Ok(Some(serde_json::from_slice(&b)?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn save_chat(&self, user: &str, id: &str, mut chat: Value) -> Result<()> {
        if !valid_id(id) {
            bail!("invalid conversation id");
        }
        chat["id"] = json!(id);
        chat["updated"] = json!(crate::server::metrics::utc_timestamp());
        let p = self.user_dir(user)?.join("chats").join(format!("{id}.json"));
        write_private(&p, &serde_json::to_vec(&chat)?)
    }

    pub fn delete_chat(&self, user: &str, id: &str) -> Result<bool> {
        if !valid_id(id) {
            bail!("invalid conversation id");
        }
        let p = self.user_dir(user)?.join("chats").join(format!("{id}.json"));
        match std::fs::remove_file(p) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memories_roundtrip() {
        let d = tempfile::tempdir().unwrap();
        let s = Store::new(d.path().to_path_buf()).unwrap();
        assert!(s.memories("ana").unwrap().is_empty());
        let a = s.add_memory("ana", "likes Rust", "user").unwrap();
        let b = s.add_memory("ana", "lives in Recife", "model").unwrap();
        assert_eq!((a.id.as_str(), b.id.as_str()), ("m1", "m2"));
        // duplicates are not stored twice
        assert_eq!(s.add_memory("ana", "likes Rust", "model").unwrap().id, "m1");
        s.update_memory("ana", "m2", "lives in Olinda").unwrap();
        assert!(s.delete_memory("ana", "m1").unwrap());
        assert!(!s.delete_memory("ana", "m1").unwrap());
        let all = s.memories("ana").unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].text, "lives in Olinda");
        // a new id never reuses a live one
        assert_eq!(s.add_memory("ana", "x", "user").unwrap().id, "m3");
        assert_eq!(s.users(), vec!["ana".to_string()]);
        assert!(s.memories("../etc").is_err());
    }

    #[test]
    fn chats_roundtrip() {
        let d = tempfile::tempdir().unwrap();
        let s = Store::new(d.path().to_path_buf()).unwrap();
        s.save_chat("bo", "c-1", json!({"title": "hi", "messages": [{"role": "user"}]}))
            .unwrap();
        let list = s.chats("bo").unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0]["messages"], 1);
        assert_eq!(s.chat("bo", "c-1").unwrap().unwrap()["title"], "hi");
        assert!(s.chat("bo", "../x").is_err());
        assert!(s.delete_chat("bo", "c-1").unwrap());
        assert!(s.chat("bo", "c-1").unwrap().is_none());
    }
}
