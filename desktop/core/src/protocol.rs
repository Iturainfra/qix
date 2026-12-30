//! What the service and its clients say to each other: one JSON object per line on a Unix socket.

use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

use serde_json::{Value, json};

use crate::key::ApiKey;
use crate::machine::Fit;
use crate::state::{Download, DownloadState, EngineState, LocalModel, Memory, Offer, Snapshot};

/// Both sides send it first. It changes when a line changes its meaning.
pub const PROTOCOL: u64 = 3;
/// Sent beside it: a service of another build is replaced, or named when it is in use.
pub(crate) const BUILD: &str = env!("CARGO_PKG_VERSION");
/// The longest line a client may send: a model's path is the largest thing in one.
pub(crate) const MAX_REQUEST_BYTES: usize = 64 * 1024;
/// The longest line the service sends: a snapshot with its models and history.
pub(crate) const MAX_REPLY_BYTES: usize = 1 << 20;
/// The part of a reply the model list may take. The rest of a snapshot needs far less than the
/// other half.
pub(crate) const MAX_MODEL_BYTES: usize = MAX_REPLY_BYTES / 2;

/// Who a client is. The service forgets the popup of a window that leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Window,
    Command,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Request {
    Status,
    /// Snapshots from now on, newest only.
    Watch,
    /// `keep`: the engine stays until a stop. Without it the engine this request starts stops when
    /// this client leaves. `switch` allows replacing a running model.
    Start {
        model: Option<PathBuf>,
        keep: bool,
        switch: bool,
    },
    /// Choose a model; a running engine restarts with it.
    Select(PathBuf),
    /// Download a catalogue model, or join its download. A command that leaves gives it up; the
    /// window's download goes on.
    Pull(String),
    /// Give up a download: the window ends it, a command only if nobody else wants it.
    Cancel(String),
    /// What `rm` would delete, or delete it when `yes`.
    Remove {
        name: String,
        yes: bool,
    },
    Stop,
    /// Give up what this client started, as leaving would.
    Release,
    /// The key of the running engine; none when it asks for none.
    Key,
    /// Ask every request for the API key, or for none; a running engine restarts.
    RequireKey(bool),
    Popup(bool),
    Rescan,
    /// Stop the engine and end the service.
    Quit,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Reply {
    Snapshot(Box<Snapshot>),
    Status {
        snapshot: Box<Snapshot>,
        /// `qix start` asked for the engine to stay.
        kept: bool,
        /// The engine program is where the service looks for it.
        engine_found: bool,
    },
    Key(Option<ApiKey>),
    /// `started`: this request started an engine. `stopping`: it made one stop.
    Done {
        started: bool,
        stopping: bool,
    },
    /// The download runs or waits. `present` bytes were left by an earlier attempt.
    Pulling {
        folder: PathBuf,
        bytes: u64,
        present: u64,
        free: u64,
        fit: Option<Fit>,
        joined: bool,
    },
    /// The model to download is on this Mac already.
    Installed(PathBuf),
    /// The folders qix made for a model and would delete, and their size.
    Removable {
        folders: Vec<PathBuf>,
        bytes: u64,
    },
    /// Another model runs and the request did not allow a switch.
    Busy(String),
    Refused(String),
}

impl Request {
    pub(crate) fn to_line(&self) -> String {
        let value = match self {
            Request::Status => json!({"do": "status"}),
            Request::Watch => json!({"do": "watch"}),
            Request::Start {
                model,
                keep,
                switch,
            } => json!({
                "do": "start",
                "model": model.as_ref().map(|p| p.to_string_lossy()),
                "keep": keep,
                "switch": switch,
            }),
            Request::Select(model) => json!({"do": "select", "model": model.to_string_lossy()}),
            Request::Pull(name) => json!({"do": "pull", "model": name}),
            Request::Cancel(name) => json!({"do": "cancel", "model": name}),
            Request::Remove { name, yes } => json!({"do": "remove", "model": name, "yes": yes}),
            Request::Stop => json!({"do": "stop"}),
            Request::Release => json!({"do": "release"}),
            Request::Key => json!({"do": "key"}),
            Request::RequireKey(on) => json!({"do": "require_key", "on": on}),
            Request::Popup(visible) => json!({"do": "popup", "visible": visible}),
            Request::Rescan => json!({"do": "rescan"}),
            Request::Quit => json!({"do": "quit"}),
        };
        value.to_string()
    }

    pub(crate) fn parse(line: &str) -> Option<Request> {
        let v: Value = serde_json::from_str(line).ok()?;
        let flag = |name: &str| v.get(name).and_then(Value::as_bool).unwrap_or(false);
        let model = || v.get("model").and_then(Value::as_str).map(PathBuf::from);
        let name = || v.get("model").and_then(Value::as_str).map(str::to_string);
        Some(match v.get("do")?.as_str()? {
            "pull" => Request::Pull(name()?),
            "cancel" => Request::Cancel(name()?),
            "remove" => Request::Remove {
                name: name()?,
                yes: flag("yes"),
            },
            "status" => Request::Status,
            "watch" => Request::Watch,
            "start" => Request::Start {
                model: model(),
                keep: flag("keep"),
                switch: flag("switch"),
            },
            "select" => Request::Select(model()?),
            "stop" => Request::Stop,
            "release" => Request::Release,
            "key" => Request::Key,
            "require_key" => Request::RequireKey(v.get("on")?.as_bool()?),
            "popup" => Request::Popup(flag("visible")),
            "rescan" => Request::Rescan,
            "quit" => Request::Quit,
            _ => return None,
        })
    }
}

impl Reply {
    pub(crate) fn to_line(&self) -> String {
        let value = match self {
            Reply::Snapshot(s) => json!({"snapshot": snapshot_json(s)}),
            Reply::Status {
                snapshot,
                kept,
                engine_found,
            } => json!({
                "status": snapshot_json(snapshot),
                "kept": kept,
                "engine_found": engine_found,
            }),
            Reply::Key(key) => json!({"key": key.as_ref().map(ApiKey::expose)}),
            Reply::Done { started, stopping } => {
                json!({"done": {"started": started, "stopping": stopping}})
            }
            Reply::Pulling {
                folder,
                bytes,
                present,
                free,
                fit,
                joined,
            } => json!({"pulling": with_fit(json!({
                "folder": folder.to_string_lossy(),
                "bytes": bytes,
                "present": present,
                "free": free,
                "joined": joined,
            }), *fit)}),
            Reply::Installed(folder) => json!({"installed": folder.to_string_lossy()}),
            Reply::Removable { folders, bytes } => json!({"removable": {
                "folders": folders.iter().map(|f| f.to_string_lossy()).collect::<Vec<_>>(),
                "bytes": bytes,
            }}),
            Reply::Busy(model) => json!({"busy": model}),
            Reply::Refused(why) => json!({"error": why}),
        };
        value.to_string()
    }

    pub(crate) fn parse(line: &str) -> Option<Reply> {
        let v: Value = serde_json::from_str(line).ok()?;
        let flag = |v: &Value, name: &str| v.get(name).and_then(Value::as_bool).unwrap_or(false);
        if let Some(s) = v.get("snapshot") {
            return Some(Reply::Snapshot(Box::new(parse_snapshot(s)?)));
        }
        if let Some(s) = v.get("status") {
            return Some(Reply::Status {
                snapshot: Box::new(parse_snapshot(s)?),
                kept: flag(&v, "kept"),
                engine_found: flag(&v, "engine_found"),
            });
        }
        if let Some(key) = v.get("key") {
            let key = key.as_str().and_then(|k| ApiKey::new(k.to_string()).ok());
            return Some(Reply::Key(key));
        }
        if let Some(done) = v.get("done") {
            return Some(Reply::Done {
                started: flag(done, "started"),
                stopping: flag(done, "stopping"),
            });
        }
        if let Some(p) = v.get("pulling") {
            let number = |name: &str| p.get(name).and_then(Value::as_u64);
            return Some(Reply::Pulling {
                folder: PathBuf::from(p.get("folder")?.as_str()?),
                bytes: number("bytes")?,
                present: number("present")?,
                free: number("free")?,
                fit: parse_fit(p),
                joined: flag(p, "joined"),
            });
        }
        if let Some(folder) = v.get("installed").and_then(Value::as_str) {
            return Some(Reply::Installed(PathBuf::from(folder)));
        }
        if let Some(r) = v.get("removable") {
            let folders = r.get("folders")?.as_array()?.iter();
            return Some(Reply::Removable {
                folders: folders
                    .filter_map(|f| f.as_str().map(PathBuf::from))
                    .collect(),
                bytes: r.get("bytes")?.as_u64()?,
            });
        }
        if let Some(model) = v.get("busy").and_then(Value::as_str) {
            return Some(Reply::Busy(model.to_string()));
        }
        let why = v.get("error")?.as_str()?;
        Some(Reply::Refused(why.to_string()))
    }
}

fn model_json(m: &LocalModel) -> Value {
    json!({"path": m.path.to_string_lossy(), "name": m.name, "bits": m.bits, "hf_id": m.hf_id})
}

/// The bytes one model takes in a reply.
pub(crate) fn listed_bytes(model: &LocalModel) -> usize {
    model_json(model).to_string().len() + 1
}

fn parse_model(v: &Value) -> Option<LocalModel> {
    Some(LocalModel {
        path: PathBuf::from(v.get("path")?.as_str()?),
        name: v.get("name")?.as_str()?.to_string(),
        bits: v
            .get("bits")
            .and_then(Value::as_u64)
            .and_then(|b| u32::try_from(b).ok()),
        hf_id: v.get("hf_id").and_then(Value::as_str).map(str::to_string),
    })
}

/// A snapshot as it crosses the socket and as `qix status --json` prints it. It holds no key.
pub fn snapshot_json(s: &Snapshot) -> Value {
    let state = match &s.state {
        EngineState::Stopped => json!({"name": "stopped"}),
        EngineState::Loading { progress } => json!({"name": "loading", "progress": progress}),
        EngineState::Ready => json!({"name": "ready"}),
        EngineState::Serving => json!({"name": "serving"}),
        EngineState::Stopping => json!({"name": "stopping"}),
        EngineState::Attention { reason } => json!({"name": "attention", "reason": reason}),
    };
    json!({
        "state": state,
        "models": s.models.iter().map(model_json).collect::<Vec<_>>(),
        "selected": s.selected.as_ref().map(model_json),
        "api_address": s.api_address,
        "generation_tps": s.generation_tps,
        "history": s.history,
        "active": s.active,
        "queued": s.queued,
        "first_token_ms": s.first_token.map(|d| d.as_secs_f64() * 1000.0),
        "memory": s.memory.map(|m| json!({
            "model_bytes": m.model_bytes,
            "cache_bytes": m.cache_bytes,
            "budget_bytes": m.budget_bytes,
        })),
        "stale_for_s": s.stale_for.map(|d| d.as_secs()),
        "note": s.note,
        "key_required": s.key_required,
        "offers": s.offers.iter().map(|o| with_fit(
            json!({"name": o.name, "bytes": o.bytes}), o.fit,
        )).collect::<Vec<_>>(),
        "downloads": s.downloads.iter().map(download_json).collect::<Vec<_>>(),
    })
}

/// "fits", "tight" or "does_not_fit", as `--json` writes it.
pub fn fit_word(fit: Fit) -> &'static str {
    match fit {
        Fit::Fits => "fits",
        Fit::Tight => "tight",
        Fit::DoesNotFit { .. } => "does_not_fit",
    }
}

/// `object` with `fit` and, when it does not fit, `missing_bytes`.
fn with_fit(mut object: Value, fit: Option<Fit>) -> Value {
    object["fit"] = json!(fit.map(fit_word));
    if let Some(Fit::DoesNotFit { missing }) = fit {
        object["missing_bytes"] = json!(missing);
    }
    object
}

fn parse_fit(v: &Value) -> Option<Fit> {
    match v.get("fit")?.as_str()? {
        "fits" => Some(Fit::Fits),
        "tight" => Some(Fit::Tight),
        "does_not_fit" => Some(Fit::DoesNotFit {
            missing: v.get("missing_bytes")?.as_u64()?,
        }),
        _ => None,
    }
}

fn download_json(d: &Download) -> Value {
    let (state, reason) = match &d.state {
        DownloadState::Waiting => ("waiting", None),
        DownloadState::Running => ("running", None),
        DownloadState::Done => ("done", None),
        DownloadState::Cancelled => ("cancelled", None),
        DownloadState::Failed(why) => ("failed", Some(why)),
    };
    json!({"name": d.name, "done": d.done, "total": d.total, "state": state, "reason": reason})
}

fn parse_download(v: &Value) -> Option<Download> {
    let number = |name: &str| v.get(name).and_then(Value::as_u64);
    let state = match v.get("state")?.as_str()? {
        "waiting" => DownloadState::Waiting,
        "running" => DownloadState::Running,
        "done" => DownloadState::Done,
        "cancelled" => DownloadState::Cancelled,
        "failed" => DownloadState::Failed(v.get("reason")?.as_str()?.to_string()),
        _ => return None,
    };
    Some(Download {
        name: v.get("name")?.as_str()?.to_string(),
        done: number("done")?,
        total: number("total")?,
        state,
    })
}

fn list<'a>(v: &'a Value, name: &str) -> impl Iterator<Item = &'a Value> {
    v.get(name).and_then(Value::as_array).into_iter().flatten()
}

fn parse_snapshot(v: &Value) -> Option<Snapshot> {
    let state = v.get("state")?;
    let text = |v: &Value, name: &str| v.get(name).and_then(Value::as_str).map(str::to_string);
    let number = |v: &Value| v.as_f64().map(|n| n as f32);
    let state = match state.get("name")?.as_str()? {
        "stopped" => EngineState::Stopped,
        "loading" => EngineState::Loading {
            progress: state.get("progress").and_then(number),
        },
        "ready" => EngineState::Ready,
        "serving" => EngineState::Serving,
        "stopping" => EngineState::Stopping,
        "attention" => EngineState::Attention {
            reason: text(state, "reason")?,
        },
        _ => return None,
    };
    let count = |name: &str| v.get(name).and_then(Value::as_u64);
    let memory = v.get("memory").and_then(|m| {
        let bytes = |name: &str| m.get(name).and_then(Value::as_u64);
        Some(Memory {
            model_bytes: bytes("model_bytes")?,
            cache_bytes: bytes("cache_bytes")?,
            budget_bytes: bytes("budget_bytes")?,
        })
    });
    Some(Snapshot {
        state,
        models: v
            .get("models")?
            .as_array()?
            .iter()
            .filter_map(parse_model)
            .collect(),
        selected: v.get("selected").and_then(parse_model),
        api_address: text(v, "api_address"),
        generation_tps: v.get("generation_tps").and_then(number),
        history: v.get("history")?.as_array()?.iter().map(number).collect(),
        active: count("active"),
        queued: count("queued"),
        first_token: v
            .get("first_token_ms")
            .and_then(Value::as_f64)
            .and_then(|ms| Duration::try_from_secs_f64(ms / 1000.0).ok()),
        memory,
        stale_for: count("stale_for_s").map(Duration::from_secs),
        note: text(v, "note"),
        key_required: v
            .get("key_required")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        offers: list(v, "offers")
            .filter_map(|o| {
                Some(Offer {
                    name: text(o, "name")?,
                    bytes: o.get("bytes")?.as_u64()?,
                    fit: parse_fit(o),
                })
            })
            .collect(),
        downloads: list(v, "downloads").filter_map(parse_download).collect(),
    })
}

/// Lines from a socket, none longer than `limit`.
pub(crate) struct Lines {
    stream: UnixStream,
    buffer: Vec<u8>,
    limit: usize,
}

impl Lines {
    pub fn new(stream: UnixStream, limit: usize) -> Self {
        Lines {
            stream,
            buffer: Vec::new(),
            limit,
        }
    }

    pub fn set_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.stream.set_read_timeout(timeout)
    }

    /// The next line; `None` when the other side closed. A timeout keeps what has arrived.
    pub fn next(&mut self) -> io::Result<Option<String>> {
        let mut chunk = [0u8; 4096];
        loop {
            if let Some(end) = self.buffer.iter().position(|&b| b == b'\n') {
                let line = String::from_utf8_lossy(&self.buffer[..end]).into_owned();
                self.buffer.drain(..=end);
                return Ok(Some(line));
            }
            if self.buffer.len() > self.limit {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "line too long"));
            }
            match self.stream.read(&mut chunk)? {
                0 => return Ok(None),
                n => self.buffer.extend_from_slice(&chunk[..n]),
            }
        }
    }
}

pub(crate) fn write_line(stream: &mut UnixStream, line: &str) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(line.len() + 1);
    bytes.extend_from_slice(line.as_bytes());
    bytes.push(b'\n');
    stream.write_all(&bytes)
}
