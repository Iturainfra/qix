//! What the window shows and what it can ask for.
//!
//! A value the engine did not report is `None`. The window shows the word
//! "Unavailable" for it, never a zero.

use std::path::PathBuf;
use std::time::Duration;

use crate::machine::Fit;

/// Seconds of generation speed kept for the popup's chart, one point a second.
pub const HISTORY_SECONDS: usize = 60;

#[derive(Clone, Debug, PartialEq)]
pub enum EngineState {
    /// No process.
    Stopped,
    /// The process is up and not serving yet. `progress` is 0.0 to 1.0.
    Loading { progress: Option<f32> },
    /// Healthy, no request.
    Ready,
    /// One or more requests run.
    Serving,
    /// Asked to stop; running requests finish first.
    Stopping,
    /// Something needs the user. `reason` is one plain sentence.
    Attention { reason: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalModel {
    pub path: PathBuf,
    /// "Qwen3-8B".
    pub name: String,
    /// 4 for a 4-bit model.
    pub bits: Option<u32>,
    /// The catalogue checkpoint this folder is known to be; `None` for any other folder.
    pub hf_id: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Memory {
    pub model_bytes: u64,
    pub cache_bytes: u64,
    /// What this Mac lets one process keep on the GPU.
    pub budget_bytes: u64,
}

impl Memory {
    pub fn free_bytes(&self) -> u64 {
        self.budget_bytes
            .saturating_sub(self.model_bytes)
            .saturating_sub(self.cache_bytes)
    }
}

/// A model that is not on this Mac and can be downloaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Offer {
    pub name: String,
    /// The download's size.
    pub bytes: u64,
    /// `None` when this Mac's GPU limit cannot be read.
    pub fit: Option<Fit>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DownloadState {
    Waiting,
    Running,
    Done,
    Cancelled,
    /// One sentence.
    Failed(String),
}

/// A download that was asked for, kept after it ends until it is asked for again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Download {
    pub name: String,
    pub done: u64,
    pub total: u64,
    pub state: DownloadState,
}

impl Download {
    /// Waiting or running.
    pub fn active(&self) -> bool {
        matches!(self.state, DownloadState::Waiting | DownloadState::Running)
    }
}

/// Everything the window draws, replaced as a whole.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub state: EngineState,
    /// Models found on this Mac that the engine can run.
    pub models: Vec<LocalModel>,
    pub selected: Option<LocalModel>,
    /// "http://127.0.0.1:51234/v1" while the engine listens.
    pub api_address: Option<String>,
    /// Generated tokens in the last second.
    pub generation_tps: Option<f32>,
    /// Oldest first, at most `HISTORY_SECONDS` points. `None` is a gap.
    pub history: Vec<Option<f32>>,
    pub active: Option<u64>,
    pub queued: Option<u64>,
    /// Mean time to first token over the last minute with a request.
    pub first_token: Option<Duration>,
    pub memory: Option<Memory>,
    /// Set when the engine stopped answering: how old the values are.
    pub stale_for: Option<Duration>,
    /// One sentence the user should know, such as a port that changed.
    pub note: Option<String>,
    /// The user's setting: requests need the API key. Off unless they turn it on.
    pub key_required: bool,
    /// What can be downloaded.
    pub offers: Vec<Offer>,
    pub downloads: Vec<Download>,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            state: EngineState::Stopped,
            models: Vec::new(),
            selected: None,
            api_address: None,
            generation_tps: None,
            history: Vec::new(),
            active: None,
            queued: None,
            first_token: None,
            memory: None,
            stale_for: None,
            note: None,
            key_required: false,
            offers: Vec::new(),
            downloads: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Intent {
    Start,
    /// Drain, then stop.
    Stop,
    /// Choose a model; a running engine restarts with it.
    Select(PathBuf),
    /// The popup opened or closed: poll once a second, or every 5 seconds.
    PopupVisible(bool),
    /// Read the model folders again.
    RescanModels,
    /// Fetch this catalogue model.
    Download(String),
    CancelDownload(String),
    /// Ask every request for the API key, or for none; a running engine restarts.
    RequireKey(bool),
}
