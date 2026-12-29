//! The words for what the engine reports. The window and the `qix` command both take them from
//! here, so the two never say different things about the same state.

use std::time::Duration;

use crate::machine::Fit;
use crate::state::{Download, DownloadState, EngineState, Memory, Snapshot};

/// The command a user types, as the sentences name it.
pub const COMMAND: &str = "qix-cli";
pub const ENGINE_MISSING: &str = "qix-engine is not beside qix-cli, so install qix again.";
/// `text` without control characters, so a file name or a line of a log cannot drive a terminal.
/// A tab becomes a space.
pub fn clean(text: &str) -> String {
    let shown = |c: char| match c {
        '\t' => Some(' '),
        c => (!c.is_control()).then_some(c),
    };
    text.chars().filter_map(shown).collect()
}

/// What stands where the engine reported no value.
pub const UNAVAILABLE: &str = "Unavailable";
/// The engine counts a first token when its answer is finished.
const NOT_YET: &str = "Not yet";

pub fn state_word(state: &EngineState) -> &'static str {
    match state {
        EngineState::Stopped => "Stopped",
        EngineState::Loading { .. } => "Loading",
        EngineState::Ready => "Ready",
        EngineState::Serving => "Serving",
        EngineState::Stopping => "Stopping",
        EngineState::Attention { .. } => "Needs attention",
    }
}

/// The one line about the state, when there is something to add to the word. The longer
/// [`Snapshot::note`] is shown beside it.
pub fn state_note(snapshot: &Snapshot) -> Option<String> {
    if let Some(stale) = snapshot.stale_for {
        Some(format!("Not answering. Values are {} old.", age(stale)))
    } else if snapshot.state == EngineState::Stopping {
        Some("Running requests finish first.".into())
    } else {
        None
    }
}

pub fn age(value: Duration) -> String {
    match value.as_secs() {
        s @ 0..=59 => format!("{s} s"),
        s @ 60..=3599 => format!("{} min", s / 60),
        s => format!("{} h", s / 3600),
    }
}

pub fn speed(tokens_per_second: Option<f32>) -> (String, Option<&'static str>) {
    match tokens_per_second {
        Some(v) if v.is_finite() && v >= 0.0 => (format!("{v:.1}"), Some("tok/s")),
        _ => (UNAVAILABLE.into(), None),
    }
}

pub fn count(value: Option<u64>) -> String {
    value.map_or_else(|| UNAVAILABLE.into(), |v| v.to_string())
}

pub fn first_token(value: Option<Duration>) -> String {
    match value {
        None => NOT_YET.into(),
        Some(d) if d < Duration::from_secs(1) => format!("{} ms", d.as_millis()),
        Some(d) => format!("{:.1} s", d.as_secs_f64()),
    }
}

/// Memory in GB of 1024 MB, as macOS counts memory.
pub fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / f64::from(1u32 << 30))
}

/// "Model 4.0 GB", "Cache 2.0 GB", "Free 10.0 GB".
pub fn memory(memory: &Memory) -> [String; 3] {
    [
        format!("Model {}", gigabytes(memory.model_bytes)),
        format!("Cache {}", gigabytes(memory.cache_bytes)),
        format!("Free {}", gigabytes(memory.free_bytes())),
    ]
}

/// A download's or a file's size, in the units of 1000 Finder uses.
pub fn size(bytes: u64) -> String {
    match bytes {
        0..1_000_000_000 => format!("{:.0} MB", bytes as f64 / 1e6),
        _ => format!("{:.1} GB", bytes as f64 / 1e9),
    }
}

/// Whether a model fits this Mac's GPU limit.
pub fn fit(fit: Option<Fit>) -> String {
    match fit {
        None => "-".into(),
        Some(Fit::Fits) => "fits".into(),
        Some(Fit::Tight) => "tight".into(),
        Some(Fit::DoesNotFit { missing }) => {
            format!("does not fit (short by {})", gigabytes(missing))
        }
    }
}

pub fn percent(download: &Download) -> u64 {
    (download.done.min(download.total) * 100)
        .checked_div(download.total)
        .unwrap_or(0)
}

/// Where a download stands, in a few words. A failure's sentence is in its state.
pub fn download(download: &Download) -> String {
    match download.state {
        DownloadState::Waiting => "waiting".into(),
        DownloadState::Running => {
            format!("{}% of {}", percent(download), size(download.total))
        }
        DownloadState::Done => "downloaded".into(),
        DownloadState::Cancelled => "cancelled".into(),
        DownloadState::Failed(_) => "failed".into(),
    }
}
