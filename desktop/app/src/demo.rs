//! Fixed sample snapshots for `--demo`. None of the numbers is a measurement.

use std::path::PathBuf;
use std::time::Duration;

use qix_core::{
    Download, DownloadState, EngineState, Fit, HISTORY_SECONDS, LocalModel, Memory, Offer, Snapshot,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DemoState {
    Stopped,
    Loading,
    Ready,
    Serving,
    Attention,
    Stale,
    NoModels,
}

impl DemoState {
    pub fn parse(text: &str) -> Option<Self> {
        Some(match text {
            "stopped" => Self::Stopped,
            "loading" => Self::Loading,
            "ready" => Self::Ready,
            "serving" => Self::Serving,
            "attention" => Self::Attention,
            "stale" => Self::Stale,
            "nomodels" => Self::NoModels,
            _ => return None,
        })
    }
}

fn model(name: &str, bits: u32) -> LocalModel {
    LocalModel {
        path: PathBuf::from(format!("/sample/{name}")),
        name: name.into(),
        bits: Some(bits),
        hf_id: None,
    }
}

/// A wavy line with a gap of six seconds.
fn history(speed: f32) -> Vec<Option<f32>> {
    (0..HISTORY_SECONDS)
        .map(|i| {
            let wave = (i as f32 * 0.9).sin() * 0.12 + (i as f32 * 2.3).sin() * 0.06;
            (!(18..24).contains(&i)).then_some(speed * (1.0 + wave))
        })
        .collect()
}

fn offers() -> Vec<Offer> {
    let offer = |name: &str, bytes, fit| Offer {
        name: name.into(),
        bytes,
        fit: Some(fit),
    };
    vec![
        offer("qwen2.5-coder-7b", 4_300_000_000, Fit::Fits),
        offer(
            "qwen3.8-27b",
            16_100_000_000,
            Fit::DoesNotFit {
                missing: 2_500_000_000,
            },
        ),
    ]
}

/// `current` with a sample download of `name` under way.
pub fn downloading(current: &Snapshot, name: &str) -> Snapshot {
    let mut next = cancelled(current, name);
    let offer = next.offers.iter().find(|o| o.name == name);
    let total = offer.map_or(0, |o| o.bytes);
    next.downloads.push(Download {
        name: name.into(),
        done: total / 100 * 42,
        total,
        state: DownloadState::Running,
    });
    next
}

/// `current` without a download of `name`.
pub fn cancelled(current: &Snapshot, name: &str) -> Snapshot {
    let mut next = current.clone();
    next.downloads.retain(|d| d.name != name);
    next
}

pub fn snapshot(state: DemoState) -> Snapshot {
    let models = vec![model("Qwen3-8B", 4), model("Qwen3-0.6B", 4)];
    let off = Snapshot {
        selected: models.first().cloned(),
        models,
        offers: offers(),
        ..Snapshot::default()
    };
    let memory = |cache_bytes| {
        Some(Memory {
            model_bytes: 4_600_000_000,
            cache_bytes,
            budget_bytes: 22_900_000_000,
        })
    };
    let serving = Snapshot {
        state: EngineState::Serving,
        api_address: Some("http://127.0.0.1:51234/v1".into()),
        generation_tps: Some(42.0),
        history: history(42.0),
        active: Some(4),
        queued: Some(1),
        first_token: Some(Duration::from_millis(400)),
        memory: memory(9_000_000_000),
        ..off.clone()
    };
    match state {
        DemoState::Stopped => off,
        DemoState::NoModels => Snapshot {
            offers: offers(),
            ..Snapshot::default()
        },
        DemoState::Loading => Snapshot {
            state: EngineState::Loading {
                progress: Some(0.4),
            },
            ..off
        },
        DemoState::Ready => Snapshot {
            state: EngineState::Ready,
            generation_tps: Some(0.0),
            history: vec![Some(0.0); HISTORY_SECONDS],
            active: Some(0),
            queued: Some(0),
            first_token: None,
            memory: memory(1_100_000_000),
            ..serving
        },
        DemoState::Serving => serving,
        DemoState::Attention => Snapshot {
            state: EngineState::Attention {
                reason: "The engine stopped unexpectedly. Turn it on to try again.".into(),
            },
            api_address: None,
            generation_tps: None,
            history: Vec::new(),
            active: None,
            queued: None,
            first_token: None,
            memory: None,
            ..serving
        },
        DemoState::Stale => Snapshot {
            stale_for: Some(Duration::from_secs(12)),
            queued: None,
            ..serving
        },
    }
}
