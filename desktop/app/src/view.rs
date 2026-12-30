//! Turns a `Snapshot` into the words, numbers and shapes to draw. Plain
//! functions only, so the tests can check them without a window.

use std::path::Path;

use qix_core::text;
pub use qix_core::text::{UNAVAILABLE, count, first_token, speed};
use qix_core::{DownloadState, EngineState, HISTORY_SECONDS, Intent, Memory, Offer, Snapshot};

/// Which colour a state word gets. The word itself always says the state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Good,
    Busy,
    Warn,
    Muted,
}

/// The state's word, as `qix-cli status` prints it, and its colour.
pub fn state_word(state: &EngineState) -> (&'static str, Tone) {
    let tone = match state {
        EngineState::Stopped => Tone::Muted,
        EngineState::Loading { .. } | EngineState::Stopping => Tone::Busy,
        EngineState::Ready | EngineState::Serving => Tone::Good,
        EngineState::Attention { .. } => Tone::Warn,
    };
    (text::state_word(state), tone)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Switch {
    pub on: bool,
    pub enabled: bool,
}

impl Switch {
    /// What a click asks for.
    pub fn intent(self) -> Option<Intent> {
        self.enabled
            .then_some(if self.on { Intent::Stop } else { Intent::Start })
    }
}

pub fn switch(snapshot: &Snapshot) -> Switch {
    let has_model = snapshot.selected.is_some() || !snapshot.models.is_empty();
    match snapshot.state {
        EngineState::Stopped => Switch {
            on: false,
            enabled: has_model,
        },
        EngineState::Loading { .. } | EngineState::Ready | EngineState::Serving => Switch {
            on: true,
            enabled: true,
        },
        EngineState::Stopping => Switch {
            on: false,
            enabled: false,
        },
        // An engine that still listens can be stopped; a dead one can be started.
        EngineState::Attention { .. } => Switch {
            on: snapshot.api_address.is_some(),
            enabled: snapshot.api_address.is_some() || has_model,
        },
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MenuText {
    pub state: String,
    pub action: &'static str,
    pub action_enabled: bool,
    pub copy_enabled: bool,
    pub key: &'static str,
    pub key_enabled: bool,
}

pub fn menu_text(snapshot: &Snapshot) -> MenuText {
    let switch = switch(snapshot);
    let stopping = snapshot.state == EngineState::Stopping;
    MenuText {
        state: format!("qix: {}", state_word(&snapshot.state).0),
        action: if switch.on || stopping {
            "Stop engine"
        } else {
            "Start engine"
        },
        action_enabled: switch.enabled,
        copy_enabled: snapshot.api_address.is_some(),
        key: if snapshot.key_required {
            "Copy API key"
        } else {
            "No API key needed"
        },
        key_enabled: shows_key(snapshot),
    }
}

/// Whether there is a key to copy.
pub fn shows_key(snapshot: &Snapshot) -> bool {
    snapshot.key_required && snapshot.api_address.is_some()
}

/// What the settings say under the switch for the API key.
pub fn key_words(required: bool) -> &'static str {
    if required {
        "Your tools must send the key. A change restarts the engine."
    } else {
        "Any program on this Mac can use the engine; web pages cannot. A change restarts the engine."
    }
}

/// The one line under the header, when there is something to add.
pub fn header_note(snapshot: &Snapshot) -> Option<String> {
    text::state_note(snapshot)
}

/// The sentences of the notice card, or nothing.
pub fn notice(snapshot: &Snapshot, model_folder: &str) -> Option<String> {
    let no_models = snapshot.models.is_empty() && snapshot.selected.is_none();
    let find =
        format!("No model found. Put a model folder in {model_folder}, then open this again.");
    let state = match &snapshot.state {
        // The list of models to download says what to do instead.
        EngineState::Stopped if no_models && !snapshot.offers.is_empty() => None,
        EngineState::Stopped if no_models => Some(find),
        EngineState::Stopped => {
            Some("The engine is stopped. Turn on the switch to start it.".into())
        }
        EngineState::Attention { reason } => Some(reason.clone()),
        _ => None,
    };
    // What the service has to say besides the state, such as a port that changed.
    let sentences: Vec<String> = state
        .into_iter()
        .chain(snapshot.note.clone())
        .chain(failures(snapshot))
        .collect();
    (!sentences.is_empty()).then(|| sentences.join(" "))
}

/// Why a download did not finish, for the models still offered.
fn failures(snapshot: &Snapshot) -> impl Iterator<Item = String> {
    snapshot.downloads.iter().filter_map(|d| match &d.state {
        DownloadState::Failed(why) => Some(why.clone()),
        _ => None,
    })
}

/// One model that can be downloaded, and what its button does.
#[derive(Clone, Debug, PartialEq)]
pub struct OfferRow {
    pub name: String,
    /// The size and the fit, or where its download stands.
    pub detail: String,
    pub button: &'static str,
    pub action: Intent,
}

pub fn offer_rows(snapshot: &Snapshot) -> Vec<OfferRow> {
    let row = |offer: &Offer| {
        let name = offer.name.clone();
        let running = snapshot
            .downloads
            .iter()
            .find(|d| d.name == offer.name && d.active());
        match running {
            Some(download) => OfferRow {
                detail: text::download(download),
                button: "Cancel",
                action: Intent::CancelDownload(name.clone()),
                name,
            },
            None => OfferRow {
                detail: match offer.fit {
                    Some(_) => format!("{} · {}", text::size(offer.bytes), text::fit(offer.fit)),
                    None => text::size(offer.bytes),
                },
                button: "Download",
                action: Intent::Download(name.clone()),
                name,
            },
        }
    };
    snapshot.offers.iter().map(row).collect()
}

/// Speed, memory and counts are drawn only while there is an engine to report them.
pub fn shows_numbers(snapshot: &Snapshot) -> bool {
    match snapshot.state {
        EngineState::Ready | EngineState::Serving | EngineState::Stopping => true,
        EngineState::Attention { .. } => snapshot.memory.is_some() || !snapshot.history.is_empty(),
        EngineState::Stopped | EngineState::Loading { .. } => false,
    }
}

/// The popup is never taller than this; a longer middle part scrolls.
pub const MAX_HEIGHT: f32 = 548.0;
pub const HEADER_HEIGHT: f32 = 64.0;
pub const CARD_GAP: f32 = 12.0;
pub const MODEL_HEIGHT: f32 = 64.0;
pub const LOADING_HEIGHT: f32 = 84.0;
pub const GENERATION_HEIGHT: f32 = 174.0;
pub const MEMORY_HEIGHT: f32 = 88.0;
/// The memory card when the engine reports no memory.
pub const MEMORY_UNKNOWN_HEIGHT: f32 = 66.0;
/// A title, the switch for the API key and two lines about it.
pub const SETTINGS_HEIGHT: f32 = 118.0;
pub const NOTICE_LINE_HEIGHT: f32 = 16.0;
pub const LIST_ROW_HEIGHT: f32 = 34.0;
/// A name over its size and fit.
pub const OFFER_ROW_HEIGHT: f32 = 44.0;

/// What the popup's middle part is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    Engine,
    /// The list to choose a model from.
    Models,
    Settings,
}

/// One card of the popup's middle part.
#[derive(Clone, Debug, PartialEq)]
pub enum Card {
    Notice(String),
    Model,
    /// The open model list, with this many models.
    ModelList(usize),
    /// The models that can be downloaded, this many.
    Available(usize),
    Settings,
    Loading(Option<f32>),
    Generation,
    Memory {
        known: bool,
    },
}

/// The cards to draw, top to bottom.
pub fn cards(snapshot: &Snapshot, model_folder: &str, page: Page) -> Vec<Card> {
    if page == Page::Settings {
        return vec![Card::Settings];
    }
    let offered = snapshot.offers.len();
    let available = (offered > 0).then_some(Card::Available(offered));
    if page == Page::Models && !snapshot.models.is_empty() {
        let failed = failures(snapshot).collect::<Vec<_>>().join(" ");
        let mut cards: Vec<Card> = (!failed.is_empty())
            .then_some(Card::Notice(failed))
            .into_iter()
            .collect();
        cards.push(Card::ModelList(snapshot.models.len()));
        cards.extend(available);
        return cards;
    }
    let mut cards = Vec::new();
    cards.extend(notice(snapshot, model_folder).map(Card::Notice));
    if snapshot.selected.is_some() || !snapshot.models.is_empty() {
        cards.push(Card::Model);
    }
    if let EngineState::Loading { progress } = snapshot.state {
        cards.push(Card::Loading(progress));
    }
    // With no model this list is what there is to do; a running download stays in sight.
    let nothing_installed = snapshot.models.is_empty() && snapshot.selected.is_none();
    if nothing_installed || snapshot.downloads.iter().any(|d| d.active()) {
        cards.extend(available);
    }
    if shows_numbers(snapshot) {
        cards.push(Card::Generation);
        cards.push(Card::Memory {
            known: snapshot.memory.is_some(),
        });
    }
    cards
}

/// The window height that fits `cards`. `notice_lines` is how many lines the
/// notice sentence wraps to; `copy_button` is the footer's optional button.
pub fn popup_height(cards: &[Card], notice_lines: usize, copy_button: bool) -> f32 {
    let body: f32 = cards
        .iter()
        .map(|card| match card {
            // Padding and border, then the lines.
            Card::Notice(_) => 26.0 + NOTICE_LINE_HEIGHT * notice_lines.max(1) as f32,
            Card::Model => MODEL_HEIGHT,
            Card::ModelList(rows) => 41.0 + LIST_ROW_HEIGHT * *rows as f32,
            Card::Available(rows) => 41.0 + OFFER_ROW_HEIGHT * *rows as f32,
            Card::Settings => SETTINGS_HEIGHT,
            Card::Loading(_) => LOADING_HEIGHT,
            Card::Generation => GENERATION_HEIGHT,
            Card::Memory { known: true } => MEMORY_HEIGHT,
            Card::Memory { known: false } => MEMORY_UNKNOWN_HEIGHT,
        })
        .sum();
    let gaps = CARD_GAP * cards.len().saturating_sub(1) as f32;
    let footer = if copy_button { 94.0 } else { 54.0 };
    // The shell's border adds a point above and below.
    (2.0 + HEADER_HEIGHT + body + gaps + footer).min(MAX_HEIGHT)
}

pub fn bits(value: Option<u32>) -> String {
    value.map_or_else(|| "Bits unavailable".into(), |b| format!("{b}-bit"))
}

#[derive(Clone, Debug, PartialEq)]
pub struct MemoryBar {
    /// Model and cache as parts of the whole bar, 0.0 to 1.0.
    pub model: f32,
    pub cache: f32,
    pub labels: [String; 3],
}

pub fn memory_bar(memory: &Memory) -> MemoryBar {
    let used = memory.model_bytes.saturating_add(memory.cache_bytes);
    // More in use than the budget still fits in one bar.
    let whole = memory.budget_bytes.max(used).max(1) as f64;
    MemoryBar {
        model: (memory.model_bytes as f64 / whole) as f32,
        cache: (memory.cache_bytes as f64 / whole) as f32,
        labels: text::memory(memory),
    }
}

/// The chart line as separate pieces: a `None` second breaks it. The newest
/// point is at the right edge; y grows downwards.
pub fn chart_segments(history: &[Option<f32>], width: f32, height: f32) -> Vec<Vec<(f32, f32)>> {
    let shown = &history[history.len().saturating_sub(HISTORY_SECONDS)..];
    let usable = |v: &Option<f32>| v.filter(|v| v.is_finite() && *v >= 0.0);
    // Never scale an idle line up to the full height.
    let top = shown.iter().filter_map(usable).fold(1.0f32, f32::max) * 1.1;
    let step = width / (HISTORY_SECONDS - 1) as f32;
    let first = HISTORY_SECONDS - shown.len();
    let mut segments = Vec::new();
    let mut current = Vec::new();
    for (i, value) in shown.iter().enumerate() {
        match usable(value) {
            Some(v) => current.push(((first + i) as f32 * step, height * (1.0 - v / top))),
            None if current.is_empty() => {}
            None => segments.push(std::mem::take(&mut current)),
        }
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

/// A folder as the user knows it: the home folder reads `~`.
pub fn tilde(path: &Path, home: Option<&Path>) -> String {
    match home.and_then(|home| path.strip_prefix(home).ok()) {
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}
