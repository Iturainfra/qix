//! The one thread that owns the engine process. The window talks to it through a bounded queue
//! and reads whole snapshots.

use std::path::Path;
use std::process::ExitStatus;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use crate::CoreConfig;
use crate::download::Downloads;
use crate::engine::Engine;
use crate::http::{self, Reading};
use crate::key::{self, ApiKey, KeyStore};
use crate::log::Log;
use crate::machine;
use crate::meter::Meter;
use crate::models;
use crate::port::Port;
use crate::protocol::{MAX_MODEL_BYTES, listed_bytes};
use crate::state::{Download, EngineState, Intent, LocalModel, Memory, Offer, Snapshot};
use crate::text;

/// The engine finishes its requests for up to `kDrainGraceCapMs`, 10 s
/// (csrc/serve_auto/stop_deadlines.h); 5 s more for its teardown, then SIGKILL.
const STOP_CAP: Duration = Duration::from_secs(15);
/// An engine that never got ready has no request to finish.
const STOP_CAP_LOADING: Duration = Duration::from_secs(2);
/// A second unexpected death within this stops the restarts.
const DEATH_WINDOW: Duration = Duration::from_secs(60);
/// How often the process is looked at.
const TICK: Duration = Duration::from_millis(100);
const POLL_LOADING: Duration = Duration::from_millis(250);
const POLL_VISIBLE: Duration = Duration::from_secs(1);
const POLL_HIDDEN: Duration = Duration::from_secs(5);
/// The longest `shutdown` waits: the stop cap and the requests in flight to the engine.
pub(crate) const SHUTDOWN_CAP: Duration = Duration::from_secs(25);

pub(crate) enum Message {
    /// The sender, if any, is told once the intent took effect.
    Intent(Intent, Option<SyncSender<()>>),
    /// Look at the quit flag.
    Wake,
}

/// What the window's threads and the core thread share. No lock is held across I/O.
#[derive(Default)]
pub(crate) struct Shared {
    slot: Mutex<Slot>,
    changed: Condvar,
    key: Mutex<Option<ApiKey>>,
    pub quit: AtomicBool,
}

#[derive(Default)]
struct Slot {
    latest: Arc<Snapshot>,
    /// Counts the snapshots published.
    sequence: u64,
    /// The last one `next` returned.
    seen: u64,
    ended: bool,
}

impl Shared {
    fn slot(&self) -> MutexGuard<'_, Slot> {
        self.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn latest(&self) -> Arc<Snapshot> {
        Arc::clone(&self.slot().latest)
    }

    pub fn next(&self) -> Option<Arc<Snapshot>> {
        let mut slot = self
            .changed
            .wait_while(self.slot(), |s| !s.ended && s.sequence == s.seen)
            .unwrap_or_else(PoisonError::into_inner);
        if slot.sequence == slot.seen {
            return None;
        }
        slot.seen = slot.sequence;
        Some(Arc::clone(&slot.latest))
    }

    pub fn key(&self) -> Option<ApiKey> {
        self.key
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The first snapshot after `*seen`, for a reader of its own. `None` when the core ended or
    /// `gone` was set and [`Shared::nudge`] called.
    pub fn next_after(&self, seen: &mut u64, gone: &AtomicBool) -> Option<Arc<Snapshot>> {
        let slot = self
            .changed
            .wait_while(self.slot(), |s| {
                !s.ended && s.sequence == *seen && !gone.load(Ordering::SeqCst)
            })
            .unwrap_or_else(PoisonError::into_inner);
        if gone.load(Ordering::SeqCst) || slot.sequence == *seen {
            return None;
        }
        *seen = slot.sequence;
        Some(Arc::clone(&slot.latest))
    }

    /// Wakes every reader to look at its own flag.
    pub fn nudge(&self) {
        let _slot = self.slot();
        self.changed.notify_all();
    }

    pub fn publish(&self, snapshot: Snapshot) {
        let mut slot = self.slot();
        if slot.sequence > 0 && *slot.latest == snapshot {
            return;
        }
        slot.latest = Arc::new(snapshot);
        slot.sequence += 1;
        self.changed.notify_all();
    }

    pub fn end(&self) {
        self.slot().ended = true;
        self.changed.notify_all();
    }

    /// False when the core thread did not end within `cap`.
    pub fn wait_ended(&self, cap: Duration) -> bool {
        let (slot, _) = self
            .changed
            .wait_timeout_while(self.slot(), cap, |s| !s.ended)
            .unwrap_or_else(PoisonError::into_inner);
        slot.ended
    }
}

enum Run {
    /// No process. With a reason, something needs the user.
    Idle(Option<String>),
    Up(Box<Up>),
}

/// A running engine.
struct Up {
    engine: Engine,
    /// `None`: it asks for none.
    key: Option<ApiKey>,
    /// `/health` answered 200 at least once.
    ready: bool,
    meter: Meter,
    next_poll: Instant,
    last_answer: Instant,
    /// The last poll of a ready engine got no answer.
    silent: bool,
    progress: Option<f32>,
    active: Option<u64>,
    queued: Option<u64>,
    memory: Option<Memory>,
    stopping: Option<Stopping>,
}

#[derive(Clone, Copy)]
struct Stopping {
    kill_at: Instant,
    start_after: bool,
}

pub(crate) struct Control {
    config: CoreConfig,
    keys: Box<dyn KeyStore>,
    shared: Arc<Shared>,
    port: Port,
    log: Option<Arc<Mutex<Log>>>,
    key_required: bool,
    key_notice: Option<String>,
    /// Models chosen by their folder, outside the searched ones.
    named: Vec<LocalModel>,
    downloads: Downloads,
    /// The downloads as last read, with the folders that went with that reading.
    download_list: Vec<Download>,
    /// The downloads that had ended at the last look.
    ended: u64,
    /// What Metal lets the GPU keep, asked once.
    gpu_limit: Option<u64>,
    offers: Vec<Offer>,
    models: Vec<LocalModel>,
    /// Models found that a reply has no room for.
    left_out: usize,
    selected: Option<LocalModel>,
    run: Run,
    popup_visible: bool,
    last_death: Option<Instant>,
}

impl Control {
    pub fn new(config: CoreConfig, keys: Box<dyn KeyStore>, shared: Arc<Shared>) -> Self {
        let log = config
            .log
            .as_deref()
            .and_then(|path| Log::open(path).ok())
            .map(|log| Arc::new(Mutex::new(log)));
        Control {
            port: Port::new(config.port, config.port_file.clone(), config.engine.clone()),
            log,
            key_required: key::required(config.key_setting.as_deref()),
            key_notice: None,
            named: Vec::new(),
            downloads: Downloads::new(&config.catalog, config.download_dir.clone()),
            download_list: Vec::new(),
            ended: 0,
            gpu_limit: machine::gpu_memory_limit(),
            offers: Vec::new(),
            config,
            keys,
            shared,
            models: Vec::new(),
            left_out: 0,
            selected: None,
            run: Run::Idle(None),
            popup_visible: false,
            last_death: None,
        }
    }

    /// Runs until the quit flag, then stops the engine.
    pub fn run(mut self, inbox: Receiver<Message>) {
        self.rescan();
        self.port.hold();
        self.publish();
        while !self.quitting() {
            let message = match &self.run {
                // A download's progress is read as it goes.
                Run::Idle(_) if self.download_list.iter().any(Download::active) => {
                    inbox.recv_timeout(TICK)
                }
                // Nothing to watch: sleep until the window asks for something.
                Run::Idle(_) => inbox.recv().map_err(|_| RecvTimeoutError::Disconnected),
                Run::Up(up) => {
                    let until_poll = up.next_poll.saturating_duration_since(Instant::now());
                    let wait = if until_poll.is_zero() {
                        TICK
                    } else {
                        TICK.min(until_poll)
                    };
                    inbox.recv_timeout(wait)
                }
            };
            let mut done = None;
            match message {
                Ok(Message::Intent(intent, reply)) if !self.quitting() => {
                    self.handle(intent);
                    done = reply;
                }
                Ok(_) | Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            self.tick();
            self.take_downloads();
            // With no engine, the port is ours to keep.
            if matches!(self.run, Run::Idle(_)) {
                self.port.hold();
            }
            self.publish();
            // After the publish, so whoever waits reads the new state.
            if let Some(done) = done {
                let _ = done.try_send(());
            }
        }
        self.close();
    }

    fn quitting(&self) -> bool {
        self.shared.quit.load(Ordering::SeqCst)
    }

    fn handle(&mut self, intent: Intent) {
        match intent {
            Intent::Start => self.start(),
            Intent::Stop => self.stop(false),
            Intent::Select(path) => {
                if !self.models.iter().any(|m| m.path == path) {
                    self.name(&path);
                    self.rescan();
                }
                let Some(model) = self.models.iter().find(|m| m.path == path).cloned() else {
                    return;
                };
                if self.selected.as_ref() == Some(&model) {
                    return;
                }
                self.selected = Some(model);
                match &self.run {
                    // A stop the user asked for stays a stop.
                    Run::Up(up) if up.stopping.is_none() => self.stop(true),
                    Run::Up(_) => {}
                    Run::Idle(_) => self.run = Run::Idle(None),
                }
            }
            Intent::PopupVisible(visible) => {
                self.popup_visible = visible;
                if let Run::Up(up) = &mut self.run
                    && visible
                {
                    up.next_poll = Instant::now();
                }
            }
            Intent::RescanModels => self.rescan(),
            Intent::Download(name) => match self.config.catalog.offered(&name) {
                Ok(entry) => self.downloads.add(entry.clone()),
                Err(why) => self.downloads.reject(&name, why),
            },
            Intent::CancelDownload(name) => self.downloads.cancel(&name),
            Intent::RequireKey(on) => self.require_key(on),
        }
    }

    fn require_key(&mut self, on: bool) {
        if self.key_required == on {
            return;
        }
        // Not changed unless it can be remembered: a key that is gone after a restart would leave
        // the engine open without a word.
        if let Err(why) = key::remember_required(self.config.key_setting.as_deref(), on) {
            self.key_notice = Some(format!("The API key setting could not be saved: {why}."));
            return;
        }
        self.key_required = on;
        self.key_notice = None;
        match &self.run {
            // A stop the user asked for stays a stop.
            Run::Up(up) if up.stopping.is_none() => self.stop(true),
            Run::Up(_) => {}
            Run::Idle(_) => {
                self.run = Run::Idle(None);
                self.keep_key(None);
            }
        }
    }

    /// Keeps a runnable folder that the searched ones do not hold.
    fn name(&mut self, path: &Path) {
        if let Some(model) = models::read_folder(path, &self.config.catalog)
            && !self.named.contains(&model)
        {
            self.named.push(model);
        }
    }

    /// Reads the downloads. One that ended may have brought a model.
    fn take_downloads(&mut self) {
        let (list, ended) = self.downloads.report();
        self.download_list = list;
        if ended == self.ended {
            return;
        }
        self.ended = ended;
        let had_none = self.models.is_empty();
        self.rescan();
        // "No model was found" no longer holds.
        if had_none && !self.models.is_empty() && matches!(self.run, Run::Idle(_)) {
            self.run = Run::Idle(None);
        }
    }

    fn rescan(&mut self) {
        self.models = models::scan(&self.config.model_dirs, &self.config.catalog);
        self.named.retain(|m| m.path.is_dir());
        for model in &self.named {
            if !self.models.iter().any(|m| m.path == model.path) {
                self.models.push(model.clone());
            }
        }
        self.cap_models();
        let kept = self
            .selected
            .as_ref()
            .and_then(|s| self.models.iter().find(|m| m.path == s.path))
            .cloned();
        // A running engine keeps its model even if the folder is gone from the list.
        self.selected = match (&self.run, kept) {
            (_, Some(model)) => Some(model),
            (Run::Up(_), None) => self.selected.take(),
            (Run::Idle(_), None) => self.models.first().cloned(),
        };
        self.offers = self.config.catalog.offers(&self.models, self.gpu_limit);
        // What is gone again is not "downloaded".
        for offer in &self.offers {
            self.downloads.forget_done(&offer.name);
        }
    }

    /// Keeps the list small enough for a reply. The models chosen by hand and the present one
    /// come first, so they are never the ones left out.
    fn cap_models(&mut self) {
        let chosen = |m: &LocalModel| {
            self.named.iter().any(|n| n.path == m.path)
                || self.selected.as_ref().is_some_and(|s| s.path == m.path)
        };
        let mut order: Vec<usize> = (0..self.models.len()).collect();
        order.sort_by_key(|&i| !chosen(&self.models[i]));
        let mut room = MAX_MODEL_BYTES;
        let mut keep = vec![false; self.models.len()];
        for i in order {
            let bytes = listed_bytes(&self.models[i]);
            if bytes <= room {
                room -= bytes;
                keep[i] = true;
            }
        }
        self.left_out = keep.iter().filter(|&&k| !k).count();
        let mut keep = keep.into_iter();
        self.models.retain(|_| keep.next().unwrap_or(false));
    }

    fn start(&mut self) {
        match &mut self.run {
            Run::Up(up) => {
                if let Some(stopping) = &mut up.stopping {
                    stopping.start_after = true;
                }
            }
            Run::Idle(_) => {
                self.last_death = None;
                // A model may have arrived since the folders were last read.
                if self.selected.is_none() {
                    self.rescan();
                }
                self.launch();
            }
        }
    }

    fn launch(&mut self) {
        self.run = Run::Idle(None);
        let Some(model) = self.selected.clone() else {
            self.run = attention("No model that qix can run was found on this Mac.");
            return;
        };
        if !self.config.engine.is_file() {
            self.run = attention(text::ENGINE_MISSING);
            return;
        }
        // Looked at again, in case the port was lost while no engine ran.
        self.port.hold();
        // The key store can ask the user for permission, so say what is happening first.
        self.shared.publish(Snapshot {
            state: EngineState::Loading { progress: None },
            ..self.snapshot()
        });
        let key = match self.key() {
            Ok(key) => key,
            Err(why) => {
                self.run = attention(why);
                return;
            }
        };
        self.keep_key(key.clone());
        if self.quitting() {
            return;
        }
        let now = Instant::now();
        // From here until the engine listens (its model load) nothing has the port.
        let spawned = Engine::spawn(
            &self.config.engine,
            &model.path,
            self.port.release(),
            key.as_ref(),
            self.log.clone(),
        );
        self.run = match spawned {
            Ok(engine) => Run::Up(Box::new(Up {
                engine,
                key,
                ready: false,
                meter: Meter::default(),
                next_poll: now,
                last_answer: now,
                silent: false,
                progress: None,
                active: None,
                queued: None,
                memory: None,
                stopping: None,
            })),
            Err(why) => attention(format!("qix-engine could not be started: {why}.")),
        };
    }

    /// The key for the next engine. The key store is not touched unless a key is required.
    fn key(&mut self) -> Result<Option<ApiKey>, String> {
        if !self.key_required {
            return Ok(None);
        }
        if self.port.needs_new_key() {
            let key = self
                .keys
                .replace()
                .map_err(|why| format!("The API key could not be replaced: {why}."))?;
            self.port.key_replaced();
            return Ok(Some(key));
        }
        if let Some(key) = self.shared.key() {
            return Ok(Some(key));
        }
        let key = self
            .keys
            .load_or_create()
            .map_err(|why| format!("The API key could not be read: {why}."))?;
        self.key_notice = self.keys.notice();
        Ok(Some(key))
    }

    fn keep_key(&self, key: Option<ApiKey>) {
        *self
            .shared
            .key
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = key;
    }

    fn stop(&mut self, start_after: bool) {
        match &mut self.run {
            Run::Idle(_) => self.run = Run::Idle(None),
            Run::Up(up) => match &mut up.stopping {
                Some(stopping) => stopping.start_after = start_after,
                None => {
                    up.engine.terminate();
                    let cap = if up.ready { STOP_CAP } else { STOP_CAP_LOADING };
                    up.stopping = Some(Stopping {
                        kill_at: Instant::now() + cap,
                        start_after,
                    });
                }
            },
        }
    }

    fn tick(&mut self) {
        let Run::Up(up) = &mut self.run else {
            return;
        };
        if let Some(status) = up.engine.exited() {
            self.ended(status);
            return;
        }
        let now = Instant::now();
        if up.stopping.is_some_and(|s| now >= s.kill_at) {
            up.engine.kill();
            return;
        }
        // An engine on its way out is not asked anything: the key must not follow it.
        if up.stopping.is_some() {
            return;
        }
        let port = up.engine.output().port;
        let Some(port) = port else {
            return;
        };
        if now < up.next_poll {
            return;
        }
        let engine = &mut up.engine;
        match http::read_engine(port, up.key.as_ref(), &mut || engine.alive()) {
            Some(reading) => up.apply(reading),
            None if up.ready => {
                up.silent = true;
                up.meter.gap(Instant::now());
            }
            None => {}
        }
        up.next_poll = now
            + match (up.ready, self.popup_visible) {
                (false, _) => POLL_LOADING,
                (true, true) => POLL_VISIBLE,
                (true, false) => POLL_HIDDEN,
            };
    }

    /// The process is gone: asked for, refused, or a death to restart from once.
    fn ended(&mut self, status: ExitStatus) {
        let Run::Up(up) = std::mem::replace(&mut self.run, Run::Idle(None)) else {
            return;
        };
        if let Some(stopping) = up.stopping {
            if stopping.start_after && !self.quitting() {
                self.last_death = None;
                self.launch();
            }
            return;
        }
        let (error, complaint) = {
            let output = up.engine.output();
            (output.error.clone(), output.last_complaint())
        };
        // A load error or a bad command line will not be different the second time.
        if let Some(why) = error.filter(|_| !up.ready) {
            self.run = attention(why);
        } else if status.code() == Some(2) {
            self.run = attention(
                complaint.unwrap_or_else(|| "qix-engine refused to start (exit code 2).".into()),
            );
        } else if self.last_death.is_some_and(|t| t.elapsed() < DEATH_WINDOW) {
            let detail = complaint.map_or_else(|| ".".into(), |c| format!(": {c}"));
            self.run = attention(format!(
                "The engine stopped twice within a minute and was not restarted{detail}"
            ));
        } else {
            self.last_death = Some(Instant::now());
            drop(up);
            self.launch();
        }
    }

    fn snapshot(&self) -> Snapshot {
        let base = Snapshot {
            models: self.models.clone(),
            selected: self.selected.clone(),
            note: self.note(),
            key_required: self.key_required,
            offers: self.offers.clone(),
            downloads: self.download_list.clone(),
            ..Snapshot::default()
        };
        let up = match &self.run {
            Run::Idle(None) => return base,
            Run::Idle(Some(reason)) => {
                return Snapshot {
                    state: EngineState::Attention {
                        reason: reason.clone(),
                    },
                    ..base
                };
            }
            Run::Up(up) => up,
        };
        let (port, progress) = {
            let output = up.engine.output();
            (output.port, output.progress)
        };
        let busy = up.active.unwrap_or(0) > 0 || up.queued.unwrap_or(0) > 0;
        let state = if up.stopping.is_some() {
            EngineState::Stopping
        } else if !up.ready {
            EngineState::Loading {
                progress: up.progress.or(progress),
            }
        } else if busy {
            EngineState::Serving
        } else {
            EngineState::Ready
        };
        // A draining engine closes its listener before it exits; that is not staleness.
        let stale_for = (up.silent && up.stopping.is_none())
            .then(|| Duration::from_secs(up.last_answer.elapsed().as_secs()));
        Snapshot {
            state,
            api_address: port.map(|p| format!("http://127.0.0.1:{p}/v1")),
            generation_tps: up.meter.speed(),
            history: up.meter.history(),
            active: up.active,
            queued: up.queued,
            first_token: up.meter.first_token(),
            memory: up.memory,
            stale_for,
            ..base
        }
    }

    /// What the user should know besides the state.
    fn note(&self) -> Option<String> {
        let left_out = (self.left_out > 0).then(|| {
            format!(
                "{} more models were found than qix can list, so they are left out; give a \
                 folder's path to run one of them.",
                self.left_out
            )
        });
        let notes: Vec<String> = [
            self.key_notice.clone(),
            self.port.note(self.key_required),
            left_out,
        ]
        .into_iter()
        .flatten()
        .collect();
        (!notes.is_empty()).then(|| notes.join(" "))
    }

    fn publish(&self) {
        self.shared.publish(self.snapshot());
    }

    /// Drains and stops the engine before the thread ends.
    fn close(&mut self) {
        self.downloads.close();
        self.stop(false);
        self.publish();
        while let Run::Up(up) = &mut self.run {
            if up.engine.exited().is_some() {
                self.run = Run::Idle(None);
            } else {
                if up.stopping.is_some_and(|s| Instant::now() >= s.kill_at) {
                    up.engine.kill();
                }
                thread::sleep(Duration::from_millis(20));
            }
        }
        self.publish();
    }
}

impl Up {
    fn apply(&mut self, reading: Reading) {
        let now = Instant::now();
        self.ready |= reading.healthy;
        self.silent = false;
        self.last_answer = now;
        self.progress = reading.progress;
        self.memory = reading.memory;
        let count = |v: Option<f64>| v.map(|v| v as u64);
        self.active = reading.metrics.as_ref().and_then(|m| count(m.running));
        self.queued = reading.metrics.as_ref().and_then(|m| count(m.waiting));
        if let Some(metrics) = reading.metrics.filter(|_| self.ready) {
            self.meter.sample(now, &metrics);
        }
    }
}

fn attention(reason: impl Into<String>) -> Run {
    Run::Idle(Some(reason.into()))
}
