//! The qix desktop core: it owns the engine process, its key and its numbers.
//!
//! [`Core`] runs one thread that starts `qix-engine`, watches it and reads it. One background
//! service per user holds that `Core` ([`service`]). The window ([`Client`]) and the `qix` command
//! ([`Session`]) are its clients: they send [`Intent`]s and draw the [`Snapshot`]s they get back.

mod catalog;
mod client;
mod control;
mod download;
mod engine;
mod http;
mod key;
mod log;
pub mod machine;
mod meter;
mod models;
mod port;
mod protocol;
pub mod service;
pub mod state;
mod sys;
pub mod text;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::control::{Control, Message, SHUTDOWN_CAP, Shared};

pub use catalog::{Catalog, Entry, Hub, ModelFile, ModelRow};
pub use client::{Client, ConnectError, Launch, Session};
pub use key::{ApiKey, KeyStore, Keychain};
pub use machine::Fit;
pub use models::{default_model_dirs, installed as installed_models};
pub use protocol::{PROTOCOL, Reply, Request, Role, fit_word, snapshot_json};
pub use state::*;
pub use sys::{catch_stop_signals, stop_signalled};

/// Intents waiting for the core thread. A window cannot click faster than they are taken.
const INBOX: usize = 64;

/// What the core needs to run an engine.
#[derive(Clone, Debug)]
pub struct CoreConfig {
    /// The `qix-engine` program.
    pub engine: PathBuf,
    /// Folders searched for models.
    pub model_dirs: Vec<PathBuf>,
    /// 0 takes the remembered port, else any free one.
    pub port: u16,
    /// Where the port is remembered between runs.
    pub port_file: Option<PathBuf>,
    /// Where the choice to require an API key is remembered.
    pub key_setting: Option<PathBuf>,
    /// Where the engine's stderr goes.
    pub log: Option<PathBuf>,
    /// The names and downloads; [`Catalog::compiled`] outside tests.
    pub catalog: Catalog,
    /// Where downloads go. It must be one of `model_dirs`; `None` downloads nothing.
    pub download_dir: Option<PathBuf>,
}

/// The longest `request` waits for a key store that asks the user.
const REQUEST_CAP: Duration = Duration::from_secs(120);

/// Snapshots for one reader among several.
pub(crate) struct Feed(Arc<Shared>);

impl Feed {
    pub fn next_after(&self, seen: &mut u64, gone: &AtomicBool) -> Option<Arc<Snapshot>> {
        self.0.next_after(seen, gone)
    }
}

/// The handle the service holds. Dropping it drains and stops an engine it started.
pub struct Core {
    inbox: SyncSender<Message>,
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

/// Marks the core ended however its thread leaves, so no reader waits forever.
struct Ended(Arc<Shared>);

impl Drop for Ended {
    fn drop(&mut self) {
        self.0.end();
    }
}

impl Core {
    /// Reads the model folders. The engine starts on [`Intent::Start`].
    pub fn start(config: CoreConfig, keys: Box<dyn KeyStore>) -> Core {
        let (inbox, messages) = sync_channel(INBOX);
        let shared = Arc::new(Shared::default());
        let control = Control::new(config, keys, Arc::clone(&shared));
        let ended = Ended(Arc::clone(&shared));
        // A thread that does not start drops `ended`, so `next` returns `None`.
        let thread = thread::Builder::new()
            .name("qix-core".into())
            .spawn(move || {
                let _ended = ended;
                control.run(messages);
            })
            .ok();
        Core {
            inbox,
            shared,
            thread: Mutex::new(thread),
        }
    }

    /// The newest snapshot. Never blocks.
    pub fn latest(&self) -> Arc<Snapshot> {
        self.shared.latest()
    }

    /// Blocks until a snapshot newer than the last one this call returned; `None` when the core
    /// ended.
    pub fn next(&self) -> Option<Arc<Snapshot>> {
        self.shared.next()
    }

    /// Never blocks.
    pub fn send(&self, intent: Intent) {
        // The queue is full only when the core is stuck; the window must not be.
        let _ = self.inbox.try_send(Message::Intent(intent, None));
    }

    /// Sends an intent and waits until it took effect, so `latest` shows it. A key store that asks
    /// the user first can make this wait; a core that ended does not.
    pub fn request(&self, intent: Intent) {
        let (done, waited) = sync_channel(1);
        if self.inbox.send(Message::Intent(intent, Some(done))).is_ok() {
            let _ = waited.recv_timeout(REQUEST_CAP);
        }
    }

    /// A reader of its own, for a thread that outlives a borrow of the core.
    pub(crate) fn feed(&self) -> Feed {
        Feed(Arc::clone(&self.shared))
    }

    /// Wakes the feeds to look at their flags.
    pub(crate) fn nudge(&self) {
        self.shared.nudge();
    }

    /// The engine's key, once an engine that asks for one has been started.
    pub fn api_key(&self) -> Option<ApiKey> {
        self.shared.key()
    }

    /// Drains and stops an engine this core started, then ends its thread. Bounded in time.
    pub fn shutdown(&self) {
        self.shared.quit.store(true, Ordering::SeqCst);
        // A full queue wakes the thread by itself.
        let _ = self.inbox.try_send(Message::Wake);
        if self.shared.wait_ended(SHUTDOWN_CAP) {
            let thread = self
                .thread
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some(thread) = thread {
                // A panic there was already reported; its engine died with its handle.
                let _ = thread.join();
            }
        }
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        self.shutdown();
    }
}

const _: () = {
    const fn shared_across_threads<T: Send + Sync>() {}
    shared_across_threads::<Core>();
};
