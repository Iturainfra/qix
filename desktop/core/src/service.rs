//! The background service: one per user, the only owner of the engine. It listens on a Unix socket
//! in the state folder, which only the user can enter.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::catalog::Catalog;
use crate::download;
use crate::key::{self, KeyStore};
use crate::protocol::{
    BUILD, Lines, MAX_REQUEST_BYTES, PROTOCOL, Reply, Request, Role, write_line,
};
use crate::state::{EngineState, Intent, Snapshot};
use crate::sys;
use crate::text::{self, COMMAND};
use crate::{Core, CoreConfig};
use crate::{machine, models};

const MAX_CLIENTS: usize = 16;
/// A client that does not read for this long is dropped.
const WRITE_TIMEOUT: Duration = Duration::from_secs(5);
const HELLO_TIMEOUT: Duration = Duration::from_secs(5);
/// How long the service waits for the client that started it.
const FIRST_CLIENT: Duration = Duration::from_secs(10);
/// How long after the last client left, with no engine wanted, the service ends.
const LINGER: Duration = Duration::from_secs(1);
const TICK: Duration = Duration::from_millis(200);

/// The state folder: `QIX_RUN_DIR`, else `~/Library/Application Support/qix/run`.
pub fn run_dir() -> Result<PathBuf, String> {
    if let Some(dir) = std::env::var_os("QIX_RUN_DIR").filter(|v| !v.is_empty()) {
        return std::path::absolute(dir).map_err(|e| format!("QIX_RUN_DIR is not a path: {e}."));
    }
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .ok_or("HOME is not set, so qix has no place for its state.")?;
    Ok(PathBuf::from(home).join("Library/Application Support/qix/run"))
}

pub(crate) fn socket_path(run_dir: &Path) -> PathBuf {
    run_dir.join("service.sock")
}

fn key_setting(run_dir: &Path) -> PathBuf {
    run_dir.join("api-key")
}

/// Whether the user asked for an API key, read from the state folder while no service runs.
pub fn key_required(run_dir: &Path) -> bool {
    key::required(Some(&key_setting(run_dir)))
}

/// The engine's log in the state folder.
pub fn log_path(run_dir: &Path) -> PathBuf {
    run_dir.join("engine.log")
}

/// Makes the state folder, or checks that the one there is the user's, and closes it to others.
pub(crate) fn prepare_run_dir(dir: &Path) -> Result<(), String> {
    let failed = |e: io::Error| format!("qix cannot use its folder {}: {e}.", dir.display());
    fs::create_dir_all(dir).map_err(failed)?;
    let about = fs::symlink_metadata(dir).map_err(failed)?;
    if !about.is_dir() || about.uid() != sys::user_id() {
        return Err(format!(
            "qix will not use {}: it is not a folder of yours.",
            dir.display()
        ));
    }
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(failed)
}

/// The program of this name beside the running one. Nothing is looked up on PATH.
pub fn beside(name: &str) -> Result<PathBuf, String> {
    let me = std::env::current_exe()
        .and_then(fs::canonicalize)
        .map_err(|_| "qix cannot tell which folder it runs from.".to_string())?;
    me.parent()
        .map(|folder| folder.join(name))
        .filter(|file| file.is_file())
        .ok_or_else(|| format!("{name} is not beside this program, so install qix again."))
}

/// What the service runs with.
#[derive(Clone, Debug)]
pub struct ServiceConfig {
    pub run_dir: PathBuf,
    pub core: CoreConfig,
}

impl ServiceConfig {
    /// `QIX_ENGINE`, `QIX_MODEL_DIRS`, `QIX_PORT` and `QIX_RUN_DIR`, else the defaults.
    pub fn from_env() -> Result<ServiceConfig, String> {
        let run_dir = run_dir()?;
        let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
        let engine = match set("QIX_ENGINE") {
            Some(path) => {
                std::path::absolute(path).map_err(|e| format!("QIX_ENGINE is not a path: {e}."))?
            }
            // An empty path is reported as the missing engine when one is asked for.
            None => beside("qix-engine").unwrap_or_default(),
        };
        let model_dirs = match set("QIX_MODEL_DIRS") {
            Some(list) => std::env::split_paths(&list)
                .filter_map(|p| std::path::absolute(p).ok())
                .collect(),
            None => crate::default_model_dirs(),
        };
        let port = match set("QIX_PORT") {
            Some(text) => text
                .to_str()
                .and_then(|t| t.parse().ok())
                .ok_or("QIX_PORT is not a number from 0 to 65535.")?,
            None => 0,
        };
        // Never the Hugging Face cache: with QIX_MODEL_DIRS the first of them, else qix's own.
        let download_dir = match set("QIX_MODEL_DIRS") {
            Some(_) => model_dirs.first().cloned(),
            None => models::own_model_dir(),
        };
        Ok(ServiceConfig {
            core: CoreConfig {
                engine,
                model_dirs,
                port,
                port_file: Some(run_dir.join("port")),
                key_setting: Some(key_setting(&run_dir)),
                log: Some(log_path(&run_dir)),
                catalog: Catalog::compiled().clone(),
                download_dir,
            },
            run_dir,
        })
    }
}

/// The lock of the one service. The system drops it when the process ends.
fn lock_file(run_dir: &Path) -> Result<Option<File>, String> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .mode(0o600)
        .open(run_dir.join("service.lock"))
        .map_err(|e| format!("cannot open the service's lock file: {e}."))?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(e)) => Err(format!("cannot lock the service's lock file: {e}.")),
    }
}

#[derive(Default)]
struct Life {
    /// Clients whose start the engine runs for, when `kept` is not set.
    owners: HashSet<u64>,
    was_ready: bool,
    /// Who asked for each download.
    wanted: HashMap<String, Wanted>,
}

#[derive(Default)]
struct Wanted {
    /// The window's download goes on when it closes.
    window: bool,
    commands: HashSet<u64>,
}

struct Service {
    core: Core,
    engine: PathBuf,
    catalog: Catalog,
    download_dir: Option<PathBuf>,
    /// Held while a start or a stop is decided.
    life: Mutex<Life>,
    /// `qix start` asked for the engine to stay until a stop.
    kept: AtomicBool,
    quit: AtomicBool,
    clients: Mutex<HashMap<u64, UnixStream>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn running(state: &EngineState) -> bool {
    matches!(
        state,
        EngineState::Loading { .. } | EngineState::Ready | EngineState::Serving
    )
}

/// Whether ending the service would take something from the user: an engine or a download.
pub(crate) fn in_use(snapshot: &Snapshot) -> bool {
    !matches!(
        snapshot.state,
        EngineState::Stopped | EngineState::Attention { .. }
    ) || snapshot.downloads.iter().any(|d| d.active())
}

/// Serves until no engine is wanted and no client is connected, or until told to stop. Returns at
/// once when another service of this user already runs.
pub fn serve(config: ServiceConfig, keys: Box<dyn KeyStore>) -> Result<(), String> {
    prepare_run_dir(&config.run_dir)?;
    let Some(_lock) = lock_file(&config.run_dir)? else {
        return Ok(());
    };
    let socket = socket_path(&config.run_dir);
    // Only the holder of the lock gets here, so a socket left by a crash is nobody's.
    let _ = fs::remove_file(&socket);
    let listener = UnixListener::bind(&socket)
        .map_err(|e| format!("cannot listen on {}: {e}.", socket.display()))?;
    fs::set_permissions(&socket, fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("cannot close the socket to others: {e}."))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("cannot set up the socket: {e}."))?;
    sys::catch_stop_signals();

    let engine = config.core.engine.clone();
    let catalog = config.core.catalog.clone();
    let download_dir = config.core.download_dir.clone();
    let service = Arc::new(Service {
        core: Core::start(config.core, keys),
        engine,
        catalog,
        download_dir,
        life: Mutex::default(),
        kept: AtomicBool::new(false),
        quit: AtomicBool::new(false),
        clients: Mutex::default(),
    });

    // Nobody is answered before the folders were read once.
    service.core.request(Intent::RescanModels);

    let mut threads = Vec::new();
    let mut next_id = 0u64;
    let mut quiet_since = None;
    while !service.quit.load(Ordering::SeqCst) && !sys::stop_signalled() {
        if sys::wait_readable(&listener, TICK)
            && let Ok((stream, _)) = listener.accept()
        {
            next_id += 1;
            if let Some(thread) = admit(&service, next_id, stream) {
                threads.push(thread);
            }
        }
        threads.retain(|t: &thread::JoinHandle<()>| !t.is_finished());
        if service.settle() && lock(&service.clients).is_empty() {
            let linger = if next_id == 0 { FIRST_CLIENT } else { LINGER };
            if quiet_since.get_or_insert_with(Instant::now).elapsed() >= linger {
                break;
            }
        } else {
            quiet_since = None;
        }
    }

    // New clients fail to connect from here on, and start the next service.
    let _ = fs::remove_file(&socket);
    service.core.shutdown();
    for stream in lock(&service.clients).values() {
        let _ = stream.shutdown(std::net::Shutdown::Both);
    }
    for thread in threads {
        let _ = thread.join();
    }
    Ok(())
}

/// "it left <folder>, which also holds a, b".
fn left_behind(folder: &Path, names: &[String]) -> String {
    let shown: Vec<&str> = names.iter().take(5).map(String::as_str).collect();
    let more = match names.len() - shown.len() {
        0 => String::new(),
        n => format!(" and {n} more"),
    };
    text::clean(&format!(
        "left {}, which also holds {}{more}",
        folder.display(),
        shown.join(", ")
    ))
}

/// A thread for a client of this user, while there is room.
fn admit(
    service: &Arc<Service>,
    id: u64,
    mut stream: UnixStream,
) -> Option<thread::JoinHandle<()>> {
    if sys::peer_user(&stream).ok()? != sys::user_id() {
        return None;
    }
    // Accepted sockets inherit the listener's non-blocking mode on macOS.
    stream.set_nonblocking(false).ok()?;
    stream.set_write_timeout(Some(WRITE_TIMEOUT)).ok()?;
    let mut clients = lock(&service.clients);
    if clients.len() >= MAX_CLIENTS {
        let reply = Reply::Refused(format!(
            "The qix service has {MAX_CLIENTS} clients already, so close one first."
        ));
        let _ = write_line(&mut stream, &reply.to_line());
        return None;
    }
    clients.insert(id, stream.try_clone().ok()?);
    drop(clients);
    let owner = Arc::clone(service);
    let thread = thread::Builder::new()
        .name("qix-client".into())
        .spawn(move || {
            owner.client(id, stream);
            lock(&owner.clients).remove(&id);
        });
    if thread.is_err() {
        lock(&service.clients).remove(&id);
    }
    thread.ok()
}

impl Service {
    /// Forgets a start that failed. True when no engine runs and none is wanted.
    fn settle(&self) -> bool {
        let Ok(mut life) = self.life.try_lock() else {
            return false;
        };
        let latest = self.core.latest();
        if latest.downloads.iter().any(|d| d.active()) {
            return false;
        }
        match latest.state.clone() {
            EngineState::Ready | EngineState::Serving => {
                life.was_ready = true;
                false
            }
            EngineState::Stopped => true,
            EngineState::Attention { .. } => {
                // An engine that never got ready is not kept; one that died later stays visible.
                if !life.was_ready {
                    self.kept.store(false, Ordering::SeqCst);
                    life.owners.clear();
                }
                !self.kept.load(Ordering::SeqCst)
            }
            EngineState::Loading { .. } | EngineState::Stopping => false,
        }
    }

    fn client(&self, id: u64, stream: UnixStream) {
        let Ok(reader) = stream.try_clone() else {
            return;
        };
        let mut lines = Lines::new(reader, MAX_REQUEST_BYTES);
        let _ = lines.set_timeout(Some(HELLO_TIMEOUT));
        let Ok(Some(first)) = lines.next() else {
            return;
        };
        let Ok(first) = serde_json::from_str::<Value>(&first) else {
            return;
        };
        let Some(hello) = first.get("hello") else {
            return;
        };
        let protocol = hello.get("protocol").and_then(Value::as_u64).unwrap_or(0);
        let role = match hello.get("role").and_then(Value::as_str) {
            Some("window") => Role::Window,
            _ => Role::Command,
        };
        let writer = Arc::new(Mutex::new(stream));
        let send = |line: &str| write_line(&mut lock(&writer), line).is_ok();
        let mine = json!({"hello": {
            "protocol": PROTOCOL,
            "version": BUILD,
            "pid": std::process::id(),
            "engine": in_use(&self.core.latest()),
        }});
        if !send(&mine.to_string()) || lines.set_timeout(None).is_err() {
            return;
        }

        let gone = Arc::new(AtomicBool::new(false));
        let mut watcher = None;
        while let Ok(Some(line)) = lines.next() {
            let reply = match Request::parse(&line) {
                None => Reply::Refused("The qix service did not understand that request.".into()),
                // Another version may still ask this service to end.
                Some(request) if protocol != PROTOCOL && request != Request::Quit => {
                    Reply::Refused(format!(
                        "This qix service speaks protocol {PROTOCOL}, not {protocol}: type \
                         `{COMMAND} stop`, then try again."
                    ))
                }
                Some(Request::Watch) => {
                    if watcher.is_none() {
                        watcher = self.watch(Arc::clone(&writer), Arc::clone(&gone));
                    }
                    continue;
                }
                Some(request) => self.answer(id, role, request),
            };
            if !send(&reply.to_line()) {
                break;
            }
        }
        gone.store(true, Ordering::SeqCst);
        self.core.nudge();
        let _ = lock(&writer).shutdown(std::net::Shutdown::Both);
        if let Some(watcher) = watcher {
            let _ = watcher.join();
        }
        self.release(id);
        self.give_up(id);
        if role == Role::Window {
            self.core.send(Intent::PopupVisible(false));
        }
    }

    /// Sends this client each new snapshot; one it is too slow for is replaced by the next.
    fn watch(
        &self,
        writer: Arc<Mutex<UnixStream>>,
        gone: Arc<AtomicBool>,
    ) -> Option<thread::JoinHandle<()>> {
        let feed = self.core.feed();
        thread::Builder::new()
            .name("qix-watch".into())
            .spawn(move || {
                let mut seen = 0;
                while let Some(snapshot) = feed.next_after(&mut seen, &gone) {
                    let line = Reply::Snapshot(Box::new((*snapshot).clone())).to_line();
                    let mut stream = lock(&writer);
                    if write_line(&mut stream, &line).is_err() {
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                        break;
                    }
                }
            })
            .ok()
    }

    fn answer(&self, id: u64, role: Role, request: Request) -> Reply {
        let done = |started, stopping| Reply::Done { started, stopping };
        match request {
            Request::Status => Reply::Status {
                snapshot: Box::new((*self.core.latest()).clone()),
                kept: self.kept.load(Ordering::SeqCst),
                engine_found: self.engine.is_file(),
            },
            Request::Start {
                model,
                keep,
                switch,
            } => self.start(id, model, keep, switch),
            Request::Select(model) => {
                let _life = lock(&self.life);
                self.core.request(Intent::Select(model));
                done(false, false)
            }
            Request::Pull(name) => self.pull(id, role, &name),
            Request::Cancel(name) => self.cancel(id, role, &name),
            Request::Remove { name, yes } => self.remove(&name, yes),
            Request::Stop => {
                let stopping = self.stop();
                done(false, stopping)
            }
            Request::Release => done(false, self.release(id)),
            Request::Key => Reply::Key(self.core.api_key()),
            Request::RequireKey(on) => {
                let _life = lock(&self.life);
                self.core.request(Intent::RequireKey(on));
                let latest = self.core.latest();
                if latest.key_required == on {
                    done(false, false)
                } else {
                    let why = latest.note.clone();
                    Reply::Refused(why.unwrap_or_else(|| "The setting did not change.".into()))
                }
            }
            Request::Popup(visible) => {
                self.core.send(Intent::PopupVisible(visible));
                done(false, false)
            }
            Request::Rescan => {
                self.core.request(Intent::RescanModels);
                done(false, false)
            }
            Request::Quit => {
                let stopping = self.stop();
                self.quit.store(true, Ordering::SeqCst);
                done(false, stopping)
            }
            // The caller handles it: it needs the connection.
            Request::Watch => done(false, false),
        }
    }

    fn start(&self, id: u64, model: Option<PathBuf>, keep: bool, switch: bool) -> Reply {
        let mut life = lock(&self.life);
        let before = self.core.latest();
        let is_running = running(&before.state);
        let other = model.filter(|m| before.selected.as_ref().is_none_or(|s| &s.path != m));
        if let Some(model) = other {
            if is_running && !switch {
                let name = before.selected.as_ref().map(|m| m.name.clone());
                return Reply::Busy(name.unwrap_or_else(|| "A model".into()));
            }
            self.core.request(Intent::Select(model.clone()));
            let chosen = self.core.latest();
            if chosen.selected.as_ref().is_none_or(|s| s.path != model) {
                return Reply::Refused(format!("{} is not a model qix can run.", model.display()));
            }
        }
        if keep {
            self.kept.store(true, Ordering::SeqCst);
        }
        if !is_running {
            life.owners.clear();
            if !self.kept.load(Ordering::SeqCst) {
                life.owners.insert(id);
            }
            life.was_ready = false;
            self.core.request(Intent::Start);
        }
        Reply::Done {
            started: !is_running,
            stopping: false,
        }
    }

    /// Starts a download or joins it. Whether it may start is looked at here, so a command hears
    /// why at once; the window hears it from the download's state.
    fn pull(&self, id: u64, role: Role, name: &str) -> Reply {
        let mut life = lock(&self.life);
        let entry = match self.catalog.offered(name) {
            Ok(entry) => entry,
            Err(why) => return Reply::Refused(why),
        };
        let latest = self.core.latest();
        let joined = latest
            .downloads
            .iter()
            .any(|d| d.name == entry.name && d.active());
        if !joined && let Some(model) = latest.models.iter().find(|m| entry.is(m)) {
            return Reply::Installed(model.path.clone());
        }
        let Some(dir) = &self.download_dir else {
            return Reply::Refused("qix has no folder to download into.".into());
        };
        let plan = match download::plan(&self.catalog.hub, entry, dir) {
            Ok(Some(plan)) => plan,
            Ok(None) => {
                self.core.request(Intent::RescanModels);
                return Reply::Installed(dir.join(entry.folder()));
            }
            Err(why) => {
                if role == Role::Window {
                    self.core.request(Intent::Download(entry.name.clone()));
                }
                return Reply::Refused(why);
            }
        };
        let wanted = life.wanted.entry(entry.name.clone()).or_default();
        if !joined {
            *wanted = Wanted::default();
        }
        match role {
            Role::Window => wanted.window = true,
            Role::Command => {
                wanted.commands.insert(id);
            }
        }
        self.core.request(Intent::Download(entry.name.clone()));
        Reply::Pulling {
            folder: plan.folder,
            bytes: plan.bytes,
            present: plan.present,
            free: plan.free,
            fit: machine::gpu_memory_limit().map(|limit| entry.fit(limit)),
            joined,
        }
    }

    /// `stopping` when this ended the download.
    fn cancel(&self, id: u64, role: Role, name: &str) -> Reply {
        let mut life = lock(&self.life);
        let name = self
            .catalog
            .find(name)
            .map_or_else(|| name.to_string(), |e| e.name.clone());
        let others = life.wanted.get_mut(&name).is_some_and(|wanted| {
            // The window's Cancel ends the download, whoever else asked.
            if role == Role::Command {
                wanted.commands.remove(&id);
                return wanted.window || !wanted.commands.is_empty();
            }
            false
        });
        let active = self
            .core
            .latest()
            .downloads
            .iter()
            .any(|d| d.name == name && d.active());
        let stopping = active && !others;
        if !others {
            life.wanted.remove(&name);
        }
        if stopping {
            self.core.request(Intent::CancelDownload(name));
        }
        Reply::Done {
            started: false,
            stopping,
        }
    }

    /// A command that left gives up what it was downloading.
    fn give_up(&self, id: u64) {
        let names: Vec<String> = lock(&self.life)
            .wanted
            .iter()
            .filter(|(_, wanted)| wanted.commands.contains(&id))
            .map(|(name, _)| name.clone())
            .collect();
        for name in names {
            self.cancel(id, Role::Command, &name);
        }
    }

    /// Deletes what qix downloaded for a model, and nothing else.
    fn remove(&self, name: &str, yes: bool) -> Reply {
        // Held, so no start can pick the model while it goes.
        let _life = lock(&self.life);
        let latest = self.core.latest();
        let installed = latest.models.iter().find(|m| {
            m.name.eq_ignore_ascii_case(name) || self.catalog.find(name).is_some_and(|e| e.is(m))
        });
        let not_ours = |path: &Path| {
            Reply::Refused(format!(
                "qix did not download {name}, so it does not delete it; it is at {}.",
                path.display()
            ))
        };
        let Some(entry) = self.catalog.find(name) else {
            return match installed {
                Some(model) => not_ours(&model.path),
                None => Reply::Refused(match self.catalog.offered(name) {
                    Err(why) => why,
                    Ok(_) => format!("{name} is not on this Mac."),
                }),
            };
        };
        if latest
            .downloads
            .iter()
            .any(|d| d.name == entry.name && d.active())
        {
            return Reply::Refused(format!(
                "{} is downloading: cancel it first (Ctrl-C on its `{COMMAND} pull`, or Cancel in \
                 the window).",
                entry.name
            ));
        }
        let removals = match &self.download_dir {
            Some(dir) => download::removable(entry, dir),
            None => Ok(Vec::new()),
        };
        let removals = match removals {
            Ok(removals) => removals,
            Err(why) => return Reply::Refused(why),
        };
        let folders: Vec<PathBuf> = removals.iter().map(|r| r.folder.clone()).collect();
        if folders.is_empty() {
            return match installed {
                Some(model) => not_ours(&model.path),
                None => Reply::Refused(format!("{} is not on this Mac.", entry.name)),
            };
        }
        let real = |path: &Path| fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let in_use = !matches!(
            latest.state,
            EngineState::Stopped | EngineState::Attention { .. }
        ) && latest.selected.as_ref().is_some_and(|selected| {
            let selected = real(&selected.path);
            folders.iter().any(|f| selected.starts_with(real(f)))
        });
        if in_use {
            return Reply::Refused(format!(
                "{} is running: type `{COMMAND} stop` first.",
                entry.name
            ));
        }
        let bytes = removals
            .iter()
            .flat_map(|r| &r.files)
            .map(|(_, bytes)| bytes)
            .sum();
        if !yes {
            return Reply::Removable { folders, bytes };
        }
        let stay = download::delete(&removals);
        self.core.request(Intent::RescanModels);
        match stay {
            Ok(stay) if stay.is_empty() => Reply::Done {
                started: false,
                stopping: false,
            },
            Ok(stay) => Reply::Refused(format!(
                "qix deleted what it downloaded of {} ({}), but {}.",
                entry.name,
                text::size(bytes),
                stay.iter()
                    .map(|(folder, names)| left_behind(folder, names))
                    .collect::<Vec<_>>()
                    .join(" and ")
            )),
            Err(why) => Reply::Refused(why),
        }
    }

    /// True when there was an engine to stop.
    fn stop(&self) -> bool {
        let mut life = lock(&self.life);
        self.kept.store(false, Ordering::SeqCst);
        life.owners.clear();
        let had = self.core.latest().state != EngineState::Stopped;
        self.core.request(Intent::Stop);
        had
    }

    /// A client gives up its start, or leaves. True when that stopped the engine.
    fn release(&self, id: u64) -> bool {
        let mut life = lock(&self.life);
        let owned = life.owners.remove(&id);
        let unwanted = life.owners.is_empty() && !self.kept.load(Ordering::SeqCst);
        if !(owned && unwanted && running(&self.core.latest().state)) {
            return false;
        }
        self.core.request(Intent::Stop);
        true
    }
}
