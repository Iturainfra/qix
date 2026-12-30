//! The service's clients: a connection for the `qix` command, and [`Client`] for the window.

use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io;
use std::net::Shutdown;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::control::Shared;
use crate::key::ApiKey;
use crate::protocol::{BUILD, Lines, MAX_REPLY_BYTES, PROTOCOL, Reply, Request, Role, write_line};
use crate::service::{in_use, prepare_run_dir, run_dir, socket_path};
use crate::state::{EngineState, Intent, Snapshot};
use crate::sys;
use crate::text::COMMAND;

/// How long a service may take to start.
const START: Duration = Duration::from_secs(10);
/// A spawn that found another service starting is tried again after this.
const RESPAWN: Duration = Duration::from_millis(500);
const HELLO_TIMEOUT: Duration = Duration::from_secs(5);
const SERVICE_GONE: &str = "The qix service stopped.";
/// Orders from the window that wait for the connection thread.
const ORDERS: usize = 64;

/// How to start the service when none runs.
#[derive(Clone, Debug)]
pub struct Launch {
    pub run_dir: PathBuf,
    /// The full path of the program.
    pub program: PathBuf,
    pub args: Vec<OsString>,
    pub envs: Vec<(OsString, OsString)>,
}

impl Launch {
    /// `<program> daemon`, with the state folder from the environment.
    pub fn new(program: PathBuf) -> Result<Launch, String> {
        Ok(Launch {
            run_dir: run_dir()?,
            program,
            args: vec!["daemon".into()],
            envs: Vec::new(),
        })
    }

    /// Starts the service in a session of its own, so a terminal's Ctrl-C does not reach it.
    fn spawn(&self) -> Result<(), String> {
        prepare_run_dir(&self.run_dir)?;
        if !self.program.is_absolute() {
            return Err("the service's program is not a full path.".into());
        }
        let path = self.run_dir.join("service.log");
        let small = std::fs::metadata(&path).is_ok_and(|m| m.len() < 64 * 1024);
        let log = OpenOptions::new()
            .create(true)
            .write(true)
            .append(small)
            .truncate(!small)
            .mode(0o600)
            .open(&path)
            .map_err(|e| format!("cannot open {}: {e}.", path.display()))?;
        let mut command = Command::new(&self.program);
        command
            .args(&self.args)
            .envs(absolute_settings())
            .env("QIX_RUN_DIR", &self.run_dir)
            .envs(self.envs.iter().map(|(k, v)| (k, v)))
            // A shell that ran `eval "$(qix env)"` holds the key; the service must not inherit it.
            .env_remove("OPENAI_API_KEY")
            .env_remove("QIX_API_KEY")
            .current_dir("/")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log);
        // SAFETY: setsid is async-signal-safe and touches no memory of this process.
        unsafe {
            command.pre_exec(|| {
                libc::setsid();
                Ok(())
            })
        };
        let mut child =
            sys::spawn(&mut command).map_err(|e| format!("cannot start the qix service: {e}."))?;
        // Reaped when it ends, so a long-lived window keeps no dead process.
        let _ = thread::Builder::new()
            .name("qix-reaper".into())
            .spawn(move || child.wait());
        Ok(())
    }
}

/// The settings that name files, made absolute: the service runs in `/`.
fn absolute_settings() -> Vec<(&'static str, OsString)> {
    let mut settings = Vec::new();
    if let Some(engine) = std::env::var_os("QIX_ENGINE").filter(|v| !v.is_empty())
        && let Ok(path) = std::path::absolute(engine)
    {
        settings.push(("QIX_ENGINE", path.into_os_string()));
    }
    if let Some(list) = std::env::var_os("QIX_MODEL_DIRS").filter(|v| !v.is_empty())
        && let Ok(joined) = std::env::join_paths(
            std::env::split_paths(&list).filter_map(|p| std::path::absolute(p).ok()),
        )
    {
        settings.push(("QIX_MODEL_DIRS", joined));
    }
    settings
}

pub enum ConnectError {
    /// A service of another build is in use; the connection can still ask it to quit.
    Version(Box<Session>),
    /// Something listens and does not answer.
    Silent(String),
    Other(String),
}

impl ConnectError {
    pub fn sentence(&self) -> String {
        match self {
            ConnectError::Version(_) => format!(
                "The running qix service is from another build of qix and is in use: type \
                 `{COMMAND} stop`, then try again."
            ),
            ConnectError::Silent(why) | ConnectError::Other(why) => why.clone(),
        }
    }
}

fn timed_out(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
    )
}

/// One connection to the service.
pub struct Session {
    lines: Lines,
    stream: UnixStream,
    pid: u32,
}

impl Session {
    /// The running service, or `None` when there is none. A service of another build that nothing
    /// uses is told to quit, and counts as none.
    pub fn attach(run_dir: &Path, role: Role) -> Result<Option<Session>, ConnectError> {
        let other = |why: String| ConnectError::Other(why);
        let socket = socket_path(run_dir);
        let stream = match UnixStream::connect(&socket) {
            Ok(stream) => stream,
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
                ) =>
            {
                return Ok(None);
            }
            Err(e) => return Err(other(format!("cannot reach the qix service: {e}."))),
        };
        if sys::peer_user(&stream).ok() != Some(sys::user_id()) {
            return Err(other(
                "the qix service's socket belongs to another user.".into(),
            ));
        }
        let Ok(mut writer) = stream.try_clone() else {
            return Ok(None);
        };
        let _ = writer.set_write_timeout(Some(HELLO_TIMEOUT));
        let role = match role {
            Role::Window => "window",
            Role::Command => "command",
        };
        let hello = json!({"hello": {"protocol": PROTOCOL, "version": BUILD, "role": role}});
        let silent = || {
            ConnectError::Silent(format!(
                "The qix service is not answering; see {}.",
                run_dir.join("service.log").display()
            ))
        };
        // A service on its way out closes without answering.
        if let Err(e) = write_line(&mut writer, &hello.to_string()) {
            return if timed_out(&e) {
                Err(silent())
            } else {
                Ok(None)
            };
        }
        let mut lines = Lines::new(stream, MAX_REPLY_BYTES);
        let _ = lines.set_timeout(Some(HELLO_TIMEOUT));
        let answer = match lines.next() {
            Ok(Some(answer)) => answer,
            Err(e) if timed_out(&e) => return Err(silent()),
            Ok(None) | Err(_) => return Ok(None),
        };
        let answer: Value = serde_json::from_str(&answer).unwrap_or(Value::Null);
        if let Some(why) = answer.get("error").and_then(Value::as_str) {
            return Err(other(why.to_string()));
        }
        // An answer of another shape is another build too.
        let theirs = answer.get("hello").unwrap_or(&Value::Null);
        let number = |name: &str| theirs.get(name).and_then(Value::as_u64).unwrap_or(0);
        let mut session = Session {
            lines,
            stream: writer,
            pid: u32::try_from(number("pid")).unwrap_or(0),
        };
        let protocol = number("protocol");
        let version = theirs.get("version").and_then(Value::as_str);
        if protocol == PROTOCOL && version == Some(BUILD) {
            return Ok(Some(session));
        }
        // Only a service of this protocol can be asked; an unsure answer counts as in use.
        let used = theirs.get("engine").and_then(Value::as_bool);
        let used = used.unwrap_or_else(|| {
            protocol != PROTOCOL
                || match session.ask(&Request::Status) {
                    Some(Reply::Status { snapshot, .. }) => in_use(&snapshot),
                    _ => true,
                }
        });
        if used {
            return Err(ConnectError::Version(Box::new(session)));
        }
        session.ask(&Request::Quit);
        let until = Instant::now() + START;
        while UnixStream::connect(&socket).is_ok() {
            if Instant::now() > until {
                return Err(silent());
            }
            thread::sleep(Duration::from_millis(20));
        }
        Ok(None)
    }

    /// The answer to `request` from a service that may not give one.
    fn ask(&mut self, request: &Request) -> Option<Reply> {
        self.send(request).ok()?;
        let until = Instant::now() + HELLO_TIMEOUT;
        while Instant::now() < until {
            match self.read(Some(Duration::from_millis(200))).ok()? {
                Some(Reply::Snapshot(_)) | None => {}
                reply => return reply,
            }
        }
        None
    }

    /// The running service, started first when there is none.
    pub fn open(launch: &Launch, role: Role) -> Result<Session, ConnectError> {
        let until = Instant::now() + START;
        let mut spawned: Option<Instant> = None;
        loop {
            match Session::attach(&launch.run_dir, role) {
                Ok(Some(session)) => return Ok(session),
                Ok(None) => {}
                // A service that is still starting has not begun to answer.
                Err(ConnectError::Silent(_)) if Instant::now() <= until => continue,
                Err(e) => return Err(e),
            }
            if Instant::now() > until {
                return Err(ConnectError::Other(format!(
                    "The qix service did not start; see {}.",
                    launch.run_dir.join("service.log").display()
                )));
            }
            if spawned.is_none_or(|t| t.elapsed() > RESPAWN) {
                launch.spawn().map_err(ConnectError::Other)?;
                spawned = Some(Instant::now());
            }
            thread::sleep(Duration::from_millis(20));
        }
    }

    /// The service's process.
    pub fn service_pid(&self) -> u32 {
        self.pid
    }

    pub fn send(&mut self, request: &Request) -> Result<(), String> {
        write_line(&mut self.stream, &request.to_line()).map_err(|_| SERVICE_GONE.to_string())
    }

    /// The next message; `None` when none came within `wait`. An error means the service is gone.
    pub fn read(&mut self, wait: Option<Duration>) -> Result<Option<Reply>, String> {
        let _ = self.lines.set_timeout(wait);
        match self.lines.next() {
            Ok(Some(line)) => Reply::parse(&line)
                .map(Some)
                .ok_or_else(|| "The qix service sent something unreadable.".to_string()),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                Ok(None)
            }
            Ok(None) | Err(_) => Err(SERVICE_GONE.to_string()),
        }
    }

    /// Sends a request and waits for its answer, passing over snapshots.
    pub fn call(&mut self, request: &Request) -> Result<Reply, String> {
        self.send(request)?;
        loop {
            match self.read(None)? {
                Some(Reply::Snapshot(_)) | None => {}
                Some(reply) => return Ok(reply),
            }
        }
    }
}

enum Order {
    Intent(Intent),
    Key,
}

#[derive(Default)]
struct KeySlot {
    answer: Mutex<Option<Option<ApiKey>>>,
    answered: Condvar,
}

impl KeySlot {
    fn give(&self, key: Option<ApiKey>) {
        *self.answer.lock().unwrap_or_else(PoisonError::into_inner) = Some(key);
        self.answered.notify_all();
    }
}

/// What the connection threads share with the window.
struct Ends {
    shared: Arc<Shared>,
    key: KeySlot,
    closing: AtomicBool,
}

impl Ends {
    /// The window without its service: what it knows of models stays, the engine's values go.
    fn lost(&self, reason: String) {
        let latest = self.shared.latest();
        self.shared.publish(Snapshot {
            state: EngineState::Attention { reason },
            models: latest.models.clone(),
            selected: latest.selected.clone(),
            key_required: latest.key_required,
            ..Snapshot::default()
        });
    }
}

struct Link {
    stream: UnixStream,
    reader: JoinHandle<()>,
}

/// The window's end of the service. Dropping it leaves the service, which then stops an engine
/// this window started, unless `qix start` asked for it too.
pub struct Client {
    orders: SyncSender<Order>,
    ends: Arc<Ends>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Client {
    /// Attaches to the service, or starts one, and holds the present state when it returns. A
    /// failure is a snapshot that says why; [`Intent::Start`] tries again.
    pub fn connect(launch: Result<Launch, String>) -> Client {
        let ends = Arc::new(Ends {
            shared: Arc::default(),
            key: KeySlot::default(),
            closing: AtomicBool::new(false),
        });
        let (orders, inbox) = sync_channel(ORDERS);
        let link = match &launch {
            Ok(launch) => match open_link(launch, &ends) {
                Ok(link) => Some(link),
                Err(why) => {
                    ends.lost(why);
                    None
                }
            },
            Err(why) => {
                ends.lost(why.clone());
                None
            }
        };
        let theirs = Arc::clone(&ends);
        let thread = thread::Builder::new()
            .name("qix-connection".into())
            .spawn(move || {
                carry(launch, link, &inbox, &theirs);
                theirs.shared.end();
            })
            .ok();
        if thread.is_none() {
            ends.shared.end();
        }
        Client {
            orders,
            ends,
            thread: Mutex::new(thread),
        }
    }

    pub fn latest(&self) -> Arc<Snapshot> {
        self.ends.shared.latest()
    }

    /// Blocks until a snapshot newer than the last one this call returned; `None` once shut down.
    pub fn next(&self) -> Option<Arc<Snapshot>> {
        self.ends.shared.next()
    }

    /// Never blocks.
    pub fn send(&self, intent: Intent) {
        let _ = self.orders.try_send(Order::Intent(intent));
    }

    /// The engine's key, asked of the service now. Waits at most a second.
    pub fn api_key(&self) -> Option<ApiKey> {
        let slot = &self.ends.key;
        *slot.answer.lock().unwrap_or_else(PoisonError::into_inner) = None;
        self.orders.try_send(Order::Key).ok()?;
        let guard = slot.answer.lock().unwrap_or_else(PoisonError::into_inner);
        let (answer, _) = slot
            .answered
            .wait_timeout_while(guard, Duration::from_secs(1), |a| a.is_none())
            .unwrap_or_else(PoisonError::into_inner);
        answer.clone().flatten()
    }

    /// Leaves the service. The service drains an engine nothing else wants.
    pub fn shutdown(&self) {
        self.ends.closing.store(true, Ordering::SeqCst);
        if self.ends.shared.wait_ended(START + HELLO_TIMEOUT) {
            let thread = self
                .thread
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some(thread) = thread {
                let _ = thread.join();
            }
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Connects, asks for snapshots and publishes the first before it returns.
fn open_link(launch: &Launch, ends: &Arc<Ends>) -> Result<Link, String> {
    let mut session = Session::open(launch, Role::Window).map_err(|e| e.sentence())?;
    session.send(&Request::Watch)?;
    if let Some(Reply::Snapshot(first)) = session.read(Some(HELLO_TIMEOUT))? {
        ends.shared.publish(*first);
    }
    let stream = session
        .stream
        .try_clone()
        .map_err(|e| format!("cannot use the connection: {e}."))?;
    let theirs = Arc::clone(ends);
    let reader = thread::Builder::new()
        .name("qix-snapshots".into())
        .spawn(move || {
            loop {
                match session.read(None) {
                    Ok(Some(Reply::Snapshot(snapshot))) => theirs.shared.publish(*snapshot),
                    Ok(Some(Reply::Key(key))) => theirs.key.give(key),
                    Ok(_) => {}
                    Err(why) => {
                        theirs.key.give(None);
                        if !theirs.closing.load(Ordering::SeqCst) {
                            theirs.lost(format!("{why} Turn the engine on to start it again."));
                        }
                        break;
                    }
                }
            }
        })
        .map_err(|e| format!("cannot start the connection thread: {e}."))?;
    Ok(Link { stream, reader })
}

/// Sends the window's orders until the window leaves.
fn carry(
    launch: Result<Launch, String>,
    mut link: Option<Link>,
    inbox: &Receiver<Order>,
    ends: &Arc<Ends>,
) {
    while !ends.closing.load(Ordering::SeqCst) {
        let order = match inbox.recv_timeout(Duration::from_millis(100)) {
            Ok(order) => order,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        let alive = link.as_ref().is_some_and(|l| !l.reader.is_finished());
        let requests = match order {
            Order::Key if alive => vec![Request::Key],
            Order::Key => {
                ends.key.give(None);
                continue;
            }
            Order::Intent(intent) => {
                let again = matches!(
                    intent,
                    Intent::Start | Intent::Select(_) | Intent::Download(_) | Intent::RequireKey(_)
                );
                let mut requests = Vec::new();
                if !alive {
                    // Only what the user asked for brings a service back.
                    let (true, Ok(launch)) = (again, &launch) else {
                        continue;
                    };
                    let chosen = ends.shared.latest().selected.clone();
                    match open_link(launch, ends) {
                        Ok(new) => link = Some(new),
                        Err(why) => {
                            ends.lost(why);
                            continue;
                        }
                    }
                    // The model the window showed, not the new service's first.
                    if let (Intent::Start, Some(model)) = (&intent, chosen) {
                        requests.push(Request::Select(model.path));
                    }
                }
                requests.push(match intent {
                    Intent::Start => Request::Start {
                        model: None,
                        keep: false,
                        switch: false,
                    },
                    Intent::Stop => Request::Stop,
                    Intent::Select(path) => Request::Select(path),
                    Intent::PopupVisible(visible) => Request::Popup(visible),
                    Intent::RescanModels => Request::Rescan,
                    Intent::Download(name) => Request::Pull(name),
                    Intent::CancelDownload(name) => Request::Cancel(name),
                    Intent::RequireKey(on) => Request::RequireKey(on),
                });
                requests
            }
        };
        if let Some(open) = &mut link {
            for request in requests {
                // A failed write shows up in the reader, which says the service is gone.
                let _ = write_line(&mut open.stream, &request.to_line());
            }
        }
    }
    if let Some(link) = link {
        let _ = link.stream.shutdown(Shutdown::Both);
        let _ = link.reader.join();
    }
}
