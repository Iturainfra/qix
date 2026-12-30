//! The core against a fake engine that speaks qix-engine's stdin, stdout, HTTP and exit protocol.
//! The key store is in memory: no test touches the Keychain.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use qix_core::service::{self, ServiceConfig};
use qix_core::{
    ApiKey, Catalog, Client, ConnectError, Core, CoreConfig, DownloadState, EngineState, Entry,
    Hub, Intent, KeyStore, Launch, Memory, ModelFile, Reply, Request, Role, Session, Snapshot,
    installed_models, snapshot_json, text,
};
use sha2::{Digest, Sha256};

struct MemoryKeys(ApiKey);

impl KeyStore for MemoryKeys {
    fn load_or_create(&self) -> Result<ApiKey, String> {
        Ok(self.0.clone())
    }

    fn replace(&self) -> Result<ApiKey, String> {
        ApiKey::generate()
    }
}

/// A scratch folder with one model in it, removed at the end.
struct Scratch {
    root: PathBuf,
    model: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Scratch {
        let root = std::env::temp_dir().join(format!("qix-core-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model = root.join("Fake-4bit");
        fake_model(&model);
        Scratch { root, model }
    }

    fn engine() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fake_engine.py")
    }

    /// Starts this test binary again as the service: it runs the test `name`, which serves when
    /// `QIX_TEST_SERVICE` is set.
    fn launch(&self, name: &str) -> Launch {
        let env = |k: &str, v: PathBuf| (k.into(), v.into_os_string());
        Launch {
            run_dir: self.root.join("run"),
            program: std::env::current_exe().unwrap(),
            args: ["--exact", name, "--nocapture"].map(Into::into).to_vec(),
            envs: vec![
                env("QIX_TEST_SERVICE", "1".into()),
                env("QIX_ENGINE", Scratch::engine()),
                env("QIX_MODEL_DIRS", self.root.clone()),
            ],
        }
    }

    fn core(&self, key: &ApiKey) -> Core {
        let config = CoreConfig {
            engine: Scratch::engine(),
            model_dirs: vec![self.root.clone(), self.root.join("missing")],
            port: 0,
            port_file: None,
            key_setting: None,
            log: None,
            catalog: Catalog::compiled().clone(),
            download_dir: None,
        };
        let core = Core::start(config, Box::new(MemoryKeys(key.clone())));
        core.request(Intent::RequireKey(true));
        core
    }

    fn record(&self, name: &str) -> String {
        fs::read_to_string(self.model.join(name)).unwrap_or_default()
    }

    fn pids(&self) -> Vec<i32> {
        self.record("pids")
            .lines()
            .map(|l| l.parse().unwrap())
            .collect()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // A test that failed must not leave its service behind.
        if let Ok(Some(mut session)) = Session::attach(&self.root.join("run"), Role::Command) {
            let _ = session.call(&Request::Quit);
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn wait_for(core: &Core, what: &str, ready: impl Fn(&Snapshot) -> bool) -> Snapshot {
    let until = Instant::now() + Duration::from_secs(20);
    loop {
        let snapshot = core.latest();
        if ready(&snapshot) {
            return (*snapshot).clone();
        }
        assert!(Instant::now() < until, "no {what}; last: {snapshot:?}");
        thread::sleep(Duration::from_millis(10));
    }
}

fn alive(pid: i32) -> bool {
    // SAFETY: signal 0 only asks whether the process exists.
    unsafe { libc::kill(pid, 0) == 0 }
}

#[test]
fn start_serve_and_stop_with_the_key_on_stdin_only() {
    let scratch = Scratch::new("serve");
    let key = ApiKey::generate().unwrap();
    assert_eq!(format!("{key:?}"), "ApiKey(hidden)");
    let core = scratch.core(&key);

    let first = core.next().unwrap();
    assert_eq!(first.state, EngineState::Stopped);
    let model = first.selected.clone().unwrap();
    assert_eq!((model.name.as_str(), model.bits), ("Fake", Some(4)));
    assert_eq!(first.models, vec![model]);
    assert!(core.api_key().is_none());

    core.send(Intent::PopupVisible(true));
    core.send(Intent::Start);
    wait_for(&core, "loading", |s| {
        s.state
            == EngineState::Loading {
                progress: Some(0.4),
            }
    });
    let ready = wait_for(&core, "ready", |s| {
        s.state == EngineState::Ready && s.memory.is_some()
    });
    assert!(ready.api_address.unwrap().starts_with("http://127.0.0.1:"));
    assert_eq!(
        ready.memory,
        Some(Memory {
            model_bytes: 1000,
            cache_bytes: 200,
            budget_bytes: 5000
        })
    );
    assert_eq!(ready.first_token, None);

    fs::write(scratch.model.join("serve"), "").unwrap();
    // The fake makes 100 tokens a second; the first interval holds the idle part too.
    let serving = wait_for(&core, "serving", |s| {
        s.state == EngineState::Serving && s.generation_tps.is_some_and(|v| v > 80.0)
    });
    let speed = serving.generation_tps.unwrap();
    assert!(speed < 130.0, "speed {speed}");
    assert_eq!((serving.active, serving.queued), (Some(2), Some(1)));
    assert_eq!(serving.first_token, Some(Duration::from_millis(250)));
    assert!(serving.history.iter().any(Option::is_some));
    assert_eq!(serving.stale_for, None);
    assert_eq!(core.api_key(), Some(key.clone()));

    assert_eq!(scratch.record("stdin_key").trim(), key.expose());
    let argv = scratch.record("argv");
    assert!(argv.contains("--api-key-stdin") && argv.contains("--exit-with-parent"));
    assert!(!argv.contains(key.expose()));
    assert!(!scratch.record("env").contains(key.expose()));

    core.send(Intent::Stop);
    let stopped = wait_for(&core, "stopped", |s| s.state == EngineState::Stopped);
    assert_eq!((stopped.api_address, stopped.generation_tps), (None, None));
    let pids = scratch.pids();
    assert_eq!(pids.len(), 1);
    assert!(!alive(pids[0]));
    // SIGTERM reached it and it left by itself.
    assert_eq!(scratch.record("drained").trim(), pids[0].to_string());

    core.shutdown();
    while core.next().is_some() {}

    // More models than a reply can hold: some are left out, and the user is told.
    let many = scratch.root.join("many");
    let long = "m".repeat(240);
    for i in 0..700 {
        fake_model(&many.join(&long).join(format!("{i:03}{}", "n".repeat(237))));
    }
    let config = CoreConfig {
        engine: Scratch::engine(),
        model_dirs: vec![many.clone()],
        port: 0,
        port_file: None,
        key_setting: None,
        log: None,
        catalog: Catalog::compiled().clone(),
        download_dir: None,
    };
    let core = Core::start(config, Box::new(MemoryKeys(key)));
    let listed = core.next().unwrap();
    assert!(listed.models.len() > 100 && listed.models.len() < 700);
    let note = listed.note.clone().unwrap();
    let dropped = format!("{} more models", 700 - listed.models.len());
    assert!(
        note.starts_with(&dropped) && note.contains("left out"),
        "{note}"
    );
    assert!(snapshot_json(&listed).to_string().len() < 1 << 20);
    // One that was left out is kept once it is chosen by its folder.
    let last = many.join(&long).join(format!("699{}", "n".repeat(237)));
    core.request(Intent::Select(last.clone()));
    let chosen = core.latest();
    assert_eq!(chosen.selected.as_ref().map(|m| &m.path), Some(&last));
    assert!(snapshot_json(&chosen).to_string().len() < 1 << 20);
    core.shutdown();
}

#[test]
fn restarts_once_then_asks_and_leaves_no_child() {
    let scratch = Scratch::new("death");
    let core = scratch.core(&ApiKey::generate().unwrap());
    core.send(Intent::Start);
    wait_for(&core, "ready", |s| s.state == EngineState::Ready);

    let first = scratch.pids()[0];
    // SAFETY: the pid of the fake engine this test started.
    unsafe { libc::kill(first, libc::SIGKILL) };
    wait_for(&core, "a second engine, ready", |s| {
        scratch.pids().len() == 2 && s.state == EngineState::Ready
    });

    let second = scratch.pids()[1];
    // SAFETY: as above.
    unsafe { libc::kill(second, libc::SIGKILL) };
    let attention = wait_for(&core, "attention", |s| {
        matches!(s.state, EngineState::Attention { .. })
    });
    let EngineState::Attention { reason } = attention.state else {
        unreachable!();
    };
    assert!(reason.contains("twice within a minute"), "{reason}");
    thread::sleep(Duration::from_millis(500));
    assert_eq!(scratch.pids().len(), 2);
    assert!(!alive(first) && !alive(second));

    // The user may try again; shutting down ends that engine too.
    core.send(Intent::Start);
    wait_for(&core, "ready again", |s| {
        scratch.pids().len() == 3 && s.state == EngineState::Ready
    });
    let third = scratch.pids()[2];
    core.shutdown();
    assert!(!alive(third));
    assert_eq!(core.latest().state, EngineState::Stopped);
}

fn fake_model(folder: &Path) {
    fs::create_dir_all(folder).unwrap();
    fs::write(
        folder.join("config.json"),
        r#"{"model_type":"qwen3","quantization":{"bits":4,"group_size":64}}"#,
    )
    .unwrap();
    fs::write(folder.join("tokenizer.json"), "{}").unwrap();
    fs::write(folder.join("model.safetensors"), "").unwrap();
}

/// True in the process a test started to be its service, after it served.
fn served_as_the_service() -> bool {
    if std::env::var_os("QIX_TEST_SERVICE").is_none() {
        return false;
    }
    let keys = MemoryKeys(ApiKey::generate().unwrap());
    let mut config = ServiceConfig::from_env().unwrap();
    // Set by a test that downloads: the service then knows that test's hub and nothing else.
    if let Ok(hosts) = std::env::var("QIX_TEST_HUB") {
        let (hub, cdn) = hosts.split_once(' ').unwrap();
        config.core.catalog = test_catalog(hub, cdn);
    }
    service::serve(config, Box::new(keys)).unwrap();
    true
}

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let limit = Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(Instant::now() < limit, "no {what}");
        thread::sleep(Duration::from_millis(10));
    }
}

fn status(session: &mut Session) -> (Snapshot, bool) {
    match session.call(&Request::Status).unwrap() {
        Reply::Status { snapshot, kept, .. } => (*snapshot, kept),
        other => panic!("{other:?}"),
    }
}

fn wait_status(session: &mut Session, state: EngineState) -> Snapshot {
    let limit = Instant::now() + Duration::from_secs(20);
    loop {
        let (snapshot, _) = status(session);
        if snapshot.state == state {
            return snapshot;
        }
        assert!(Instant::now() < limit, "no {state:?}; last: {snapshot:?}");
        thread::sleep(Duration::from_millis(20));
    }
}

fn wait_window(window: &Client, what: &str, ready: impl Fn(&Snapshot) -> bool) -> Snapshot {
    until(what, || ready(&window.latest()));
    (*window.latest()).clone()
}

fn start(session: &mut Session, model: Option<PathBuf>, keep: bool) -> Reply {
    let request = Request::Start {
        model,
        keep,
        switch: false,
    };
    session.call(&request).unwrap()
}

fn key_of(session: &mut Session) -> ApiKey {
    match session.call(&Request::Key).unwrap() {
        Reply::Key(Some(key)) => key,
        other => panic!("{other:?}"),
    }
}

#[test]
fn two_clients_share_one_service_and_one_engine() {
    if served_as_the_service() {
        return;
    }
    let scratch = Scratch::new("share");
    fake_model(&scratch.root.join("Other-4bit"));
    let launch = scratch.launch("two_clients_share_one_service_and_one_engine");

    // Both find no service and start one at the same moment.
    let open = || Session::open(&launch, Role::Command).map_err(|e| e.sentence());
    let (first, second) = thread::scope(|s| {
        let other = s.spawn(open);
        (open(), other.join().unwrap())
    });
    let (mut first, mut second) = (first.unwrap(), second.unwrap());
    assert_eq!(first.service_pid(), second.service_pid());

    let done = |started| Reply::Done {
        started,
        stopping: false,
    };
    assert_eq!(start(&mut first, None, false), done(true));
    assert_eq!(start(&mut second, None, false), done(false));
    let a = wait_status(&mut first, EngineState::Ready);
    let b = wait_status(&mut second, EngineState::Ready);
    assert_eq!((&a.selected, &a.api_address), (&b.selected, &b.api_address));
    // Out of the box no key is asked for, none is made, and the engine answers without one.
    let key = |session: &mut Session| session.call(&Request::Key).unwrap();
    assert!(!a.key_required && a.memory.is_some());
    assert_eq!(key(&mut first), Reply::Key(None));
    assert_eq!(scratch.record("stdin_key"), "");
    assert!(!scratch.record("argv").contains("--api-key-stdin"));
    // Turning it on restarts the engine with a key, for both clients; off again takes it away.
    assert_eq!(
        second.call(&Request::RequireKey(true)).unwrap(),
        done(false)
    );
    until("the engine with a key", || {
        let (now, _) = status(&mut first);
        now.key_required && now.state == EngineState::Ready && scratch.pids().len() == 2
    });
    assert_eq!(key_of(&mut first), key_of(&mut second));
    assert!(service::key_required(&launch.run_dir));
    first.call(&Request::RequireKey(false)).unwrap();
    until("the engine without a key", || {
        let (now, _) = status(&mut second);
        !now.key_required && now.state == EngineState::Ready && scratch.pids().len() == 3
    });
    assert_eq!(key(&mut second), Reply::Key(None));
    assert!(!service::key_required(&launch.run_dir));
    let other = Some(scratch.root.join("Other-4bit"));
    let busy = start(&mut second, other, false);
    assert!(matches!(busy, Reply::Busy(ref name) if name == "Fake"));
    assert_eq!(scratch.pids().len(), 3);
    let engine = scratch.pids()[2];

    // Only the client that started the engine takes it along when it leaves.
    drop(second);
    thread::sleep(Duration::from_millis(400));
    assert!(alive(engine));
    drop(first);
    until("the engine to stop", || !alive(engine));
    let socket = launch.run_dir.join("service.sock");
    until("the service to end", || !socket.exists());
    assert_eq!(scratch.pids().len(), 3);

    // A service of another build that nothing uses is told to quit, and counts as none.
    for (name, hello) in [
        ("same-protocol", r#"{"hello":{"protocol":3,"pid":1}}"#),
        (
            "other",
            r#"{"hello":{"protocol":9,"version":"9","pid":1,"engine":false}}"#,
        ),
    ] {
        let run = scratch.root.join(name);
        let asked = old_service(&run, hello, "stopped");
        assert!(
            matches!(Session::attach(&run, Role::Command), Ok(None)),
            "{name}"
        );
        assert!(asked.lock().unwrap().iter().any(|l| l.contains("quit")));
        assert!(!run.join("service.sock").exists());
    }
    // One in use stays, and the sentence says how to end it. An answer of an unknown shape too.
    for (name, hello, state) in [
        ("busy", r#"{"hello":{"protocol":3,"pid":1}}"#, "ready"),
        ("strange", r#"{"welcome":true}"#, "stopped"),
    ] {
        let run = scratch.root.join(name);
        let asked = old_service(&run, hello, state);
        let Err(error) = Session::attach(&run, Role::Command) else {
            panic!("{name}: attached");
        };
        let sentence = error.sentence();
        assert!(sentence.contains("`qix-cli stop`"), "{sentence}");
        let ConnectError::Version(mut session) = error else {
            panic!("{sentence}");
        };
        assert!(!asked.lock().unwrap().iter().any(|l| l.contains("quit")));
        session.call(&Request::Quit).unwrap();
    }
    // One that says nothing is not answering, which is not the same as none.
    let run = scratch.root.join("silent");
    old_service(&run, "", "stopped");
    let answer = Session::attach(&run, Role::Command);
    assert!(matches!(&answer, Err(ConnectError::Silent(why)) if why.contains("not answering")));
}

/// A stand-in for the service of another build: it answers the hello with `hello`, or not at all
/// when that is empty, reports `state` and records what it is asked.
fn old_service(run: &Path, hello: &'static str, state: &'static str) -> Arc<Mutex<Vec<String>>> {
    fs::create_dir_all(run).unwrap();
    let socket = run.join("service.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    let asked: Arc<Mutex<Vec<String>>> = Arc::default();
    let seen = Arc::clone(&asked);
    thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut lines = BufReader::new(stream.try_clone().unwrap()).lines();
            let _ = lines.next();
            if hello.is_empty() {
                thread::sleep(Duration::from_secs(30));
                return;
            }
            let _ = writeln!(stream, "{hello}");
            for line in lines.map_while(Result::ok) {
                seen.lock().unwrap().push(line.clone());
                if line.contains("quit") {
                    let _ = fs::remove_file(&socket);
                    let _ = writeln!(stream, r#"{{"done":{{}}}}"#);
                    return;
                }
                let _ = writeln!(
                    stream,
                    r#"{{"status":{{"state":{{"name":"{state}"}},"models":[],"history":[]}}}}"#
                );
            }
        }
    });
    asked
}

#[test]
fn a_kept_engine_outlives_the_window_and_dies_with_a_killed_service() {
    if served_as_the_service() {
        return;
    }
    let scratch = Scratch::new("life");
    let launch = scratch.launch("a_kept_engine_outlives_the_window_and_dies_with_a_killed_service");
    let ready = |s: &Snapshot| s.state == EngineState::Ready;
    fs::create_dir_all(&launch.run_dir).unwrap();
    fs::write(launch.run_dir.join("api-key"), "required\n").unwrap();

    let window = Client::connect(Ok(launch.clone()));
    assert_eq!(window.latest().state, EngineState::Stopped);
    window.send(Intent::Start);
    wait_window(&window, "ready", ready);
    let mut command = Session::open(&launch, Role::Command)
        .map_err(|e| e.sentence())
        .unwrap();
    start(&mut command, None, true);
    drop(window);
    thread::sleep(Duration::from_millis(400));
    let (snapshot, kept) = status(&mut command);
    assert_eq!((snapshot.state, kept), (EngineState::Ready, true));
    command.call(&Request::Stop).unwrap();
    wait_status(&mut command, EngineState::Stopped);
    assert!(!alive(scratch.pids()[0]));

    start(&mut command, None, true);
    let address = wait_status(&mut command, EngineState::Ready).api_address;
    let key = key_of(&mut command);
    let window = Client::connect(Ok(launch.clone()));
    assert_eq!(window.latest().state, EngineState::Ready);
    assert_eq!(window.api_key(), Some(key.clone()));

    let engine = scratch.pids()[1];
    let service = i32::try_from(command.service_pid()).unwrap();
    // SAFETY: the service this test started.
    unsafe { libc::kill(service, libc::SIGKILL) };
    until("the engine to follow its service", || !alive(engine));
    let lost = wait_window(&window, "the loss", |s| s.api_address.is_none());
    let EngineState::Attention { reason } = &lost.state else {
        panic!("{lost:?}");
    };
    assert!(reason.contains("service stopped"), "{reason}");

    // The window starts a new service over the dead one's socket, on the same port.
    window.send(Intent::Start);
    let again = wait_window(&window, "ready again", ready);
    assert_eq!(again.api_address, address);
    let log = fs::read_to_string(launch.run_dir.join("engine.log")).unwrap();
    assert!(log.contains("my key is (key)") && !log.contains(key.expose()));
    assert!(log.contains("colour [31mred") && !log.chars().any(|c| c != '\n' && c.is_control()));
    let third = scratch.pids()[2];
    drop(window);
    until("the window's engine to stop", || !alive(third));
}

#[test]
fn the_port_stays_ours_and_no_key_follows_a_stopping_engine() {
    let scratch = Scratch::new("port");
    let key = ApiKey::generate().unwrap();
    let core = scratch.core(&key);
    core.send(Intent::PopupVisible(true));
    core.send(Intent::Start);
    let ready = wait_for(&core, "ready", |s| s.state == EngineState::Ready);
    let address = ready.api_address.unwrap();
    let port: u16 = address
        .trim_start_matches("http://127.0.0.1:")
        .trim_end_matches("/v1")
        .parse()
        .unwrap();

    // The engine takes two seconds to leave and still answers meanwhile.
    fs::write(scratch.model.join("linger"), "").unwrap();
    core.send(Intent::Stop);
    wait_for(&core, "stopped", |s| s.state == EngineState::Stopped);
    let at = |line: &str| line.split_whitespace().next().unwrap().parse().unwrap();
    let asked: f64 = at(&scratch.record("asked_to_stop"));
    let keyed = scratch.record("keyed");
    assert!(!keyed.is_empty());
    assert!(keyed.lines().all(|line| at(line) < asked), "{keyed}");

    // With no engine the port is held: nobody else gets it, and nothing answers on it.
    let address: SocketAddr = (Ipv4Addr::LOCALHOST, port).into();
    assert!(TcpListener::bind(address).is_err());
    assert!(TcpStream::connect_timeout(&address, Duration::from_millis(200)).is_err());

    // Our own engine on the remembered port, or on the one the user set: another port, same key.
    fs::write(scratch.root.join("api-key"), "required\n").unwrap();
    core.send(Intent::Start);
    wait_for(&core, "ready again", |s| s.state == EngineState::Ready);
    for (wanted, name) in [(0, "port-remembered"), (port, "port-set")] {
        let file = scratch.root.join(name);
        fs::write(&file, port.to_string()).unwrap();
        let second = Core::start(
            port_config(&scratch, wanted, &file),
            Box::new(MemoryKeys(key.clone())),
        );
        let note = second.next().unwrap().note.clone().unwrap();
        assert!(
            note.contains("new address") && !note.contains("API key"),
            "{note}"
        );
        second.send(Intent::Start);
        wait_for(&second, "ready", |s| s.state == EngineState::Ready);
        assert_eq!(second.api_key(), Some(key.clone()));
        second.shutdown();
    }
    core.shutdown();

    // A port someone else took is replaced, and so is the key, before an engine gets it.
    let taken = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let number = taken.local_addr().unwrap().port();
    let file = scratch.root.join("port");
    fs::write(&file, number.to_string()).unwrap();
    let keys = || Box::new(MemoryKeys(key.clone()));
    let core = Core::start(port_config(&scratch, 0, &file), keys());
    let note = core.next().unwrap().note.clone().unwrap();
    let remembered = fs::read_to_string(&file).unwrap();
    let mut words = remembered.split_whitespace();
    let chosen = words.next().unwrap();
    assert!(note.contains(&number.to_string()) && note.contains(chosen));
    assert!(
        note.contains("new API key") && note.contains("address and key"),
        "{note}"
    );
    assert_ne!(chosen, number.to_string());
    // Kept in the file, so a service that ends before an engine started does not forget it.
    assert_eq!(words.next(), Some("new-key"));
    // Without a key there is none to replace, only an address to tell.
    core.request(Intent::RequireKey(false));
    let note = core.latest().note.clone().unwrap();
    assert!(
        note.contains("new address") && !note.contains("API key"),
        "{note}"
    );
    core.request(Intent::RequireKey(true));
    core.shutdown();
    let core = Core::start(port_config(&scratch, 0, &file), keys());
    assert!(
        core.next()
            .unwrap()
            .note
            .clone()
            .unwrap()
            .contains("new API key")
    );
    core.send(Intent::Start);
    wait_for(&core, "ready", |s| s.state == EngineState::Ready);
    let fresh = core.api_key().unwrap();
    assert_ne!(fresh, key);
    assert_eq!(
        scratch.record("stdin_key").lines().last(),
        Some(fresh.expose())
    );
    assert!(!fs::read_to_string(&file).unwrap().contains("new-key"));
}

fn port_config(scratch: &Scratch, port: u16, file: &Path) -> CoreConfig {
    CoreConfig {
        engine: Scratch::engine(),
        model_dirs: vec![scratch.root.clone()],
        port,
        port_file: Some(file.to_path_buf()),
        key_setting: Some(scratch.root.join("api-key")),
        log: None,
        catalog: Catalog::compiled().clone(),
        download_dir: None,
    }
}

const CONFIG: &str = r#"{"model_type":"qwen3","quantization":{"bits":4,"group_size":64}}"#;
/// What the fake hub sends of a weight file before it waits for the test.
const FIRST_PART: usize = 100_000;

fn weights() -> Vec<u8> {
    (0..300_000u32).map(|i| (i % 251) as u8).collect()
}

fn model_file(name: &str, body: &[u8]) -> ModelFile {
    let hash = Sha256::digest(body);
    ModelFile {
        name: name.into(),
        bytes: body.len() as u64,
        sha256: hash.iter().map(|b| format!("{b:02x}")).collect(),
    }
}

fn entry(name: &str, repo: &str) -> Entry {
    Entry {
        name: name.into(),
        hf_id: format!("org/{repo}"),
        revision: "abc123".into(),
        architecture: "Qwen3ForCausalLM".into(),
        model_type: "qwen3".into(),
        context_bytes: 1 << 20,
        ready: true,
        files: vec![
            model_file("config.json", CONFIG.as_bytes()),
            model_file("model.safetensors", &weights()),
            model_file("tokenizer.json", b"{}"),
        ],
    }
}

fn test_catalog(hub: &str, cdn: &str) -> Catalog {
    let mut bad_hash = entry("badhash", "Bad-4bit");
    bad_hash.files[1].sha256 = "0".repeat(64);
    let mut path_name = entry("pathname", "Path-4bit");
    path_name.files[0].name = "../escaped.json".into();
    let mut too_big = entry("toobig", "Big-4bit");
    too_big.files[1].bytes -= 1;
    Catalog {
        hub: Hub {
            url: format!("http://{hub}"),
            redirect_domains: vec![cdn.into()],
            split_from: u64::MAX,
        },
        models: vec![
            entry("tiny", "Tiny-4bit"),
            bad_hash,
            entry("elsewhere", "Elsewhere-4bit"),
            path_name,
            entry("linked", "Linked-4bit"),
            too_big,
        ],
        elsewhere: Vec::new(),
    }
}

/// A hub on 127.0.0.1 and the second host it sends large files on to.
struct FakeHub {
    hub: String,
    cdn: String,
    /// One line per request: path, range and every header name.
    seen: Arc<Mutex<Vec<String>>>,
    /// Closed, a weight file stops after its first part.
    open: Arc<(Mutex<bool>, Condvar)>,
}

impl FakeHub {
    fn start() -> FakeHub {
        let listen = || TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let (hub, cdn) = (listen(), listen());
        let address = |l: &TcpListener| l.local_addr().unwrap().to_string();
        let fake = FakeHub {
            hub: address(&hub),
            cdn: address(&cdn),
            seen: Arc::default(),
            open: Arc::default(),
        };
        for listener in [hub, cdn] {
            let (seen, open, cdn) = (fake.seen.clone(), fake.open.clone(), fake.cdn.clone());
            thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let (seen, open, cdn) = (seen.clone(), open.clone(), cdn.clone());
                    thread::spawn(move || answer(stream, &cdn, &seen, &open));
                }
            });
        }
        fake
    }

    fn requests(&self, part: &str) -> Vec<String> {
        let seen = self.seen.lock().unwrap();
        seen.iter().filter(|l| l.contains(part)).cloned().collect()
    }

    fn release(&self) {
        *self.open.0.lock().unwrap() = true;
        self.open.1.notify_all();
    }
}

fn answer(
    mut stream: TcpStream,
    cdn: &str,
    seen: &Mutex<Vec<String>>,
    open: &(Mutex<bool>, Condvar),
) {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if stream.read_exact(&mut byte).is_err() {
            return;
        }
        head.push(byte[0]);
    }
    let head = String::from_utf8(head).unwrap().to_ascii_lowercase();
    let mut lines = head.lines();
    let path = lines.next().unwrap().split(' ').nth(1).unwrap().to_string();
    let headers: Vec<(&str, &str)> = lines.filter_map(|l| l.split_once(": ")).collect();
    let header = |name: &str| headers.iter().find(|h| h.0 == name).map(|h| h.1);
    let names: Vec<&str> = headers.iter().map(|h| h.0).collect();
    seen.lock().unwrap().push(format!(
        "{path} agent={} range={} headers={}",
        header("user-agent").unwrap_or_default(),
        header("range").unwrap_or("-"),
        names.join(",")
    ));
    let send = |stream: &mut TcpStream, status: &str, extra: &str, length: usize| {
        let head = format!(
            "HTTP/1.1 {status}\r\n{extra}Content-Length: {length}\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(head.as_bytes())
    };
    let parts: Vec<&str> = path.trim_start_matches('/').split('/').collect();
    match parts.as_slice() {
        ["org", repo, "resolve", _, "model.safetensors"] => {
            // One repository sends the large file to a host that is not listed.
            let host = match *repo {
                "elsewhere-4bit" => cdn.replace("127.0.0.1", "localhost"),
                _ => cdn.to_string(),
            };
            let location = format!("Location: http://{host}/blob/{repo}\r\n");
            let _ = send(&mut stream, "302 Found", &location, 0);
        }
        ["org", repo, "resolve", _, name] => {
            let location = format!("Location: /cache/{repo}/{name}\r\n");
            let _ = send(&mut stream, "307 Temporary Redirect", &location, 0);
        }
        ["cache", _, name] => {
            let body = match *name {
                "config.json" => CONFIG,
                _ => "{}",
            };
            let _ = send(&mut stream, "200 OK", "", body.len());
            let _ = stream.write_all(body.as_bytes());
        }
        ["blob", _] => {
            let all = weights();
            // One repository's server knows no ranges.
            let asked = header("range").filter(|_| path != "/blob/whole-4bit");
            let (from, to) = asked
                .and_then(|r| r.strip_prefix("bytes=")?.split_once('-'))
                .map_or((0, all.len() - 1), |(from, to)| {
                    let to = to.parse().unwrap_or(all.len() - 1);
                    (from.parse::<usize>().unwrap(), to)
                });
            let rest = &all[from..=to];
            let range = format!("Content-Range: bytes {from}-{to}/{}\r\n", all.len());
            let (status, extra) = match asked {
                None => ("200 OK", ""),
                Some(_) => ("206 Partial Content", range.as_str()),
            };
            let first = rest.len().min(FIRST_PART);
            if send(&mut stream, status, extra, rest.len()).is_err()
                || stream.write_all(&rest[..first]).is_err()
            {
                return;
            }
            let guard = open.0.lock().unwrap();
            drop(open.1.wait_while(guard, |open| !*open).unwrap());
            let _ = stream.write_all(&rest[first..]);
        }
        _ => {
            let _ = send(&mut stream, "404 Not Found", "", 0);
        }
    }
}

fn names_in(folder: &Path) -> Vec<String> {
    let entries = fs::read_dir(folder).into_iter().flatten().flatten();
    let mut names: Vec<String> = entries
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn download_of(snapshot: &Snapshot, name: &str) -> Option<DownloadState> {
    let found = snapshot.downloads.iter().find(|d| d.name == name);
    found.map(|d| d.state.clone())
}

#[test]
fn a_download_is_asked_for_shared_resumed_and_seen_only_when_whole() {
    if served_as_the_service() {
        return;
    }
    let scratch = Scratch::new("pull");
    let models = scratch.root.join("models");
    fs::create_dir_all(&models).unwrap();
    let fake = FakeHub::start();
    let mut launch =
        scratch.launch("a_download_is_asked_for_shared_resumed_and_seen_only_when_whole");
    launch
        .envs
        .push(("QIX_MODEL_DIRS".into(), models.clone().into()));
    let hosts = format!("{} {}", fake.hub, fake.cdn);
    launch.envs.push(("QIX_TEST_HUB".into(), hosts.into()));
    let open = || {
        Session::open(&launch, Role::Command)
            .map_err(|e| e.sentence())
            .unwrap()
    };
    let pull = |session: &mut Session| match session.call(&Request::Pull("tiny".into())).unwrap() {
        Reply::Pulling {
            joined, present, ..
        } => (joined, present),
        other => panic!("{other:?}"),
    };

    // Nothing is fetched by starting: not the service, not an engine without a model.
    let mut first = open();
    let offers = status(&mut first).0.offers;
    assert!(offers.iter().any(|o| o.name == "tiny" && o.bytes > 300_000));
    start(&mut first, None, false);
    assert!(fake.requests("/").is_empty(), "{:?}", fake.requests("/"));

    // The only client that wants it cancels: what came so far stays, hidden.
    assert_eq!(pull(&mut first), (false, 0));
    let part = models.join(".Tiny-4bit.partial/model.safetensors.part");
    let length = || fs::metadata(&part).map_or(0, |m| m.len());
    until("the first part", || length() == FIRST_PART as u64);
    first.call(&Request::Cancel("tiny".into())).unwrap();
    until("the cancel", || {
        download_of(&status(&mut open()).0, "tiny") == Some(DownloadState::Cancelled)
    });
    assert_eq!(length(), FIRST_PART as u64);
    assert!(status(&mut first).0.models.is_empty());

    // Two clients ask: one download, which goes on from the part, and one of them may leave.
    let mut second = open();
    let (joined, present) = pull(&mut first);
    assert!(!joined && present > FIRST_PART as u64, "{joined} {present}");
    assert!(pull(&mut second).0);
    until("the resumed part", || length() == 2 * FIRST_PART as u64);
    let request = Request::Remove {
        name: "tiny".into(),
        yes: true,
    };
    let busy = second.call(&request).unwrap();
    assert!(
        matches!(&busy, Reply::Refused(why) if why.contains("is downloading")),
        "{busy:?}"
    );
    assert_eq!(length(), 2 * FIRST_PART as u64);
    assert!(status(&mut second).0.models.is_empty());
    assert_eq!(names_in(&models), [".Tiny-4bit.partial"]);
    drop(first);
    thread::sleep(Duration::from_millis(400));
    assert_eq!(
        download_of(&status(&mut second).0, "tiny"),
        Some(DownloadState::Running)
    );
    fake.release();
    until("the end", || {
        download_of(&status(&mut second).0, "tiny") == Some(DownloadState::Done)
    });

    assert_eq!(names_in(&models), ["Tiny-4bit"]);
    let folder = models.join("Tiny-4bit");
    assert_eq!(
        fs::read(folder.join("model.safetensors")).unwrap(),
        weights()
    );
    let snapshot = status(&mut second).0;
    assert_eq!(snapshot.models.len(), 1);
    let model = &snapshot.models[0];
    assert_eq!(
        (model.name.as_str(), model.hf_id.as_deref()),
        ("tiny", Some("org/Tiny-4bit"))
    );
    assert!(!snapshot.offers.iter().any(|o| o.name == "tiny"));
    // Two requests for the weights, the second from where the first stopped; only a plain agent.
    let asked = fake.requests("/blob/");
    assert_eq!(asked.len(), 2, "{asked:?}");
    assert!(
        asked[1].contains(&format!("range=bytes={FIRST_PART}-")),
        "{asked:?}"
    );
    for line in fake.requests("/") {
        assert!(line.contains("agent=qix "), "{line}");
        assert!(
            !line.contains("authorization") && !line.contains("cookie"),
            "{line}"
        );
    }

    // `rm` deletes what qix downloaded, and only that.
    let remove = |session: &mut Session, yes| {
        let request = Request::Remove {
            name: "tiny".into(),
            yes,
        };
        session.call(&request).unwrap()
    };
    let marker = fs::read(folder.join(".qix-download.json")).unwrap();
    fs::remove_file(folder.join(".qix-download.json")).unwrap();
    let refused = remove(&mut second, true);
    assert!(matches!(&refused, Reply::Refused(why) if why.contains("did not download")));
    assert!(folder.is_dir());
    fs::write(folder.join(".qix-download.json"), marker).unwrap();
    // Only the catalogue's files, their parts and the marker go; anything else stays, named.
    let partial = models.join(".Tiny-4bit.partial");
    fs::create_dir(&partial).unwrap();
    fs::write(partial.join("model.safetensors.part"), "12345").unwrap();
    fs::write(partial.join("notes.txt"), "mine").unwrap();
    let ours: u64 = names_in(&folder)
        .iter()
        .map(|name| fs::metadata(folder.join(name)).unwrap().len())
        .sum::<u64>()
        + 5;
    let listed = remove(&mut second, false);
    assert!(
        matches!(listed, Reply::Removable { bytes, .. } if bytes == ours),
        "{listed:?}"
    );
    assert!(folder.is_dir());
    let answer = remove(&mut second, true);
    assert!(
        matches!(&answer, Reply::Refused(why) if why.contains("notes.txt")),
        "{answer:?}"
    );
    assert!(!folder.exists());
    assert_eq!(names_in(&partial), ["notes.txt"]);
    fs::remove_file(partial.join("notes.txt")).unwrap();
    assert!(matches!(remove(&mut second, true), Reply::Done { .. }));
    assert!(names_in(&models).is_empty());
}

#[test]
fn a_wrong_hash_is_deleted_and_a_strange_host_or_a_path_name_is_refused() {
    let scratch = Scratch::new("refuse");
    let models = scratch.root.join("models");
    let outside = scratch.root.join("outside");
    fs::create_dir_all(&models).unwrap();
    fs::create_dir_all(&outside).unwrap();
    let fake = FakeHub::start();
    fake.release();
    let config = CoreConfig {
        engine: Scratch::engine(),
        model_dirs: vec![models.clone()],
        port: 0,
        port_file: None,
        key_setting: None,
        log: None,
        catalog: test_catalog(&fake.hub, &fake.cdn),
        download_dir: Some(models.clone()),
    };
    let core = Core::start(config, Box::new(MemoryKeys(ApiKey::generate().unwrap())));
    let refused = |name: &str| {
        core.send(Intent::Download(name.into()));
        let done = wait_for(&core, name, |s| {
            matches!(download_of(s, name), Some(DownloadState::Failed(_)))
        });
        match download_of(&done, name) {
            Some(DownloadState::Failed(why)) => why,
            other => panic!("{other:?}"),
        }
    };

    // The catalogue's own rule for https: a domain it lists or a name below it, nothing else.
    let real = &Catalog::compiled().hub;
    let from = "https://huggingface.co/org/model/resolve/abc/model.safetensors";
    let redirect = |to: &str| real.redirect(from, to);
    for to in [
        "https://us.aws.cdn.hf.co/x?sig=1",
        "https://cdn-lfs-eu-1.hf.co/x",
        "https://hf.co/x",
        "https://cdn-lfs.huggingface.co/x",
        "https://US.AWS.CDN.HF.CO/x",
        "/api/resolve-cache/x",
    ] {
        assert!(redirect(to).is_ok(), "{to}: {:?}", redirect(to));
    }
    for to in [
        "https://evilhf.co/x",
        "https://hf.co.evil.com/x",
        "https://evilhuggingface.co/x",
        "https://user@us.aws.cdn.hf.co/x",
        "https://us.aws.cdn.hf.co@evil.com/x",
        "https://evil.com\\@hf.co/x",
        "https://us.aws.cdn.hf.co:443/x",
        "https://.hf.co/x",
        "https://evil.com#.hf.co",
        "http://us.aws.cdn.hf.co/x",
        "//evil.com/x",
    ] {
        assert!(redirect(to).is_err(), "{to} is allowed");
    }

    // What is on disk before a strange redirect stays there.
    let kept = models.join(".Elsewhere-4bit.partial");
    fs::create_dir(&kept).unwrap();
    fs::write(kept.join("model.safetensors.part"), &weights()[..1000]).unwrap();

    // A wrong checksum or too many bytes costs that file's part; the finished ones stay.
    let why = refused("badhash");
    assert!(why.contains("does not match its checksum"), "{why}");
    assert!(why.contains("finished files"), "{why}");
    let why = refused("toobig");
    assert!(
        why.contains("sent more than") && why.contains("finished files"),
        "{why}"
    );
    for partial in [".Bad-4bit.partial", ".Big-4bit.partial"] {
        assert_eq!(names_in(&models.join(partial)), ["config.json"]);
    }
    let why = refused("elsewhere");
    assert!(
        why.contains("localhost:") && why.contains("does not allow"),
        "{why}"
    );
    // The other repository's one request: the listed host, not the one in the redirect.
    assert!(fake.requests("/blob/elsewhere").is_empty());
    let why = refused("pathname");
    assert!(why.contains("not a model's"), "{why}");
    assert!(fake.requests("path-4bit").is_empty());
    assert_eq!(
        names_in(&models),
        [
            ".Bad-4bit.partial",
            ".Big-4bit.partial",
            ".Elsewhere-4bit.partial"
        ]
    );
    assert_eq!(names_in(&kept), ["config.json", "model.safetensors.part"]);
    assert_eq!(
        fs::read(kept.join("model.safetensors.part")).unwrap(),
        weights()[..1000]
    );
    assert!(!scratch.root.join("escaped.json").exists());

    // A link where the download would go is not followed.
    std::os::unix::fs::symlink(&outside, models.join(".Linked-4bit.partial")).unwrap();
    let why = refused("linked");
    assert!(why.contains("a link"), "{why}");
    assert!(names_in(&outside).is_empty());
    assert!(core.latest().models.is_empty());
    core.shutdown();

    // A folder is a catalogue model only by the cache's whole "owner/name" or by qix's marker.
    let catalog = Catalog::compiled();
    let cached_id = &catalog.find("qwen3-8b").unwrap().hf_id;
    let marked_id = &catalog.find("qwen3-0.6b").unwrap().hf_id;
    let repo = |id: &str| id.rsplit('/').next().unwrap().to_string();
    let found = scratch.root.join("found");
    let lookalike = found.join(repo(cached_id));
    fake_model(&lookalike);
    let marked = found.join("anything");
    fake_model(&marked);
    fs::write(
        marked.join(".qix-download.json"),
        format!(r#"{{"hf_id":"{marked_id}","revision":"abc"}}"#),
    )
    .unwrap();
    let stranger = found.join(format!("models--someone--{}/snapshots/a1", repo(cached_id)));
    fake_model(&stranger);
    fake_model(&found.join("Bad\u{1b}[31m\u{7}name-4bit"));
    let installed = installed_models(std::slice::from_ref(&found));
    let mut names: Vec<(&str, Option<&str>)> = installed
        .iter()
        .map(|m| (m.name.as_str(), m.hf_id.as_deref()))
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            ("Bad[31mname", None),
            (repo(cached_id).as_str(), None),
            (repo(cached_id).as_str(), None),
            ("qwen3-0.6b", Some(marked_id.as_str())),
        ]
    );
    // The look-alikes do not stand in for the pinned copy, which is still offered.
    let offered = catalog.offers(&installed, None);
    assert!(offered.iter().any(|o| o.name == "qwen3-8b"));
    assert!(!offered.iter().any(|o| o.name == "qwen3-0.6b"));
    let why = catalog.resolve("qwen3-8b", &installed).unwrap_err();
    assert!(why.contains("qix-cli pull qwen3-8b"), "{why}");
    assert_eq!(text::clean("a\u{1b}[1m\r\nb\tc"), "a[1mb c");

    // The cache's own copy is that model, and a name is looked up before the current folder.
    let cache = format!("models--{}/snapshots/a1", cached_id.replace('/', "--"));
    fake_model(&found.join(&cache));
    let installed = installed_models(std::slice::from_ref(&found));
    let cached = fs::canonicalize(found.join(&cache)).unwrap();
    let here = std::env::current_dir().unwrap();
    let trap = scratch.root.join("trap");
    fake_model(&trap.join("qwen3-8b"));
    fake_model(&trap.join(cached_id));
    std::env::set_current_dir(&trap).unwrap();
    let by_name = catalog.resolve("qwen3-8b", &installed);
    let by_id = catalog.resolve(cached_id, &installed);
    let by_path = catalog.resolve("./qwen3-8b", &installed);
    std::env::set_current_dir(here).unwrap();
    let same = |path: Result<PathBuf, String>| fs::canonicalize(path.unwrap()).unwrap();
    assert_eq!((same(by_name), same(by_id)), (cached.clone(), cached));
    assert_eq!(
        same(by_path),
        fs::canonicalize(trap.join("qwen3-8b")).unwrap()
    );
    assert!(!catalog.is_path("qwen3-8b") && !catalog.is_path(cached_id));
    for path in ["./x", "../x", "~/x", "/x", "some/folder"] {
        assert!(catalog.is_path(path), "{path}");
    }
}

#[test]
fn a_large_file_comes_in_four_parts_that_resume_and_join() {
    let scratch = Scratch::new("split");
    let models = scratch.root.join("models");
    fs::create_dir_all(&models).unwrap();
    let fake = FakeHub::start();
    fake.release();
    let mut catalog = test_catalog(&fake.hub, &fake.cdn);
    catalog.hub.split_from = 200_000;
    catalog.models.push(entry("whole", "Whole-4bit"));
    let config = CoreConfig {
        engine: Scratch::engine(),
        model_dirs: vec![models.clone()],
        port: 0,
        port_file: None,
        key_setting: None,
        log: None,
        catalog,
        download_dir: Some(models.clone()),
    };
    let core = Core::start(config, Box::new(MemoryKeys(ApiKey::generate().unwrap())));
    let ended = |name: &str| {
        core.send(Intent::Download(name.into()));
        let done = wait_for(&core, name, |s| {
            matches!(
                download_of(s, name),
                Some(DownloadState::Failed(_) | DownloadState::Done)
            )
        });
        download_of(&done, name).unwrap()
    };
    let all = weights();
    let left = |repo: &str, parts: &[(&str, &[u8])]| {
        let folder = models.join(format!(".{repo}.partial"));
        fs::create_dir(&folder).unwrap();
        for (end, body) in parts {
            fs::write(folder.join(format!("model.safetensors.part{end}")), body).unwrap();
        }
    };
    let ranges = |repo: &str| {
        let asked = fake.requests(&format!("/blob/{repo} "));
        let mut asked: Vec<String> = asked
            .iter()
            .map(|l| l.split("range=").nth(1).unwrap())
            .map(|l| l.split(' ').next().unwrap().to_string())
            .collect();
        asked.sort();
        asked
    };
    let same = |repo: &str| {
        let folder = models.join(repo);
        assert_eq!(fs::read(folder.join("model.safetensors")).unwrap(), all);
        let names = names_in(&folder);
        assert!(!names.iter().any(|n| n.contains(".part")), "{names:?}");
    };

    // Each span goes on from its own part; the finished one is not asked for again.
    left(
        "Tiny-4bit",
        &[
            ("", &all[..1000]),
            ("1", &all[75_000..150_000]),
            ("3", &all[225_000..225_500]),
        ],
    );
    assert_eq!(ended("tiny"), DownloadState::Done);
    let wanted = ["bytes=1000-74999", "bytes=150000-224999", "bytes=225500-"];
    assert_eq!(ranges("tiny-4bit"), wanted);
    same("Tiny-4bit");

    // Cut off while the parts were joined: nothing is fetched twice.
    left(
        "Linked-4bit",
        &[
            ("", &all[..160_000]),
            ("2", &all[150_000..225_000]),
            ("3", &all[225_000..]),
        ],
    );
    assert_eq!(ended("linked"), DownloadState::Done);
    assert!(ranges("linked-4bit").is_empty());
    same("Linked-4bit");

    // A server that sends whole files only: one connection, and the same file.
    assert_eq!(ended("whole"), DownloadState::Done);
    assert!(ranges("whole-4bit").contains(&"-".to_string()));
    same("Whole-4bit");

    // A wrong checksum costs all of that file's parts.
    let DownloadState::Failed(why) = ended("badhash") else {
        panic!("a wrong file was accepted");
    };
    assert!(why.contains("does not match its checksum"), "{why}");
    assert_eq!(names_in(&models.join(".Bad-4bit.partial")), ["config.json"]);
}
