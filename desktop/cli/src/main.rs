//! `qix-cli`: the command line of the Mac build. It holds no engine logic: it asks the background
//! service, which the menu bar app asks too, so both always show and control the same engine.
//! `run`, `models`, `--json`, the exit codes and the unknown-name sentence follow the Linux `qix`
//! (python/tnd/cli.py).

mod keys;

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use qix_core::service::{self, ServiceConfig};
use qix_core::text::{self, COMMAND};
use qix_core::{
    Catalog, ConnectError, Download, DownloadState, EngineState, Fit, Launch, Reply, Request, Role,
    Session, Snapshot, fit_word, machine, snapshot_json,
};
use serde_json::{Value, json};

const OK: u8 = 0;
const FAILED: u8 = 1;
const USAGE_ERROR: u8 = 2;
/// The engine program is missing, as the Linux command reports a missing launcher.
const NOT_FOUND: u8 = 127;

fn usage() -> String {
    format!(
        "usage: {COMMAND} <command> [args...]

commands:
  run <name|path>             start the engine, print its address, stop it on Ctrl-C
  start [<name|path>]         start the engine in the background; it stays until `{COMMAND} stop`
  stop                        stop the engine
  status [--json]             say what is running
  models [--json]             list the models on this Mac and the ones to download
  pull <name>                 download a model; Ctrl-C stops it and keeps what came
  rm <name> [--yes]           delete a model that qix downloaded
  env                         print the shell lines for `eval \"$({COMMAND} env)\"`
  key [on|off]                say whether requests need an API key, or change it
  logs                        print the engine's log
  doctor                      check this Mac (chip, macOS, GPU memory, disk, engine, service)

`run` and `start` take --switch to replace a running model. A short name comes from
`{COMMAND} models`; a folder path is used as given. `{COMMAND} run` with no model reads QIX_MODEL.
Only `pull` downloads anything.
"
    )
}

/// Why the command ends, and with which code.
struct Fail(u8, String);

fn failed(why: impl Into<String>) -> Fail {
    Fail(FAILED, why.into())
}

fn wrong(why: impl Into<String>) -> Fail {
    Fail(USAGE_ERROR, why.into())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let code = match dispatch(&args) {
        Ok(code) => code,
        Err(Fail(code, why)) => {
            eprintln!("{COMMAND}: {}", text::clean(&why));
            code
        }
    };
    ExitCode::from(code)
}

fn dispatch(args: &[String]) -> Result<u8, Fail> {
    let Some((command, rest)) = args.split_first() else {
        print!("{}", usage());
        return Ok(USAGE_ERROR);
    };
    let flags = |allowed: &[&str]| -> Result<(), Fail> {
        match rest.iter().find(|a| !allowed.contains(&a.as_str())) {
            Some(other) => Err(wrong(format!(
                "`{COMMAND} {command}` does not take '{other}'."
            ))),
            None => Ok(()),
        }
    };
    match command.as_str() {
        "-h" | "--help" | "help" => {
            print!("{}", usage());
            Ok(OK)
        }
        "run" | "start" => {
            let mut model = None;
            let mut switch = false;
            for arg in rest {
                match arg.as_str() {
                    "--switch" => switch = true,
                    other if other.starts_with('-') => {
                        return Err(wrong(format!(
                            "`{COMMAND} {command}` does not take '{other}'."
                        )));
                    }
                    other if model.is_none() => model = Some(other.to_string()),
                    other => {
                        return Err(wrong(format!(
                            "`{COMMAND} {command}` takes one model, not also '{other}'."
                        )));
                    }
                }
            }
            if command == "run" {
                run(model, switch)
            } else {
                start(model, switch)
            }
        }
        "stop" => flags(&[]).and_then(|()| stop()),
        "status" => flags(&["--json"]).and_then(|()| status(!rest.is_empty())),
        "models" => flags(&["--json"]).and_then(|()| models(!rest.is_empty())),
        "pull" => match rest {
            [name] if !name.starts_with('-') => pull(name),
            _ => Err(wrong(format!("type `{COMMAND} pull <name>`."))),
        },
        "rm" => {
            let yes = rest.iter().any(|a| a == "--yes");
            let names: Vec<&String> = rest.iter().filter(|a| *a != "--yes").collect();
            match names.as_slice() {
                [name] if !name.starts_with('-') => remove(name, yes),
                _ => Err(wrong(format!("type `{COMMAND} rm <name> [--yes]`."))),
            }
        }
        "env" => flags(&[]).and_then(|()| env()),
        "key" => match rest {
            [] => key(None),
            [word] if word == "on" => key(Some(true)),
            [word] if word == "off" => key(Some(false)),
            _ => Err(wrong(format!(
                "type `{COMMAND} key`, `{COMMAND} key on` or `{COMMAND} key off`."
            ))),
        },
        "logs" => flags(&[]).and_then(|()| logs()),
        "doctor" => flags(&[]).and_then(|()| doctor()),
        "serve" => Err(wrong(format!(
            "`{COMMAND} serve` runs the Linux server; on a Mac use `{COMMAND} start <model>` or \
             `{COMMAND} run <model>`."
        ))),
        "plan" => Err(wrong(format!(
            "`{COMMAND} plan` prints the Linux server's GPU plan, which a Mac does not have; use \
             `{COMMAND} doctor` and `{COMMAND} models`."
        ))),
        // The service itself; the command and the app start it.
        "daemon" => flags(&[]).and_then(|()| daemon()),
        other => {
            eprintln!("{COMMAND}: unknown command '{other}'");
            eprint!("{}", usage());
            Ok(USAGE_ERROR)
        }
    }
}

fn daemon() -> Result<u8, Fail> {
    let config = ServiceConfig::from_env().map_err(failed)?;
    service::serve(config, keys::store()).map_err(failed)?;
    Ok(OK)
}

fn run_dir() -> Result<PathBuf, Fail> {
    service::run_dir().map_err(failed)
}

/// The running service, if there is one.
fn attach() -> Result<Option<Session>, ConnectError> {
    let run_dir = service::run_dir().map_err(ConnectError::Other)?;
    Session::attach(&run_dir, Role::Command)
}

fn attached() -> Result<Option<Session>, Fail> {
    attach().map_err(|e| failed(e.sentence()))
}

/// The running service, started first when there is none.
fn open() -> Result<Session, Fail> {
    let program = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .map_err(|_| failed("qix cannot tell which folder it runs from."))?;
    let launch = Launch::new(program).map_err(failed)?;
    Session::open(&launch, Role::Command).map_err(|e| failed(e.sentence()))
}

fn call(session: &mut Session, request: &Request) -> Result<Reply, Fail> {
    session.call(request).map_err(failed)
}

struct Status {
    snapshot: Snapshot,
    kept: bool,
    engine_found: bool,
}

fn ask_status(session: &mut Session) -> Result<Status, Fail> {
    match call(session, &Request::Status)? {
        Reply::Status {
            snapshot,
            kept,
            engine_found,
        } => Ok(Status {
            snapshot: *snapshot,
            kept,
            engine_found,
        }),
        Reply::Refused(why) => Err(failed(why)),
        _ => Err(failed("The qix service answered something else.")),
    }
}

/// "qwen3-0.6b", or what stands for it when the service names no model.
fn name_of(snapshot: &Snapshot) -> String {
    snapshot
        .selected
        .as_ref()
        .map_or_else(|| "The model".into(), |m| m.name.clone())
}

struct Started {
    session: Session,
    ready: Snapshot,
    /// This command's request started the engine.
    started: bool,
    /// The folder that was asked for by its path.
    folder: Option<PathBuf>,
}

/// Asks for the engine and waits until it answers requests.
fn bring_up(
    model: Option<&str>,
    keep: bool,
    switch: bool,
    interrupted: &dyn Fn() -> bool,
) -> Result<Option<Started>, Fail> {
    let mut session = open()?;
    call(&mut session, &Request::Rescan)?;
    let before = ask_status(&mut session)?;
    if !before.engine_found {
        return Err(Fail(NOT_FOUND, text::ENGINE_MISSING.into()));
    }
    let by_path = model.is_some_and(|arg| Catalog::compiled().is_path(arg));
    let path = match model {
        Some(arg) => Some(
            Catalog::compiled()
                .resolve(arg, &before.snapshot.models)
                .map_err(wrong)?,
        ),
        None if before.snapshot.models.is_empty() && before.snapshot.selected.is_none() => {
            return Err(wrong(format!(
                "No model is on this Mac: `{COMMAND} models` lists them, `{COMMAND} pull <name>` \
                 downloads one."
            )));
        }
        None => None,
    };
    let request = Request::Start {
        model: path.clone(),
        keep,
        switch,
    };
    let started = match call(&mut session, &request)? {
        Reply::Done { started, .. } => started,
        Reply::Busy(running) => {
            let asked = model.unwrap_or_default();
            let verb = if keep { "start" } else { "run" };
            return Err(failed(format!(
                "{running} is running; type `{COMMAND} {verb} {asked} --switch` to switch to {asked}."
            )));
        }
        Reply::Refused(why) => return Err(failed(why)),
        _ => return Err(failed("The qix service answered something else.")),
    };
    session.send(&Request::Watch).map_err(failed)?;
    let terminal = std::io::stderr().is_terminal();
    let mut shown = None;
    loop {
        if interrupted() {
            // The service stops what this connection started once it closes.
            return Ok(None);
        }
        let Some(reply) = session
            .read(Some(Duration::from_millis(200)))
            .map_err(failed)?
        else {
            continue;
        };
        let Reply::Snapshot(snapshot) = reply else {
            continue;
        };
        let asked = path
            .as_ref()
            .is_none_or(|p| snapshot.selected.as_ref().is_some_and(|m| &m.path == p));
        match &snapshot.state {
            EngineState::Ready | EngineState::Serving
                if asked && snapshot.api_address.is_some() =>
            {
                if terminal && shown.is_some() {
                    eprintln!();
                }
                return Ok(Some(Started {
                    session,
                    ready: *snapshot,
                    started,
                    folder: path.clone().filter(|_| by_path),
                }));
            }
            EngineState::Attention { reason } => return Err(failed(reason.clone())),
            EngineState::Stopped => {
                return Err(failed("The engine was stopped before it was ready."));
            }
            EngineState::Loading {
                progress: Some(progress),
            } if terminal => {
                let percent = (progress * 100.0) as u32;
                if shown != Some(percent) {
                    eprint!("\rLoading {} {percent}%", name_of(&snapshot));
                    let _ = std::io::stderr().flush();
                    shown = Some(percent);
                }
            }
            _ => {}
        }
    }
}

/// A path as a terminal may show it.
fn shown(path: &Path) -> String {
    text::clean(&path.display().to_string())
}

fn print_ready(up: &Started) {
    let address = up.ready.api_address.as_deref();
    println!(
        "{} is ready at {}",
        name_of(&up.ready),
        address.unwrap_or(text::UNAVAILABLE)
    );
    if let Some(folder) = &up.folder {
        println!("From the folder {}", shown(folder));
    }
    if let Some(note) = &up.ready.note {
        println!("{}", text::clean(note));
    }
}

fn start(model: Option<String>, switch: bool) -> Result<u8, Fail> {
    let Some(up) = bring_up(model.as_deref(), true, switch, &|| false)? else {
        return Ok(OK);
    };
    print_ready(&up);
    println!("It stays until `{COMMAND} stop`. For your shell: eval \"$({COMMAND} env)\"");
    Ok(OK)
}

fn run(model: Option<String>, switch: bool) -> Result<u8, Fail> {
    let model = model
        .or_else(|| std::env::var("QIX_MODEL").ok().filter(|m| !m.is_empty()))
        .ok_or_else(|| {
            wrong(format!(
                "`{COMMAND} run` needs a model: a short name or a local path (or set QIX_MODEL)."
            ))
        })?;
    qix_core::catch_stop_signals();
    let interrupted = qix_core::stop_signalled;
    let Some(mut up) = bring_up(Some(&model), false, switch, &interrupted)? else {
        return Ok(OK);
    };
    let name = name_of(&up.ready);
    print_ready(&up);
    if up.started {
        println!("Ctrl-C stops it.");
    } else {
        println!("It was already running; Ctrl-C leaves it running.");
    }
    while !interrupted() {
        let Some(reply) = up
            .session
            .read(Some(Duration::from_millis(200)))
            .map_err(failed)?
        else {
            continue;
        };
        let Reply::Snapshot(snapshot) = reply else {
            continue;
        };
        match &snapshot.state {
            EngineState::Stopped => {
                println!("{name} was stopped from elsewhere.");
                return Ok(OK);
            }
            EngineState::Attention { reason } => return Err(failed(reason.clone())),
            _ => {}
        }
    }
    if !up.started {
        return Ok(OK);
    }
    match call(&mut up.session, &Request::Release)? {
        Reply::Done { stopping: true, .. } => {
            wait_stopped(&mut up.session, false)?;
            println!("\nStopped {name}.");
        }
        _ => println!("\n{name} keeps running until `{COMMAND} stop`."),
    }
    Ok(OK)
}

/// Waits for a stop to finish. The session already watches when `watch` is false.
fn wait_stopped(session: &mut Session, watch: bool) -> Result<(), Fail> {
    // A stop that already finished shows in the status; a watch would only repeat changes.
    if ask_status(session)?.snapshot.state == EngineState::Stopped {
        return Ok(());
    }
    if watch {
        session.send(&Request::Watch).map_err(failed)?;
    }
    let until = Instant::now() + Duration::from_secs(30);
    while Instant::now() < until {
        if let Some(Reply::Snapshot(snapshot)) = session
            .read(Some(Duration::from_millis(200)))
            .map_err(failed)?
            && snapshot.state == EngineState::Stopped
        {
            return Ok(());
        }
    }
    Err(failed("The engine did not stop within 30 s."))
}

fn stop() -> Result<u8, Fail> {
    let mut session = match attach() {
        Ok(Some(session)) => session,
        Ok(None) => {
            println!("Nothing is running.");
            return Ok(OK);
        }
        // An older or newer service still takes a quit.
        Err(ConnectError::Version(mut session)) => {
            call(&mut session, &Request::Quit)?;
            println!("Stopped the qix service of another version.");
            return Ok(OK);
        }
        Err(e) => return Err(failed(e.sentence())),
    };
    match call(&mut session, &Request::Stop)? {
        Reply::Done { stopping: true, .. } => {
            wait_stopped(&mut session, true)?;
            println!("Stopped.");
        }
        Reply::Refused(why) => return Err(failed(why)),
        _ => println!("Nothing was running."),
    }
    Ok(OK)
}

fn status(as_json: bool) -> Result<u8, Fail> {
    // Asking what runs starts nothing.
    let (snapshot, kept) = match attached()? {
        Some(mut session) => {
            let status = ask_status(&mut session)?;
            (status.snapshot, status.kept)
        }
        None => {
            let snapshot = Snapshot {
                key_required: service::key_required(&run_dir()?),
                ..Snapshot::default()
            };
            (snapshot, false)
        }
    };
    if as_json {
        let mut value = snapshot_json(&snapshot);
        value["kept"] = json!(kept);
        println!("{value}");
        return Ok(OK);
    }
    let running = !matches!(
        snapshot.state,
        EngineState::Stopped | EngineState::Attention { .. }
    );
    let word = text::state_word(&snapshot.state);
    match &snapshot.selected {
        Some(model) if running => {
            let bits = model
                .bits
                .map_or_else(String::new, |b| format!(" ({b}-bit)"));
            println!("{word}: {}{bits}", model.name);
        }
        _ => println!("{word}"),
    }
    if let EngineState::Attention { reason } = &snapshot.state {
        println!("{}", text::clean(reason));
    }
    for note in text::state_note(&snapshot).iter().chain(&snapshot.note) {
        println!("{}", text::clean(note));
    }
    for download in snapshot.downloads.iter().filter(|d| Download::active(d)) {
        println!(
            "Downloading {}: {}",
            download.name,
            text::download(download)
        );
    }
    if !running {
        if snapshot.state == EngineState::Stopped {
            println!("Type `{COMMAND} start` to start the engine.");
        }
        return Ok(OK);
    }
    let line = |label: &str, value: String| println!("{label:<12}{value}");
    line(
        "address",
        snapshot
            .api_address
            .clone()
            .unwrap_or_else(|| text::UNAVAILABLE.into()),
    );
    line("API key", key_word(snapshot.key_required).into());
    let (speed, unit) = text::speed(snapshot.generation_tps);
    line(
        "speed",
        unit.map_or(speed.clone(), |u| format!("{speed} {u}")),
    );
    line("active", text::count(snapshot.active));
    line("queued", text::count(snapshot.queued));
    line("first token", text::first_token(snapshot.first_token));
    line(
        "memory",
        snapshot
            .memory
            .as_ref()
            .map_or_else(|| text::UNAVAILABLE.into(), |m| text::memory(m).join(", ")),
    );
    line(
        "stays",
        if kept {
            format!("until `{COMMAND} stop`")
        } else {
            "until the app or `run` that started it quits".into()
        },
    );
    Ok(OK)
}

fn models(as_json: bool) -> Result<u8, Fail> {
    let (installed, running, downloads) = match attached()? {
        Some(mut session) => {
            call(&mut session, &Request::Rescan)?;
            let snapshot = ask_status(&mut session)?.snapshot;
            let running = !matches!(
                snapshot.state,
                EngineState::Stopped | EngineState::Attention { .. }
            );
            let running = snapshot.selected.filter(|_| running).map(|m| m.path);
            (snapshot.models, running, snapshot.downloads)
        }
        None => {
            let config = ServiceConfig::from_env().map_err(failed)?;
            let installed = qix_core::installed_models(&config.core.model_dirs);
            (installed, None, Vec::new())
        }
    };
    let rows = Catalog::compiled().model_list(&installed, machine::gpu_memory_limit());
    let is_running = |path: Option<&Path>| path.is_some() && path == running.as_deref();
    let loading = |name: &str| downloads.iter().find(|d| d.name == name && d.active());
    if as_json {
        // The Linux command's field names, then the ones only this build has.
        let rows: Vec<Value> = rows
            .iter()
            .map(|row| {
                let model = row.installed.as_ref();
                let missing = match row.fit {
                    Some(Fit::DoesNotFit { missing }) => Some(missing),
                    _ => None,
                };
                json!({
                    "name": row.name,
                    "hf_id": row.hf_id,
                    "architecture": row.architecture,
                    "gpus": "Apple silicon",
                    "installed": model.is_some(),
                    "running": is_running(model.map(|m| m.path.as_path())),
                    "path": model.map(|m| m.path.to_string_lossy()),
                    "bits": model.and_then(|m| m.bits),
                    "bytes": row.bytes,
                    "fit": row.fit.map(fit_word),
                    "missing_bytes": missing,
                    "download": loading(&row.name).map(text::download),
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&rows).unwrap_or_default()
        );
        return Ok(OK);
    }
    let head = ["NAME", "HUGGING FACE ID", "DOWNLOAD", "FIT", "ON THIS MAC"];
    let table: Vec<[String; 5]> = std::iter::once(head.map(str::to_string))
        .chain(rows.iter().map(|row| {
            let state = match &row.installed {
                Some(m) => {
                    let bits = m.bits.map_or_else(String::new, |b| format!(", {b}-bit"));
                    let running = if is_running(Some(&m.path)) {
                        ", running"
                    } else {
                        ""
                    };
                    format!("installed{bits}{running}")
                }
                None => loading(&row.name).map_or_else(
                    || "not installed".into(),
                    |d| format!("downloading, {}", text::download(d)),
                ),
            };
            [
                row.name.clone(),
                row.hf_id.clone().unwrap_or_else(|| "-".into()),
                row.bytes.map_or_else(|| "-".into(), text::size),
                text::fit(row.fit),
                state,
            ]
        }))
        .collect();
    let width = |i: usize| {
        table
            .iter()
            .map(|r| r[i].chars().count())
            .max()
            .unwrap_or(0)
    };
    let widths = [width(0), width(1), width(2), width(3)];
    for [name, id, size, fit, state] in &table {
        let [a, b, c, d] = widths;
        println!("{name:<a$}  {id:<b$}  {size:<c$}  {fit:<d$}  {state}");
    }
    Ok(OK)
}

/// The download of `name`, followed until it ends or Ctrl-C gives it up.
fn follow(session: &mut Session, name: &str) -> Result<u8, Fail> {
    session.send(&Request::Watch).map_err(failed)?;
    let terminal = std::io::stderr().is_terminal();
    let mut shown = String::new();
    let end_line = |shown: &str| {
        if terminal && !shown.is_empty() {
            eprintln!();
        }
    };
    loop {
        if qix_core::stop_signalled() {
            end_line(&shown);
            match call(session, &Request::Cancel(name.into()))? {
                Reply::Done { stopping: true, .. } => println!(
                    "Cancelled. What came stays: `{COMMAND} pull {name}` goes on from there, \
                     `{COMMAND} rm {name}` deletes it."
                ),
                _ => println!("{name} stays downloading for the others who asked."),
            }
            return Ok(FAILED);
        }
        let Some(Reply::Snapshot(snapshot)) = session
            .read(Some(Duration::from_millis(200)))
            .map_err(failed)?
        else {
            continue;
        };
        let Some(download) = snapshot.downloads.iter().find(|d| d.name == name) else {
            continue;
        };
        match &download.state {
            DownloadState::Done => {
                end_line(&shown);
                println!("Downloaded {name}. Start it with `{COMMAND} start {name}`.");
                return Ok(OK);
            }
            DownloadState::Failed(why) => {
                end_line(&shown);
                return Err(failed(why.clone()));
            }
            DownloadState::Cancelled => {
                end_line(&shown);
                return Err(failed(format!("The download of {name} was cancelled.")));
            }
            DownloadState::Waiting | DownloadState::Running => {
                let now = text::download(download);
                if terminal && now != shown {
                    eprint!("\r{now:<24}");
                    let _ = std::io::stderr().flush();
                    shown = now;
                }
            }
        }
    }
}

fn pull(name: &str) -> Result<u8, Fail> {
    // A name qix cannot download is a usage error, and needs no service.
    let name = Catalog::compiled()
        .offered(name)
        .map_err(wrong)?
        .name
        .clone();
    qix_core::catch_stop_signals();
    let mut session = open()?;
    call(&mut session, &Request::Rescan)?;
    match call(&mut session, &Request::Pull(name.clone()))? {
        Reply::Installed(folder) => {
            println!("{name} is on this Mac already: {}", shown(&folder));
            return Ok(OK);
        }
        Reply::Pulling {
            folder,
            bytes,
            present,
            free,
            fit,
            joined,
        } => {
            println!(
                "{name}: {} to download into {} ({} free). On this Mac it {}.",
                text::size(bytes),
                shown(&folder),
                text::size(free),
                match fit {
                    Some(Fit::Fits) => "fits".into(),
                    Some(Fit::Tight) => "is a tight fit".into(),
                    Some(Fit::DoesNotFit { .. }) => text::fit(fit),
                    None => "may or may not fit".into(),
                }
            );
            if joined {
                println!("It is downloading already; waiting for it.");
            } else if present > 0 {
                println!("{} is here from before.", text::size(present));
            }
        }
        Reply::Refused(why) => return Err(failed(why)),
        _ => return Err(failed("The qix service answered something else.")),
    }
    follow(&mut session, &name)
}

fn remove(name: &str, yes: bool) -> Result<u8, Fail> {
    let known = Catalog::compiled().find(name).map(|e| e.name.clone());
    let code = if known.is_some() { FAILED } else { USAGE_ERROR };
    let name = known.unwrap_or_else(|| name.to_string());
    let mut session = open()?;
    call(&mut session, &Request::Rescan)?;
    let ask = |yes| Request::Remove {
        name: name.clone(),
        yes,
    };
    let (folders, bytes) = match call(&mut session, &ask(false))? {
        Reply::Removable { folders, bytes } => (folders, bytes),
        Reply::Refused(why) => return Err(Fail(code, why)),
        _ => return Err(failed("The qix service answered something else.")),
    };
    if !yes {
        if !std::io::stdin().is_terminal() {
            return Err(wrong(format!(
                "`{COMMAND} rm` asks first; without a terminal type `{COMMAND} rm {name} --yes`."
            )));
        }
        let folders: Vec<String> = folders.iter().map(|f| shown(f)).collect();
        eprint!(
            "Delete {name} ({}) in {}? [y/N] ",
            text::size(bytes),
            folders.join(" and ")
        );
        let mut answer = String::new();
        let _ = std::io::stdin().read_line(&mut answer);
        if !matches!(answer.trim(), "y" | "Y" | "yes") {
            println!("Nothing was deleted.");
            return Ok(OK);
        }
    }
    match call(&mut session, &ask(true))? {
        Reply::Done { .. } => {
            println!("Deleted {name} ({}).", text::size(bytes));
            Ok(OK)
        }
        Reply::Refused(why) => Err(failed(why)),
        _ => Err(failed("The qix service answered something else.")),
    }
}

/// Many tools refuse to start with an empty key. An engine that asks for none takes any.
const NO_KEY: &str = "qix";

/// One word of a POSIX shell, whatever it holds.
fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', r"'\''"))
}

fn env() -> Result<u8, Fail> {
    let nothing = || {
        failed(format!(
            "No engine is running; type `{COMMAND} start` first."
        ))
    };
    let mut session = attached()?.ok_or_else(nothing)?;
    let snapshot = ask_status(&mut session)?.snapshot;
    // Only an engine that serves: the lines carry the key to that address.
    let serves = matches!(snapshot.state, EngineState::Ready | EngineState::Serving);
    let address = match snapshot.api_address {
        Some(address) if serves => address,
        _ if snapshot.state == EngineState::Stopped => return Err(nothing()),
        _ => {
            return Err(failed(format!(
                "The engine is not ready; try again when `{COMMAND} status` says Ready."
            )));
        }
    };
    let key = match call(&mut session, &Request::Key)? {
        Reply::Key(Some(key)) => key.expose().to_string(),
        Reply::Key(None) if !snapshot.key_required => NO_KEY.into(),
        _ => return Err(failed("The service gave no key.")),
    };
    println!("export OPENAI_BASE_URL={}", quoted(&address));
    println!("export OPENAI_API_KEY={}", quoted(&key));
    Ok(OK)
}

fn key_word(required: bool) -> &'static str {
    if required { "required" } else { "not needed" }
}

/// Says whether requests need the API key, or changes it.
fn key(on: Option<bool>) -> Result<u8, Fail> {
    let Some(on) = on else {
        let required = match attached()? {
            Some(mut session) => ask_status(&mut session)?.snapshot.key_required,
            None => service::key_required(&run_dir()?),
        };
        println!("API key: {}", key_word(required));
        return Ok(OK);
    };
    let mut session = open()?;
    let before = ask_status(&mut session)?.snapshot;
    match call(&mut session, &Request::RequireKey(on))? {
        Reply::Done { .. } => println!("API key: {}", key_word(on)),
        Reply::Refused(why) => return Err(failed(why)),
        _ => return Err(failed("The qix service answered something else.")),
    }
    let runs = !matches!(
        before.state,
        EngineState::Stopped | EngineState::Attention { .. }
    );
    if runs && before.key_required != on {
        println!(
            "The engine restarts. When it is ready, run `{COMMAND} env` again in your shells."
        );
    }
    Ok(OK)
}

fn logs() -> Result<u8, Fail> {
    match std::fs::read(service::log_path(&run_dir()?)) {
        Ok(bytes) => {
            let mut out = std::io::stdout().lock();
            for line in String::from_utf8_lossy(&bytes).lines() {
                // A pipe that closes early, as under `head`, is not an error.
                if writeln!(out, "{}", text::clean(line)).is_err() {
                    break;
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => eprintln!("No engine log yet."),
        Err(e) => return Err(failed(format!("cannot read the engine log: {e}."))),
    }
    Ok(OK)
}

fn doctor() -> Result<u8, Fail> {
    let config = ServiceConfig::from_env().map_err(failed)?;
    let mut code = OK;
    let mut report = |label: &str, found: Result<String, String>| {
        let (mark, value) = match found {
            Ok(value) => ("ok", value),
            Err(why) => {
                code = code.max(FAILED);
                ("FAIL", why)
            }
        };
        println!("{mark:<5}{label:<18}{}", text::clean(&value));
    };
    let unknown = || "cannot be read".to_string();
    report("chip", machine::chip().ok_or_else(unknown));
    report("macOS", machine::os_version().ok_or_else(unknown));
    report(
        "GPU memory limit",
        machine::gpu_memory_limit()
            .map(text::gigabytes)
            .ok_or_else(|| "Metal gives no device".into()),
    );
    let models = config.core.model_dirs.first().cloned().unwrap_or_default();
    report(
        "free disk",
        machine::free_disk(&models)
            .map(text::gigabytes)
            .ok_or_else(unknown),
    );
    let engine = &config.core.engine;
    let found = engine.is_file();
    report(
        "qix-engine",
        if found {
            std::process::Command::new(engine)
                .arg("--help")
                .output()
                .map_err(|e| format!("does not start: {e}"))
                .and_then(|out| {
                    if out.status.success() {
                        Ok("starts".into())
                    } else {
                        Err(format!("`--help` ended with {}", out.status))
                    }
                })
        } else {
            Err(text::ENGINE_MISSING.into())
        },
    );
    report(
        "service",
        match attach() {
            Ok(Some(session)) => Ok(format!("running, process {}", session.service_pid())),
            Ok(None) => Ok("not running; it starts when needed".into()),
            Err(e) => Err(e.sentence()),
        },
    );
    Ok(if found { code } else { NOT_FOUND })
}
