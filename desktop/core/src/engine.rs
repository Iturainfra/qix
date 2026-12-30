//! One `qix-engine` child process: how it is started, read and ended.

use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use crate::key::ApiKey;
use crate::log::Log;
use crate::sys;

/// stderr lines kept in memory.
const TAIL_LINES: usize = 200;
/// A line longer than this is cut.
const MAX_LINE_BYTES: usize = 16 * 1024;
/// The longest sentence of the engine that reaches the window.
const MAX_SENTENCE_CHARS: usize = 300;
/// How long the last output is waited for after the process ended.
const OUTPUT_GRACE: Duration = Duration::from_millis(500);

/// What the engine wrote so far.
#[derive(Default)]
pub(crate) struct Output {
    /// The port of the `listening` line.
    pub port: Option<u16>,
    /// The `loading` line's progress, 0.0 to 1.0.
    pub progress: Option<f32>,
    /// The `error` line's sentence.
    pub error: Option<String>,
    tail: VecDeque<String>,
    open_streams: u8,
    /// Cut out of every line, whatever the engine writes.
    secret: String,
    log: Option<Arc<Mutex<Log>>>,
}

pub(crate) struct Engine {
    child: Child,
    /// Held open for the life of the child, after the key line.
    _stdin: Option<ChildStdin>,
    output: Arc<Mutex<Output>>,
    reaped: bool,
}

impl Engine {
    /// Starts the engine. A key goes to it on stdin, never in an argument or a variable; with
    /// `None` it asks for none.
    pub fn spawn(
        program: &Path,
        model: &Path,
        port: u16,
        key: Option<&ApiKey>,
        log: Option<Arc<Mutex<Log>>>,
    ) -> io::Result<Self> {
        // A bare name would be looked up on PATH and handed the key.
        if !program.is_absolute() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the engine's path is not a full path",
            ));
        }
        let mut command = Command::new(program);
        command
            .arg("--model")
            .arg(model)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .arg("--exit-with-parent")
            .args(key.map(|_| "--api-key-stdin"))
            .env_remove("QIX_API_KEY")
            .env_remove("OPENAI_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = sys::spawn(&mut command)?;
        if let Some(log) = &log {
            lock_log(log).line(&format!("--- qix-engine started with {}", model.display()));
        }
        let output = Arc::new(Mutex::new(Output {
            secret: key.map(ApiKey::expose).unwrap_or_default().to_string(),
            log,
            ..Output::default()
        }));
        let mut stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        // Built first, so every error below ends the child when `engine` drops.
        let mut engine = Engine {
            child,
            _stdin: None,
            output,
            reaped: false,
        };
        if let Some(stream) = stdout {
            read_lines(stream, &engine.output, on_stdout)?;
        }
        if let Some(stream) = stderr {
            read_lines(stream, &engine.output, on_stderr)?;
        }
        if let (Some(pipe), Some(key)) = (stdin.as_mut(), key) {
            // A child that already ended gives EPIPE; its exit is what gets reported.
            let _ = pipe.write_all(format!("{}\n", key.expose()).as_bytes());
        }
        engine._stdin = stdin;
        Ok(engine)
    }

    pub fn output(&self) -> MutexGuard<'_, Output> {
        lock(&self.output)
    }

    /// Whether the process still runs.
    pub fn alive(&mut self) -> bool {
        // Reaping here is fine: the status is kept and `exited` returns it again.
        match self.child.try_wait() {
            Ok(None) => true,
            Ok(Some(_)) | Err(_) => {
                self.reaped = true;
                false
            }
        }
    }

    /// The exit status, once the process has ended.
    pub fn exited(&mut self) -> Option<ExitStatus> {
        // An error means the process is not ours to wait for any more, so it counts as ended.
        let status = match self.child.try_wait() {
            Ok(status) => status?,
            Err(_) => ExitStatus::default(),
        };
        self.reaped = true;
        // The last lines may still be in the pipes.
        let until = Instant::now() + OUTPUT_GRACE;
        while self.output().open_streams > 0 && Instant::now() < until {
            thread::sleep(Duration::from_millis(5));
        }
        Some(status)
    }

    /// SIGTERM: the engine finishes its requests and leaves.
    pub fn terminate(&mut self) {
        if self.reaped {
            return;
        }
        if let Ok(pid) = libc::pid_t::try_from(self.child.id()) {
            // SAFETY: the child is not reaped, so the pid is still ours.
            unsafe { libc::kill(pid, libc::SIGTERM) };
        }
    }

    /// SIGKILL, then reap.
    pub fn kill(&mut self) {
        if !self.reaped {
            let _ = self.child.kill();
            self.reaped = self.child.wait().is_ok();
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.kill();
    }
}

impl Output {
    /// The last thing the engine said about itself on stderr.
    pub fn last_complaint(&self) -> Option<String> {
        self.tail
            .iter()
            .rev()
            .find_map(|line| line.strip_prefix("qix-engine: "))
            .and_then(sentence)
    }
}

/// One line of text the window can show: no control characters, bounded.
fn sentence(text: &str) -> Option<String> {
    let clean: String = text
        .trim()
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(MAX_SENTENCE_CHARS)
        .collect();
    (!clean.is_empty()).then_some(clean)
}

fn lock(output: &Mutex<Output>) -> MutexGuard<'_, Output> {
    output.lock().unwrap_or_else(PoisonError::into_inner)
}

fn on_stdout(output: &mut Output, line: &str) {
    let Ok(event) = serde_json::from_str::<serde_json::Value>(line) else {
        return;
    };
    match event.get("event").and_then(|v| v.as_str()) {
        Some("loading") => {
            if let Some(p) = event.get("progress").and_then(|v| v.as_f64()) {
                output.progress = Some(p.clamp(0.0, 1.0) as f32);
            }
        }
        Some("listening") => {
            output.port = event
                .get("port")
                .and_then(|v| v.as_u64())
                .and_then(|p| u16::try_from(p).ok())
                .filter(|p| *p != 0);
        }
        Some("error") => {
            output.error = event
                .get("message")
                .and_then(|v| v.as_str())
                .and_then(sentence);
        }
        _ => {}
    }
}

fn lock_log(log: &Mutex<Log>) -> MutexGuard<'_, Log> {
    log.lock().unwrap_or_else(PoisonError::into_inner)
}

fn on_stderr(output: &mut Output, line: &str) {
    if let Some(log) = &output.log {
        lock_log(log).line(line);
    }
    if output.tail.len() == TAIL_LINES {
        output.tail.pop_front();
    }
    output.tail.push_back(line.to_string());
}

/// Reads a stream on its own thread until it closes, so the engine never blocks on a full pipe.
fn read_lines(
    stream: impl Read + Send + 'static,
    output: &Arc<Mutex<Output>>,
    on_line: fn(&mut Output, &str),
) -> io::Result<()> {
    let output = Arc::clone(output);
    lock(&output).open_streams += 1;
    thread::Builder::new()
        .name("qix-engine-output".into())
        .spawn(move || {
            let mut reader = BufReader::new(stream);
            let mut line = Vec::new();
            while let Ok(true) = read_line(&mut reader, &mut line) {
                let mut output = lock(&output);
                let text = String::from_utf8_lossy(&line);
                if !output.secret.is_empty() && text.contains(&output.secret) {
                    let clean = text.replace(&output.secret, "(key)");
                    on_line(&mut output, &clean);
                } else {
                    on_line(&mut output, &text);
                }
            }
            lock(&output).open_streams -= 1;
        })?;
    Ok(())
}

/// The next line into `line`, cut at `MAX_LINE_BYTES`. False at the end of the stream.
fn read_line(reader: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<bool> {
    line.clear();
    let mut any = false;
    loop {
        let chunk = match reader.fill_buf() {
            Ok(chunk) => chunk,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if chunk.is_empty() {
            return Ok(any);
        }
        any = true;
        let newline = chunk.iter().position(|&b| b == b'\n');
        let body = &chunk[..newline.unwrap_or(chunk.len())];
        let room = MAX_LINE_BYTES.saturating_sub(line.len());
        line.extend_from_slice(&body[..body.len().min(room)]);
        let used = newline.map_or(chunk.len(), |i| i + 1);
        reader.consume(used);
        if newline.is_some() {
            return Ok(true);
        }
    }
}
