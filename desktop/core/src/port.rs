//! The one port the engine listens on. A coding tool keeps sending its key to the address it was
//! given, so the port is remembered, and while the service runs and no engine does, it is kept
//! bound here. Nothing holds it when no service runs: where a key is required, a remembered port
//! found taken then brings a new key, so the program that took it learns nothing that still works.

use std::fs;
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::sys;

/// Behind the number in the file: the key is still to be replaced.
const NEW_KEY: &str = "new-key";

/// What the user should know about the port.
enum Note {
    /// An earlier service lost the port to a stranger, and the key was not replaced yet.
    KeyDue,
    Moved {
        from: u16,
        to: u16,
        stranger: bool,
    },
}

pub(crate) struct Port {
    /// 0 until one is chosen.
    number: u16,
    /// The number the file holds: the address the user's tools were given.
    remembered: u16,
    holder: Option<OwnedFd>,
    file: Option<PathBuf>,
    engine: PathBuf,
    note: Option<Note>,
    new_key: bool,
}

impl Port {
    /// `wanted` wins over the number remembered in `file`; 0 asks for any. `engine` is this qix's
    /// engine program.
    pub fn new(wanted: u16, file: Option<PathBuf>, engine: PathBuf) -> Port {
        let text = file.as_ref().and_then(|f| fs::read_to_string(f).ok());
        let mut words = text.as_deref().unwrap_or_default().split_whitespace();
        let remembered = words.next().and_then(|n| n.parse().ok()).unwrap_or(0);
        let new_key = words.next() == Some(NEW_KEY);
        Port {
            number: if wanted != 0 { wanted } else { remembered },
            remembered,
            holder: None,
            file,
            engine,
            note: new_key.then_some(Note::KeyDue),
            new_key,
        }
    }

    /// Binds the port without listening. When another program has it, another one is taken.
    pub fn hold(&mut self) {
        if self.holder.is_some() {
            return;
        }
        let wanted = self.number;
        if wanted != 0
            && !answers(wanted)
            && let Ok((socket, _)) = sys::bind_only(wanted)
        {
            self.holder = Some(socket);
        } else if let Ok((socket, number)) = sys::bind_only(0) {
            if wanted != 0 {
                // Tools send their key to a remembered address. Our own engine may have it.
                let stranger = wanted == self.remembered && !ours(wanted, &self.engine);
                self.new_key |= stranger;
                self.note = Some(Note::Moved {
                    from: wanted,
                    to: number,
                    stranger,
                });
            }
            self.number = number;
            self.holder = Some(socket);
        } else {
            return;
        }
        self.remember();
    }

    fn remember(&mut self) {
        self.remembered = self.number;
        if let Some(file) = &self.file {
            let word = if self.new_key { NEW_KEY } else { "" };
            // Not remembered means another number next time, which the note would then say.
            let _ = fs::write(file, format!("{} {word}\n", self.number));
        }
    }

    /// Whether the key must be replaced before an engine starts with one.
    pub fn needs_new_key(&self) -> bool {
        self.new_key
    }

    pub fn key_replaced(&mut self) {
        self.new_key = false;
        self.remember();
    }

    /// Lets go, for the engine to bind. The number to give it; 0 lets it pick.
    pub fn release(&mut self) -> u16 {
        self.holder = None;
        self.number
    }

    /// `keyed`: the engine asks for the API key.
    pub fn note(&self, keyed: bool) -> Option<String> {
        match self.note.as_ref()? {
            Note::KeyDue => keyed.then(|| {
                "qix took a new API key, because another program had taken its port. Give your \
                 tools the new address and key."
                    .to_string()
            }),
            Note::Moved {
                from,
                to,
                stranger: true,
            } if keyed => Some(format!(
                "Port {from} was taken, so qix now uses {to} and a new API key. Give your tools \
                 the new address and key."
            )),
            Note::Moved { from, to, .. } => Some(format!(
                "Port {from} was taken, so qix now uses {to}. Point your tools at the new address."
            )),
        }
    }
}

/// Whether a program already listens there, on this address or on every address.
fn answers(number: u16) -> bool {
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, number));
    TcpStream::connect_timeout(&address, Duration::from_millis(100)).is_ok()
}

/// Whether every program listening there is this qix's engine. The system is asked; nothing is
/// sent to the port. Another user's program is not listed, so it is not ours.
fn ours(number: u16, engine: &Path) -> bool {
    let said = |program: &str, args: &[&str]| {
        let out = Command::new(program)
            .args(args)
            .env_clear()
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output();
        out.ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default()
    };
    let listening = format!("-iTCP:{number}");
    let pids = said("/usr/sbin/lsof", &["-nP", "-t", &listening, "-sTCP:LISTEN"]);
    let engine = engine.to_string_lossy();
    let mut pids = pids.split_whitespace().peekable();
    pids.peek().is_some()
        && pids.all(|pid| said("/bin/ps", &["-ww", "-o", "command=", "-p", pid]).contains(&*engine))
}
