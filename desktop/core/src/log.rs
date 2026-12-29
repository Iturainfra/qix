//! The engine's stderr in one file that stays small.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// Past this the older half is dropped.
const CAP_BYTES: u64 = 4 << 20;

pub(crate) struct Log {
    path: PathBuf,
    file: File,
    size: u64,
}

impl Log {
    /// Appends to `path`, which only its owner can read.
    pub fn open(path: &Path) -> io::Result<Log> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(path)?;
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        let size = file.metadata()?.len();
        Ok(Log {
            path: path.to_path_buf(),
            file,
            size,
        })
    }

    /// A full disk or a removed folder costs the line, nothing else.
    pub fn line(&mut self, text: &str) {
        if self.size > CAP_BYTES && self.halve().is_err() {
            return;
        }
        let text = crate::text::clean(text);
        let mut bytes = Vec::with_capacity(text.len() + 1);
        bytes.extend_from_slice(text.as_bytes());
        bytes.push(b'\n');
        if self.file.write_all(&bytes).is_ok() {
            self.size += bytes.len() as u64;
        }
    }

    fn halve(&mut self) -> io::Result<()> {
        let old = fs::read(&self.path)?;
        let from = old.len().saturating_sub(CAP_BYTES as usize / 2);
        let from = old[from..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(old.len(), |i| from + i + 1);
        self.file.set_len(0)?;
        self.file.write_all(&old[from..])?;
        self.size = (old.len() - from) as u64;
        Ok(())
    }
}
