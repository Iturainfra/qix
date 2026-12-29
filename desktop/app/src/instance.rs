//! One window per user, so there is one menu bar icon. The engine needs no guard here: the
//! background service holds it.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::PathBuf;

/// The open file holds the lock. The system drops it when the process ends.
pub fn lock() -> Result<File, String> {
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .ok_or("HOME is not set, so the lock file has no place")?;
    let folder = PathBuf::from(home).join("Library/Application Support/qix");
    fs::create_dir_all(&folder).map_err(|e| format!("cannot create the qix folder: {e}"))?;
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(folder.join("desktop.lock"))
        .map_err(|e| format!("cannot open the lock file: {e}"))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => {
            Err("qix is already running. Use its icon in the menu bar.".into())
        }
        Err(TryLockError::Error(e)) => Err(format!("cannot lock the lock file: {e}")),
    }
}
