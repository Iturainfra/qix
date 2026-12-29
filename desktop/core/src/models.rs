//! Finds the models on this Mac that the engine can run. It only reads.

use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::catalog::Catalog;
use crate::download;
use crate::state::LocalModel;
use crate::text;

/// Levels below a search folder; the hub cache needs three (repo, `snapshots`, revision).
const MAX_DEPTH: u32 = 3;
/// Folders visited in one search folder, so a huge tree cannot stall the core.
const MAX_FOLDERS: usize = 10_000;
/// `config.json` is a few kilobytes.
const MAX_CONFIG_BYTES: u64 = 1 << 20;

/// The app's own model folder and the Hugging Face hub cache.
pub fn default_model_dirs() -> Vec<PathBuf> {
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let hub = std::env::var_os("HF_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| home.as_ref().map(|h| h.join(".cache/huggingface")))
        .map(|h| h.join("hub"));
    own_model_dir().into_iter().chain(hub).collect()
}

/// The folder that is qix's own: downloads go here.
pub(crate) fn own_model_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty())?;
    Some(PathBuf::from(home).join("Library/Application Support/qix/models"))
}

/// [`scan`] with the catalogue built into this program.
pub fn installed(dirs: &[PathBuf]) -> Vec<LocalModel> {
    scan(dirs, Catalog::compiled())
}

/// Every runnable model under `dirs`, sorted by name. A missing folder is empty.
pub(crate) fn scan(dirs: &[PathBuf], catalog: &Catalog) -> Vec<LocalModel> {
    let mut found = Vec::new();
    for dir in dirs {
        let mut seen = HashSet::new();
        walk(dir, catalog, 0, &mut seen, &mut found);
    }
    found.sort_by(|a, b| (&a.name, a.bits, &a.path).cmp(&(&b.name, b.bits, &b.path)));
    found.dedup_by(|a, b| a.path == b.path);
    found
}

/// The model in this one folder, if qix can run it.
pub(crate) fn read_folder(dir: &Path, catalog: &Catalog) -> Option<LocalModel> {
    let folder = dir.file_name()?.to_str()?;
    read_model(dir, catalog, folder, marked(dir))
}

/// The hub id qix wrote into a folder it downloaded.
fn marked(dir: &Path) -> Option<String> {
    download::marked(dir).map(|(hf_id, _)| hf_id)
}

fn walk(
    dir: &Path,
    catalog: &Catalog,
    depth: u32,
    seen: &mut HashSet<PathBuf>,
    found: &mut Vec<LocalModel>,
) {
    // The canonical path stops a symlink that points back up the tree.
    let Ok(real) = fs::canonicalize(dir) else {
        return;
    };
    if seen.len() >= MAX_FOLDERS || !seen.insert(real) {
        return;
    }
    let folder = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    if let Some(repo) = folder.strip_prefix("models--") {
        // One entry per cached repository, not one per downloaded revision.
        // The cache's folder for "owner/name" is "models--owner--name".
        found.extend(hub_snapshot(dir, catalog, &repo.replacen("--", "/", 1)));
        return;
    }
    if let Some(model) = read_model(dir, catalog, folder, marked(dir)) {
        found.push(model);
        return;
    }
    if depth >= MAX_DEPTH {
        return;
    }
    for child in subfolders(dir) {
        // Hidden folders hold no models; an unfinished download is one.
        let hidden = child
            .file_name()
            .is_some_and(|n| n.as_encoded_bytes().starts_with(b"."));
        if !hidden {
            walk(&child, catalog, depth + 1, seen, found);
        }
    }
}

fn subfolders(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .take(MAX_FOLDERS)
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect()
}

/// The revision `refs/main` names, else the newest one that can run.
fn hub_snapshot(repo: &Path, catalog: &Catalog, id: &str) -> Option<LocalModel> {
    let name = id.rsplit('/').next().unwrap_or(id);
    let read = |dir: &Path| read_model(dir, catalog, name, Some(id.to_string()));
    let snapshots = repo.join("snapshots");
    let main = read_bounded(&repo.join("refs/main"), 128).map(|s| s.trim().to_string());
    let plain = |rev: &String| !rev.is_empty() && rev.bytes().all(|b| b.is_ascii_alphanumeric());
    if let Some(model) = main
        .filter(plain)
        .and_then(|rev| read(&snapshots.join(rev)))
    {
        return Some(model);
    }
    let mut revisions = subfolders(&snapshots);
    revisions.sort_by_key(|p| {
        fs::metadata(p)
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH)
    });
    revisions.iter().rev().find_map(|p| read(p))
}

/// A checkpoint in MLX's 4-bit or 8-bit format, of a family the Mac engine runs. `id` is the
/// repository the folder is known to hold; without one a folder is only its own name.
fn read_model(
    dir: &Path,
    catalog: &Catalog,
    folder: &str,
    id: Option<String>,
) -> Option<LocalModel> {
    let config = read_bounded(&dir.join("config.json"), MAX_CONFIG_BYTES)?;
    let config: serde_json::Value = serde_json::from_str(&config).ok()?;
    if !catalog.runs(config.get("model_type")?.as_str()?) {
        return None;
    }
    let bits = config.get("quantization")?.get("bits")?.as_u64()?;
    if bits != 4 && bits != 8 {
        return None;
    }
    if !dir.join("tokenizer.json").is_file() || !has_weights(dir) {
        return None;
    }
    let entry = id.and_then(|id| catalog.by_hub_id(&id));
    let name = match entry {
        Some(entry) => entry.name.clone(),
        None => {
            // A folder that only looks like a catalogue model keeps its whole name.
            let shown = display_name(folder, bits);
            match catalog.find(&shown) {
                Some(_) => folder.to_string(),
                None => shown,
            }
        }
    };
    Some(LocalModel {
        path: dir.to_path_buf(),
        name: text::clean(&name),
        bits: u32::try_from(bits).ok(),
        hf_id: entry.map(|e| e.hf_id.clone()),
    })
}

fn has_weights(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries
        .take(MAX_FOLDERS)
        .filter_map(Result::ok)
        .map(|e| e.path())
        .any(|p| p.extension().is_some_and(|x| x == "safetensors") && p.is_file())
}

/// The folder name without the "-4bit" the window shows from `bits`.
fn display_name(folder: &str, bits: u64) -> String {
    let suffix = format!("-{bits}bit");
    let cut = folder.len().saturating_sub(suffix.len());
    match (folder.get(..cut), folder.get(cut..)) {
        (Some(head), Some(tail)) if !head.is_empty() && tail.eq_ignore_ascii_case(&suffix) => {
            head.to_string()
        }
        _ => folder.to_string(),
    }
}

/// A small text file, or `None` when it is missing, too long or not UTF-8.
fn read_bounded(path: &Path, limit: u64) -> Option<String> {
    // `is_file` keeps a named pipe from blocking the open.
    if !path.is_file() {
        return None;
    }
    let mut text = String::new();
    fs::File::open(path)
        .ok()?
        .take(limit + 1)
        .read_to_string(&mut text)
        .ok()?;
    (text.len() as u64 <= limit).then_some(text)
}
