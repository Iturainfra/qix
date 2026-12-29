//! Fetches a model the user chose: only the files its catalogue row lists, from the catalogue's
//! host, each checked against its size and SHA-256. The model is a hidden folder until all of it is
//! right, so nothing half-fetched or wrong is ever listed or run.
//!
//! A large file comes in spans, each over its own connection into its own part on disk. The parts are
//! joined in order and the whole is hashed then, so a wrong byte in any span is found.
//!
//! The transfer is the system's `/usr/bin/curl`, which verifies TLS against the system's trust. It
//! is given no redirect to follow: each one is read here and its host checked.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::catalog::{Catalog, Entry, Hub, ModelFile};
use crate::machine;
use crate::state::{Download, DownloadState};
use crate::sys;
use crate::text::{self, COMMAND};

const CURL: &str = "/usr/bin/curl";
/// In a folder qix downloaded. `rm` deletes no folder without it.
const MARKER: &str = ".qix-download.json";
/// Left free on the disk beyond the download.
const DISK_MARGIN: u64 = 1_000_000_000;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HOPS: u32 = 5;
/// Tries per file when the connection breaks; each continues where the last stopped.
const ATTEMPTS: u32 = 3;
const POLL: Duration = Duration::from_millis(200);
/// Connections for one large file. Measured on one home line (2026-12-29): 1 gave 55 MB/s, 4 gave 76,
/// and neither 8 nor 16 was better in both passes.
const SPANS: u64 = 4;

/// The only file names a download may write. A name from the list is never used as a path.
fn allowed(name: &str) -> bool {
    const NAMES: [&str; 15] = [
        "added_tokens.json",
        "chat_template.jinja",
        "chat_template.json",
        "config.json",
        "generation_config.json",
        "merges.txt",
        "model.safetensors",
        "model.safetensors.index.json",
        "preprocessor_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "video_preprocessor_config.json",
        "vocab.json",
    ];
    // model-00001-of-00003.safetensors
    let shard = |name: &str| {
        let numbers = name
            .strip_prefix("model-")?
            .strip_suffix(".safetensors")?
            .split_once("-of-")?;
        let five = |n: &str| n.len() == 5 && n.bytes().all(|b| b.is_ascii_digit());
        Some(five(numbers.0) && five(numbers.1))
    };
    NAMES.contains(&name) || shard(name) == Some(true)
}

/// A single folder name, or a part of a URL: letters, digits, `.`, `-`, `_`, not starting with a dot.
fn plain(part: &str) -> bool {
    !part.is_empty()
        && !part.starts_with('.')
        && part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

/// Refuses a row that could write outside its folder or check nothing.
fn check(entry: &Entry) -> Result<(), String> {
    let bad = |what: &str| {
        Err(format!(
            "qix will not download {}: its list names {what}.",
            entry.name
        ))
    };
    if !plain(entry.folder()) || !entry.hf_id.split('/').all(plain) || !plain(&entry.revision) {
        return bad("a repository that is not a plain name");
    }
    for (i, file) in entry.files.iter().enumerate() {
        if !allowed(&file.name) {
            return bad("a file that is not a model's");
        }
        let hex = file.sha256.len() == 64 && file.sha256.bytes().all(|b| b.is_ascii_hexdigit());
        if !hex || file.bytes == 0 || entry.files[..i].iter().any(|f| f.name == file.name) {
            return bad("a file twice, or one without a size and a SHA-256");
        }
    }
    if entry.files.is_empty() {
        return bad("no file");
    }
    Ok(())
}

/// True for a real folder of this user, false when nothing is there.
fn own_folder(path: &Path) -> Result<bool, String> {
    match fs::symlink_metadata(path) {
        Ok(about) if about.is_dir() && about.uid() == sys::user_id() => Ok(true),
        Ok(_) => Err(format!(
            "qix will not use {}: it is a link, a file or another user's folder.",
            path.display()
        )),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("cannot look at {}: {e}.", path.display())),
    }
}

/// The length of a regular file; a link or anything else there counts as nothing.
fn file_length(path: &Path) -> Option<u64> {
    let about = fs::symlink_metadata(path).ok()?;
    about.is_file().then_some(about.len())
}

/// The hub id in the marker of a folder qix downloaded.
pub(crate) fn marked(folder: &Path) -> Option<(String, String)> {
    let path = folder.join(MARKER);
    file_length(&path).filter(|&n| n < 4096)?;
    let marker: Value = serde_json::from_str(&fs::read_to_string(path).ok()?).ok()?;
    let text = |name: &str| Some(marker.get(name)?.as_str()?.to_string());
    Some((text("hf_id")?, text("revision")?))
}

fn partial_folder(dir: &Path, entry: &Entry) -> PathBuf {
    dir.join(format!(".{}.partial", entry.folder()))
}

/// The part of span `i`. The first one becomes the whole file.
fn part_name(file: &str, i: u64) -> String {
    match i {
        0 => format!("{file}.part"),
        _ => format!("{file}.part{i}"),
    }
}

/// Bytes `start..end` of a file, which span `index` fetches.
#[derive(Clone, Copy, Debug)]
struct Span {
    index: u64,
    start: u64,
    end: u64,
}

impl Span {
    fn length(self) -> u64 {
        self.end - self.start
    }
}

/// The spans of a file. They depend only on its size, so a later attempt finds the same ones.
fn spans(hub: &Hub, bytes: u64) -> Vec<Span> {
    let count = match bytes >= hub.split_from.max(SPANS) {
        true => SPANS,
        false => 1,
    };
    let at = |i: u64| (u128::from(bytes) * u128::from(i) / u128::from(count)) as u64;
    (0..count)
        .map(|index| Span {
            index,
            start: at(index),
            end: at(index + 1),
        })
        .collect()
}

/// Bytes that `file` and its parts take on disk in `partial`. A join that was cut off leaves more
/// than the file's own length.
fn on_disk(partial: &Path, file: &ModelFile) -> u64 {
    let parts = (0..SPANS).map(|i| part_name(&file.name, i));
    std::iter::once(file.name.clone())
        .chain(parts)
        .filter_map(|name| file_length(&partial.join(name)))
        .sum()
}

/// Disk space a download still takes at its largest, with `there` bytes of it on disk already.
fn still_needed(hub: &Hub, files: &[ModelFile], there: u64) -> u64 {
    let bytes: u64 = files.iter().map(|f| f.bytes).sum();
    // While the parts of a file are joined, its largest later one is on disk twice.
    let later = files.iter().flat_map(|f| spans(hub, f.bytes));
    let twice = later.filter(|s| s.index > 0).map(Span::length).max();
    (bytes + twice.unwrap_or(0)).saturating_sub(there)
}

/// What a download will do.
#[derive(Debug)]
pub(crate) struct Plan {
    /// Where the model will be.
    pub folder: PathBuf,
    pub bytes: u64,
    /// Bytes an earlier attempt left.
    pub present: u64,
    pub free: u64,
}

/// Looks before anything is fetched: the folders, what is already there and the free disk space.
/// `Ok(None)` when qix has downloaded this revision already.
pub(crate) fn plan(hub: &Hub, entry: &Entry, dir: &Path) -> Result<Option<Plan>, String> {
    check(entry)?;
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}.", dir.display()))?;
    if !own_folder(dir)? {
        return Err(format!("cannot create {}.", dir.display()));
    }
    let folder = dir.join(entry.folder());
    if fs::symlink_metadata(&folder).is_ok() {
        let ours = marked(&folder) == Some((entry.hf_id.clone(), entry.revision.clone()));
        if own_folder(&folder)? && ours {
            return Ok(None);
        }
        return Err(format!(
            "{} is there already and qix will not write over it: move it away, then type \
             `{COMMAND} pull {}`.",
            folder.display(),
            entry.name
        ));
    }
    let partial = partial_folder(dir, entry);
    let there: Vec<u64> = match own_folder(&partial)? {
        true => entry.files.iter().map(|f| on_disk(&partial, f)).collect(),
        false => Vec::new(),
    };
    let present = entry.files.iter().zip(&there);
    let present = present.map(|(f, there)| f.bytes.min(*there)).sum();
    let bytes = entry.bytes();
    let free = machine::free_disk(dir).unwrap_or(0);
    let need = still_needed(hub, &entry.files, there.iter().sum());
    if free < need.saturating_add(DISK_MARGIN) {
        return Err(format!(
            "Not enough free disk space for {}: it needs {} and {} to spare, and {} is free.",
            entry.name,
            text::size(need),
            text::size(DISK_MARGIN),
            text::size(free)
        ));
    }
    Ok(Some(Plan {
        folder,
        bytes,
        present,
        free,
    }))
}

/// Why a download did not finish.
#[derive(Debug)]
enum Fail {
    Cancelled,
    /// The connection broke: worth another try, and the part stays.
    Interrupted(String),
    /// Nothing to retry now; the part stays.
    Failed(String),
    /// What the server sent cannot be trusted: that file's parts are deleted.
    Refused(String),
    /// The server sends whole files only.
    NoRanges,
}

fn disk(path: &Path) -> impl Fn(io::Error) -> Fail + '_ {
    move |e| Fail::Failed(format!("cannot write {}: {e}.", path.display()))
}

/// Ends a transfer: the user cancelled, or another span of the same file failed.
#[derive(Clone, Copy)]
struct Stop<'a> {
    user: &'a AtomicBool,
    file: &'a AtomicBool,
}

impl Stop<'_> {
    fn file_failed(self) {
        self.file.store(true, Ordering::SeqCst);
    }

    fn check(self) -> Result<(), Fail> {
        match self.user.load(Ordering::SeqCst) || self.file.load(Ordering::SeqCst) {
            true => Err(Fail::Cancelled),
            false => Ok(()),
        }
    }
}

struct Fetch<'a> {
    hub: &'a Hub,
    entry: &'a Entry,
    cancelled: &'a AtomicBool,
}

impl Fetch<'_> {
    fn check_cancelled(&self) -> Result<(), Fail> {
        match self.cancelled.load(Ordering::SeqCst) {
            true => Err(Fail::Cancelled),
            false => Ok(()),
        }
    }

    /// The whole model: every file, then the marker, then the folder gets its name.
    fn model(&self, dir: &Path, progress: &mut dyn FnMut(u64)) -> Result<(), Fail> {
        let Some(plan) = plan(self.hub, self.entry, dir).map_err(Fail::Failed)? else {
            return Ok(());
        };
        let partial = partial_folder(dir, self.entry);
        if !own_folder(&partial).map_err(Fail::Failed)? {
            fs::create_dir(&partial).map_err(disk(&partial))?;
        }
        self.files(&partial, progress).and_then(|()| {
            let marker = json!({
                "name": self.entry.name,
                "hf_id": self.entry.hf_id,
                "revision": self.entry.revision,
            });
            let path = partial.join(MARKER);
            let _ = fs::remove_file(&path);
            fs::write(&path, marker.to_string()).map_err(disk(&path))?;
            if fs::symlink_metadata(&plan.folder).is_ok() {
                return Err(Fail::Failed(format!(
                    "{} appeared during the download, so qix left it alone.",
                    plan.folder.display()
                )));
            }
            fs::rename(&partial, &plan.folder).map_err(disk(&plan.folder))
        })
    }

    fn files(&self, partial: &Path, progress: &mut dyn FnMut(u64)) -> Result<(), Fail> {
        let mut before = 0;
        for file in &self.entry.files {
            self.file(partial, file, &mut |n| progress(before + n))?;
            before += file.bytes;
        }
        Ok(())
    }

    fn wrong_hash(&self, file: &ModelFile) -> Fail {
        Fail::Refused(format!(
            "{} from the server does not match its checksum, so qix deleted that file; the \
             finished files of {} stay.",
            file.name, self.entry.name
        ))
    }

    fn file(
        &self,
        partial: &Path,
        file: &ModelFile,
        progress: &mut dyn FnMut(u64),
    ) -> Result<(), Fail> {
        let whole = partial.join(&file.name);
        // A file an earlier attempt finished is checked again, or fetched again.
        if file_length(&whole) == Some(file.bytes) {
            let mut hash = Sha256::new();
            let mut open = File::open(&whole).map_err(disk(&whole))?;
            self.hash_into(&mut open, &mut hash)?;
            if hex(hash) == file.sha256 {
                progress(file.bytes);
                return Ok(());
            }
        }
        if fs::symlink_metadata(&whole).is_ok() {
            fs::remove_file(&whole).map_err(disk(&whole))?;
        }
        let mut spans = spans(self.hub, file.bytes);
        let mut got = self.fetch(partial, file, &spans, progress);
        if matches!(got, Err(Fail::NoRanges)) {
            self.remove_parts(partial, file)?;
            spans = vec![Span {
                index: 0,
                start: 0,
                end: file.bytes,
            }];
            got = self.fetch(partial, file, &spans, progress);
        }
        let joined = got.and_then(|()| self.join(partial, file, &spans));
        if let Err(Fail::Refused(_)) = joined {
            self.remove_parts(partial, file)?;
        }
        joined?;
        progress(file.bytes);
        fs::rename(partial.join(part_name(&file.name, 0)), &whole).map_err(disk(&whole))
    }

    fn remove_parts(&self, partial: &Path, file: &ModelFile) -> Result<(), Fail> {
        for path in (0..SPANS).map(|i| partial.join(part_name(&file.name, i))) {
            match fs::remove_file(&path) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(disk(&path)(e)),
                _ => {}
            }
        }
        Ok(())
    }

    /// Every span into its part, all at once.
    fn fetch(
        &self,
        partial: &Path,
        file: &ModelFile,
        spans: &[Span],
        progress: &mut dyn FnMut(u64),
    ) -> Result<(), Fail> {
        self.undo_join(partial, file, spans)?;
        let failed = AtomicBool::new(false);
        let done: Vec<AtomicU64> = spans.iter().map(|_| AtomicU64::new(0)).collect();
        let total = || done.iter().map(|d| d.load(Ordering::Relaxed)).sum::<u64>();
        let stop = Stop {
            user: self.cancelled,
            file: &failed,
        };
        let results: Vec<Result<(), Fail>> = thread::scope(|scope| {
            let start = |(&span, done)| {
                let run = move || {
                    let result = self.span(partial, file, span, stop, done);
                    if result.is_err() {
                        stop.file_failed();
                    }
                    result
                };
                let thread = thread::Builder::new().spawn_scoped(scope, run);
                thread.map_err(|e| {
                    stop.file_failed();
                    Fail::Failed(format!("cannot start a part of the download: {e}."))
                })
            };
            let threads: Vec<_> = spans.iter().zip(&done).map(start).collect();
            while threads.iter().flatten().any(|t| !t.is_finished()) {
                thread::sleep(POLL / 4);
                progress(total());
            }
            let gone = || Err(Fail::Failed("a part of the download stopped.".into()));
            threads
                .into_iter()
                .map(|t| t.and_then(|t| t.join().unwrap_or_else(|_| gone())))
                .collect()
        });
        self.check_cancelled()?;
        // The span that failed says why; the ones it stopped say only that they were stopped.
        let mut errors: Vec<Fail> = results.into_iter().filter_map(Result::err).collect();
        let first = errors.iter().position(|e| !matches!(e, Fail::Cancelled));
        match errors.is_empty() {
            true => Ok(()),
            false => Err(errors.swap_remove(first.unwrap_or(0))),
        }
    }

    /// A join that was cut off left the first part longer than its span. What was added is still in
    /// its own part, except for the spans whose part is gone: those are only here.
    fn undo_join(&self, partial: &Path, file: &ModelFile, spans: &[Span]) -> Result<(), Fail> {
        let first = partial.join(part_name(&file.name, 0));
        let Some(length) = file_length(&first) else {
            return Ok(());
        };
        let part = |span: &Span| partial.join(part_name(&file.name, span.index));
        let joined = |span: &&Span| {
            span.index > 0 && span.end <= length && fs::symlink_metadata(part(span)).is_err()
        };
        let keep = 1 + spans.iter().skip(1).take_while(joined).count();
        let end = spans[keep - 1].end;
        if length > end {
            let open = OpenOptions::new()
                .write(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&first)
                .map_err(disk(&first))?;
            open.set_len(end).map_err(disk(&first))?;
        }
        Ok(())
    }

    /// One span, tried again when the connection breaks.
    fn span(
        &self,
        partial: &Path,
        file: &ModelFile,
        span: Span,
        stop: Stop,
        done: &AtomicU64,
    ) -> Result<(), Fail> {
        let first = partial.join(part_name(&file.name, 0));
        if span.index > 0 && file_length(&first).is_some_and(|n| n >= span.end) {
            done.store(span.length(), Ordering::Relaxed);
            return Ok(());
        }
        let part = partial.join(part_name(&file.name, span.index));
        let mut attempt = 1;
        loop {
            match self.attempt(&part, file, span, stop, done) {
                Err(Fail::Interrupted(why)) if attempt < ATTEMPTS => {
                    eprintln!("qix: {}: {why}; trying again", file.name);
                    let again = Instant::now() + Duration::from_secs(1);
                    while Instant::now() < again {
                        stop.check()?;
                        thread::sleep(POLL);
                    }
                    attempt += 1;
                }
                other => return other,
            }
        }
    }

    /// Adds the later parts to the first one, in order, and checks the whole.
    fn join(&self, partial: &Path, file: &ModelFile, spans: &[Span]) -> Result<(), Fail> {
        let first = partial.join(part_name(&file.name, 0));
        let mut out = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&first)
            .map_err(disk(&first))?;
        let mut hash = Sha256::new();
        let mut have = self.hash_into(&mut out, &mut hash)?;
        let mut buffer = vec![0u8; 1 << 20];
        for span in spans.iter().skip(1) {
            if span.end <= have {
                continue;
            }
            let path = partial.join(part_name(&file.name, span.index));
            if span.start != have || file_length(&path) != Some(span.length()) {
                break;
            }
            let mut part = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&path)
                .map_err(disk(&path))?;
            loop {
                self.check_cancelled()?;
                let n = part.read(&mut buffer).map_err(disk(&path))?;
                if n == 0 {
                    break;
                }
                out.write_all(&buffer[..n]).map_err(disk(&first))?;
                hash.update(&buffer[..n]);
            }
            // On the disk before its only other copy goes.
            out.sync_all().map_err(disk(&first))?;
            fs::remove_file(&path).map_err(disk(&path))?;
            have = span.end;
        }
        if have != file.bytes {
            return Err(Fail::Failed(format!(
                "a part of {} is missing or changed on disk.",
                file.name
            )));
        }
        match hex(hash) == file.sha256 {
            true => out.sync_all().map_err(disk(&first)),
            false => Err(self.wrong_hash(file)),
        }
    }

    fn hash_into(&self, file: &mut File, hash: &mut Sha256) -> Result<u64, Fail> {
        let mut buffer = vec![0u8; 1 << 20];
        let mut total = 0;
        loop {
            self.check_cancelled()?;
            let n = file
                .read(&mut buffer)
                .map_err(|e| Fail::Failed(format!("cannot read the part on disk: {e}.")))?;
            if n == 0 {
                return Ok(total);
            }
            hash.update(&buffer[..n]);
            total += n as u64;
        }
    }

    /// One transfer of `span` into `part`, continuing what is there.
    fn attempt(
        &self,
        part: &Path,
        file: &ModelFile,
        span: Span,
        stop: Stop,
        done: &AtomicU64,
    ) -> Result<(), Fail> {
        if fs::symlink_metadata(part).is_ok() && file_length(part).is_none() {
            fs::remove_file(part).map_err(disk(part))?;
        }
        let mut out = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o644)
            .custom_flags(libc::O_NOFOLLOW)
            .open(part)
            .map_err(disk(part))?;
        let start_over = |out: &mut File| {
            out.set_len(0)
                .and_then(|()| out.seek(SeekFrom::Start(0)))
                .map_err(disk(part))
        };
        let mut have = out.seek(SeekFrom::End(0)).map_err(disk(part))?;
        // The first part may hold later spans already: a join that was cut off.
        if have >= span.length() && (span.index == 0 || have == span.length()) {
            done.store(span.length(), Ordering::Relaxed);
            return Ok(());
        }
        if have > span.length() {
            start_over(&mut out)?;
            have = 0;
        }
        done.store(have, Ordering::Relaxed);
        let url = format!(
            "{}/{}/resolve/{}/{}",
            self.hub.url, self.entry.hf_id, self.entry.revision, file.name
        );
        let whole = span.length() == file.bytes;
        let from = span.start + have;
        // The last byte is named only when the file goes on after this span.
        let range = match (from, span.end == file.bytes) {
            (0, true) => None,
            (_, true) => Some(format!("{from}-")),
            (_, false) => Some(format!("{from}-{}", span.end - 1)),
        };
        let mut answer = self.request(&url, range.as_deref(), file, stop)?;
        match answer.status {
            200 if whole => {
                start_over(&mut out)?;
                have = 0;
            }
            200 => return Err(Fail::NoRanges),
            206 if range.is_some()
                && answer.header("content-range")
                    == Some(format!("bytes {from}-{}/{}", span.end - 1, file.bytes)) => {}
            206 | 416 => {
                start_over(&mut out)?;
                return Err(Fail::Interrupted(
                    "the server did not continue the file".into(),
                ));
            }
            status @ (429 | 500..=599) => {
                return Err(Fail::Interrupted(format!("the server answered {status}")));
            }
            status => {
                return Err(Fail::Failed(format!(
                    "The server answered {status} for {}.",
                    file.name
                )));
            }
        }
        let mut chunk = std::mem::take(&mut answer.body);
        loop {
            if !chunk.is_empty() {
                have += chunk.len() as u64;
                if have > span.length() {
                    return Err(Fail::Refused(format!(
                        "The server sent more than {} should hold, so qix deleted that file; \
                         the finished files of {} stay.",
                        file.name, self.entry.name
                    )));
                }
                out.write_all(&chunk).map_err(disk(part))?;
                done.store(have, Ordering::Relaxed);
            }
            if !answer.read(&mut chunk, stop)? {
                break;
            }
        }
        match have < span.length() {
            true => Err(Fail::Interrupted(answer.why())),
            false => Ok(()),
        }
    }

    /// Asks for `url`, or `range` of it, following only redirects the catalogue allows.
    fn request(
        &self,
        url: &str,
        range: Option<&str>,
        file: &ModelFile,
        stop: Stop,
    ) -> Result<Answer, Fail> {
        let mut url = url.to_string();
        for _ in 0..MAX_HOPS {
            let answer = Answer::ask(self.hub, &url, range, stop)?;
            if !(300..400).contains(&answer.status) {
                return Ok(answer);
            }
            let Some(location) = answer.header("location") else {
                return Err(Fail::Failed("The server redirected to nowhere.".into()));
            };
            // Nothing came from there, so what is on disk stays.
            url = self.hub.redirect(&url, &location).map_err(|host| {
                Fail::Failed(format!(
                    "The server sent {} on to {host}, which qix does not allow, so it stopped the \
                     download of {}.",
                    file.name, self.entry.name
                ))
            })?;
        }
        Err(Fail::Failed("The server redirected too many times.".into()))
    }
}

fn hex(hash: Sha256) -> String {
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Plain http is for a server on this machine; everything else is https.
fn scheme(hub: &Hub) -> &'static str {
    match hub.url.starts_with("http://127.0.0.1:") {
        true => "http",
        false => "https",
    }
}

/// "host" or "host:port" of a URL with this scheme.
fn authority<'a>(url: &'a str, scheme: &str) -> Option<&'a str> {
    let rest = url.strip_prefix(scheme)?.strip_prefix("://")?;
    rest.split(['/', '?', '#']).next()
}

impl Hub {
    /// The URL that a redirect from `from` to `location` leads to, or what is not allowed about it.
    pub fn redirect(&self, from: &str, location: &str) -> Result<String, String> {
        let shown = |text: &str| -> String {
            let printable = text.chars().filter(char::is_ascii_graphic);
            printable.take(60).collect()
        };
        if location
            .bytes()
            .any(|b| b <= b' ' || b >= 0x7f || b == b'\\')
        {
            return Err(format!("an address qix cannot read ({})", shown(location)));
        }
        let scheme = scheme(self);
        if location.starts_with('/') && !location.starts_with("//") {
            let here = authority(from, scheme).ok_or_else(|| shown(from))?;
            return Ok(format!("{scheme}://{here}{location}"));
        }
        let Some(there) = authority(location, scheme) else {
            return Err(format!(
                "an address that is not {scheme} ({})",
                shown(location)
            ));
        };
        let home = authority(&self.url, scheme) == Some(there);
        let mut listed = self.redirect_domains.iter();
        let allowed = match scheme {
            // The test server on 127.0.0.1: exactly the hosts listed, port and all.
            "http" => listed.any(|host| host == there),
            _ => listed.any(|domain| under(there, domain)),
        };
        match home || allowed {
            true => Ok(location.to_string()),
            false => Err(shown(there)),
        }
    }
}

/// True when `host` is `domain` or a name below it. A port, or a user name before an `@`, makes it
/// false: neither is part of a host name.
fn under(host: &str, domain: &str) -> bool {
    let label =
        |l: &str| !l.is_empty() && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
    let host = host.to_ascii_lowercase();
    host.split('.').all(label)
        && host
            .strip_suffix(domain)
            .is_some_and(|above| above.is_empty() || above.ends_with('.'))
}

/// One curl process and what it has said.
struct Answer {
    child: Child,
    out: ChildStdout,
    status: u16,
    headers: Vec<(String, String)>,
    /// What came after the headers in the same read.
    body: Vec<u8>,
}

impl Drop for Answer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Answer {
    fn ask(hub: &Hub, url: &str, range: Option<&str>, stop: Stop) -> Result<Answer, Fail> {
        let scheme = scheme(hub);
        let mut command = Command::new(CURL);
        // `-q` comes first: no curlrc, so no header or token of the user's is added.
        command.args(["-q", "--silent", "--show-error", "--include", "--globoff"]);
        // Unbuffered, so what arrived is on disk when a transfer is cut off.
        command.args([
            "--suppress-connect-headers",
            "--max-redirs",
            "0",
            "--no-buffer",
        ]);
        command.args(["--user-agent", "qix", "--connect-timeout", "30"]);
        // A server that sends nothing for a minute is given up on.
        command.args(["--speed-limit", "1", "--speed-time", "60"]);
        command.args(["--proto", &format!("={scheme}")]);
        if scheme == "http" {
            command.args(["--noproxy", "*"]);
        }
        if let Some(range) = range {
            command.args(["--range", range]);
        }
        command.arg("--").arg(url).env_clear();
        for name in [
            "https_proxy",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "no_proxy",
        ] {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        command
            .current_dir("/")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = sys::spawn(&mut command)
            .map_err(|e| Fail::Failed(format!("cannot run {CURL}: {e}.")))?;
        let Some(out) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Fail::Failed("cannot read from curl.".into()));
        };
        let mut answer = Answer {
            child,
            out,
            status: 0,
            headers: Vec::new(),
            body: Vec::new(),
        };
        let mut seen: Vec<u8> = Vec::new();
        let mut chunk = Vec::new();
        loop {
            if let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&seen[..end]).into_owned();
                seen.drain(..end + 4);
                let mut lines = head.split("\r\n");
                let status = lines.next().and_then(|l| l.split_whitespace().nth(1));
                let status: u16 = status.and_then(|s| s.parse().ok()).unwrap_or(0);
                // An interim answer is followed by the real one.
                if (100..200).contains(&status) {
                    continue;
                }
                answer.status = status;
                answer.headers = lines
                    .filter_map(|line| line.split_once(':'))
                    .map(|(k, v)| (k.to_ascii_lowercase(), v.trim().to_string()))
                    .collect();
                answer.body = seen;
                return Ok(answer);
            }
            if seen.len() > MAX_HEADER_BYTES {
                return Err(Fail::Failed("The server's headers are too long.".into()));
            }
            if !answer.read(&mut chunk, stop)? {
                return Err(Fail::Interrupted(answer.why()));
            }
            seen.extend_from_slice(&chunk);
        }
    }

    fn header(&self, name: &str) -> Option<String> {
        let found = self.headers.iter().find(|(k, _)| k == name);
        found.map(|(_, v)| v.clone())
    }

    /// The next bytes into `chunk`; false at the end.
    fn read(&mut self, chunk: &mut Vec<u8>, stop: Stop) -> Result<bool, Fail> {
        loop {
            stop.check()?;
            if !sys::wait_readable(&self.out, POLL) {
                continue;
            }
            chunk.resize(256 * 1024, 0);
            match self.out.read(chunk) {
                Ok(n) => {
                    chunk.truncate(n);
                    return Ok(n > 0);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(Fail::Interrupted(format!("cannot read from curl: {e}"))),
            }
        }
    }

    /// What curl says about a transfer that ended early.
    fn why(&mut self) -> String {
        let mut said = String::new();
        if let Some(stderr) = self.child.stderr.take() {
            let _ = self.child.wait();
            let _ = stderr.take(512).read_to_string(&mut said);
        }
        let first = said.lines().next().unwrap_or_default();
        match first.split_once(") ") {
            Some((_, why)) => why.to_string(),
            None => "the connection broke".into(),
        }
    }
}

/// What `rm` deletes in one folder qix made: the files qix put there, and nothing else.
pub(crate) struct Removal {
    pub folder: PathBuf,
    /// Each with its size.
    pub files: Vec<(PathBuf, u64)>,
}

/// The folders of `entry` that qix made under `dir`: the model and what a download left.
pub(crate) fn removable(entry: &Entry, dir: &Path) -> Result<Vec<Removal>, String> {
    let mut folders = Vec::new();
    if !plain(entry.folder()) || !own_folder(dir)? {
        return Ok(Vec::new());
    }
    let folder = dir.join(entry.folder());
    let ours = marked(&folder).is_some_and(|(hf_id, _)| hf_id == entry.hf_id);
    if ours && own_folder(&folder)? {
        folders.push(folder);
    }
    let partial = partial_folder(dir, entry);
    if own_folder(&partial)? {
        folders.push(partial);
    }
    let names: Vec<String> = entry
        .files
        .iter()
        .filter(|f| allowed(&f.name))
        .flat_map(|f| {
            let parts = (0..SPANS).map(|i| part_name(&f.name, i));
            parts.chain([f.name.clone()])
        })
        // Finder writes the last one into any folder it shows.
        .chain([MARKER.to_string(), ".DS_Store".to_string()])
        .collect();
    Ok(folders
        .into_iter()
        .map(|folder| {
            let files = names
                .iter()
                .map(|name| folder.join(name))
                .filter_map(|path| file_length(&path).map(|bytes| (path, bytes)))
                .collect();
            Removal { folder, files }
        })
        .collect())
}

/// Deletes the files, then each folder if that emptied it. Returns the folders that stay, each
/// with what else is in it.
pub(crate) fn delete(removals: &[Removal]) -> Result<Vec<(PathBuf, Vec<String>)>, String> {
    let failed = |path: &Path, e: io::Error| format!("cannot delete {}: {e}.", path.display());
    let mut stay = Vec::new();
    for removal in removals {
        for (file, _) in &removal.files {
            fs::remove_file(file).map_err(|e| failed(file, e))?;
        }
        if let Err(e) = fs::remove_dir(&removal.folder) {
            let mut names: Vec<String> = fs::read_dir(&removal.folder)
                .map_err(|e| failed(&removal.folder, e))?
                .filter_map(Result::ok)
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect();
            if names.is_empty() {
                return Err(failed(&removal.folder, e));
            }
            names.sort();
            stay.push((removal.folder.clone(), names));
        }
    }
    Ok(stay)
}

#[derive(Default)]
struct State {
    list: Vec<Download>,
    queue: VecDeque<Entry>,
    running: Option<String>,
    /// Downloads that have ended, so the caller knows to look at the folders again.
    ended: u64,
    closing: bool,
}

#[derive(Default)]
struct Work {
    state: Mutex<State>,
    wake: Condvar,
    /// Stops the running download.
    stop: AtomicBool,
}

impl Work {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set(&self, name: &str, change: impl FnOnce(&mut Download)) {
        if let Some(download) = self.state().list.iter_mut().find(|d| d.name == name) {
            change(download);
        }
    }
}

/// The downloads of one core: one runs, the others wait.
pub(crate) struct Downloads {
    work: Arc<Work>,
    hub: Hub,
    dir: Option<PathBuf>,
    worker: Option<JoinHandle<()>>,
}

impl Downloads {
    pub fn new(catalog: &Catalog, dir: Option<PathBuf>) -> Downloads {
        Downloads {
            work: Arc::default(),
            hub: catalog.hub.clone(),
            dir,
            worker: None,
        }
    }

    /// Queues `entry`; asking again for one that runs or waits changes nothing.
    pub fn add(&mut self, entry: Entry) {
        let Some(dir) = self.dir.clone() else {
            return self.reject(&entry.name, "qix has no folder to download into.".into());
        };
        if self.worker.is_none() {
            let (work, hub) = (Arc::clone(&self.work), self.hub.clone());
            self.worker = thread::Builder::new()
                .name("qix-download".into())
                .spawn(move || run(&work, &hub, &dir))
                .ok();
            if self.worker.is_none() {
                return self.reject(&entry.name, "qix cannot start the download.".into());
            }
        }
        let mut state = self.work.state();
        if state
            .list
            .iter()
            .any(|d| d.name == entry.name && d.active())
        {
            return;
        }
        state.list.retain(|d| d.name != entry.name);
        state.list.push(Download {
            name: entry.name.clone(),
            done: 0,
            total: entry.bytes(),
            state: DownloadState::Waiting,
        });
        state.queue.push_back(entry);
        self.work.wake.notify_all();
    }

    /// Shows why a download that was asked for will not happen.
    pub fn reject(&mut self, name: &str, why: String) {
        let mut state = self.work.state();
        if state.list.iter().any(|d| d.name == name && d.active()) {
            return;
        }
        state.list.retain(|d| d.name != name);
        state.list.push(Download {
            name: name.to_string(),
            done: 0,
            total: 0,
            state: DownloadState::Failed(why),
        });
    }

    pub fn cancel(&mut self, name: &str) {
        let mut state = self.work.state();
        if state.running.as_deref() == Some(name) {
            self.work.stop.store(true, Ordering::SeqCst);
            return;
        }
        state.queue.retain(|e| e.name != name);
        if let Some(d) = state.list.iter_mut().find(|d| d.name == name && d.active()) {
            d.state = DownloadState::Cancelled;
        }
    }

    /// Forgets that a model which is not on this Mac any more was downloaded.
    pub fn forget_done(&mut self, name: &str) {
        self.work
            .state()
            .list
            .retain(|d| d.name != name || d.state != DownloadState::Done);
    }

    /// Every download, and how many have ended: one reading of both.
    pub fn report(&self) -> (Vec<Download>, u64) {
        let state = self.work.state();
        (state.list.clone(), state.ended)
    }

    /// Stops the running download, keeping its part, and ends the thread.
    pub fn close(&mut self) {
        self.work.state().closing = true;
        self.work.stop.store(true, Ordering::SeqCst);
        self.work.wake.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn run(work: &Work, hub: &Hub, dir: &Path) {
    loop {
        let entry = {
            let mut state = work
                .wake
                .wait_while(work.state(), |s| !s.closing && s.queue.is_empty())
                .unwrap_or_else(PoisonError::into_inner);
            if state.closing {
                return;
            }
            let Some(entry) = state.queue.pop_front() else {
                continue;
            };
            state.running = Some(entry.name.clone());
            // Under the lock, so a cancel cannot fall between the two.
            work.stop.store(false, Ordering::SeqCst);
            entry
        };
        work.set(&entry.name, |d| d.state = DownloadState::Running);
        let fetch = Fetch {
            hub,
            entry: &entry,
            cancelled: &work.stop,
        };
        let result = fetch.model(dir, &mut |done| work.set(&entry.name, |d| d.done = done));
        let finish = |d: &mut Download| {
            d.state = match result {
                Ok(()) => {
                    d.done = d.total;
                    DownloadState::Done
                }
                Err(Fail::Cancelled) => DownloadState::Cancelled,
                Err(Fail::Refused(why) | Fail::Failed(why)) => DownloadState::Failed(why),
                Err(Fail::NoRanges) => {
                    DownloadState::Failed("The server does not send this file.".into())
                }
                Err(Fail::Interrupted(why)) => DownloadState::Failed(format!(
                    "The download of {} broke off ({why}): type `{COMMAND} pull {}` to continue it.",
                    entry.name, entry.name
                )),
            }
        };
        // Under one lock: who reads the end also reads the new state.
        let mut state = work.state();
        if let Some(download) = state.list.iter_mut().find(|d| d.name == entry.name) {
            finish(download);
        }
        state.running = None;
        state.ended += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_off_join_needs_no_more_disk_than_the_download_did() {
        let mut hub = Catalog::compiled().hub.clone();
        hub.split_from = 400;
        let file = |bytes| ModelFile {
            name: "model.safetensors".into(),
            bytes,
            sha256: String::new(),
        };
        let files = [file(400)];
        assert_eq!(still_needed(&hub, &files, 0), 500);
        // All four parts are there: only the part that is copied next is still to come.
        assert_eq!(still_needed(&hub, &files, 400), 100);
        // Half of the second part was copied when the join was cut off.
        assert_eq!(still_needed(&hub, &files, 450), 50);
    }
}
