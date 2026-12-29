//! The model names, from the one file both `qix` commands read: the list they make, and what of
//! each the Mac build downloads.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::Value;

use crate::machine::{self, Fit};
use crate::state::{LocalModel, Offer};
use crate::text::{self, COMMAND};

/// The Linux command reads the same file (python/tnd/cli.py).
const NAMES: &str = include_str!("../../../python/tnd/model_aliases.json");

/// Every weight file of the list is larger and every other file smaller. UNMEASURED: where splitting
/// starts to pay.
const SPLIT_FROM: u64 = 64_000_000;

/// The only server downloads ask, and where it may send them on to.
#[derive(Clone, Debug, Default)]
pub struct Hub {
    /// "https://huggingface.co". Plain http is allowed for a server on 127.0.0.1 only.
    pub url: String,
    /// A redirect may lead to one of these domains or a name below it. For the plain-http server
    /// of the tests, each is an exact "host:port".
    pub redirect_domains: Vec<String>,
    /// A file of this many bytes or more is fetched over several connections at once.
    pub split_from: u64,
}

/// One file of a checkpoint.
#[derive(Clone, Debug)]
pub struct ModelFile {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

/// A checkpoint the Mac build knows by a short name.
#[derive(Clone, Debug, Default)]
pub struct Entry {
    pub name: String,
    /// The Mac checkpoint on the Hugging Face hub.
    pub hf_id: String,
    pub revision: String,
    pub architecture: String,
    /// `model_type` of its config.json.
    pub model_type: String,
    /// The key/value cache of one [`machine::FIT_TOKENS`] session.
    pub context_bytes: u64,
    /// The Mac engine passed its check with it. Only such a row is offered.
    pub ready: bool,
    /// All that is downloaded.
    pub files: Vec<ModelFile>,
}

impl Entry {
    /// The download's size.
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|f| f.bytes).sum()
    }

    /// The name of its folder on this Mac.
    pub fn folder(&self) -> &str {
        self.hf_id.rsplit('/').next().unwrap_or(&self.hf_id)
    }

    /// Whether it fits a Mac that lets the GPU keep `limit` bytes.
    pub fn fit(&self, limit: u64) -> Fit {
        let weights = self
            .files
            .iter()
            .filter(|f| f.name.ends_with(".safetensors"));
        machine::fit(weights.map(|f| f.bytes).sum(), self.context_bytes, limit)
    }

    /// Whether `model` is this checkpoint, wherever it came from.
    pub fn is(&self, model: &LocalModel) -> bool {
        model
            .hf_id
            .as_deref()
            .is_some_and(|id| id.eq_ignore_ascii_case(&self.hf_id))
    }
}

/// One line of the model list.
pub struct ModelRow {
    pub name: String,
    /// `None` for a folder that is not a checkpoint qix knows by name.
    pub hf_id: Option<String>,
    pub architecture: Option<String>,
    /// The download's size and whether it fits, for a checkpoint qix knows.
    pub bytes: Option<u64>,
    pub fit: Option<Fit>,
    pub installed: Option<LocalModel>,
}

/// The names and what they stand for.
#[derive(Clone, Debug, Default)]
pub struct Catalog {
    pub hub: Hub,
    /// Every name with a Mac checkpoint, in file order.
    pub models: Vec<Entry>,
    /// Names that only another system runs.
    pub elsewhere: Vec<String>,
}

impl Catalog {
    /// The list built into this program.
    pub fn compiled() -> &'static Catalog {
        static COMPILED: OnceLock<Catalog> = OnceLock::new();
        COMPILED.get_or_init(|| Catalog::parse(NAMES))
    }

    fn parse(file: &str) -> Catalog {
        let file: Value = serde_json::from_str(file).unwrap_or_default();
        let text = |v: &Value, name: &str| Some(v.get(name)?.as_str()?.to_string());
        let number = |v: &Value, name: &str| v.get(name).and_then(Value::as_u64);
        let strings = |v: Option<&Value>| -> Vec<String> {
            v.and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|s| s.as_str().map(str::to_string))
                .collect()
        };
        let mut catalog = Catalog {
            hub: Hub {
                url: file
                    .get("mac_hub")
                    .and_then(|h| text(h, "url"))
                    .unwrap_or_default(),
                redirect_domains: strings(
                    file.get("mac_hub").and_then(|h| h.get("redirect_domains")),
                ),
                split_from: SPLIT_FROM,
            },
            ..Catalog::default()
        };
        let rows = ["models", "mac_models"]
            .iter()
            .filter_map(|list| file.get(list)?.as_array())
            .flatten();
        for row in rows {
            let Some(name) = text(row, "name") else {
                continue;
            };
            let entry = row.get("mac").and_then(|mac| {
                let files = mac.get("files")?.as_array()?;
                Some(Entry {
                    name: name.clone(),
                    hf_id: text(mac, "hf_id")?,
                    revision: text(mac, "revision")?,
                    architecture: text(row, "architecture")?,
                    model_type: text(mac, "model_type")?,
                    context_bytes: number(mac, "context_bytes")?,
                    ready: mac.get("ready").and_then(Value::as_bool).unwrap_or(false),
                    files: files
                        .iter()
                        .filter_map(|f| {
                            Some(ModelFile {
                                name: f.get(0)?.as_str()?.to_string(),
                                bytes: f.get(1)?.as_u64()?,
                                sha256: f.get(2)?.as_str()?.to_string(),
                            })
                        })
                        .collect(),
                })
            });
            match entry {
                Some(entry) => catalog.models.push(entry),
                None => catalog.elsewhere.push(name),
            }
        }
        catalog
    }

    /// The row of a short name or a Mac hub id, whether it is ready or not.
    pub fn find(&self, arg: &str) -> Option<&Entry> {
        self.models.iter().find(|e| {
            e.name.eq_ignore_ascii_case(arg)
                || e.hf_id.eq_ignore_ascii_case(arg)
                || ["-4bit", "-8bit"]
                    .iter()
                    .any(|s| format!("{}{s}", e.name).eq_ignore_ascii_case(arg))
        })
    }

    /// The row a download may be asked for. The error is one sentence.
    pub fn offered(&self, arg: &str) -> Result<&Entry, String> {
        match self.find(arg) {
            Some(entry) if entry.ready => Ok(entry),
            Some(_) => Err(not_on_mac(arg)),
            None if self.elsewhere.iter().any(|n| n.eq_ignore_ascii_case(arg)) => {
                Err(not_on_mac(arg))
            }
            None => Err(unknown(arg, &self.model_list(&[], None))),
        }
    }

    /// The installed models, then the ready ones that are not installed.
    pub fn model_list(&self, installed: &[LocalModel], limit: Option<u64>) -> Vec<ModelRow> {
        let row = |name: &str, entry: Option<&Entry>, installed: Option<&LocalModel>| ModelRow {
            name: name.to_string(),
            hf_id: entry.map(|e| e.hf_id.clone()),
            architecture: entry.map(|e| e.architecture.clone()),
            bytes: entry.map(Entry::bytes),
            fit: entry.and_then(|e| limit.map(|limit| e.fit(limit))),
            installed: installed.cloned(),
        };
        let mut rows: Vec<ModelRow> = installed
            .iter()
            .map(|m| row(&m.name, self.models.iter().find(|e| e.is(m)), Some(m)))
            .collect();
        let missing = self
            .models
            .iter()
            .filter(|e| e.ready && !installed.iter().any(|m| e.is(m)));
        rows.extend(missing.map(|e| row(&e.name, Some(e), None)));
        rows
    }

    /// The ready models that are not on this Mac.
    pub fn offers(&self, installed: &[LocalModel], limit: Option<u64>) -> Vec<Offer> {
        self.model_list(installed, limit)
            .into_iter()
            .filter(|row| row.installed.is_none())
            .map(|row| Offer {
                name: row.name,
                bytes: row.bytes.unwrap_or(0),
                fit: row.fit,
            })
            .collect()
    }

    /// Whether `arg` is taken as a folder. A name or a Hub id never is, whatever the current folder
    /// holds.
    pub fn is_path(&self, arg: &str) -> bool {
        Path::new(arg).is_absolute()
            || arg.starts_with(['.', '~'])
            || (arg.contains('/')
                && !self
                    .models
                    .iter()
                    .any(|e| e.hf_id.eq_ignore_ascii_case(arg)))
    }

    /// The folder of the model `arg` names: a short name, a Hub id or, when [`Catalog::is_path`],
    /// a folder. A model that is not on this Mac is never fetched here: the sentence says how to.
    pub fn resolve(&self, arg: &str, installed: &[LocalModel]) -> Result<PathBuf, String> {
        if self.is_path(arg) {
            let path = expand_home(arg);
            if !path.is_dir() {
                return Err(unknown(arg, &[]));
            }
            return std::fs::canonicalize(path).map_err(|e| format!("cannot open '{arg}': {e}."));
        }
        let wanted = arg.to_ascii_lowercase();
        let by_name = |m: &&LocalModel| {
            let name = m.name.to_ascii_lowercase();
            name == wanted || m.bits.is_some_and(|b| format!("{name}-{b}bit") == wanted)
        };
        let entry = self.find(arg);
        // A catalogue name means a copy known to be that checkpoint, never a look-alike.
        let hits: Vec<&LocalModel> = match entry {
            Some(entry) => installed
                .iter()
                .filter(|m| entry.is(m))
                .filter(|m| {
                    ![4, 8].iter().any(|&b| {
                        wanted.ends_with(&format!("-{b}bit")) && m.bits.is_some_and(|x| x != b)
                    })
                })
                .collect(),
            None => installed.iter().filter(by_name).collect(),
        };
        match hits.as_slice() {
            [model] => Ok(model.path.clone()),
            [] => {
                let entry = self.offered(arg)?;
                let mut why = format!(
                    "{} is not on this Mac ({} to download): type `{COMMAND} pull {}`.",
                    entry.name,
                    text::size(entry.bytes()),
                    entry.name
                );
                if let Some(other) = installed.iter().find(by_name) {
                    let folder = text::clean(&other.path.display().to_string());
                    why.push_str(&format!(
                        " The folder {folder} has that name but is not known to be that model; \
                         give its path to run it."
                    ));
                }
                Err(why)
            }
            [first, ..] => Err(format!(
                "{arg} is installed more than once; type `{COMMAND} start <folder>` with one of the \
                 folders that `{COMMAND} models --json` lists for {}.",
                first.name
            )),
        }
    }

    /// The row of a Mac hub id, whether it is ready or not.
    pub(crate) fn by_hub_id(&self, id: &str) -> Option<&Entry> {
        self.models
            .iter()
            .find(|e| e.hf_id.eq_ignore_ascii_case(id))
    }

    /// Whether the Mac engine runs a local folder of this `model_type`: the ready rows' families.
    pub(crate) fn runs(&self, model_type: &str) -> bool {
        self.models
            .iter()
            .any(|e| e.ready && e.model_type == model_type)
    }
}

/// "~" and "~/…" as the user's home folder; a shell that saw them quoted leaves them to us.
fn expand_home(arg: &str) -> PathBuf {
    let rest = match arg.strip_prefix('~') {
        Some("") => Some(""),
        Some(rest) => rest.strip_prefix('/'),
        None => None,
    };
    match (rest, std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(arg),
    }
}

fn not_on_mac(name: &str) -> String {
    format!("{name} does not run on a Mac yet; `{COMMAND} models` lists the models that do.")
}

/// The Linux command's sentence for a name it does not know, suggestions included.
fn unknown(arg: &str, rows: &[ModelRow]) -> String {
    if arg.contains('/') || arg.starts_with(['.', '~']) {
        return format!(
            "'{arg}' is not a model folder on this Mac; `{COMMAND} models` lists the short names."
        );
    }
    let wanted = arg.to_lowercase();
    let mut close: Vec<(f64, String)> = rows
        .iter()
        .map(|r| r.name.to_lowercase())
        .map(|name| (similarity(&name, &wanted), name))
        .filter(|(score, _)| *score >= 0.5)
        .collect();
    close.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    close.dedup();
    close.truncate(3);
    let mut message = format!("unknown model short name '{arg}'");
    if !close.is_empty() {
        let names: Vec<&str> = close.iter().map(|(_, n)| n.as_str()).collect();
        message.push_str("; did you mean: ");
        message.push_str(&names.join(", "));
    }
    message.push_str(&format!(
        ". `{COMMAND} models` lists the short names; a local path also works."
    ));
    message
}

/// Python's `difflib.SequenceMatcher.ratio`, so both commands suggest the same names.
fn similarity(a: &str, b: &str) -> f64 {
    fn matched(a: &[char], b: &[char]) -> usize {
        // The longest common block, the earliest in `a` and then in `b`.
        let (mut best, mut at_a, mut at_b) = (0, 0, 0);
        let mut ends = vec![0usize; b.len() + 1];
        for (i, x) in a.iter().enumerate() {
            let mut previous = 0;
            for (j, y) in b.iter().enumerate() {
                let above = ends[j + 1];
                ends[j + 1] = if x == y { previous + 1 } else { 0 };
                previous = above;
                if ends[j + 1] > best {
                    best = ends[j + 1];
                    at_a = i + 1 - best;
                    at_b = j + 1 - best;
                }
            }
        }
        if best == 0 {
            return 0;
        }
        best + matched(&a[..at_a], &b[..at_b]) + matched(&a[at_a + best..], &b[at_b + best..])
    }
    let a: Vec<char> = a.chars().take(128).collect();
    let b: Vec<char> = b.chars().take(128).collect();
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    2.0 * matched(&a, &b) as f64 / total as f64
}
