//! The one API key of the engine: whether it is asked for, how it is made, kept and hidden.

use std::fmt;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

/// The longest key the engine accepts (csrc/server/static_key_rules.h).
const MAX_KEY_BYTES: usize = 4096;

const REQUIRED: &str = "required\n";
const NOT_REQUIRED: &str = "not required\n";

/// Whether the user asked for a key. No file is the default, no key; a file that says neither or
/// cannot be read counts as asked for.
pub(crate) fn required(file: Option<&Path>) -> bool {
    match file.map(fs::read_to_string) {
        None => false,
        Some(Ok(text)) => text != NOT_REQUIRED,
        Some(Err(e)) => e.kind() != io::ErrorKind::NotFound,
    }
}

pub(crate) fn remember_required(file: Option<&Path>, on: bool) -> io::Result<()> {
    let text = if on { REQUIRED } else { NOT_REQUIRED };
    file.map_or(Ok(()), |file| fs::write(file, text))
}

/// Where the key lives between runs.
pub trait KeyStore: Send + 'static {
    /// The stored key, or a new one stored now.
    fn load_or_create(&self) -> Result<ApiKey, String>;

    /// A new key, stored in place of the old one: another program may have seen that one.
    fn replace(&self) -> Result<ApiKey, String> {
        Err("this key store cannot replace its key".into())
    }

    /// A sentence the user must hear about the last load, once.
    fn notice(&self) -> Option<String> {
        None
    }
}

/// An API key. `Debug` never shows it.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(String);

impl ApiKey {
    /// Accepts what the engine accepts: printable ASCII with no space and no '%'.
    /// The error never quotes the key.
    pub fn new(key: String) -> Result<Self, String> {
        let printable = key.bytes().all(|b| (0x21..=0x7e).contains(&b) && b != b'%');
        if key.is_empty() || key.len() > MAX_KEY_BYTES || !printable {
            return Err("the stored API key is not one the engine accepts".into());
        }
        Ok(Self(key))
    }

    /// The key if `bytes` are exactly what [`ApiKey::generate`] writes: 64 lowercase hex digits.
    fn as_generated(bytes: &[u8]) -> Option<Self> {
        let hex = bytes.len() == 64 && bytes.iter().all(|b| b"0123456789abcdef".contains(b));
        hex.then(|| Self(String::from_utf8_lossy(bytes).into_owned()))
    }

    /// 256 bits from the operating system, as 64 hex digits.
    pub fn generate() -> Result<Self, String> {
        let mut bytes = [0u8; 32];
        // SAFETY: the pointer and length describe `bytes`, and 32 is under getentropy's limit of 256.
        if unsafe { libc::getentropy(bytes.as_mut_ptr().cast(), bytes.len()) } != 0 {
            let why = std::io::Error::last_os_error();
            return Err(format!("the system gave no random bytes: {why}"));
        }
        Ok(Self(bytes.iter().map(|b| format!("{b:02x}")).collect()))
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(hidden)")
    }
}

/// The macOS Keychain.
pub struct Keychain;

/// Set when the last load replaced a stored key.
static REPLACED: Mutex<Option<String>> = Mutex::new(None);

#[cfg(target_os = "macos")]
const SERVICE: &str = "ai.itur.qix.desktop";
#[cfg(target_os = "macos")]
const ACCOUNT: &str = "api-key";
/// `errSecItemNotFound`.
#[cfg(target_os = "macos")]
const NOT_FOUND: i32 = -25300;

#[cfg(target_os = "macos")]
fn create() -> Result<ApiKey, String> {
    let key = ApiKey::generate()?;
    security_framework::passwords::set_generic_password(SERVICE, ACCOUNT, key.expose().as_bytes())
        .map_err(|e| format!("Keychain did not store the API key: {e}"))?;
    Ok(key)
}

/// The item is deleted, not updated, so its access list goes with it.
#[cfg(target_os = "macos")]
fn create_anew() -> Result<ApiKey, String> {
    match security_framework::passwords::delete_generic_password(SERVICE, ACCOUNT) {
        Err(e) if e.code() != NOT_FOUND => {
            Err(format!("Keychain did not remove the old API key: {e}"))
        }
        _ => create(),
    }
}

#[cfg(target_os = "macos")]
impl KeyStore for Keychain {
    fn load_or_create(&self) -> Result<ApiKey, String> {
        use security_framework::passwords::get_generic_password;

        match get_generic_password(SERVICE, ACCOUNT) {
            Ok(bytes) => match ApiKey::as_generated(&bytes) {
                Some(key) => Ok(key),
                // Another program wrote it, so another program may know it.
                None => {
                    let key = create_anew()?;
                    let said = "The API key in Keychain was not one qix made, so qix replaced it. \
                                Give your tools the new one.";
                    eprintln!("{said}");
                    *REPLACED.lock().unwrap_or_else(PoisonError::into_inner) = Some(said.into());
                    Ok(key)
                }
            },
            Err(e) if e.code() == NOT_FOUND => create(),
            // Any other error (locked, denied) must not overwrite a key that is there.
            Err(e) => Err(format!("Keychain did not give the API key: {e}")),
        }
    }

    fn replace(&self) -> Result<ApiKey, String> {
        create_anew()
    }

    fn notice(&self) -> Option<String> {
        REPLACED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

#[cfg(not(target_os = "macos"))]
impl KeyStore for Keychain {
    fn load_or_create(&self) -> Result<ApiKey, String> {
        Err("the Keychain exists on macOS only".into())
    }
}
