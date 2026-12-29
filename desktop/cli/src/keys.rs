//! Where the service keeps the engine's key: the Keychain.

use qix_core::{KeyStore, Keychain};

#[cfg(not(feature = "test-keys"))]
pub fn store() -> Box<dyn KeyStore> {
    Box::new(Keychain)
}

/// A check build keeps the key in the file `QIX_TEST_KEY_FILE` names, when it is set.
#[cfg(feature = "test-keys")]
pub fn store() -> Box<dyn KeyStore> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    use qix_core::ApiKey;

    struct KeyFile(std::path::PathBuf);

    impl KeyStore for KeyFile {
        fn load_or_create(&self) -> Result<ApiKey, String> {
            if let Ok(text) = std::fs::read_to_string(&self.0) {
                return ApiKey::new(text.trim().to_string());
            }
            let key = ApiKey::generate()?;
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&self.0)
                .and_then(|mut f| f.write_all(key.expose().as_bytes()))
                .map_err(|e| format!("cannot write the test key: {e}"))?;
            Ok(key)
        }

        fn replace(&self) -> Result<ApiKey, String> {
            std::fs::remove_file(&self.0)
                .map_err(|e| format!("cannot remove the test key: {e}"))?;
            self.load_or_create()
        }
    }

    match std::env::var_os("QIX_TEST_KEY_FILE") {
        Some(path) => Box::new(KeyFile(path.into())),
        None => Box::new(Keychain),
    }
}
