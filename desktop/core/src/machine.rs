//! What this Mac is, for `doctor` and for saying whether a model fits.

use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// The chip's name, "Apple M4 Pro".
pub fn chip() -> Option<String> {
    system_text("machdep.cpu.brand_string")
}

/// The macOS version, "26.1".
pub fn os_version() -> Option<String> {
    system_text("kern.osproductversion")
}

#[cfg(target_os = "macos")]
fn system_text(name: &str) -> Option<String> {
    let name = CString::new(name).ok()?;
    let mut buffer = [0u8; 256];
    let mut length = buffer.len();
    // SAFETY: the name is a C string and `length` is the size of `buffer`.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            buffer.as_mut_ptr().cast(),
            &mut length,
            std::ptr::null_mut(),
            0,
        )
    };
    let text = buffer.get(..length.min(buffer.len()))?;
    let text = text.split(|&b| b == 0).next()?;
    (rc == 0 && !text.is_empty()).then(|| String::from_utf8_lossy(text).into_owned())
}

#[cfg(not(target_os = "macos"))]
fn system_text(_name: &str) -> Option<String> {
    None
}

/// The memory Metal lets one process keep on the GPU (`recommendedMaxWorkingSetSize`), asked of
/// the default device, so no engine has to run.
#[cfg(target_os = "macos")]
pub fn gpu_memory_limit() -> Option<u64> {
    use std::ffi::{c_char, c_void};

    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    }
    // A command line program gets no default device unless CoreGraphics is linked.
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {}
    #[link(name = "objc")]
    unsafe extern "C" {
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
        fn objc_release(object: *mut c_void);
    }

    // SAFETY: the function has no arguments; it returns a device this code owns, or null.
    let device = unsafe { MTLCreateSystemDefaultDevice() };
    if device.is_null() {
        return None;
    }
    // SAFETY: `recommendedMaxWorkingSetSize` takes no argument and returns a 64-bit integer, which
    // is the shape `objc_msgSend` is called with; the selector is a C string.
    let size = unsafe {
        let selector = sel_registerName(c"recommendedMaxWorkingSetSize".as_ptr());
        let send: extern "C" fn(*mut c_void, *mut c_void) -> u64 =
            std::mem::transmute(objc_msgSend as *const ());
        send(device, selector)
    };
    // SAFETY: the device was returned owned, and it is released once.
    unsafe { objc_release(device) };
    (size > 0).then_some(size)
}

#[cfg(not(target_os = "macos"))]
pub fn gpu_memory_limit() -> Option<u64> {
    None
}

/// Free bytes on the volume that holds `path`, or its nearest existing parent.
pub fn free_disk(path: &Path) -> Option<u64> {
    let existing = path.ancestors().find(|p| p.exists())?;
    let name = CString::new(existing.as_os_str().as_bytes()).ok()?;
    // SAFETY: an all-zero statvfs is a valid value.
    let mut about: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: the name is a C string and `about` is writable.
    if unsafe { libc::statvfs(name.as_ptr(), &mut about) } != 0 {
        return None;
    }
    #[allow(clippy::unnecessary_cast)] // The field widths differ between systems.
    let free = (about.f_bavail as u64).checked_mul(about.f_frsize as u64);
    free
}

/// The session a model is judged with, beside its weights.
pub const FIT_TOKENS: u64 = 32_768;

/// How a model's memory compares with what Metal lets this Mac's GPU keep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    Fits,
    /// Above four fifths of the limit.
    Tight,
    DoesNotFit {
        missing: u64,
    },
}

/// Weights and the cache of one [`FIT_TOKENS`] session against the GPU limit.
pub fn fit(weight_bytes: u64, context_bytes: u64, limit: u64) -> Fit {
    let need = weight_bytes.saturating_add(context_bytes);
    if need > limit {
        Fit::DoesNotFit {
            missing: need - limit,
        }
    } else if need > limit / 5 * 4 {
        // The fifth kept free is UNMEASURED: no run has tied it to the engine's working memory.
        Fit::Tight
    } else {
        Fit::Fits
    }
}
