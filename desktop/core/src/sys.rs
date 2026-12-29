//! The few calls the standard library does not offer.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// Set by SIGTERM, SIGINT and SIGHUP once [`catch_stop_signals`] ran.
static STOP: AtomicBool = AtomicBool::new(false);

/// Starts a program, one at a time in this process. On macOS a pipe is made first and closed to
/// other programs second, so one started in between would hold it open.
pub(crate) fn spawn(command: &mut Command) -> io::Result<Child> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    command.spawn()
}

pub(crate) fn user_id() -> u32 {
    // SAFETY: geteuid has no failure and no arguments.
    unsafe { libc::geteuid() }
}

/// The user on the other end of a socket.
pub(crate) fn peer_user(stream: &UnixStream) -> io::Result<u32> {
    let fd = stream.as_raw_fd();
    #[cfg(not(target_os = "linux"))]
    {
        let (mut uid, mut gid) = (0, 0);
        // SAFETY: the descriptor is open for the call and both pointers are to live locals.
        if unsafe { libc::getpeereid(fd, &mut uid, &mut gid) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(uid)
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: an all-zero ucred is a valid value.
        let mut cred: libc::ucred = unsafe { std::mem::zeroed() };
        let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        // SAFETY: `cred` and `len` describe the same buffer.
        let rc = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                (&mut cred as *mut libc::ucred).cast(),
                &mut len,
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(cred.uid)
    }
}

/// A TCP socket bound to this port of 127.0.0.1 that does not listen, and the port it got.
pub(crate) fn bind_only(port: u16) -> io::Result<(OwnedFd, u16)> {
    let check = |rc: libc::c_int| {
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(rc)
        }
    };
    // SAFETY: socket has no pointer arguments.
    let fd = check(unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) })?;
    // SAFETY: `fd` was just opened and nothing else owns it.
    let socket = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: the descriptor is open; the engine must not inherit it.
    check(unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) })?;
    let yes: libc::c_int = 1;
    let size = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: the value and its size describe `yes`. Without this the bind fails for a while after
    // an engine closed its connections.
    check(unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_REUSEADDR,
            (&yes as *const libc::c_int).cast(),
            size,
        )
    })?;
    // SAFETY: an all-zero sockaddr_in is a valid value.
    let mut address: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    address.sin_family = libc::AF_INET as libc::sa_family_t;
    address.sin_port = port.to_be();
    address.sin_addr.s_addr = u32::from_ne_bytes([127, 0, 0, 1]);
    let mut length = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
    #[cfg(target_os = "macos")]
    {
        address.sin_len = length as u8;
    }
    // SAFETY: the pointer and length describe `address`.
    check(unsafe { libc::bind(fd, (&address as *const libc::sockaddr_in).cast(), length) })?;
    // SAFETY: the pointers are to `address` and its length.
    check(unsafe {
        libc::getsockname(
            fd,
            (&mut address as *mut libc::sockaddr_in).cast(),
            &mut length,
        )
    })?;
    Ok((socket, u16::from_be(address.sin_port)))
}

/// Waits until `source` can be read, at most `wait`.
pub(crate) fn wait_readable(source: &impl AsRawFd, wait: Duration) -> bool {
    let mut poll = libc::pollfd {
        fd: source.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let millis = libc::c_int::try_from(wait.as_millis()).unwrap_or(libc::c_int::MAX);
    // SAFETY: one pollfd, and the descriptor is open for the call.
    unsafe { libc::poll(&mut poll, 1, millis) > 0 }
}

/// Turns SIGTERM, SIGINT and SIGHUP into a flag, so the caller can end in order.
pub fn catch_stop_signals() {
    extern "C" fn stop(_: libc::c_int) {
        STOP.store(true, Ordering::SeqCst);
    }
    for signal in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        // SAFETY: the handler only stores into an atomic, which is safe in a signal handler.
        unsafe { libc::signal(signal, stop as *const () as libc::sighandler_t) };
    }
}

/// True once one of those signals arrived.
pub fn stop_signalled() -> bool {
    STOP.load(Ordering::SeqCst)
}
