//! `qix-desktop`: the qix menu bar app. It draws what `qix-core` reports and
//! sends back what the user asks for.

// Elsewhere only the plain functions compile, and nothing calls them.
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

#[cfg(target_os = "macos")]
mod app;
mod args;
mod demo;
mod icon;
mod instance;
#[cfg(target_os = "macos")]
mod mac;
#[cfg(target_os = "macos")]
mod popup;
mod theme;
mod view;

#[cfg(test)]
mod tests;

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    use std::process::ExitCode;

    let args = match args::parse(std::env::args_os().skip(1)) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("qix-desktop: {message}\n{}", args::USAGE);
            return ExitCode::from(2);
        }
    };
    // Held until the process ends. Demo mode starts no engine, so it needs no lock.
    let _lock = if args.demo.is_some() {
        None
    } else {
        match instance::lock() {
            Ok(file) => Some(file),
            Err(message) => {
                eprintln!("qix-desktop: {message}");
                return ExitCode::FAILURE;
            }
        }
    };
    match app::run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("qix-desktop: {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("qix-desktop runs on macOS only.");
    std::process::ExitCode::FAILURE
}
