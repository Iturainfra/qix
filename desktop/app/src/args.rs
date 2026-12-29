//! Start-up arguments.

use std::ffi::OsString;
use std::path::PathBuf;

use crate::demo::DemoState;

pub const USAGE: &str =
    "usage: qix-desktop [--engine <path>] [--model-dir <path>]... [--port <n>] [--open]
                   [--demo [--demo-state stopped|loading|ready|serving|attention|stale|nomodels]]";

#[derive(Debug, Default)]
pub struct Args {
    pub engine: Option<PathBuf>,
    /// Empty means the core's default folders.
    pub model_dirs: Vec<PathBuf>,
    /// 0 lets the engine pick.
    pub port: u16,
    /// Set in demo mode: sample data, no engine, no Keychain.
    pub demo: Option<DemoState>,
    /// Open the popup at start-up.
    pub open: bool,
}

pub fn parse(mut input: impl Iterator<Item = OsString>) -> Result<Args, String> {
    let mut args = Args::default();
    let mut demo = false;
    let mut demo_state = None;
    while let Some(arg) = input.next() {
        let name = arg.to_string_lossy().into_owned();
        let mut value = || input.next().ok_or_else(|| format!("{name} needs a value"));
        match name.as_str() {
            "--engine" => args.engine = Some(PathBuf::from(value()?)),
            "--model-dir" => args.model_dirs.push(PathBuf::from(value()?)),
            "--port" => {
                let text = value()?;
                args.port = text
                    .to_str()
                    .and_then(|t| t.parse().ok())
                    .ok_or("--port needs a number from 0 to 65535")?;
            }
            "--open" => args.open = true,
            "--demo" => demo = true,
            "--demo-state" => {
                let text = value()?;
                demo_state = Some(
                    text.to_str()
                        .and_then(DemoState::parse)
                        .ok_or("--demo-state has an unknown value")?,
                );
            }
            // Finder adds this when it starts an app.
            other if other.starts_with("-psn_") => {}
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if demo_state.is_some() && !demo {
        return Err("--demo-state needs --demo".into());
    }
    args.demo = demo.then(|| demo_state.unwrap_or(DemoState::Serving));
    Ok(args)
}
