//! Reads from the engine on this machine. One request per connection, every read bounded.

use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use crate::key::ApiKey;
use crate::state::Memory;

/// The whole request, connect included.
const DEADLINE: Duration = Duration::from_secs(2);
/// `/metrics` is a few tens of kilobytes.
const MAX_RESPONSE_BYTES: usize = 1 << 20;

struct Reply {
    status: u16,
    body: Vec<u8>,
}

/// What one round of requests told.
pub(crate) struct Reading {
    /// `/health` answered 200.
    pub healthy: bool,
    /// Load progress, when `/health` carries it.
    pub progress: Option<f32>,
    pub metrics: Option<Metrics>,
    pub memory: Option<Memory>,
}

/// The values of `/metrics` the window draws.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Metrics {
    pub generated: Option<f64>,
    pub running: Option<f64>,
    pub waiting: Option<f64>,
    pub ttft_sum: Option<f64>,
    pub ttft_count: Option<f64>,
}

/// `None` when the engine does not answer. `alive` is asked on each connection that would carry the
/// key, after it is made and before the key is written.
pub(crate) fn read_engine(
    port: u16,
    key: &ApiKey,
    alive: &mut dyn FnMut() -> bool,
) -> Option<Reading> {
    let health = get(port, "/health", None, alive).ok()?;
    let metrics = get(port, "/metrics", Some(key), alive).ok()?;
    // Absent on an engine without the route, so a failure here is only a missing value.
    let memory = get(port, "/tnd/engine_info", Some(key), alive)
        .ok()
        .filter(|r| r.status == 200)
        .and_then(|r| memory(&r.body));
    let progress = serde_json::from_slice::<serde_json::Value>(&health.body)
        .ok()
        .and_then(|v| v.get("progress")?.as_f64())
        .map(|p| p.clamp(0.0, 1.0) as f32);
    Some(Reading {
        healthy: health.status == 200,
        progress,
        metrics: (metrics.status == 200)
            .then(|| parse_metrics(&String::from_utf8_lossy(&metrics.body))),
        memory,
    })
}

fn memory(body: &[u8]) -> Option<Memory> {
    let info: serde_json::Value = serde_json::from_slice(body).ok()?;
    let bytes = |name: &str| info.get(name)?.as_u64();
    Some(Memory {
        model_bytes: bytes("model_bytes")?,
        cache_bytes: bytes("kv_bytes")?,
        budget_bytes: bytes("budget_bytes")?,
    })
}

/// Prometheus text. A label value can hold spaces (the model id is a path), so a sample's value is
/// what follows its last space; the engine writes no timestamps.
fn parse_metrics(text: &str) -> Metrics {
    let mut m = Metrics::default();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let Some((series, value)) = line.rsplit_once(' ') else {
            continue;
        };
        let name = series.split(['{', ' ']).next().unwrap_or(series);
        let field = match name {
            "vllm:generation_tokens_total" => &mut m.generated,
            "vllm:num_requests_running" => &mut m.running,
            "vllm:num_requests_waiting" => &mut m.waiting,
            "vllm:time_to_first_token_seconds_sum" => &mut m.ttft_sum,
            "vllm:time_to_first_token_seconds_count" => &mut m.ttft_count,
            _ => continue,
        };
        if let Ok(v) = value.parse::<f64>()
            && v.is_finite()
            && v >= 0.0
        {
            *field = Some(field.unwrap_or(0.0) + v);
        }
    }
    m
}

fn get(
    port: u16,
    path: &str,
    key: Option<&ApiKey>,
    alive: &mut dyn FnMut() -> bool,
) -> io::Result<Reply> {
    let until = Instant::now() + DEADLINE;
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let mut stream = TcpStream::connect_timeout(&address, DEADLINE)?;
    // Whoever holds the port once our engine is gone must not be told the key.
    if key.is_some() && !alive() {
        return Err(io::ErrorKind::NotConnected.into());
    }
    let authorization = key
        .map(|k| format!("Authorization: Bearer {}\r\n", k.expose()))
        .unwrap_or_default();
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{authorization}Connection: close\r\n\r\n"
    );
    stream.set_write_timeout(Some(DEADLINE))?;
    stream.write_all(request.as_bytes())?;

    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        if let Some(reply) = parse_reply(&bytes, false)? {
            return Ok(reply);
        }
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        stream.set_read_timeout(Some(left))?;
        match stream.read(&mut chunk) {
            Ok(0) => {
                return parse_reply(&bytes, true)?
                    .ok_or_else(|| io::ErrorKind::UnexpectedEof.into());
            }
            Ok(n) => bytes.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
        if bytes.len() > MAX_RESPONSE_BYTES {
            return Err(bad("the response is too long"));
        }
    }
}

/// The reply, once all of it is in `bytes`. `closed` says no more will come.
fn parse_reply(bytes: &[u8], closed: bool) -> io::Result<Option<Reply>> {
    let Some(head_end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Ok(None);
    };
    let head = String::from_utf8_lossy(&bytes[..head_end]);
    let body = &bytes[head_end + 4..];
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .and_then(|l| l.split(' ').nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| bad("not an HTTP response"))?;
    let mut length = None;
    for (name, value) in lines.filter_map(|l| l.split_once(':')) {
        if name.eq_ignore_ascii_case("content-length") {
            length = value.trim().parse::<usize>().ok();
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            // Only streams are chunked, and none is read here.
            return Err(bad("a chunked response was not expected"));
        }
    }
    let body = match length {
        Some(n) if body.len() >= n => &body[..n],
        None if closed => body,
        _ => return Ok(None),
    };
    Ok(Some(Reply {
        status,
        body: body.to_vec(),
    }))
}

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}
