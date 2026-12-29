//! Turns the engine's counters into speed, its one-minute history and the time to first token.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::http::Metrics;
use crate::state::HISTORY_SECONDS;

/// Samples closer together than this give no speed: the step boundary would dominate it.
const MIN_INTERVAL: Duration = Duration::from_millis(500);
/// The span of the mean time to first token.
const TTFT_SPAN: Duration = Duration::from_secs(60);

/// One engine process's numbers. A new process gets a new meter.
#[derive(Default)]
pub(crate) struct Meter {
    /// When the token counter was last read, and what it said.
    baseline: Option<(Instant, f64)>,
    /// The history holds a point for every second up to here.
    drawn_until: Option<Instant>,
    speed: Option<f32>,
    history: VecDeque<Option<f32>>,
    /// The histogram's sum and count at the last sample; a new process starts at zero.
    ttft_seen: (f64, f64),
    /// (when, seconds, requests) for each sample that saw a first token.
    ttft: VecDeque<(Instant, f64, f64)>,
}

impl Meter {
    pub fn sample(&mut self, now: Instant, metrics: &Metrics) {
        if let Some(total) = metrics.generated {
            self.tokens(now, total);
        }
        if let (Some(sum), Some(count)) = (metrics.ttft_sum, metrics.ttft_count) {
            self.first_tokens(now, sum, count);
        }
    }

    /// The engine did not answer: the seconds since the last point stay empty.
    pub fn gap(&mut self, now: Instant) {
        self.draw(now, None);
        self.baseline = None;
    }

    pub fn speed(&self) -> Option<f32> {
        self.speed
    }

    pub fn history(&self) -> Vec<Option<f32>> {
        self.history.iter().copied().collect()
    }

    pub fn first_token(&self) -> Option<Duration> {
        let (seconds, requests) = self
            .ttft
            .iter()
            .fold((0.0, 0.0), |(s, c), (_, ds, dc)| (s + ds, c + dc));
        (requests > 0.0)
            .then(|| Duration::try_from_secs_f64(seconds / requests).ok())
            .flatten()
    }

    fn tokens(&mut self, now: Instant, total: f64) {
        let Some((then, before)) = self.baseline else {
            self.draw(now, None);
            self.baseline = Some((now, total));
            return;
        };
        if total < before {
            // The counter started again, so the engine did: no speed across that.
            self.speed = None;
            self.draw(now, None);
        } else {
            let elapsed = now.saturating_duration_since(then);
            if elapsed < MIN_INTERVAL {
                return;
            }
            let speed = ((total - before) / elapsed.as_secs_f64()) as f32;
            self.speed = Some(speed);
            self.draw(now, Some(speed));
        }
        self.baseline = Some((now, total));
    }

    /// One point for each whole second since the last one.
    fn draw(&mut self, now: Instant, value: Option<f32>) {
        let Some(from) = self.drawn_until else {
            self.drawn_until = Some(now);
            return;
        };
        let seconds = now.saturating_duration_since(from).as_secs_f64().round() as u64;
        let points = seconds.min(HISTORY_SECONDS as u64);
        for _ in 0..points {
            self.history.push_back(value);
        }
        while self.history.len() > HISTORY_SECONDS {
            self.history.pop_front();
        }
        self.drawn_until = Some(if seconds > points {
            now
        } else {
            from + Duration::from_secs(seconds)
        });
    }

    fn first_tokens(&mut self, now: Instant, sum: f64, count: f64) {
        let (seen_sum, seen_count) = self.ttft_seen;
        if count < seen_count {
            self.ttft.clear();
        } else if count > seen_count {
            self.ttft
                .push_back((now, (sum - seen_sum).max(0.0), count - seen_count));
            // Measured back from the newest request, so the value stays when the engine is idle.
            while self
                .ttft
                .front()
                .is_some_and(|(when, ..)| now.saturating_duration_since(*when) >= TTFT_SPAN)
            {
                self.ttft.pop_front();
            }
        }
        self.ttft_seen = (sum, count);
    }
}
