//! Colours as 0xRRGGBB, from the mock-ups, and the contrast computation.
//!
//! Three text colours differ from the light mock-up, because its values fail
//! 4.5:1 on the see-through shell: the state word's green is `#116329` rather
//! than `#1a7f37`, and the busy and warning colours are dark for the same reason.

use crate::view::Tone;

/// How solid the shell colour is over the glass. 0.90 keeps shell text at
/// 4.5:1 even if what shows through is black or white.
pub const SHELL_OPACITY: f32 = 0.90;

#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub shell: u32,
    pub card: u32,
    pub border: u32,
    /// Card borders with Increase Contrast on.
    pub strong_border: u32,
    pub text: u32,
    pub muted: u32,
    pub good: u32,
    pub busy: u32,
    pub warn: u32,
    pub model: u32,
    pub cache: u32,
    pub track: u32,
    pub switch_off: u32,
    pub knob: u32,
}

pub const LIGHT: Palette = Palette {
    shell: 0xffffff,
    card: 0xffffff,
    border: 0xd5d9dc,
    strong_border: 0x57606a,
    text: 0x191b1e,
    muted: 0x57606a,
    good: 0x116329,
    busy: 0x1d4ed8,
    warn: 0x804000,
    model: 0x2563eb,
    cache: 0x007d73,
    track: 0xe3e7e9,
    switch_off: 0x7a838a,
    knob: 0xffffff,
};

pub const DARK: Palette = Palette {
    shell: 0x0d383e,
    card: 0x0a2a2f,
    border: 0x24484e,
    strong_border: 0xa9b8bb,
    text: 0xf6f6f4,
    muted: 0xa9b8bb,
    good: 0x4ade80,
    busy: 0x93b4ff,
    warn: 0xfbbf24,
    model: 0x7aa5ff,
    cache: 0x2dd4c4,
    track: 0x1c4349,
    switch_off: 0x5b7378,
    knob: 0xffffff,
};

impl Palette {
    pub fn tone(&self, tone: Tone) -> u32 {
        match tone {
            Tone::Good => self.good,
            Tone::Busy => self.busy,
            Tone::Warn => self.warn,
            Tone::Muted => self.muted,
        }
    }
}

/// `top` at `opacity` over `bottom`.
#[cfg(test)]
pub fn over(top: u32, opacity: f32, bottom: u32) -> u32 {
    [16, 8, 0].into_iter().fold(0, |mixed, shift| {
        let part = |c: u32| ((c >> shift) & 0xff) as f32;
        let value = part(top) * opacity + part(bottom) * (1.0 - opacity);
        mixed | ((value.round() as u32) << shift)
    })
}

#[cfg(test)]
fn luminance(colour: u32) -> f64 {
    let linear = |shift: u32| {
        let v = f64::from((colour >> shift) & 0xff) / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * linear(16) + 0.7152 * linear(8) + 0.0722 * linear(0)
}

/// The WCAG contrast ratio of two opaque colours, 1.0 to 21.0.
#[cfg(test)]
pub fn contrast(a: u32, b: u32) -> f64 {
    let (a, b) = (luminance(a), luminance(b));
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}
