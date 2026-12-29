//! The menu bar icon: the qix X in five shapes, drawn here pixel by pixel.
//! macOS uses only the alpha of a template image, so it follows the menu bar.

use qix_core::EngineState;

/// Pixels on each side: 18 points at 2x.
pub const SIZE: u32 = 36;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Stopped.
    Outline,
    /// Loading or stopping: a small X inside a moving arc.
    Arc,
    /// Ready.
    Filled,
    /// Serving: a filled X with a dot that pulses.
    Dot,
    /// Needs attention.
    Badge,
}

pub fn shape(state: &EngineState) -> Shape {
    match state {
        EngineState::Stopped => Shape::Outline,
        EngineState::Loading { .. } | EngineState::Stopping => Shape::Arc,
        EngineState::Ready => Shape::Filled,
        EngineState::Serving => Shape::Dot,
        EngineState::Attention { .. } => Shape::Badge,
    }
}

type Point = (f32, f32);

const STROKES: [[Point; 4]; 2] = [
    [(4.0, 28.0), (10.0, 28.0), (26.0, 8.0), (32.0, 8.0)],
    [(4.0, 8.0), (10.0, 8.0), (26.0, 28.0), (32.0, 28.0)],
];
const CENTRE: Point = (18.0, 18.0);
const HALF_WIDTH: f32 = 2.8;

fn distance(a: Point, b: Point) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

fn distance_to_segment(p: Point, a: Point, b: Point) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
    distance(p, (a.0 + t * dx, a.1 + t * dy))
}

fn distance_to_x(p: Point) -> f32 {
    STROKES
        .iter()
        .flat_map(|line| line.windows(2))
        .map(|pair| distance_to_segment(p, pair[0], pair[1]))
        .fold(f32::MAX, f32::min)
}

fn inked(shape: Shape, frame: u32, p: Point) -> bool {
    match shape {
        Shape::Outline => {
            let d = distance_to_x(p);
            d <= HALF_WIDTH && d > HALF_WIDTH - 1.6
        }
        Shape::Filled => distance_to_x(p) <= HALF_WIDTH,
        Shape::Dot => {
            let from_centre = distance(p, CENTRE);
            let radius = if frame.is_multiple_of(2) { 5.5 } else { 3.5 };
            from_centre <= radius || (from_centre > 8.0 && distance_to_x(p) <= HALF_WIDTH)
        }
        Shape::Badge => {
            let badge = (27.0, 10.0);
            let from_badge = distance(p, badge);
            // An exclamation mark cut out of the disc.
            let mark = (p.0 - badge.0).abs() <= 1.4
                && ((badge.1 - 5.0..=badge.1 + 1.0).contains(&p.1)
                    || (badge.1 + 2.8..=badge.1 + 5.4).contains(&p.1));
            (from_badge <= 8.5 && !mark) || (from_badge > 11.0 && distance_to_x(p) <= HALF_WIDTH)
        }
        Shape::Arc => {
            const SCALE: f32 = 0.55;
            let grown = (
                CENTRE.0 + (p.0 - CENTRE.0) / SCALE,
                CENTRE.1 + (p.1 - CENTRE.1) / SCALE,
            );
            let small_x = distance_to_x(grown) * SCALE <= HALF_WIDTH * 0.7;
            let ring = (distance(p, CENTRE) - 15.0).abs() <= 1.6;
            let angle = (p.1 - CENTRE.1).atan2(p.0 - CENTRE.0).to_degrees();
            let start = (frame % 8) as f32 * 45.0;
            small_x || (ring && (angle - start).rem_euclid(360.0) <= 120.0)
        }
    }
}

/// RGBA, black, with the coverage of each pixel as its alpha.
pub fn render(shape: Shape, frame: u32) -> Vec<u8> {
    const SAMPLES: u32 = 4;
    let mut rgba = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let mut hits = 0;
            for sy in 0..SAMPLES {
                for sx in 0..SAMPLES {
                    let at = |pixel: u32, sample: u32| {
                        pixel as f32 + (sample as f32 + 0.5) / SAMPLES as f32
                    };
                    hits += u32::from(inked(shape, frame, (at(x, sx), at(y, sy))));
                }
            }
            rgba.extend_from_slice(&[0, 0, 0, (hits * 255 / (SAMPLES * SAMPLES)) as u8]);
        }
    }
    rgba
}
