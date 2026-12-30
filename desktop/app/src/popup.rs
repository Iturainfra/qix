//! The popup: draws the `Model` and sends messages. It decides nothing.

use std::path::Path;
use std::sync::Arc;

use futures::channel::mpsc::UnboundedSender;
use gpui_kit::{
    AnyElement, App, Bounds, Context, Div, Entity, FocusHandle, FontWeight, Hsla,
    InteractiveElement as _, IntoElement, KeyDownEvent, ParentElement as _, PathBuilder, Pixels,
    Render, Role, SharedString, StatefulInteractiveElement as _, Styled as _, Subscription,
    TextRun, Toggled, Window, WindowAppearance, WindowTextSystem, canvas, div, fill, font, point,
    px, relative, rgb, rgba, size,
};
use qix_core::{Intent, Snapshot};

use crate::app::{Copied, Msg};
use crate::mac::Accessibility;
use crate::theme::{self, DARK, LIGHT, Palette};
use crate::view::{self, Card, Page};

pub const WIDTH: f32 = 360.0;
pub const RADIUS: f32 = 26.0;
/// The notice sentence's width: the window less the borders and paddings
/// around it.
const NOTICE_WIDTH: f32 = WIDTH - 2.0 - 32.0 - 2.0 - 30.0;
const NOTICE_SIZE: f32 = 13.0;

/// What the popup draws, kept by the controller whether or not a popup is open.
pub struct Model {
    pub snapshot: Arc<Snapshot>,
    pub demo: bool,
    /// The model folder, written the way the user knows it.
    pub model_folder: String,
    /// Replaces a copy button's words for a moment.
    pub note: Option<(Copied, &'static str)>,
    pub page: Page,
    /// Moves the indeterminate bar.
    pub phase: u32,
    pub access: Accessibility,
}

pub struct Popup {
    model: Entity<Model>,
    messages: UnboundedSender<Msg>,
    focus: FocusHandle,
    _watching: [Subscription; 2],
}

impl Popup {
    pub fn new(
        model: Entity<Model>,
        messages: UnboundedSender<Msg>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let watching = [
            cx.observe(&model, |_, _, cx| cx.notify()),
            cx.observe_window_appearance(window, |_, _, cx| cx.notify()),
        ];
        Self {
            model,
            messages,
            focus,
            _watching: watching,
        }
    }

    fn send(&self, message: Msg) {
        // The receiver is gone only while the app quits.
        let _ = self.messages.unbounded_send(message);
    }

    fn sender(&self, message: Msg) -> impl Fn(&mut Window, &mut App) + 'static {
        let messages = self.messages.clone();
        move |_, _| {
            let _ = messages.unbounded_send(message.clone());
        }
    }

    /// A clickable box with a name for assistive tools.
    fn button(
        &self,
        id: &'static str,
        label: impl Into<SharedString>,
        message: Msg,
    ) -> gpui_kit::Stateful<Div> {
        let click = self.sender(message);
        div()
            .id(id)
            .role(Role::Button)
            .aria_label(label.into())
            .cursor_pointer()
            .on_click(move |_, window, cx| click(window, cx))
    }

    /// A switch; with no message it cannot be moved.
    fn toggle(
        &self,
        id: &'static str,
        label: &'static str,
        on: bool,
        message: Option<Msg>,
        p: &Palette,
    ) -> gpui_kit::Stateful<Div> {
        let knob = div()
            .absolute()
            .top(px(2.5))
            .left(px(if on { 22.5 } else { 2.5 }))
            .size(px(19.))
            .rounded_full()
            .bg(rgb(p.knob));
        let toggle = div()
            .id(id)
            .role(Role::Switch)
            .aria_label(label)
            .aria_toggled(if on { Toggled::True } else { Toggled::False })
            .flex_shrink_0()
            .relative()
            .w(px(44.))
            .h(px(24.))
            .rounded_full()
            .bg(rgb(if on { p.good } else { p.switch_off }))
            .child(knob);
        match message {
            Some(message) => {
                let click = self.sender(message);
                toggle
                    .cursor_pointer()
                    .on_click(move |_, window, cx| click(window, cx))
            }
            None => toggle.opacity(0.4),
        }
    }

    fn settings_card(&self, data: &Model, p: &Palette, border: u32) -> Div {
        let on = data.snapshot.key_required;
        let label = "Require an API key";
        card(p, border)
            .h(px(view::SETTINGS_HEIGHT))
            .child(title(p, "SETTINGS"))
            .child(
                div()
                    .mt(px(8.))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(text(14., label).font_weight(FontWeight::MEDIUM))
                    .child(self.toggle("require-key", label, on, Some(Msg::RequireKey(!on)), p)),
            )
            .child(
                text(11., view::key_words(on))
                    .mt(px(8.))
                    .line_height(px(15.))
                    .text_color(rgb(p.muted)),
            )
    }

    fn header(&self, data: &Model, p: &Palette) -> Div {
        let snapshot = &data.snapshot;
        let (word, tone) = view::state_word(&snapshot.state);
        let switch = view::switch(snapshot);
        let click = switch.enabled.then_some(Msg::Toggle);
        let toggle = self.toggle("switch", "Engine", switch.on, click, p);
        div()
            .flex_shrink_0()
            .h(px(64.))
            .px(px(20.))
            .pt(px(20.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.))
                    .child(logo())
                    .child(text(16., "qix").font_weight(FontWeight::BOLD))
                    .child(
                        text(13., word)
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(p.tone(tone))),
                    )
                    .child(div().flex_1())
                    .child(toggle),
            )
            .children(
                view::header_note(snapshot)
                    .map(|note| text(11., note).mt(px(2.)).text_color(rgb(p.muted))),
            )
    }

    fn model_card(&self, data: &Model, p: &Palette, border: u32) -> AnyElement {
        let snapshot = &data.snapshot;
        let selected = snapshot.selected.as_ref();
        let name = selected.map_or_else(|| "Choose a model".to_string(), |m| m.name.clone());
        let can_choose =
            snapshot.models.iter().any(|m| Some(m) != selected) || !snapshot.offers.is_empty();
        let mut detail = selected.map(|m| view::bits(m.bits)).unwrap_or_default();
        if can_choose {
            detail.push_str("  ›");
        }
        let card = card(p, border)
            .h(px(view::MODEL_HEIGHT))
            .child(title(p, "MODEL"))
            .child(
                div()
                    .mt(px(4.))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .child(
                        div().flex_1().min_w_0().child(
                            text(15., name.clone())
                                .truncate()
                                .font_weight(FontWeight::SEMIBOLD),
                        ),
                    )
                    .child(text(13., detail).text_color(rgb(p.muted))),
            )
            .id("model");
        if can_choose {
            let click = self.sender(Msg::Show(Page::Models));
            card.role(Role::Button)
                .aria_label(SharedString::from(format!("Model {name}. Choose another")))
                .cursor_pointer()
                .on_click(move |_, window, cx| click(window, cx))
                .into_any_element()
        } else {
            card.into_any_element()
        }
    }

    fn model_list(&self, data: &Model, p: &Palette, border: u32) -> Div {
        let selected = data.snapshot.selected.as_ref();
        let rows = data.snapshot.models.iter().enumerate().map(|(i, model)| {
            let click = self.sender(Msg::Select(model.path.clone()));
            let current = selected.is_some_and(|s| s.path == model.path);
            let detail = if current {
                format!("{}, selected", view::bits(model.bits))
            } else {
                view::bits(model.bits)
            };
            div()
                .id(("model-row", i))
                .role(Role::Button)
                .aria_label(SharedString::from(format!("{}, {detail}", model.name)))
                .h(px(view::LIST_ROW_HEIGHT))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .cursor_pointer()
                .on_click(move |_, window, cx| click(window, cx))
                .child(
                    div().flex_1().min_w_0().child(
                        text(14., model.name.clone())
                            .truncate()
                            .font_weight(if current {
                                FontWeight::BOLD
                            } else {
                                FontWeight::NORMAL
                            }),
                    ),
                )
                .child(text(12., detail).text_color(rgb(p.muted)))
        });
        card(p, border)
            .child(title(p, "CHOOSE A MODEL"))
            .children(rows)
    }

    /// The models to download: size and fit, and one button each.
    fn available(&self, data: &Model, p: &Palette, border: u32) -> Div {
        let offers = view::offer_rows(&data.snapshot).into_iter().enumerate();
        let rows = offers.map(|(i, offer)| {
            let click = self.sender(match offer.action {
                Intent::CancelDownload(name) => Msg::CancelDownload(name),
                _ => Msg::Download(offer.name.clone()),
            });
            let button = div()
                .id(("offer", i))
                .role(Role::Button)
                .aria_label(SharedString::from(format!(
                    "{} {}, {}",
                    offer.button, offer.name, offer.detail
                )))
                .h(px(26.))
                .px(px(10.))
                .rounded(px(8.))
                .border_1()
                .border_color(rgb(border))
                .flex()
                .items_center()
                .cursor_pointer()
                .on_click(move |_, window, cx| click(window, cx))
                .child(text(12., offer.button).font_weight(FontWeight::MEDIUM));
            div()
                .h(px(view::OFFER_ROW_HEIGHT))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(text(14., offer.name).truncate())
                        .child(text(11., offer.detail).truncate().text_color(rgb(p.muted))),
                )
                .child(button)
        });
        card(p, border)
            .child(title(p, "AVAILABLE TO DOWNLOAD"))
            .children(rows)
    }

    fn footer(&self, data: &Model, p: &Palette, border: u32) -> Div {
        let copy = |id, what, words| {
            let words = match data.note {
                Some((copied, note)) if copied == what => note,
                _ => words,
            };
            self.button(id, words, Msg::Copy(what))
                .flex_1()
                .h(px(30.))
                .rounded(px(9.))
                .border_1()
                .border_color(rgb(border))
                .bg(rgb(p.card))
                .flex()
                .items_center()
                .justify_center()
                .child(text(13., words).font_weight(FontWeight::MEDIUM))
        };
        let buttons = data.snapshot.api_address.is_some().then(|| {
            let key = view::shows_key(&data.snapshot)
                .then(|| copy("copy-key", Copied::Key, "Copy API key"));
            div()
                .flex()
                .gap(px(8.))
                .child(copy("copy", Copied::Address, "Copy API address"))
                .children(key)
        });
        let (settings, next) = if data.page == Page::Settings {
            ("Done", Page::Engine)
        } else {
            ("Settings", Page::Settings)
        };
        div()
            .flex_shrink_0()
            .px(px(16.))
            .pt(px(14.))
            .pb(px(16.))
            .flex()
            .flex_col()
            .gap(px(10.))
            .children(buttons)
            .child(
                div()
                    .h(px(24.))
                    .px(px(16.))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        self.button("settings", settings, Msg::Show(next))
                            .py(px(4.))
                            .child(text(13., settings)),
                    )
                    .child(
                        text(11., if data.demo { "Sample data" } else { "" })
                            .text_color(rgb(p.muted)),
                    )
                    .child(
                        self.button("quit", "Quit qix", Msg::Quit)
                            .py(px(4.))
                            .child(text(13., "Quit")),
                    ),
            )
    }
}

impl Render for Popup {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let dark = matches!(
            window.appearance(),
            WindowAppearance::Dark | WindowAppearance::VibrantDark
        );
        let p = if dark { DARK } else { LIGHT };
        let model = self.model.clone();
        let data = model.read(cx);
        let border = if data.access.increase_contrast {
            p.strong_border
        } else {
            p.border
        };
        let solid = data.access.reduce_transparency;
        let shell = if solid { 1.0 } else { theme::SHELL_OPACITY };

        let page = data.page;
        let body = div()
            .id("body")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .px(px(16.))
            .flex()
            .flex_col()
            .gap(px(view::CARD_GAP))
            .children(
                view::cards(&data.snapshot, &data.model_folder, page)
                    .into_iter()
                    .map(|kind| match kind {
                        Card::Notice(sentence) => card(&p, border)
                            .child(
                                text(NOTICE_SIZE, sentence)
                                    .line_height(px(view::NOTICE_LINE_HEIGHT)),
                            )
                            .into_any_element(),
                        Card::Model => self.model_card(data, &p, border),
                        Card::ModelList(_) => self.model_list(data, &p, border).into_any_element(),
                        Card::Available(_) => self.available(data, &p, border).into_any_element(),
                        Card::Settings => self.settings_card(data, &p, border).into_any_element(),
                        Card::Loading(progress) => {
                            loading_card(&p, border, progress, data.phase).into_any_element()
                        }
                        Card::Generation => {
                            generation_card(&data.snapshot, &p, border).into_any_element()
                        }
                        Card::Memory { .. } => {
                            memory_card(&data.snapshot, &p, border).into_any_element()
                        }
                    }),
            );

        div()
            .size_full()
            .flex()
            .flex_col()
            .rounded(px(RADIUS))
            .border_1()
            .border_color(rgb(border))
            .bg(rgba((p.shell << 8) | (shell * 255.0).round() as u32))
            .text_color(rgb(p.text))
            .line_height(relative(1.25))
            .track_focus(&self.focus)
            // Escape reaches only the key window. macOS may take that status
            // from an inactive app's panel, so a click inside takes it back.
            .capture_any_mouse_down(|_, window, _| {
                if !window.is_window_active() {
                    window.activate_window();
                }
            })
            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, _| {
                if event.keystroke.key != "escape" {
                    return;
                }
                this.send(if page == Page::Engine {
                    Msg::Close("Escape")
                } else {
                    Msg::Show(Page::Engine)
                });
            }))
            .child(self.header(data, &p))
            .child(body)
            .child(self.footer(data, &p, border))
    }
}

fn text(size: f32, words: impl Into<SharedString>) -> Div {
    div().text_size(px(size)).child(words.into())
}

fn title(p: &Palette, words: &'static str) -> Div {
    text(12., words)
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(rgb(p.muted))
}

fn card(p: &Palette, border: u32) -> Div {
    div()
        .flex_shrink_0()
        .rounded(px(14.))
        .border_1()
        .border_color(rgb(border))
        .bg(rgb(p.card))
        .px(px(15.))
        .py(px(12.))
}

fn loading_card(p: &Palette, border: u32, progress: Option<f32>, phase: u32) -> Div {
    let progress = progress
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0));
    let words = match progress {
        Some(v) => format!("{:.0} %", v * 100.0),
        None => "Loading the model".to_string(),
    };
    let fill = div()
        .absolute()
        .top_0()
        .h_full()
        .rounded_full()
        .bg(rgb(p.cache));
    let fill = match progress {
        Some(v) => fill.left_0().w(relative(v)),
        // A short piece that walks along the track.
        None => fill
            .left(relative((phase % 16) as f32 / 20.0))
            .w(relative(0.25)),
    };
    card(p, border)
        .h(px(view::LOADING_HEIGHT))
        .child(title(p, "LOADING"))
        .child(
            div()
                .relative()
                .mt(px(10.))
                .mb(px(8.))
                .h(px(8.))
                .rounded_full()
                .overflow_hidden()
                .bg(rgb(p.track))
                .child(fill),
        )
        .child(text(13., words))
}

fn generation_card(snapshot: &Snapshot, p: &Palette, border: u32) -> Div {
    let stale = snapshot.stale_for.is_some();
    let value_colour = rgb(if stale { p.muted } else { p.text });
    let line: Hsla = rgb(if stale { p.muted } else { p.cache }).into();
    let (speed, unit) = view::speed(snapshot.generation_tps);
    let history = snapshot.history.clone();
    let chart = canvas(
        |_, _, _| (),
        move |bounds: Bounds<Pixels>, (), window, _| paint_line(&history, bounds, line, window),
    )
    .w_full()
    .h(px(40.));
    let stat = |value: String, label: &'static str| {
        div()
            .flex_1()
            .child(
                text(16., value)
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(value_colour),
            )
            .child(text(11., label).text_color(rgb(p.muted)))
    };
    card(p, border)
        .h(px(view::GENERATION_HEIGHT))
        .child(title(p, "GENERATION, LAST 60 S"))
        .child(
            div()
                .mt(px(2.))
                .h(px(38.))
                .flex()
                .items_baseline()
                .gap(px(6.))
                .child(
                    text(if unit.is_some() { 30. } else { 22. }, speed)
                        .font_weight(FontWeight::BOLD)
                        .text_color(value_colour),
                )
                .children(unit.map(|unit| text(13., unit).text_color(rgb(p.muted)))),
        )
        .child(div().mt(px(6.)).child(chart))
        .child(
            div()
                .mt(px(12.))
                .flex()
                .child(stat(view::count(snapshot.active), "active"))
                .child(stat(view::count(snapshot.queued), "queued"))
                .child(stat(view::first_token(snapshot.first_token), "first token")),
        )
}

fn paint_line(history: &[Option<f32>], bounds: Bounds<Pixels>, colour: Hsla, window: &mut Window) {
    const STROKE: f32 = 2.0;
    let width = bounds.size.width.as_f32() - STROKE;
    let height = bounds.size.height.as_f32() - STROKE;
    let at = |(x, y): (f32, f32)| bounds.origin + point(px(x + STROKE / 2.0), px(y + STROKE / 2.0));
    for segment in view::chart_segments(history, width, height) {
        // A lone second between two gaps has no line, so it is a dot.
        if let [only] = segment[..] {
            let corner = at(only) - point(px(1.), px(1.));
            window.paint_quad(fill(
                Bounds::new(corner, size(px(STROKE), px(STROKE))),
                colour,
            ));
            continue;
        }
        let mut path = PathBuilder::stroke(px(STROKE));
        let mut points = segment.into_iter();
        if let Some(first) = points.next() {
            path.move_to(at(first));
        }
        for next in points {
            path.line_to(at(next));
        }
        if let Ok(path) = path.build() {
            window.paint_path(path, colour);
        }
    }
}

fn memory_card(snapshot: &Snapshot, p: &Palette, border: u32) -> Div {
    let card = card(p, border).child(title(p, "MEMORY"));
    let Some(bar) = snapshot.memory.as_ref().map(view::memory_bar) else {
        return card
            .h(px(view::MEMORY_UNKNOWN_HEIGHT))
            .child(text(13., view::UNAVAILABLE).mt(px(8.)));
    };
    let stale = snapshot.stale_for.is_some();
    let part = |share: f32, colour: u32| {
        div()
            .h_full()
            .w(relative(share))
            .bg(rgb(if stale { p.muted } else { colour }))
    };
    let colours = [p.model, p.cache, p.muted];
    let legend = bar.labels.into_iter().zip(colours).map(|(label, colour)| {
        div()
            .flex()
            .items_center()
            .gap(px(5.))
            .child(div().size(px(8.)).rounded_full().bg(rgb(colour)))
            .child(text(12., label).text_color(rgb(if stale { p.muted } else { p.text })))
    });
    card.h(px(view::MEMORY_HEIGHT))
        .child(
            div()
                .mt(px(10.))
                .h(px(12.))
                .flex()
                // The gap tells model from cache without colour.
                .gap(px(1.))
                .rounded(px(6.))
                .overflow_hidden()
                .bg(rgb(p.track))
                .child(part(bar.model, p.model))
                .child(part(bar.cache, p.cache)),
        )
        .child(div().mt(px(10.)).flex().justify_between().children(legend))
}

/// The qix mark in its own colours.
fn logo() -> impl IntoElement {
    canvas(
        |_, _, _| (),
        |bounds: Bounds<Pixels>, (), window, _| {
            let at = |x: f32, y: f32| bounds.origin + point(px(x), px(y));
            let dot = |window: &mut Window, x: f32, y: f32, radius: f32, colour: u32| {
                let corner = at(x - radius, y - radius);
                let side = px(radius * 2.0);
                window.paint_quad(
                    fill(Bounds::new(corner, size(side, side)), rgb(colour))
                        .corner_radii(px(radius)),
                );
            };
            let strokes = [
                (
                    0x2563eb,
                    [(2.1, 19.8), (5.8, 19.8), (19.4, 5.1), (23.0, 5.1)],
                ),
                (
                    0x00b2a9,
                    [(2.1, 5.1), (5.8, 5.1), (19.4, 19.8), (23.0, 19.8)],
                ),
            ];
            for (colour, points) in strokes {
                let mut path = PathBuilder::stroke(px(4.3));
                path.move_to(at(points[0].0, points[0].1));
                for (x, y) in &points[1..] {
                    path.line_to(at(*x, *y));
                }
                if let Ok(path) = path.build() {
                    window.paint_path(path, rgb(colour));
                }
                for (x, y) in [points[0], points[3]] {
                    dot(window, x, y, 2.15, colour);
                }
            }
            dot(window, 12.6, 12.5, 4.2, 0xd97706);
        },
    )
    .size(px(25.))
}

/// How tall the window must be for what `data` shows now.
pub fn height(data: &Model, cx: &App) -> f32 {
    let cards = view::cards(&data.snapshot, &data.model_folder, data.page);
    let lines = cards
        .iter()
        .find_map(|card| match card {
            Card::Notice(sentence) => Some(wrapped_lines(sentence, cx)),
            _ => None,
        })
        .unwrap_or(0);
    view::popup_height(&cards, lines, data.snapshot.api_address.is_some())
}

/// The lines the notice card will need, shaped as GPUI will draw them.
fn wrapped_lines(sentence: &str, cx: &App) -> usize {
    let run = TextRun {
        len: sentence.len(),
        font: font(".SystemUIFont"),
        color: rgb(0).into(),
        background_color: None,
        underline: None,
        strikethrough: None,
    };
    WindowTextSystem::new(cx.text_system().clone())
        .shape_text(
            SharedString::from(sentence.to_string()),
            px(NOTICE_SIZE),
            &[run],
            Some(px(NOTICE_WIDTH)),
            None,
        )
        .map_or(1, |lines| {
            lines
                .iter()
                .map(|line| line.wrap_boundaries().len() + 1)
                .sum()
        })
}

/// The folder named in the "no model" sentence.
pub fn folder_name(dirs: &[std::path::PathBuf]) -> String {
    let home = std::env::var_os("HOME");
    dirs.first().map_or_else(
        || "the model folder".to_string(),
        |dir| view::tilde(dir, home.as_deref().map(Path::new)),
    )
}
