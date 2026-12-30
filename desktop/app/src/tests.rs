//! Two checks of the logic that can be wrong without a window showing it.

use std::time::Duration;

use qix_core::{EngineState, Memory, Snapshot, text};

use crate::demo::{self, DemoState};
use crate::theme::{self, DARK, LIGHT};
use crate::view::Page;
use crate::{icon, view};

#[test]
fn every_state_says_what_it_is_and_missing_values_say_unavailable() {
    let menu = |state| {
        let text = view::menu_text(&demo::snapshot(state));
        (
            text.state,
            text.action,
            text.action_enabled,
            text.copy_enabled,
            text.key_enabled,
        )
    };
    // No key is asked for unless the user turns it on.
    let row = |s: &str, a, enabled, copy| (s.to_string(), a, enabled, copy, false);
    // The window and `qix-cli status` take a state's words from the same functions.
    let states = [
        DemoState::Stopped,
        DemoState::Loading,
        DemoState::Serving,
        DemoState::Stale,
        DemoState::Attention,
    ];
    for snapshot in states.map(demo::snapshot) {
        let word = view::state_word(&snapshot.state).0;
        assert_eq!(word, text::state_word(&snapshot.state));
        assert_eq!(view::header_note(&snapshot), text::state_note(&snapshot));
    }
    assert_eq!(
        menu(DemoState::Stopped),
        row("qix: Stopped", "Start engine", true, false)
    );
    assert_eq!(
        menu(DemoState::NoModels),
        row("qix: Stopped", "Start engine", false, false)
    );
    assert_eq!(
        menu(DemoState::Loading),
        row("qix: Loading", "Stop engine", true, false)
    );
    assert_eq!(
        menu(DemoState::Serving),
        row("qix: Serving", "Stop engine", true, true)
    );
    assert_eq!(
        menu(DemoState::Attention),
        row("qix: Needs attention", "Start engine", true, false)
    );
    let keyed = |state| Snapshot {
        key_required: true,
        ..demo::snapshot(state)
    };
    let text = view::menu_text(&keyed(DemoState::Ready));
    assert_eq!((text.key, text.key_enabled), ("Copy API key", true));
    assert!(!view::menu_text(&keyed(DemoState::Stopped)).key_enabled);
    let stopping = Snapshot {
        state: EngineState::Stopping,
        ..demo::snapshot(DemoState::Serving)
    };
    assert!(!view::menu_text(&stopping).action_enabled);
    assert_eq!(
        view::header_note(&stopping).as_deref(),
        Some("Running requests finish first.")
    );
    assert_eq!(
        view::header_note(&demo::snapshot(DemoState::Stale)).as_deref(),
        Some("Not answering. Values are 12 s old.")
    );
    // With no model, the list to download stands where "No model found" did.
    let empty = demo::snapshot(DemoState::NoModels);
    assert_eq!(view::notice(&empty, "~/models"), None);
    assert_eq!(
        view::cards(&empty, "~/models", Page::Engine),
        [view::Card::Available(2)]
    );
    let nothing_offered = Snapshot::default();
    let notice = view::notice(&nothing_offered, "~/models");
    assert!(notice.is_some_and(|text| text.contains("~/models")));
    let rows = view::offer_rows(&empty);
    assert_eq!(rows[0].detail, "4.3 GB · fits");
    assert_eq!(rows[1].detail, "16.1 GB · does not fit (short by 2.3 GB)");
    assert!(rows.iter().all(|row| row.button == "Download"));
    let running = demo::downloading(&empty, "qwen2.5-coder-7b");
    let row = view::offer_rows(&running).remove(0);
    assert_eq!(
        (row.detail.as_str(), row.button),
        ("42% of 4.3 GB", "Cancel")
    );

    assert_eq!(view::speed(None), ("Unavailable".into(), None));
    assert_eq!(view::speed(Some(f32::NAN)), ("Unavailable".into(), None));
    assert_eq!(view::speed(Some(0.0)), ("0.0".into(), Some("tok/s")));
    assert_eq!(view::count(None), "Unavailable");
    assert_eq!(view::count(Some(0)), "0");
    assert_eq!(view::first_token(None), "Not yet");
    assert_eq!(
        view::first_token(Some(Duration::from_millis(400))),
        "400 ms"
    );
    assert_eq!(
        view::first_token(Some(Duration::from_millis(1250))),
        "1.2 s"
    );
    assert_eq!(text::age(Duration::from_secs(200)), "3 min");

    let bar = view::memory_bar(&Memory {
        model_bytes: 4 << 30,
        cache_bytes: 2 << 30,
        budget_bytes: 16 << 30,
    });
    assert_eq!((bar.model, bar.cache), (0.25, 0.125));
    assert_eq!(bar.labels, ["Model 4.0 GB", "Cache 2.0 GB", "Free 10.0 GB"]);
    let over = view::memory_bar(&Memory {
        model_bytes: 3,
        cache_bytes: 1,
        budget_bytes: 0,
    });
    assert_eq!(over.model + over.cache, 1.0);

    // The window is as tall as its cards.
    let height = |state, lines, page| {
        let snapshot = demo::snapshot(state);
        let cards = view::cards(&snapshot, "~/models", page);
        view::popup_height(&cards, lines, snapshot.api_address.is_some())
    };
    assert_eq!(height(DemoState::Serving, 0, Page::Engine), 510.0);
    assert_eq!(height(DemoState::Loading, 0, Page::Engine), 280.0);
    assert_eq!(height(DemoState::Stopped, 2, Page::Engine), 254.0);
    assert_eq!(height(DemoState::NoModels, 2, Page::Engine), 249.0);
    assert_eq!(height(DemoState::Attention, 2, Page::Engine), 254.0);
    assert_eq!(height(DemoState::Serving, 0, Page::Models), 410.0);
    assert_eq!(height(DemoState::Serving, 0, Page::Settings), 278.0);
    assert_eq!(
        view::popup_height(&[view::Card::ModelList(40)], 0, true),
        view::MAX_HEIGHT
    );

    // Five states, five different icons.
    let states = [
        DemoState::Stopped,
        DemoState::Loading,
        DemoState::Ready,
        DemoState::Serving,
        DemoState::Attention,
    ];
    let icons: Vec<_> = states
        .map(|s| icon::render(icon::shape(&demo::snapshot(s).state), 0))
        .into_iter()
        .collect();
    for (i, a) in icons.iter().enumerate() {
        assert_eq!(a.len(), (icon::SIZE * icon::SIZE * 4) as usize);
        assert!(a.chunks(4).any(|pixel| pixel[3] == 255));
        assert!(icons[i + 1..].iter().all(|b| a != b));
    }
}

#[test]
fn the_chart_breaks_at_gaps_and_text_reaches_contrast() {
    let segments =
        view::chart_segments(&[Some(5.0), Some(10.0), None, None, Some(10.0)], 59.0, 11.0);
    // Five seconds sit at the right edge of a 60-second line, one unit apart.
    assert_eq!(segments.len(), 2);
    let rounded: Vec<Vec<_>> = segments
        .iter()
        .map(|line| line.iter().map(|(x, y)| (x.round(), y.round())).collect())
        .collect();
    assert_eq!(rounded[0], [(55.0, 6.0), (56.0, 1.0)]);
    assert_eq!(rounded[1], [(59.0, 1.0)]);
    assert!(view::chart_segments(&[None, None], 59.0, 11.0).is_empty());
    assert_eq!(
        view::chart_segments(&[Some(0.0)], 59.0, 11.0),
        [[(59.0, 11.0)]]
    );

    // The backdrop is the worst thing that can show through the shell.
    for (theme, p, backdrop) in [("light", LIGHT, 0x000000), ("dark", DARK, 0xffffff)] {
        let shell = theme::over(p.shell, theme::SHELL_OPACITY, backdrop);
        let pairs = [
            ("text", p.text),
            ("muted", p.muted),
            ("good", p.good),
            ("busy", p.busy),
            ("warn", p.warn),
        ];
        for (name, colour) in pairs {
            for (place, under) in [("card", p.card), ("shell", shell)] {
                let ratio = theme::contrast(colour, under);
                println!("{theme} {name} on {place}: {ratio:.2}");
                assert!(ratio >= 4.5, "{theme} {name} on {place} is {ratio:.2}");
            }
        }
    }
}
