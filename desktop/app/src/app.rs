//! The menu bar icon, its menu, the popup window and the one loop that takes
//! every event: from the core, the tray, AppKit and signals.

use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use futures::StreamExt as _;
use futures::channel::mpsc::{UnboundedReceiver, UnboundedSender, unbounded};
use gpui_kit::{
    App, AppContext as _, AsyncApp, Bounds, DisplayId, Entity, QuitMode, Task,
    WindowBackgroundAppearance, WindowBounds, WindowHandle, WindowKind, WindowOptions,
    WindowingRequest, point, px, size,
};
use objc2::rc::Retained;
use objc2_app_kit::{NSStatusItem, NSWindow};
use qix_core::service;
use qix_core::{Client, EngineState, Intent, Launch, Role, Session, Snapshot, default_model_dirs};
use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
use signal_hook::iterator::Signals;
use tray_icon::menu::{ContextMenu as _, Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

use crate::args::Args;
use crate::demo::{self, DemoState};
use crate::popup::{self, Model, Popup};
use crate::view::Page;
use crate::{icon, mac, view};

/// The popup and the chart change at most this often.
const REPAINT: Duration = Duration::from_millis(100);
/// One step of the moving arc.
const TICK: Duration = Duration::from_millis(125);
const NOTE: Duration = Duration::from_secs(2);

/// What a copy button puts on the clipboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Copied {
    Address,
    Key,
}

#[derive(Clone, Debug)]
pub enum Msg {
    Snapshot(Arc<Snapshot>),
    Tray {
        button: MouseButton,
        down: bool,
    },
    Menu(MenuId),
    /// The popup's switch or the menu's Start or Stop.
    Toggle,
    Select(PathBuf),
    /// A button of the list of models to download.
    Download(String),
    CancelDownload(String),
    Copy(Copied),
    /// The settings' switch for the API key.
    RequireKey(bool),
    NoteExpired(u32),
    OutsideClick,
    /// Another program came to the front.
    AppActivated(i32),
    SpaceChanged,
    /// Close the popup, for this reason.
    Close(&'static str),
    Show(Page),
    Open,
    Tick,
    Repaint,
    Quit,
}

#[derive(Clone)]
enum Source {
    Live(Arc<Client>),
    Demo,
}

impl Source {
    fn shutdown(&self) {
        if let Source::Live(client) = self {
            client.shutdown();
        }
    }
}

pub fn run(args: Args) -> Result<(), String> {
    let (messages, inbox) = unbounded();

    let mut signals = Signals::new([SIGTERM, SIGINT, SIGHUP])
        .map_err(|e| format!("cannot watch for signals: {e}"))?;
    let on_signal = messages.clone();
    thread::Builder::new()
        .name("signals".into())
        .spawn(move || {
            for _ in signals.forever() {
                let _ = on_signal.unbounded_send(Msg::Quit);
            }
        })
        .map_err(|e| format!("cannot start the signal thread: {e}"))?;

    let model_dirs = if !args.model_dirs.is_empty() {
        args.model_dirs.clone()
    } else if let Some(list) = std::env::var_os("QIX_MODEL_DIRS").filter(|v| !v.is_empty()) {
        std::env::split_paths(&list).collect()
    } else {
        default_model_dirs()
    };
    let model_folder = popup::folder_name(&model_dirs);
    let (source, first) = match args.demo {
        Some(state) => (Source::Demo, Arc::new(demo::snapshot(state))),
        None => {
            let client = Arc::new(Client::connect(service_launch(&args)));
            let first = client.latest();
            bridge(Arc::clone(&client), messages.clone())?;
            (Source::Live(client), first)
        }
    };

    let demo = args.demo.is_some();
    let open = args.open;
    gpui_kit::application()
        // On macOS this is what keeps the app out of the Dock.
        .with_windowing(WindowingRequest::Headless)
        .with_quit_mode(QuitMode::Explicit)
        .run(move |cx| {
            let model = cx.new(|_| Model {
                snapshot: Arc::default(),
                demo,
                model_folder,
                note: None,
                page: Page::Engine,
                phase: 0,
                access: mac::accessibility(),
            });
            let on_quit = source.clone();
            cx.on_app_quit(move |_| {
                on_quit.shutdown();
                async {}
            })
            .detach();
            match Controller::new(source.clone(), messages, model) {
                Ok(controller) => start(controller, inbox, first, open, cx),
                Err(message) => {
                    eprintln!("qix-desktop: {message}");
                    source.shutdown();
                    std::process::exit(1);
                }
            }
        });
    Ok(())
}

/// How to start the service: the `qix-cli` beside this program, with what the arguments set.
fn service_launch(args: &Args) -> Result<Launch, String> {
    let mut launch = service::beside("qix-cli").and_then(Launch::new)?;
    let full = |path: &PathBuf| {
        std::path::absolute(path).map_err(|e| format!("{} is not a path: {e}.", path.display()))
    };
    if let Some(engine) = &args.engine {
        launch
            .envs
            .push(("QIX_ENGINE".into(), full(engine)?.into()));
    }
    if !args.model_dirs.is_empty() {
        let dirs = args
            .model_dirs
            .iter()
            .map(full)
            .collect::<Result<Vec<_>, _>>()?;
        let list = std::env::join_paths(dirs).map_err(|e| format!("--model-dir: {e}."))?;
        launch.envs.push(("QIX_MODEL_DIRS".into(), list));
    }
    if args.port != 0 {
        launch
            .envs
            .push(("QIX_PORT".into(), args.port.to_string().into()));
    }
    // A service that runs already keeps what it was started with.
    if !launch.envs.is_empty()
        && matches!(Session::attach(&launch.run_dir, Role::Command), Ok(Some(_)))
    {
        eprintln!(
            "qix-desktop: the qix service already runs, so --engine, --model-dir and --port are \
             not used."
        );
    }
    Ok(launch)
}

/// Hands the service's snapshots to the event loop, at most ten a second. The
/// client keeps only the newest, so nothing piles up while this thread waits.
fn bridge(client: Arc<Client>, messages: UnboundedSender<Msg>) -> Result<(), String> {
    thread::Builder::new()
        .name("snapshots".into())
        .spawn(move || {
            while let Some(snapshot) = client.next() {
                if messages.unbounded_send(Msg::Snapshot(snapshot)).is_err() {
                    break;
                }
                thread::sleep(REPAINT);
            }
        })
        .map(|_| ())
        .map_err(|e| format!("cannot start the snapshot thread: {e}"))
}

fn start(
    mut controller: Controller,
    mut inbox: UnboundedReceiver<Msg>,
    first: Arc<Snapshot>,
    open: bool,
    cx: &mut App,
) {
    cx.spawn(async move |cx: &mut AsyncApp| {
        controller.apply(first, cx);
        if open {
            // The menu bar places a new icon a moment after it is made.
            controller.later(Duration::from_millis(400), Msg::Open, cx);
        }
        while let Some(message) = inbox.next().await {
            controller.handle(message, cx).await;
        }
    })
    .detach();
}

struct MenuItems {
    state: MenuItem,
    action: MenuItem,
    copy: MenuItem,
    key: MenuItem,
    settings: MenuItem,
    quit: MenuItem,
}

struct Controller {
    source: Source,
    messages: UnboundedSender<Msg>,
    model: Entity<Model>,
    tray: TrayIcon,
    status_item: Retained<NSStatusItem>,
    items: MenuItems,
    /// What the menu shows now.
    menu: Option<view::MenuText>,
    popup: Option<OpenPopup>,
    drawn: (icon::Shape, u32),
    ticker: Option<Task<()>>,
    ticks: u32,
    painted: Instant,
    repaint_due: bool,
    note: u32,
    /// Kept alive for AppKit, which holds neither.
    _outside_clicks: Option<Retained<objc2::runtime::AnyObject>>,
    _press: Option<Retained<mac::StatusPress>>,
    _switches: mac::Switches,
}

struct OpenPopup {
    window: WindowHandle<Popup>,
    frame: Retained<NSWindow>,
    height: f32,
    /// The program in front when the popup opened.
    front: Option<i32>,
}

fn template(shape: icon::Shape, frame: u32) -> Result<Icon, String> {
    Icon::from_rgba_with_scale(icon::render(shape, frame), icon::SIZE, icon::SIZE, 2.0)
        .map_err(|e| format!("cannot make the menu bar icon: {e}"))
}

impl Controller {
    fn new(
        source: Source,
        messages: UnboundedSender<Msg>,
        model: Entity<Model>,
    ) -> Result<Self, String> {
        let items = MenuItems {
            state: MenuItem::new("qix", false, None),
            action: MenuItem::new("Start engine", false, None),
            copy: MenuItem::new("Copy API address", false, None),
            key: MenuItem::new("No API key needed", false, None),
            settings: MenuItem::new("Settings…", true, None),
            quit: MenuItem::new("Quit qix", true, None),
        };
        // GPUI does not report the popup's focus to assistive tools.
        let voice_over = MenuItem::new("VoiceOver: the window is not fully usable", false, None);
        let menu = Menu::new();
        menu.append_items(&[
            &items.state,
            &PredefinedMenuItem::separator(),
            &items.action,
            &items.copy,
            &items.key,
            &PredefinedMenuItem::separator(),
            &items.settings,
            &voice_over,
            &items.quit,
        ])
        .map_err(|e| format!("cannot build the menu: {e}"))?;

        let drawn = (icon::Shape::Outline, 0);
        let tray = TrayIconBuilder::new()
            .with_menu(Box::new(menu.clone()))
            .with_menu_on_left_click(false)
            .with_icon_templated(template(drawn.0, drawn.1)?)
            .build()
            .map_err(|e| format!("cannot add the menu bar icon: {e}"))?;
        let status_item = tray
            .ns_status_item()
            .ok_or("the menu bar gave no status item")?;

        let tray_events = messages.clone();
        TrayIconEvent::set_event_handler(Some(move |event| {
            if let TrayIconEvent::Click {
                button,
                button_state,
                ..
            } = event
            {
                let down = button_state == MouseButtonState::Down;
                let _ = tray_events.unbounded_send(Msg::Tray { button, down });
            }
        }));
        let menu_events = messages.clone();
        MenuEvent::set_event_handler(Some(Arc::new(move |event: MenuEvent| {
            let _ = menu_events.unbounded_send(Msg::Menu(event.id));
        })));
        let outside = messages.clone();
        let outside_clicks = mac::monitor_outside_clicks(move || {
            let _ = outside.unbounded_send(Msg::OutsideClick);
        });
        let press = mac::open_menu_on_press(&status_item, menu.ns_menu());
        let switched = messages.clone();
        let switches = mac::watch_switches(move |switch| {
            let _ = switched.unbounded_send(match switch {
                mac::Switch::App(pid) => Msg::AppActivated(pid),
                mac::Switch::Space => Msg::SpaceChanged,
            });
        });

        Ok(Self {
            source,
            messages,
            model,
            tray,
            status_item,
            items,
            menu: None,
            popup: None,
            drawn,
            ticker: None,
            ticks: 0,
            painted: Instant::now(),
            repaint_due: false,
            note: 0,
            _outside_clicks: outside_clicks,
            _press: press,
            _switches: switches,
        })
    }

    fn send(&self, message: Msg) {
        // This loop owns the receiver, so the send cannot fail while it runs.
        let _ = self.messages.unbounded_send(message);
    }

    fn later(&self, after: Duration, message: Msg, cx: &mut AsyncApp) {
        let messages = self.messages.clone();
        let timer = cx.background_executor().timer(after);
        cx.background_executor()
            .spawn(async move {
                timer.await;
                let _ = messages.unbounded_send(message);
            })
            .detach();
    }

    fn snapshot(&self, cx: &mut AsyncApp) -> Arc<Snapshot> {
        cx.update(|cx| Arc::clone(&self.model.read(cx).snapshot))
    }

    async fn handle(&mut self, message: Msg, cx: &mut AsyncApp) {
        match message {
            Msg::Snapshot(snapshot) => self.apply(snapshot, cx),
            Msg::Tray { button, down } => match button {
                // Control and click opens the menu, as a right click does.
                MouseButton::Left if mac::control_held() => self.close("menu", cx),
                MouseButton::Left if !down => {
                    if self.popup.is_some() {
                        self.close("click on the icon", cx);
                    } else {
                        self.open(cx).await;
                    }
                }
                MouseButton::Right if down => self.close("menu", cx),
                _ => {}
            },
            Msg::Menu(id) => {
                if id == *self.items.action.id() {
                    self.send(Msg::Toggle);
                } else if id == *self.items.copy.id() {
                    self.send(Msg::Copy(Copied::Address));
                } else if id == *self.items.key.id() {
                    self.send(Msg::Copy(Copied::Key));
                } else if id == *self.items.settings.id() {
                    self.open(cx).await;
                    self.send(Msg::Show(Page::Settings));
                } else if id == *self.items.quit.id() {
                    self.send(Msg::Quit);
                }
            }
            Msg::Toggle => {
                if let Some(intent) = view::switch(&self.snapshot(cx)).intent() {
                    self.ask(intent, cx);
                }
            }
            Msg::Show(page) => {
                cx.update(|cx| self.model.update(cx, |model, _| model.page = page));
                // A click is answered at once, outside the ten a second.
                self.paint(cx);
            }
            Msg::Select(path) => {
                cx.update(|cx| self.model.update(cx, |model, _| model.page = Page::Engine));
                self.paint(cx);
                let current = self.snapshot(cx);
                if current.selected.as_ref().is_none_or(|m| m.path != path) {
                    self.ask(Intent::Select(path), cx);
                }
            }
            Msg::Download(name) => self.ask(Intent::Download(name), cx),
            Msg::CancelDownload(name) => self.ask(Intent::CancelDownload(name), cx),
            Msg::Copy(what) => self.copy(what, cx),
            Msg::RequireKey(on) => self.ask(Intent::RequireKey(on), cx),
            Msg::NoteExpired(note) => {
                if note == self.note {
                    cx.update(|cx| self.model.update(cx, |model, _| model.note = None));
                    self.repaint(cx);
                }
            }
            // A press on our own icon is the tray's to handle.
            Msg::OutsideClick => {
                if !mac::mouse_over(&self.status_item) {
                    self.close("click outside", cx);
                }
            }
            Msg::AppActivated(pid) => {
                let ours = u32::try_from(pid).is_ok_and(|pid| pid == std::process::id());
                let other = self
                    .popup
                    .as_ref()
                    .is_some_and(|popup| popup.front != Some(pid));
                if other && !ours {
                    self.close("another app came to the front", cx);
                }
            }
            Msg::SpaceChanged => self.close("the Space changed", cx),
            Msg::Close(reason) => self.close(reason, cx),
            Msg::Open => self.open(cx).await,
            Msg::Tick => self.tick(cx),
            Msg::Repaint => {
                self.repaint_due = false;
                self.repaint(cx);
            }
            Msg::Quit => {
                self.close("quit", cx);
                // Off the main thread: a service that does not answer must not
                // hang the menu bar.
                let source = self.source.clone();
                cx.background_executor()
                    .spawn(async move { source.shutdown() })
                    .await;
                cx.update(|cx| cx.quit());
            }
        }
    }

    /// Sends an intent to the service, or moves between samples in demo mode.
    fn ask(&mut self, intent: Intent, cx: &mut AsyncApp) {
        match &self.source {
            Source::Live(client) => client.send(intent),
            Source::Demo => {
                let current = self.snapshot(cx);
                let next = match intent {
                    Intent::Start => demo::snapshot(DemoState::Ready),
                    Intent::Stop => demo::snapshot(DemoState::Stopped),
                    Intent::Select(path) => Snapshot {
                        selected: current.models.iter().find(|m| m.path == path).cloned(),
                        ..(*current).clone()
                    },
                    // Sample progress, so the list can be looked at without a download.
                    Intent::Download(name) => demo::downloading(&current, &name),
                    Intent::CancelDownload(name) => demo::cancelled(&current, &name),
                    Intent::RequireKey(on) => Snapshot {
                        key_required: on,
                        ..(*current).clone()
                    },
                    Intent::PopupVisible(_) | Intent::RescanModels => return,
                };
                self.apply(Arc::new(next), cx);
            }
        }
    }

    fn apply(&mut self, snapshot: Arc<Snapshot>, cx: &mut AsyncApp) {
        let changed = cx.update(|cx| {
            self.model.update(cx, |model, _| {
                let changed = *model.snapshot != *snapshot;
                model.snapshot = Arc::clone(&snapshot);
                changed
            })
        });
        let menu = view::menu_text(&snapshot);
        // The first snapshot may equal the empty one, and the menu still needs it.
        if self.menu.as_ref() != Some(&menu) {
            self.items.state.set_text(&menu.state);
            self.items.action.set_text(menu.action);
            self.items.action.set_enabled(menu.action_enabled);
            self.items.copy.set_enabled(menu.copy_enabled);
            self.items.key.set_text(menu.key);
            self.items.key.set_enabled(menu.key_enabled);
            mac::set_label(&self.status_item, &menu.state);
            self.menu = Some(menu);
        }
        self.draw_icon(&snapshot);
        self.animate(&snapshot, cx);
        if changed {
            self.repaint(cx);
        }
    }

    fn draw_icon(&mut self, snapshot: &Snapshot) {
        let shape = icon::shape(&snapshot.state);
        let frame = match shape {
            icon::Shape::Arc => self.ticks % 8,
            // Once a second: half a second large, half a second small.
            icon::Shape::Dot => self.ticks / 4 % 2,
            _ => 0,
        };
        if self.drawn == (shape, frame) {
            return;
        }
        match template(shape, frame).and_then(|icon| {
            self.tray
                .set_icon_templated(Some(icon))
                .map_err(|e| e.to_string())
        }) {
            Ok(()) => self.drawn = (shape, frame),
            Err(message) => eprintln!("qix-desktop: {message}"),
        }
    }

    /// Runs the ticker only while something moves.
    fn animate(&mut self, snapshot: &Snapshot, cx: &mut AsyncApp) {
        let moves = matches!(
            icon::shape(&snapshot.state),
            icon::Shape::Arc | icon::Shape::Dot
        );
        let still = mac::accessibility().reduce_motion;
        if !moves || still {
            self.ticker = None;
        } else if self.ticker.is_none() {
            let messages = self.messages.clone();
            let executor = cx.background_executor().clone();
            self.ticker = Some(cx.background_executor().spawn(async move {
                loop {
                    executor.timer(TICK).await;
                    if messages.unbounded_send(Msg::Tick).is_err() {
                        break;
                    }
                }
            }));
        }
    }

    fn tick(&mut self, cx: &mut AsyncApp) {
        self.ticks = self.ticks.wrapping_add(1);
        let snapshot = self.snapshot(cx);
        self.draw_icon(&snapshot);
        let indeterminate = snapshot.state == EngineState::Loading { progress: None };
        if indeterminate && self.popup.is_some() {
            cx.update(|cx| {
                self.model
                    .update(cx, |model, _| model.phase = model.phase.wrapping_add(1));
            });
            self.repaint(cx);
        }
    }

    /// Redraws the popup, if one is open, at most ten times a second.
    fn repaint(&mut self, cx: &mut AsyncApp) {
        if self.popup.is_none() {
            return;
        }
        let wait = REPAINT.saturating_sub(self.painted.elapsed());
        if wait.is_zero() {
            self.paint(cx);
        } else if !self.repaint_due {
            self.repaint_due = true;
            self.later(wait, Msg::Repaint, cx);
        }
    }

    fn height(&self, cx: &mut AsyncApp) -> f32 {
        cx.update(|cx| popup::height(self.model.read(cx), cx))
    }

    /// Sizes the open popup to its content, then redraws it.
    fn paint(&mut self, cx: &mut AsyncApp) {
        let height = self.height(cx);
        if let Some(popup) = &mut self.popup
            && popup.height != height
        {
            popup.height = height;
            // Not inside `cx.update`: AppKit calls back into GPUI from here.
            mac::set_height_keeping_top(&popup.frame, f64::from(height));
        }
        self.painted = Instant::now();
        cx.update(|cx| self.model.update(cx, |_, cx| cx.notify()));
    }

    fn copy(&mut self, what: Copied, cx: &mut AsyncApp) {
        let copied = match (what, &self.source) {
            (Copied::Address, _) => {
                let Some(address) = self.snapshot(cx).api_address.clone() else {
                    return;
                };
                mac::copy(&address)
            }
            // Demo mode never reads a key.
            (Copied::Key, Source::Demo) => mac::copy("sample-key"),
            (Copied::Key, Source::Live(client)) => client
                .api_key()
                .is_some_and(|key| mac::copy_concealed(key.expose())),
        };
        let note = if copied { "Copied" } else { "Copy failed" };
        self.note = self.note.wrapping_add(1);
        cx.update(|cx| {
            self.model
                .update(cx, |model, _| model.note = Some((what, note)))
        });
        self.repaint(cx);
        self.later(NOTE, Msg::NoteExpired(self.note), cx);
    }

    async fn open(&mut self, cx: &mut AsyncApp) {
        if self.popup.is_some() {
            return;
        }
        let Some(anchor) = mac::anchor_under(&self.status_item, popup::WIDTH) else {
            eprintln!("qix-desktop: the menu bar icon is on no screen");
            return;
        };
        let access = mac::accessibility();
        let front = mac::front_app();
        let model = self.model.clone();
        cx.update(|cx| {
            model.update(cx, |model, _| {
                model.access = access;
                model.page = Page::Engine;
            })
        });
        let height = self.height(cx);
        let messages = self.messages.clone();
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(Bounds::new(
                point(px(anchor.x), px(anchor.y)),
                size(px(popup::WIDTH), px(height)),
            ))),
            display_id: Some(DisplayId::new(anchor.display)),
            titlebar: None,
            // GPUI makes this a non-activating NSPanel that joins full-screen spaces.
            kind: WindowKind::PopUp,
            is_movable: false,
            is_resizable: false,
            is_minimizable: false,
            focus: true,
            show: true,
            window_background: WindowBackgroundAppearance::Transparent,
            ..WindowOptions::default()
        };
        let opening = cx.update(|cx| {
            cx.open_window(options, move |window, cx| {
                if !access.reduce_transparency {
                    mac::add_backdrop(window, f64::from(popup::RADIUS));
                }
                cx.new(|cx| Popup::new(model, messages, window, cx))
            })
        });
        match opening.await {
            Ok(window) => {
                let frame = window
                    .update(cx, |_, window, _| mac::ns_window(window))
                    .ok()
                    .flatten();
                let Some(frame) = frame else {
                    eprintln!("qix-desktop: the popup has no native window");
                    let _ = window.update(cx, |_, window, _| window.remove_window());
                    return;
                };
                self.popup = Some(OpenPopup {
                    window,
                    frame,
                    height,
                    front,
                });
                // The content may have changed while the window was opening.
                self.paint(cx);
                self.ask(Intent::PopupVisible(true), cx);
                self.ask(Intent::RescanModels, cx);
                let snapshot = self.snapshot(cx);
                self.animate(&snapshot, cx);
            }
            Err(e) => eprintln!("qix-desktop: cannot open the popup: {e}"),
        }
    }

    fn close(&mut self, reason: &str, cx: &mut AsyncApp) {
        let Some(popup) = self.popup.take() else {
            return;
        };
        eprintln!("qix-desktop: popup closed: {reason}");
        // An error means the window is already gone.
        let _ = popup
            .window
            .update(cx, |_, window, _| window.remove_window());
        self.ask(Intent::PopupVisible(false), cx);
    }
}
