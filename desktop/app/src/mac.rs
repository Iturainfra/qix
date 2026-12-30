//! The few AppKit calls GPUI and `tray-icon` do not offer.

use std::ffi::c_void;
use std::ptr::NonNull;

use block2::RcBlock;
use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject, ProtocolObject};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSAutoresizingMaskOptions, NSEvent, NSEventMask, NSEventModifierFlags, NSMenu, NSPasteboard,
    NSPasteboardContentsOptions, NSPasteboardTypeString, NSRunningApplication, NSScreen,
    NSStatusItem, NSView, NSVisualEffectBlendingMode, NSVisualEffectMaterial, NSVisualEffectState,
    NSVisualEffectView, NSWindow, NSWindowOrderingMode, NSWorkspace,
    NSWorkspaceActiveSpaceDidChangeNotification, NSWorkspaceApplicationKey,
    NSWorkspaceDidActivateApplicationNotification,
};
use objc2_foundation::{
    NSArray, NSNotification, NSNumber, NSObject, NSObjectProtocol, NSPoint, NSRect, NSString,
    ns_string,
};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};

/// The system's accessibility switches.
#[derive(Clone, Copy, Debug, Default)]
pub struct Accessibility {
    pub reduce_transparency: bool,
    pub increase_contrast: bool,
    pub reduce_motion: bool,
}

pub fn accessibility() -> Accessibility {
    let workspace = NSWorkspace::sharedWorkspace();
    Accessibility {
        reduce_transparency: workspace.accessibilityDisplayShouldReduceTransparency(),
        increase_contrast: workspace.accessibilityDisplayShouldIncreaseContrast(),
        reduce_motion: workspace.accessibilityDisplayShouldReduceMotion(),
    }
}

pub fn copy(text: &str) -> bool {
    let board = NSPasteboard::generalPasteboard();
    board.clearContents();
    // SAFETY: a constant AppKit exports for the life of the process.
    board.setString_forType(&NSString::from_str(text), unsafe { NSPasteboardTypeString })
}

/// Puts `text` on the clipboard of this Mac only, so Universal Clipboard does not carry it to
/// other devices, and marks it concealed, so clipboard history tools that follow nspasteboard.org
/// do not keep it.
pub fn copy_concealed(text: &str) -> bool {
    let concealed = ns_string!("org.nspasteboard.ConcealedType");
    // SAFETY: a constant AppKit exports for the life of the process.
    let plain = unsafe { NSPasteboardTypeString };
    let board = NSPasteboard::generalPasteboard();
    board.prepareForNewContentsWithOptions(NSPasteboardContentsOptions::CurrentHostOnly);
    let types = NSArray::from_slice(&[plain, concealed]);
    // SAFETY: with no owner AppKit never calls back for the data.
    unsafe { board.addTypes_owner(&types, None) };
    // The mark goes first: the text must never be on the board without it.
    board.setString_forType(ns_string!(""), concealed)
        && board.setString_forType(&NSString::from_str(text), plain)
}

pub fn control_held() -> bool {
    NSEvent::modifierFlags_class().contains(NSEventModifierFlags::Control)
}

/// Calls `clicked` for every mouse button press that goes to another program.
/// The monitor lives as long as the returned object is kept.
pub fn monitor_outside_clicks(clicked: impl Fn() + 'static) -> Option<Retained<AnyObject>> {
    let block = RcBlock::new(move |_: NonNull<NSEvent>| clicked());
    let mask =
        NSEventMask::LeftMouseDown | NSEventMask::RightMouseDown | NSEventMask::OtherMouseDown;
    NSEvent::addGlobalMonitorForEventsMatchingMask_handler(mask, &block)
}

fn item_frame(item: &NSStatusItem) -> Option<NSRect> {
    let mtm = MainThreadMarker::new()?;
    Some(item.button(mtm)?.window()?.frame())
}

fn contains(frame: NSRect, point: NSPoint) -> bool {
    (frame.origin.x..=frame.origin.x + frame.size.width).contains(&point.x)
        && (frame.origin.y..=frame.origin.y + frame.size.height).contains(&point.y)
}

/// Whether the pointer is over our menu bar icon.
pub fn mouse_over(item: &NSStatusItem) -> bool {
    item_frame(item).is_some_and(|frame| contains(frame, NSEvent::mouseLocation()))
}

/// Where the popup goes: a display, and the top left corner on it in points,
/// measured from that display's top left.
#[derive(Clone, Copy, Debug)]
pub struct Anchor {
    pub display: u64,
    pub x: f32,
    pub y: f32,
}

pub fn anchor_under(item: &NSStatusItem, width: f32) -> Option<Anchor> {
    const GAP: f64 = 6.0;
    const MARGIN: f64 = 8.0;
    let mtm = MainThreadMarker::new()?;
    let icon = item_frame(item)?;
    let middle = NSPoint::new(
        icon.origin.x + icon.size.width / 2.0,
        icon.origin.y + icon.size.height / 2.0,
    );
    let screen = NSScreen::screens(mtm)
        .iter()
        .find(|screen| contains(screen.frame(), middle))?;
    let number = screen
        .deviceDescription()
        .objectForKey(ns_string!("NSScreenNumber"))?
        .downcast::<NSNumber>()
        .ok()?;
    let frame = screen.frame();
    let width = f64::from(width);
    let x = (middle.x - frame.origin.x - width / 2.0)
        .min(frame.size.width - width - MARGIN)
        .max(MARGIN);
    let y = frame.origin.y + frame.size.height - icon.origin.y + GAP;
    Some(Anchor {
        display: u64::from(number.as_u32()),
        x: x as f32,
        y: y as f32,
    })
}

pub struct PressIvars {
    item: Retained<NSStatusItem>,
    menu: Retained<NSMenu>,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "QixStatusPress"]
    #[ivars = PressIvars]
    pub struct StatusPress;

    unsafe impl NSObjectProtocol for StatusPress {}

    impl StatusPress {
        #[unsafe(method(press:))]
        fn press(&self, _sender: Option<&AnyObject>) {
            let PressIvars { item, menu } = self.ivars();
            let Some(button) = item.button(self.mtm()) else {
                return;
            };
            item.setMenu(Some(menu));
            // SAFETY: a press with a menu set opens the menu and sends no action.
            unsafe { button.performClick(None) };
            item.setMenu(None);
        }
    }
);

/// Makes a VoiceOver press on the menu bar icon open the menu. A mouse click
/// does not come this way. `menu` is muda's `NSMenu` pointer. The result must
/// be kept: the button does not own its target.
pub fn open_menu_on_press(
    item: &Retained<NSStatusItem>,
    menu: *mut c_void,
) -> Option<Retained<StatusPress>> {
    let mtm = MainThreadMarker::new()?;
    // SAFETY: muda hands out a live `NSMenu`, and `retain` rejects null.
    let menu = unsafe { Retained::retain(menu.cast::<NSMenu>()) }?;
    let button = item.button(mtm)?;
    let target = StatusPress::alloc(mtm).set_ivars(PressIvars {
        item: item.clone(),
        menu,
    });
    // SAFETY: the designated initializer of NSObject.
    let target: Retained<StatusPress> = unsafe { msg_send![super(target), init] };
    // SAFETY: the target implements `press:` and outlives the button.
    unsafe {
        button.setTarget(Some(&target));
        button.setAction(Some(sel!(press:)));
    }
    Some(target)
}

/// The words VoiceOver reads for the menu bar icon.
pub fn set_label(item: &NSStatusItem, label: &str) {
    let Some(button) = MainThreadMarker::new().and_then(|mtm| item.button(mtm)) else {
        return;
    };
    let label = NSString::from_str(label);
    // SAFETY: NSButton answers the NSAccessibility label setter.
    unsafe {
        let _: () = msg_send![&*button, setAccessibilityLabel: &*label];
    }
}

/// The AppKit view GPUI draws into.
fn gpui_view(window: &gpui_kit::Window) -> Option<&NSView> {
    let handle = HasWindowHandle::window_handle(window).ok()?;
    let RawWindowHandle::AppKit(handle) = handle.as_raw() else {
        return None;
    };
    // SAFETY: the handle points at the window's live GPUI view.
    Some(unsafe { handle.ns_view.cast::<NSView>().as_ref() })
}

pub fn ns_window(window: &gpui_kit::Window) -> Option<Retained<NSWindow>> {
    gpui_view(window)?.window()
}

/// Changes the window's height in one step and leaves its top edge in place.
pub fn set_height_keeping_top(window: &NSWindow, height: f64) {
    let mut frame = window.frame();
    frame.origin.y += frame.size.height - height;
    frame.size.height = height;
    window.setFrame_display(frame, true);
    // The shadow follows the content's outline, which just changed.
    window.invalidateShadow();
}

/// What makes an open popup stale without a click.
#[derive(Clone, Copy, Debug)]
pub enum Switch {
    /// The program with this process id came to the front.
    App(i32),
    /// Another Space is shown.
    Space,
}

/// Kept for as long as the notifications are wanted.
pub type Switches = [Retained<ProtocolObject<dyn NSObjectProtocol>>; 2];

pub fn front_app() -> Option<i32> {
    NSWorkspace::sharedWorkspace()
        .frontmostApplication()
        .map(|app| app.processIdentifier())
}

fn activated_app(note: &NSNotification) -> Option<i32> {
    // SAFETY: a constant AppKit exports for the life of the process.
    let key = unsafe { NSWorkspaceApplicationKey };
    note.userInfo()?
        .objectForKey(key)?
        .downcast::<NSRunningApplication>()
        .ok()
        .map(|app| app.processIdentifier())
}

pub fn watch_switches(switched: impl Fn(Switch) + Clone + 'static) -> Switches {
    let center = NSWorkspace::sharedWorkspace().notificationCenter();
    // SAFETY: constants AppKit exports for the life of the process.
    let (activated, space) = unsafe {
        (
            NSWorkspaceDidActivateApplicationNotification,
            NSWorkspaceActiveSpaceDidChangeNotification,
        )
    };
    let on_app = switched.clone();
    let app_block = RcBlock::new(move |note: NonNull<NSNotification>| {
        // SAFETY: AppKit passes a live notification for the length of the call.
        if let Some(pid) = activated_app(unsafe { note.as_ref() }) {
            on_app(Switch::App(pid));
        }
    });
    let space_block = RcBlock::new(move |_: NonNull<NSNotification>| switched(Switch::Space));
    // SAFETY: with no queue the block runs on the posting thread, and AppKit
    // posts workspace notifications on the main thread.
    unsafe {
        [
            center.addObserverForName_object_queue_usingBlock(
                Some(activated),
                None,
                None,
                &app_block,
            ),
            center.addObserverForName_object_queue_usingBlock(
                Some(space),
                None,
                None,
                &space_block,
            ),
        ]
    }
}

/// Puts Liquid Glass (macOS 26) or the older blur behind GPUI's view.
pub fn add_backdrop(window: &gpui_kit::Window, radius: f64) {
    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let Some(gpui_view) = gpui_view(window) else {
        return;
    };
    // SAFETY: a view's superview is read on the main thread while it is live.
    let Some(content) = (unsafe { gpui_view.superview() }) else {
        return;
    };
    let frame = content.bounds();
    let glass = match AnyClass::get(c"NSGlassEffectView") {
        Some(class) => {
            // SAFETY: NSGlassEffectView is an NSView subclass.
            let view: Retained<NSView> = unsafe {
                let view: Allocated<NSView> = msg_send![class, alloc];
                msg_send![view, initWithFrame: frame]
            };
            // SAFETY: the setter is only sent to a view that answers it.
            unsafe {
                let answers: bool = msg_send![&*view, respondsToSelector: sel!(setCornerRadius:)];
                if answers {
                    let _: () = msg_send![&*view, setCornerRadius: radius];
                }
            }
            view
        }
        None => {
            let view = NSVisualEffectView::initWithFrame(NSVisualEffectView::alloc(mtm), frame);
            view.setMaterial(NSVisualEffectMaterial::Popover);
            view.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
            view.setState(NSVisualEffectState::Active);
            view.setWantsLayer(true);
            // SAFETY: a layer-backed view has a CALayer, which has both setters.
            unsafe {
                let layer: Option<Retained<AnyObject>> = msg_send![&*view, layer];
                if let Some(layer) = layer {
                    let _: () = msg_send![&*layer, setCornerRadius: radius];
                    let _: () = msg_send![&*layer, setMasksToBounds: true];
                }
            }
            Retained::into_super(view)
        }
    };
    glass.setAutoresizingMask(
        NSAutoresizingMaskOptions::ViewWidthSizable | NSAutoresizingMaskOptions::ViewHeightSizable,
    );
    content.addSubview_positioned_relativeTo(&glass, NSWindowOrderingMode::Below, Some(gpui_view));
}
