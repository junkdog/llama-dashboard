//! Key dispatch. Mutates [`App`] and the scraper [`Control`]; renders nothing.

use std::sync::Arc;

use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::app::App;
use crate::scrape::Control;

pub fn handle(app: &mut App, control: &Arc<Control>, key: KeyEvent) {
    // The help overlay swallows the next key, whatever it is.
    if app.show_help {
        app.show_help = false;
        if matches!(key.code, KeyCode::Char('q')) {
            app.should_quit = true;
        }
        return;
    }

    let page = i32::from(app.viewport_height.max(1));
    match key.code {
        KeyCode::Char('q') | KeyCode::Esc => app.should_quit = true,
        KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            app.should_quit = true;
        }
        KeyCode::Char('j') | KeyCode::Down => app.scroll_by(1),
        KeyCode::Char('k') | KeyCode::Up => app.scroll_by(-1),
        KeyCode::PageDown | KeyCode::Char('f') => app.scroll_by(page),
        KeyCode::PageUp | KeyCode::Char('b') => app.scroll_by(-page),
        KeyCode::Char('g') | KeyCode::Home => app.scroll_to_top(),
        KeyCode::Char('G') | KeyCode::End => app.scroll_to_bottom(),
        KeyCode::Char('p') => app.paused = control.toggle_pause(),
        KeyCode::Char('r') => control.refresh(),
        KeyCode::Char('?') => app.show_help = true,
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    fn key(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)
    }

    fn fixture() -> (App, Arc<Control>) {
        let mut app = App::new(&Config::default());
        app.content_height = 100;
        app.viewport_height = 10;
        (app, Arc::new(Control::default()))
    }

    #[test]
    fn scrolling_keys_move_by_line_and_page() {
        let (mut app, ctl) = fixture();
        handle(&mut app, &ctl, key('j'));
        assert_eq!(app.scroll, 1);
        handle(&mut app, &ctl, key('k'));
        assert_eq!(app.scroll, 0);
        handle(&mut app, &ctl, key('f'));
        assert_eq!(app.scroll, 10);
        handle(&mut app, &ctl, key('G'));
        assert_eq!(app.scroll, 90);
        handle(&mut app, &ctl, key('g'));
        assert_eq!(app.scroll, 0);
    }

    #[test]
    fn pause_toggles_and_is_mirrored_into_app_state() {
        let (mut app, ctl) = fixture();
        handle(&mut app, &ctl, key('p'));
        assert!(app.paused);
        handle(&mut app, &ctl, key('p'));
        assert!(!app.paused);
    }

    #[test]
    fn help_overlay_is_dismissed_by_any_key() {
        let (mut app, ctl) = fixture();
        handle(&mut app, &ctl, key('?'));
        assert!(app.show_help);
        // A scroll key dismisses the overlay rather than scrolling behind it.
        handle(&mut app, &ctl, key('j'));
        assert!(!app.show_help);
        assert_eq!(app.scroll, 0);
    }

    #[test]
    fn quit_keys_work_including_from_the_overlay() {
        let (mut app, ctl) = fixture();
        handle(&mut app, &ctl, key('q'));
        assert!(app.should_quit);

        let (mut app, ctl) = fixture();
        handle(&mut app, &ctl, KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(app.should_quit);

        let (mut app, ctl) = fixture();
        handle(&mut app, &ctl, KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert!(app.should_quit);

        let (mut app, ctl) = fixture();
        handle(&mut app, &ctl, key('?'));
        handle(&mut app, &ctl, key('q'));
        assert!(app.should_quit);
    }
}
