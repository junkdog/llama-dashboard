//! Key dispatch. Mutates [`App`] and the scraper [`Control`]; renders nothing.

use std::sync::Arc;

use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::app::{App, Overlay};
use crate::scrape::Control;
use crate::theme::{THEMES, ThemeId};

pub fn handle(app: &mut App, control: &Arc<Control>, key: KeyEvent) {
    // Ctrl-C is the one key no overlay may swallow. The help overlay used to eat it, which was a
    // side effect of "any key dismisses" rather than a decision.
    if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
        app.should_quit = true;
        return;
    }
    // Taking the overlay inverts the default to "an unhandled key closes it" — which is the help
    // overlay's existing behaviour — and moves `Confirm`'s id out without a clone.
    match std::mem::take(&mut app.overlay) {
        Overlay::None => body(app, control, key),
        Overlay::Help => help(app, key),
        Overlay::Picker { cursor } => picker(app, cursor, key),
        Overlay::Theme { cursor, original } => theme_picker(app, cursor, original, key),
    }
}

fn body(app: &mut App, control: &Arc<Control>, key: KeyEvent) {
    let page = i32::from(app.viewport_height.max(1));
    match key.code {
        KeyCode::Char('q') | KeyCode::Esc => app.should_quit = true,
        KeyCode::Char('j') | KeyCode::Down => app.scroll_by(1),
        KeyCode::Char('k') | KeyCode::Up => app.scroll_by(-1),
        KeyCode::PageDown | KeyCode::Char('f') => app.scroll_by(page),
        KeyCode::PageUp | KeyCode::Char('b') => app.scroll_by(-page),
        KeyCode::Char('g') | KeyCode::Home => app.scroll_to_top(),
        KeyCode::Char('G') | KeyCode::End => app.scroll_to_bottom(),
        KeyCode::Char('p') => app.paused = control.toggle_pause(),
        KeyCode::Char('r') => control.refresh(),
        KeyCode::Char('u') => app.open_picker(),
        KeyCode::Char('T') => app.open_theme_picker(),
        KeyCode::Char('?') => app.overlay = Overlay::Help,
        _ => {}
    }
}

/// Moving the cursor applies the theme under it, so the dashboard behind the overlay is the
/// preview. Enter (or a row's number) keeps it; `Esc`, `q` or `T` puts back the one it opened on.
fn theme_picker(app: &mut App, cursor: usize, original: ThemeId, key: KeyEvent) {
    let last = THEMES.len() - 1;
    match key.code {
        KeyCode::Char('j') | KeyCode::Down => app.preview_theme((cursor + 1).min(last), original),
        KeyCode::Char('k') | KeyCode::Up => app.preview_theme(cursor.saturating_sub(1), original),
        KeyCode::Char('g') | KeyCode::Home => app.preview_theme(0, original),
        KeyCode::Char('G') | KeyCode::End => app.preview_theme(last, original),
        KeyCode::Enter => app.keep_theme(ThemeId::nth(cursor).unwrap_or(original)),
        KeyCode::Char(c @ '1'..='9') => match ThemeId::nth(c as usize - '1' as usize) {
            Some(id) => app.keep_theme(id),
            None => app.overlay = Overlay::Theme { cursor, original },
        },
        KeyCode::Esc | KeyCode::Char('q' | 'T') => app.theme = original,
        _ => app.overlay = Overlay::Theme { cursor, original },
    }
}

/// The help overlay swallows the next key, whatever it is — now expressed as "restore nothing".
fn help(app: &mut App, key: KeyEvent) {
    if matches!(key.code, KeyCode::Char('q')) {
        app.should_quit = true;
    }
}

fn picker(app: &mut App, cursor: usize, key: KeyEvent) {
    // A model can go away while this is open — another client, or `--sleep-idle-seconds`. With
    // nothing left to pick, returning leaves the overlay closed rather than indexing into thin air.
    let Some(last) = app.unload_targets().len().checked_sub(1) else {
        return;
    };
    let cursor = cursor.min(last);

    enum Pick {
        Move(usize),
        Choose(usize),
        Cancel,
    }
    let action = match key.code {
        KeyCode::Char('j') | KeyCode::Down => Pick::Move((cursor + 1).min(last)),
        KeyCode::Char('k') | KeyCode::Up => Pick::Move(cursor.saturating_sub(1)),
        KeyCode::Char('g') | KeyCode::Home => Pick::Move(0),
        KeyCode::Char('G') | KeyCode::End => Pick::Move(last),
        // Enter acts on the row under the cursor — the same row the last frame drew, since both
        // this and `render_picker` read the live list rather than a snapshot.
        KeyCode::Enter => Pick::Choose(cursor),
        // The list is 1-based on screen, so `0` is not a target. A digit past the end is a typo,
        // not a decision — hold the overlay rather than acting on the nearest row.
        KeyCode::Char(c @ '1'..='9') => match c as usize - '1' as usize {
            i if i <= last => Pick::Choose(i),
            _ => Pick::Move(cursor),
        },
        // `q` cancels here rather than quitting: the picker is a live decision, not a page of
        // text. The asymmetry with the help overlay is deliberate.
        KeyCode::Esc | KeyCode::Char('q' | 'u') => Pick::Cancel,
        _ => Pick::Move(cursor),
    };

    // Two steps: the `Choose` arm borrows `app` to read the row it names.
    let chosen = match action {
        Pick::Move(c) => {
            app.overlay = Overlay::Picker { cursor: c };
            return;
        }
        Pick::Cancel => return,
        Pick::Choose(i) => {
            let targets = app.unload_targets();
            let t = &targets[i];
            (t.server, t.model.id.clone())
        }
    };
    // Picking a named row out of a modal list is the confirmation; the overlay closes and the
    // request goes out. `app.overlay` was already taken, so there is nothing to restore.
    app.queue_unload(chosen.0, chosen.1);
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::config::Config;
    use crate::scrape::{ModelScrape, ServerSnapshot};

    fn key(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)
    }

    fn code(c: KeyCode) -> KeyEvent {
        KeyEvent::new(c, KeyModifiers::NONE)
    }

    fn fixture() -> (App, Arc<Control>) {
        let mut app = App::new(&Config::fixture());
        app.content_height = 100;
        app.viewport_height = 10;
        (app, Arc::new(Control::default()))
    }

    /// One model on the given dispatcher per id, with `busy` slots mid-request on the first.
    fn snapshot(index: usize, ids: &[&str], busy: usize) -> ServerSnapshot {
        ServerSnapshot {
            index,
            health: Ok(()),
            total_models: 9,
            pending: Vec::new(),
            models: ids
                .iter()
                .enumerate()
                .map(|(i, id)| ModelScrape {
                    id: (*id).to_string(),
                    at: Instant::now(),
                    meta: None,
                    sample: None,
                    slots: Some(
                        (0..if i == 0 { busy } else { 0 })
                            .map(|n| {
                                serde_json::from_str(&format!(
                                    r#"{{"id":{n},"n_ctx":4096,"is_processing":true}}"#
                                ))
                                .unwrap()
                            })
                            .collect(),
                    ),
                    props: None,
                    memory: None,
                    loom: None,
                    error: None,
                    stalled: false,
                })
                .collect(),
        }
    }

    /// Three targets across two dispatchers: `(0, a)`, `(0, b)`, `(1, c)`.
    fn loaded() -> (App, Arc<Control>) {
        let (mut app, ctl) = fixture();
        app.apply(snapshot(0, &["a", "b"], 2));
        app.apply(snapshot(1, &["c"], 0));
        assert_eq!(app.unload_targets().len(), 3);
        (app, ctl)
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
        assert_eq!(app.overlay, Overlay::Help);
        // A scroll key dismisses the overlay rather than scrolling behind it.
        handle(&mut app, &ctl, key('j'));
        assert_eq!(app.overlay, Overlay::None);
        assert_eq!(app.scroll, 0);
    }

    // ------------------------------------------------------------------------------------------
    // Unload
    // ------------------------------------------------------------------------------------------

    #[test]
    fn unload_key_opens_the_picker_on_the_first_target() {
        let (mut app, ctl) = loaded();
        handle(&mut app, &ctl, key('u'));
        assert_eq!(app.overlay, Overlay::Picker { cursor: 0 });
        // `u` again toggles it back off rather than stacking a second one.
        handle(&mut app, &ctl, key('u'));
        assert_eq!(app.overlay, Overlay::None);
    }

    #[test]
    fn u_with_nothing_loaded_is_a_notice_not_an_empty_modal() {
        let (mut app, ctl) = fixture();
        handle(&mut app, &ctl, key('u'));
        assert_eq!(app.overlay, Overlay::None);
        assert!(app.notice.is_some());
    }

    #[test]
    fn the_picker_clamps_at_both_ends_and_g_jumps() {
        let (mut app, ctl) = loaded();
        handle(&mut app, &ctl, key('u'));
        handle(&mut app, &ctl, key('k')); // already at the top
        assert_eq!(app.overlay, Overlay::Picker { cursor: 0 });
        for _ in 0..9 {
            handle(&mut app, &ctl, key('j'));
        }
        assert_eq!(app.overlay, Overlay::Picker { cursor: 2 });
        handle(&mut app, &ctl, key('g'));
        assert_eq!(app.overlay, Overlay::Picker { cursor: 0 });
        handle(&mut app, &ctl, key('G'));
        assert_eq!(app.overlay, Overlay::Picker { cursor: 2 });
    }

    #[test]
    fn enter_and_digits_pick_the_same_row() {
        let (mut app, ctl) = loaded();
        handle(&mut app, &ctl, key('u'));
        handle(&mut app, &ctl, key('j'));
        handle(&mut app, &ctl, code(KeyCode::Enter));
        assert_eq!(app.outbox[0].id, "b");

        let (mut app, ctl) = loaded();
        handle(&mut app, &ctl, key('u'));
        handle(&mut app, &ctl, key('2'));
        assert_eq!(app.outbox[0].id, "b");

        // A digit past the end is a typo, not a decision — it must not unload the nearest row.
        let (mut app, ctl) = loaded();
        handle(&mut app, &ctl, key('u'));
        handle(&mut app, &ctl, key('9'));
        assert_eq!(app.overlay, Overlay::Picker { cursor: 0 });
        assert!(app.outbox.is_empty());
    }

    #[test]
    fn picking_a_row_queues_it_without_touching_the_network() {
        let (mut app, ctl) = loaded();
        handle(&mut app, &ctl, key('u'));
        handle(&mut app, &ctl, code(KeyCode::Enter));
        assert_eq!(app.overlay, Overlay::None);
        assert_eq!(app.outbox.len(), 1);
        assert_eq!(app.outbox[0].server, 0);
        assert_eq!(app.outbox[0].id, "a");
        assert!(app.notice.is_some(), "the pending notice says something is in flight");
    }

    #[test]
    fn a_pick_reads_the_id_off_the_live_list() {
        // The cursor is a row, not an identity. A tick that reorders the list must not make Enter
        // act on the id that used to be there — it acts on the row the last frame drew.
        let (mut app, ctl) = loaded();
        handle(&mut app, &ctl, key('u'));
        handle(&mut app, &ctl, key('j')); // row 1 is "b"
        app.apply(snapshot(0, &["z", "b"], 0)); // "a" replaced by "z"; row 1 is still "b"
        handle(&mut app, &ctl, code(KeyCode::Enter));
        assert_eq!(app.outbox.len(), 1);
        assert_eq!(app.outbox[0].id, "b");
    }

    #[test]
    fn cancel_keys_leave_the_picker_without_unloading() {
        for cancel in [KeyCode::Esc, KeyCode::Char('q'), KeyCode::Char('u')] {
            let (mut app, ctl) = loaded();
            handle(&mut app, &ctl, key('u'));
            handle(&mut app, &ctl, code(cancel));
            assert_eq!(app.overlay, Overlay::None);
            assert!(app.outbox.is_empty(), "{cancel:?} unloaded something");
            assert!(!app.should_quit, "{cancel:?} quit instead of closing the picker");
        }
    }

    #[test]
    fn esc_cancels_an_overlay_but_quits_from_the_body() {
        let (mut app, ctl) = loaded();
        handle(&mut app, &ctl, key('u'));
        handle(&mut app, &ctl, code(KeyCode::Esc));
        assert_eq!(app.overlay, Overlay::None);
        assert!(!app.should_quit);
        // …and with nothing over the body it still quits, as it always has.
        handle(&mut app, &ctl, code(KeyCode::Esc));
        assert!(app.should_quit);
    }

    #[test]
    fn a_picker_whose_list_empties_closes_itself() {
        let (mut app, ctl) = loaded();
        handle(&mut app, &ctl, key('u'));
        app.apply(snapshot(0, &[], 0));
        app.apply(snapshot(1, &[], 0));
        handle(&mut app, &ctl, key('j'));
        assert_eq!(app.overlay, Overlay::None);
    }

    #[test]
    fn ctrl_c_is_never_swallowed_by_an_overlay() {
        for overlay in [
            Overlay::Help,
            Overlay::Picker { cursor: 0 },
            Overlay::Theme { cursor: 0, original: ThemeId::default() },
        ] {
            let (mut app, ctl) = loaded();
            app.overlay = overlay;
            handle(&mut app, &ctl, KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
            assert!(app.should_quit);
        }
    }

    // ------------------------------------------------------------------------------------------
    // Theme picker
    // ------------------------------------------------------------------------------------------

    fn night() -> ThemeId {
        ThemeId::by_name("tokyonight-night").unwrap()
    }

    #[test]
    fn moving_the_theme_cursor_previews_and_enter_keeps_it() {
        let (mut app, ctl) = fixture();
        handle(&mut app, &ctl, key('T'));
        assert_eq!(app.overlay, Overlay::Theme { cursor: 0, original: ThemeId::default() });
        handle(&mut app, &ctl, key('j'));
        assert_eq!(app.theme, night(), "the cursor row is live while the picker is open");
        handle(&mut app, &ctl, key('j')); // clamps at the last theme
        assert_eq!(app.theme, night());
        handle(&mut app, &ctl, code(KeyCode::Enter));
        assert_eq!(app.overlay, Overlay::None);
        assert_eq!(app.theme, night());
        // Not the config's theme, so it is queued for `main` to save — and only on keeping:
        // previewing it above queued nothing.
        assert_eq!(app.theme_save, Some(night()));
    }

    #[test]
    fn cancelling_the_theme_picker_restores_the_theme_it_opened_on() {
        for cancel in [KeyCode::Esc, KeyCode::Char('q'), KeyCode::Char('T')] {
            let (mut app, ctl) = fixture();
            handle(&mut app, &ctl, key('T'));
            handle(&mut app, &ctl, key('G'));
            assert_eq!(app.theme, night());
            handle(&mut app, &ctl, code(cancel));
            assert_eq!(app.overlay, Overlay::None);
            assert_eq!(app.theme, ThemeId::default(), "{cancel:?} kept the preview");
            assert!(!app.should_quit, "{cancel:?} quit instead of closing the picker");
        }
    }

    #[test]
    fn a_theme_digit_keeps_that_row_and_one_past_the_end_holds() {
        let (mut app, ctl) = fixture();
        handle(&mut app, &ctl, key('T'));
        handle(&mut app, &ctl, key('9'));
        assert!(matches!(app.overlay, Overlay::Theme { .. }));
        handle(&mut app, &ctl, key('2'));
        assert_eq!(app.overlay, Overlay::None);
        assert_eq!(app.theme, night());
        assert_eq!(app.theme_save, Some(night()));
        // Picking the config's own theme back has nothing to save.
        app.theme_save = None;
        handle(&mut app, &ctl, key('T'));
        handle(&mut app, &ctl, key('1'));
        assert_eq!(app.theme, ThemeId::default());
        assert_eq!(app.theme_save, None);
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
