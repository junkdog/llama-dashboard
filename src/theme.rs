//! Palettes and the semantic styles built from them.
//!
//! Every palette fills the same roles. Hue carries semantics (green = decode, blue = prefill,
//! yellow = speculation, red = trouble); the `fg → fg2 → fg4 → gray → bg3` ramp carries
//! luminance-only information so it never collides with a semantic color.
//!
//! The active palette is per thread and set by `ui::render` from `App::theme` at the top of every
//! frame. Rendering only ever happens on the UI thread, and threading a palette argument through
//! every line builder would touch every function in `ui.rs` for no gain. Per thread rather than
//! global also keeps `cargo test`'s parallel tests from repainting each other.

use std::cell::Cell;

use ratatui::style::{Color, Modifier, Style};
use serde::{Deserialize, Deserializer};

pub struct Palette {
    pub name: &'static str,
    pub bg: Color,
    pub fg: Color,
    pub gray: Color,
    pub red: Color,
    pub green: Color,
    pub yellow: Color,
    pub blue: Color,
    pub aqua: Color,
    pub orange: Color,
    /// Luminance ramp (fg → bg3), for bar troughs and de-emphasized text.
    pub fg2: Color,
    pub fg4: Color,
    pub bg3: Color,
}

/// Hexes lifted verbatim from `sift-llm/review/src/theme.rs`, the set every other project in the
/// tree already agrees on.
const GRUVBOX_DARK: Palette = Palette {
    name: "gruvbox-dark",
    bg: Color::Rgb(0x28, 0x28, 0x28),     // bg0
    fg: Color::Rgb(0xeb, 0xdb, 0xb2),     // fg1
    gray: Color::Rgb(0x92, 0x83, 0x74),
    red: Color::Rgb(0xfb, 0x49, 0x34),
    green: Color::Rgb(0xb8, 0xbb, 0x26),
    yellow: Color::Rgb(0xfa, 0xbd, 0x2f),
    blue: Color::Rgb(0x83, 0xa5, 0x98),
    aqua: Color::Rgb(0x8e, 0xc0, 0x7c),
    orange: Color::Rgb(0xfe, 0x80, 0x19),
    fg2: Color::Rgb(0xd5, 0xc4, 0xa1),
    fg4: Color::Rgb(0xa8, 0x99, 0x84),
    bg3: Color::Rgb(0x66, 0x5c, 0x54),
};

/// folke/tokyonight.nvim, `night` style. `aqua` is its `green1` (teal), the ramp is
/// `fg_dark → dark5 → comment → fg_gutter`.
const TOKYONIGHT_NIGHT: Palette = Palette {
    name: "tokyonight-night",
    bg: Color::Rgb(0x1a, 0x1b, 0x26),
    fg: Color::Rgb(0xc0, 0xca, 0xf5),
    gray: Color::Rgb(0x56, 0x5f, 0x89),   // comment
    red: Color::Rgb(0xf7, 0x76, 0x8e),
    green: Color::Rgb(0x9e, 0xce, 0x6a),
    yellow: Color::Rgb(0xe0, 0xaf, 0x68),
    blue: Color::Rgb(0x7a, 0xa2, 0xf7),
    aqua: Color::Rgb(0x73, 0xda, 0xca),   // green1
    orange: Color::Rgb(0xff, 0x9e, 0x64),
    fg2: Color::Rgb(0xa9, 0xb1, 0xd6),    // fg_dark
    fg4: Color::Rgb(0x73, 0x7a, 0xa2),    // dark5
    bg3: Color::Rgb(0x3b, 0x42, 0x61),    // fg_gutter
};

/// Every theme, in picker order. The first is the default.
pub const THEMES: &[Palette] = &[GRUVBOX_DARK, TOKYONIGHT_NIGHT];

/// An index into [`THEMES`]. Deserialized from the theme's name, so a typo'd `theme` key fails
/// the config load with the list of valid names rather than quietly falling back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThemeId(usize);

impl ThemeId {
    /// `None` past the end of [`THEMES`].
    pub fn nth(i: usize) -> Option<Self> {
        (i < THEMES.len()).then_some(ThemeId(i))
    }

    pub fn by_name(name: &str) -> Option<Self> {
        THEMES.iter().position(|p| p.name == name).map(ThemeId)
    }

    pub const fn index(self) -> usize {
        self.0
    }

    pub fn palette(self) -> &'static Palette {
        &THEMES[self.0]
    }

    pub fn name(self) -> &'static str {
        self.palette().name
    }
}

impl<'de> Deserialize<'de> for ThemeId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let name = String::deserialize(d)?;
        ThemeId::by_name(&name).ok_or_else(|| {
            let known: Vec<&str> = THEMES.iter().map(|p| p.name).collect();
            serde::de::Error::custom(format!(
                "unknown theme {name:?}; expected one of: {}",
                known.join(", ")
            ))
        })
    }
}

thread_local! {
    static ACTIVE: Cell<&'static Palette> = const { Cell::new(&GRUVBOX_DARK) };
}

/// Make `id` the palette every accessor below reads, on this thread.
pub fn activate(id: ThemeId) {
    ACTIVE.with(|a| a.set(id.palette()));
}

fn p() -> &'static Palette {
    ACTIVE.with(Cell::get)
}

pub fn bg() -> Color {
    p().bg
}
pub fn red() -> Color {
    p().red
}
pub fn green() -> Color {
    p().green
}
pub fn yellow() -> Color {
    p().yellow
}
pub fn blue() -> Color {
    p().blue
}
pub fn aqua() -> Color {
    p().aqua
}
pub fn orange() -> Color {
    p().orange
}
pub fn bg3() -> Color {
    p().bg3
}

/// Decode (generation) throughput.
pub fn decode() -> Color {
    green()
}
/// Prefill (prompt processing) throughput.
pub fn prefill() -> Color {
    blue()
}

pub fn base() -> Style {
    Style::default().fg(p().fg).bg(p().bg)
}

pub fn dim() -> Style {
    Style::default().fg(p().gray)
}

pub fn label() -> Style {
    Style::default().fg(p().fg4)
}

pub fn value() -> Style {
    Style::default().fg(p().fg2)
}

/// A shortcut key in the hint bar: the brightest foreground, against the dim labels around it.
pub fn key() -> Style {
    Style::default().fg(p().fg).add_modifier(Modifier::BOLD)
}

pub fn header() -> Style {
    Style::default().fg(p().blue).add_modifier(Modifier::BOLD)
}

pub fn model_name() -> Style {
    Style::default().fg(p().fg).add_modifier(Modifier::BOLD)
}

pub fn border() -> Style {
    Style::default().fg(p().bg3)
}

pub fn title() -> Style {
    Style::default().fg(p().orange).add_modifier(Modifier::BOLD)
}

/// Color for an MTP acceptance ratio. Below ~50 % the draft budget is costing more than it
/// earns, which is the thing worth noticing at a glance.
pub fn accept_color(ratio: f64) -> Color {
    match ratio {
        r if r >= 0.70 => green(),
        r if r >= 0.50 => yellow(),
        _ => red(),
    }
}

/// Context-window fill: comfortable → getting full → about to truncate.
pub fn fill_color(ratio: f64) -> Color {
    match ratio {
        r if r >= 0.90 => red(),
        r if r >= 0.70 => yellow(),
        _ => aqua(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_round_trip() {
        for (i, p) in THEMES.iter().enumerate() {
            assert_eq!(ThemeId::by_name(p.name), ThemeId::nth(i), "{}", p.name);
        }
        assert_eq!(ThemeId::default().name(), "gruvbox-dark");
        assert_eq!(ThemeId::nth(THEMES.len()), None);
    }

    #[test]
    fn activation_repaints_the_accessors() {
        let night = ThemeId::by_name("tokyonight-night").unwrap();
        activate(night);
        assert_eq!(bg(), night.palette().bg);
        assert_eq!(decode(), night.palette().green);
        activate(ThemeId::default());
        assert_eq!(bg(), Color::Rgb(0x28, 0x28, 0x28));
    }
}
