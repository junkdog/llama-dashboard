//! Gruvbox-dark palette and the semantic styles built from it.
//!
//! Hexes are lifted verbatim from `sift-llm/review/src/theme.rs` — the same set every other
//! project in the tree already agrees on. Hue carries semantics (green = decode, blue = prefill,
//! yellow = speculation, red = trouble); the `FG0..BG3` ramp carries luminance-only information
//! so it never collides with a semantic colour.

use ratatui::style::{Color, Modifier, Style};

pub const BG: Color = Color::Rgb(0x28, 0x28, 0x28); // bg0
pub const FG: Color = Color::Rgb(0xeb, 0xdb, 0xb2); // fg1
pub const GRAY: Color = Color::Rgb(0x92, 0x83, 0x74);
pub const RED: Color = Color::Rgb(0xfb, 0x49, 0x34);
pub const GREEN: Color = Color::Rgb(0xb8, 0xbb, 0x26);
pub const YELLOW: Color = Color::Rgb(0xfa, 0xbd, 0x2f);
pub const BLUE: Color = Color::Rgb(0x83, 0xa5, 0x98);
pub const AQUA: Color = Color::Rgb(0x8e, 0xc0, 0x7c);
pub const ORANGE: Color = Color::Rgb(0xfe, 0x80, 0x19);

/// Luminance ramp (fg0 → bg3), for bar troughs and de-emphasised text.
pub const FG2: Color = Color::Rgb(0xd5, 0xc4, 0xa1);
pub const FG4: Color = Color::Rgb(0xa8, 0x99, 0x84);
pub const BG3: Color = Color::Rgb(0x66, 0x5c, 0x54);

/// Decode (generation) throughput.
pub const DECODE: Color = GREEN;
/// Prefill (prompt processing) throughput.
pub const PREFILL: Color = BLUE;

pub fn base() -> Style {
    Style::default().fg(FG).bg(BG)
}

pub fn dim() -> Style {
    Style::default().fg(GRAY)
}

pub fn label() -> Style {
    Style::default().fg(FG4)
}

pub fn value() -> Style {
    Style::default().fg(FG2)
}

pub fn header() -> Style {
    Style::default().fg(BLUE).add_modifier(Modifier::BOLD)
}

pub fn model_name() -> Style {
    Style::default().fg(FG).add_modifier(Modifier::BOLD)
}

pub fn border() -> Style {
    Style::default().fg(BG3)
}

pub fn title() -> Style {
    Style::default().fg(ORANGE).add_modifier(Modifier::BOLD)
}

/// Colour for an MTP acceptance ratio. Below ~50 % the draft budget is costing more than it
/// earns, which is the thing worth noticing at a glance.
pub fn accept_color(ratio: f64) -> Color {
    match ratio {
        r if r >= 0.70 => GREEN,
        r if r >= 0.50 => YELLOW,
        _ => RED,
    }
}

/// Context-window fill: comfortable → getting full → about to truncate.
pub fn fill_color(ratio: f64) -> Color {
    match ratio {
        r if r >= 0.90 => RED,
        r if r >= 0.70 => YELLOW,
        _ => AQUA,
    }
}
