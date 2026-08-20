//! All rendering.
//!
//! The body is built as a flat `Vec<Line>` and drawn through a single `Paragraph`, which gives
//! scrolling for free and keeps the scroll arithmetic honest — sparklines and bars are emitted as
//! styled block-character spans rather than as widgets, so every row is exactly one line tall.

use std::collections::VecDeque;

use ratatui::Frame;
use ratatui::layout::{Constraint, Flex, Layout, Rect};
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{
    Block, Clear, Padding, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState,
};

use crate::app::{App, Health, ModelState, ServerState};
use crate::models::Slot;
use crate::theme;

/// Ramp used for both sparklines and bar fills.
const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
/// Marks a break in a series: the first tick of a run, or a counter reset. Deliberately not a
/// zero-height bar, which would read as "idle" rather than "no data".
const GAP: char = '╌';
const FILLED: char = '█';
const TROUGH: char = '░';
const BUSY_SLOT: char = '▓';
/// Header mark for a dispatcher that didn't answer in time — it is busy loading.
const STALLED: char = '⋯';

const INDENT: &str = "  ";
/// `"  " + "prefill "` — the widest row label.
const LABEL_W: usize = 10;
/// `" 1234.5 tok/s"`.
const RATE_W: usize = 13;

pub fn render(frame: &mut Frame, app: &mut App) {
    let area = frame.area();
    frame.render_widget(Block::new().style(theme::base()), area);

    let mut block = Block::bordered()
        .border_style(theme::border())
        // Keep content off the border; the right-aligned columns otherwise sit flush against it.
        .padding(Padding::horizontal(1))
        .title_top(Line::from(" llama-dashboard ").style(theme::title()))
        .title_bottom(Line::from(" q quit · jk scroll · p pause · r refresh · ? help ").style(theme::dim()));
    if let Some(build) = app.build_info() {
        block = block.title_top(Line::from(format!(" {build} ")).right_aligned().style(theme::dim()));
    }
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let [chips, body] =
        inner.layout(&Layout::vertical([Constraint::Length(2), Constraint::Fill(1)]));

    // The scrollbar gutter is reserved unconditionally. Claiming it only when the content
    // overflows would reflow every line the moment a model loads, and drawing the bar over the
    // content eats the last column of every row.
    let [content, gutter] =
        body.layout(&Layout::horizontal([Constraint::Fill(1), Constraint::Length(1)]));

    frame.render_widget(Paragraph::new(chip_lines(app, chips.width)), chips);

    let lines = body_lines(app, content.width);
    app.content_height = u16::try_from(lines.len()).unwrap_or(u16::MAX);
    app.viewport_height = content.height;
    app.clamp_scroll();
    frame.render_widget(Paragraph::new(Text::from(lines)).scroll((app.scroll, 0)), content);

    let max_scroll = app.max_scroll();
    if max_scroll > 0 {
        let mut state = ScrollbarState::new(max_scroll as usize).position(app.scroll as usize);
        frame.render_stateful_widget(
            Scrollbar::new(ScrollbarOrientation::VerticalRight).style(theme::border()),
            gutter,
            &mut state,
        );
    }

    if app.show_help {
        render_help(frame, area);
    }
}

// ---------------------------------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------------------------------

fn chip_lines(app: &App, width: u16) -> Vec<Line<'static>> {
    let mut spans = Vec::new();
    for server in &app.servers {
        if !spans.is_empty() {
            spans.push(Span::raw("   "));
        }
        let (dot, style) = match &server.health {
            Health::Up => ("●", Style::default().fg(theme::GREEN)),
            Health::Down(_) => ("●", Style::default().fg(theme::RED)),
            Health::Unknown => ("○", theme::dim()),
        };
        spans.push(Span::styled(dot, style));
        spans.push(Span::styled(format!(" {}", server.name), theme::header()));
        spans.push(Span::styled(format!(" {}", server.host_label), theme::dim()));
        spans.push(Span::styled(
            format!(" {}/{}", server.loaded_count(), server.total_models),
            theme::value(),
        ));
    }
    if app.paused {
        spans.push(Span::raw("   "));
        spans.push(Span::styled(
            "PAUSED",
            Style::default().fg(theme::BG).bg(theme::YELLOW),
        ));
    }
    vec![Line::from(spans), rule(width)]
}

fn rule(width: u16) -> Line<'static> {
    Line::from(Span::styled("─".repeat(width as usize), theme::border()))
}

// ---------------------------------------------------------------------------------------------
// Body
// ---------------------------------------------------------------------------------------------

fn body_lines(app: &App, width: u16) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    for (i, server) in app.servers.iter().enumerate() {
        if i > 0 {
            lines.push(Line::default());
            lines.push(rule(width));
        }
        server_lines(server, width, &mut lines);
    }
    lines
}

fn server_lines(server: &ServerState, width: u16, out: &mut Vec<Line<'static>>) {
    match &server.health {
        Health::Unknown => out.push(status_line(server, "connecting…", theme::dim())),
        Health::Down(err) => {
            out.push(status_line(server, "unreachable", Style::default().fg(theme::RED)));
            out.push(Line::from(Span::styled(
                format!("{INDENT}{}", elide_middle(err, width.saturating_sub(2) as usize)),
                theme::dim(),
            )));
        }
        Health::Up if server.models.is_empty() => {
            out.push(status_line(server, "(nothing loaded)", theme::dim()));
        }
        Health::Up => {
            for (i, model) in server.models.iter().enumerate() {
                if i > 0 {
                    out.push(Line::default());
                }
                model_lines(server, model, width, out);
            }
        }
    }
}

fn status_line(server: &ServerState, note: &str, style: Style) -> Line<'static> {
    Line::from(vec![
        Span::styled("▏", theme::border()),
        Span::styled(server.name.clone(), theme::header()),
        Span::styled(" · ", theme::dim()),
        Span::styled(note.to_string(), style),
    ])
}

fn model_lines(
    server: &ServerState,
    model: &ModelState,
    width: u16,
    out: &mut Vec<Line<'static>>,
) {
    let w = width as usize;
    out.push(model_header(server, model, w));

    if let Some(err) = &model.error {
        out.push(Line::from(Span::styled(
            format!("{INDENT}{}", elide_middle(err, w.saturating_sub(2))),
            Style::default().fg(theme::RED),
        )));
    }

    if !model.metrics_available() {
        out.push(Line::from(Span::styled(
            format!("{INDENT}metrics endpoint disabled for this model"),
            theme::dim(),
        )));
        return;
    }

    let spark_w = w.saturating_sub(LABEL_W + RATE_W).clamp(4, 96);
    // Live figures come from `/slots` while a request is in flight; once it finishes, fall back
    // to the exact per-request rate the `/metrics` counters commit at completion.
    out.push(rate_line(
        "decode",
        &model.decode_history,
        model.live_decode_tps.filter(|_| model.processing),
        model.held.decode_tps,
        theme::DECODE,
        spark_w,
    ));
    out.push(rate_line(
        "prefill",
        &model.prefill_history,
        model.live_prefill_tps.filter(|_| model.processing),
        model.held.prefill_tps,
        theme::PREFILL,
        spark_w,
    ));

    out.push(spec_line(model));
    if model.slots_available() {
        out.push(slots_line(model));
        // Only a slot that is actually processing has meaningful occupancy; an idle one still
        // carries the previous request's numbers.
        if let Some(slot) = model.active_slot() {
            out.push(slot_line(slot, w));
        }
    }
}

/// `▏rocm · <id>  Q8_0  sleeping                    36.4 GiB · 256K ctx`
fn model_header(server: &ServerState, model: &ModelState, w: usize) -> Line<'static> {
    // Activity marker: lit while the last interval actually decoded tokens.
    let activity = if model.is_idle() {
        Span::styled("▏", theme::border())
    } else {
        Span::styled("▏", Style::default().fg(theme::GREEN))
    };
    let mut spans = vec![
        activity,
        Span::styled(server.name.clone(), theme::header()),
        Span::styled(" · ", theme::dim()),
        Span::styled(model.id.clone(), theme::model_name()),
    ];
    let mut used = 1 + server.name.chars().count() + 3 + model.id.chars().count();

    if let Some(ftype) = model.ftype() {
        spans.push(Span::styled(format!("  {ftype}"), theme::dim()));
        used += 2 + ftype.chars().count();
    }
    if model.is_sleeping() {
        spans.push(Span::styled("  sleeping", Style::default().fg(theme::YELLOW)));
        used += 10;
    }
    // A timed-out scrape is the dispatcher loading a model, not a fault: mark it in the header
    // and let the readings hold, rather than spending a row on an error that clears itself.
    if model.stalled {
        spans.push(Span::styled(format!("  {STALLED}"), Style::default().fg(theme::YELLOW)));
        used += 3;
    }

    let mut right = String::new();
    if let Some(size) = model.meta.as_ref().map(|m| m.size).filter(|n| *n > 0) {
        right = fmt_bytes(size);
    }
    if let Some(n_ctx) = model.context_size() {
        if !right.is_empty() {
            right.push_str(" · ");
        }
        right.push_str(&format!("{} ctx", fmt_count(n_ctx)));
    }
    if !right.is_empty() {
        let pad = w.saturating_sub(used + right.chars().count()).max(1);
        spans.push(Span::raw(" ".repeat(pad)));
        spans.push(Span::styled(right, theme::value()));
    }
    Line::from(spans)
}

/// `  decode  ▂▃▅▇▆▅▃▂   55.8 tok/s`
fn rate_line(
    label: &str,
    history: &VecDeque<Option<f64>>,
    live: Option<f64>,
    held: Option<f64>,
    color: Color,
    spark_w: usize,
) -> Line<'static> {
    let mut spans = vec![Span::styled(format!("{INDENT}{label:<8}"), theme::label())];
    spans.extend(spark(history, spark_w, color));
    match live {
        Some(v) => {
            spans.push(Span::styled(format!(" {v:>6.1}"), Style::default().fg(color)));
            spans.push(Span::styled(" tok/s", theme::dim()));
        }
        // Nothing decoded this interval. Parentheses mark the number as the last reading rather
        // than a current one — llama.cpp only advances the counters when a request completes, so
        // this is the normal state between requests.
        None => {
            let shown = held.map_or_else(|| "— idle".to_string(), |v| format!("({v:.1}) idle"));
            spans.push(Span::styled(format!("{shown:>RATE_W$}"), theme::dim()));
        }
    }
    Line::from(spans)
}

/// `  MTP 77.4%  pos0 84.3%  pos1 70.5%  tok/dec 2.63`
fn spec_line(model: &ModelState) -> Line<'static> {
    let live = &model.rates;
    let held = &model.held;
    // Between requests the counters stop advancing, so every spec figure would otherwise blank
    // out at once. Fall back to the held reading and dim it.
    let stale = live.accept_rate.is_none();

    let mut spans = vec![Span::styled(format!("{INDENT}MTP "), theme::label())];
    match live.accept_rate.or(held.accept_rate) {
        Some(v) => spans.push(Span::styled(
            format!("{:>5.1}%", v * 100.0),
            if stale { theme::dim() } else { Style::default().fg(theme::accept_color(v)) },
        )),
        // Absent is not zero: the per-position series don't exist until spec decoding has run.
        None => spans.push(Span::styled("    —", theme::dim())),
    }

    let per_pos = if live.accept_per_pos.is_empty() { &held.accept_per_pos } else { &live.accept_per_pos };
    for (i, v) in per_pos.iter().enumerate() {
        spans.push(Span::styled(format!("  pos{i} "), theme::label()));
        spans.push(Span::styled(
            format!("{:.1}%", v * 100.0),
            if stale { theme::dim() } else { Style::default().fg(theme::accept_color(*v)) },
        ));
    }

    // Session-scoped, so it stays put between requests rather than going stale with the rest.
    spans.push(Span::styled("  tok/dec ", theme::label()));
    match model.tokens_per_decode {
        Some(v) => spans.push(Span::styled(format!("{v:.2}"), theme::value())),
        None => spans.push(Span::styled("—", theme::dim())),
    }
    if stale && held.accept_rate.is_some() {
        spans.push(Span::styled("   (last)", theme::dim()));
    }
    Line::from(spans)
}

/// `  slots ▓▓░░ 2/4   queue 0   avg busy/dec 1.05   spec`
fn slots_line(model: &ModelState) -> Line<'static> {
    let busy = model.busy_slots();
    let total = model.total_slots();
    let mut spans = vec![Span::styled(format!("{INDENT}slots "), theme::label())];
    if total > 0 {
        spans.push(Span::styled(
            BUSY_SLOT.to_string().repeat(busy),
            Style::default().fg(theme::AQUA),
        ));
        spans.push(Span::styled(
            TROUGH.to_string().repeat(total.saturating_sub(busy)),
            Style::default().fg(theme::BG3),
        ));
        spans.push(Span::styled(format!(" {busy}/{total}"), theme::value()));
    } else {
        spans.push(Span::styled("—", theme::dim()));
    }
    let queue = model.queue_depth();
    spans.push(Span::styled("   queue ", theme::label()));
    spans.push(Span::styled(
        format!("{queue:.0}"),
        if queue > 0.0 {
            Style::default().fg(theme::YELLOW)
        } else {
            theme::value()
        },
    ));
    if let Some(busy_slots) = model.cur.as_ref().map(|s| s.busy_slots_per_decode) {
        spans.push(Span::styled("   avg busy/dec ", theme::label()));
        spans.push(Span::styled(format!("{busy_slots:.2}"), theme::value()));
    }
    if model.is_speculative() {
        spans.push(Span::styled("   spec", Style::default().fg(theme::ORANGE)));
    }
    Line::from(spans)
}

/// `  slot 3 ██████░░░░  187 / 4096   cache 25%   gen 87/250`
fn slot_line(slot: &Slot, w: usize) -> Line<'static> {
    let (used, total) = slot.context_fill().unwrap_or((0, 0));
    let ratio = if total == 0 { 0.0 } else { used as f64 / total as f64 };

    let mut tail = format!("  {used} / {total}");
    if let Some(hit) = slot.cache_hit_rate() {
        tail.push_str(&format!("   cache {:.0}%", hit * 100.0));
    }
    if let Some(p) = slot.progress() {
        tail.push_str(&format!("   gen {:.0}%", p * 100.0));
    }

    let head = format!("{INDENT}slot {} ", slot.id);
    let bar_w = w
        .saturating_sub(head.chars().count() + tail.chars().count())
        .clamp(4, 48);
    let mut spans = vec![Span::styled(head, theme::label())];
    spans.extend(bar(ratio, bar_w, theme::fill_color(ratio)));
    spans.push(Span::styled(tail, theme::value()));
    Line::from(spans)
}

// ---------------------------------------------------------------------------------------------
// Block-character primitives
// ---------------------------------------------------------------------------------------------

/// Render a history buffer as block characters, newest at the right edge.
///
/// The trace is scaled to the maximum in the visible window, so a quiet stretch still shows
/// shape. `None` entries render as a dim gap.
fn spark(history: &VecDeque<Option<f64>>, width: usize, color: Color) -> Vec<Span<'static>> {
    let mut out = Vec::new();
    if width == 0 {
        return out;
    }
    let skip = history.len().saturating_sub(width);
    let vals: Vec<Option<f64>> = history.iter().skip(skip).copied().collect();
    if vals.len() < width {
        out.push(Span::raw(" ".repeat(width - vals.len())));
    }
    let max = vals.iter().flatten().fold(0.0_f64, |a, b| a.max(*b));

    // Coalesce consecutive same-kind characters so a 60-cell trace isn't 60 spans.
    let mut run = String::new();
    let mut run_is_gap = false;
    for v in &vals {
        let is_gap = v.is_none();
        if !run.is_empty() && is_gap != run_is_gap {
            out.push(styled_run(std::mem::take(&mut run), run_is_gap, color));
        }
        run_is_gap = is_gap;
        run.push(v.map_or(GAP, |x| bar_char(x, max)));
    }
    if !run.is_empty() {
        out.push(styled_run(run, run_is_gap, color));
    }
    out
}

fn styled_run(s: String, is_gap: bool, color: Color) -> Span<'static> {
    if is_gap {
        Span::styled(s, theme::dim())
    } else {
        Span::styled(s, Style::default().fg(color))
    }
}

fn bar_char(v: f64, max: f64) -> char {
    if max <= 0.0 || v <= 0.0 {
        return BARS[0];
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = ((v / max) * (BARS.len() - 1) as f64).round() as usize;
    BARS[idx.min(BARS.len() - 1)]
}

fn bar(ratio: f64, width: usize, color: Color) -> Vec<Span<'static>> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let filled = ((ratio.clamp(0.0, 1.0)) * width as f64).round() as usize;
    vec![
        Span::styled(FILLED.to_string().repeat(filled), Style::default().fg(color)),
        Span::styled(
            TROUGH.to_string().repeat(width.saturating_sub(filled)),
            Style::default().fg(theme::BG3),
        ),
    ]
}

// ---------------------------------------------------------------------------------------------
// Help overlay
// ---------------------------------------------------------------------------------------------

const HELP: &[(&str, &str)] = &[
    ("j / k, ↓ / ↑", "scroll a line"),
    ("f / b, PgDn / PgUp", "scroll a page"),
    ("g / G", "top / bottom"),
    ("p", "pause polling"),
    ("r", "refresh now"),
    ("q, Esc", "quit"),
];

fn render_help(frame: &mut Frame, area: Rect) {
    let mut lines: Vec<Line<'static>> = HELP
        .iter()
        .map(|(k, d)| {
            Line::from(vec![
                Span::styled(format!(" {k:<20}"), Style::default().fg(theme::AQUA)),
                Span::styled((*d).to_string(), theme::value()),
            ])
        })
        .collect();
    lines.push(Line::default());
    lines.push(Line::from(vec![
        Span::styled(format!(" {STALLED}  "), Style::default().fg(theme::YELLOW)),
        Span::styled("scrape timed out — the dispatcher is busy loading", theme::dim()),
    ]));
    lines.push(Line::from(Span::styled(
        " read-only: this dashboard never loads or unloads a model",
        theme::dim(),
    )));

    let w = 62;
    let h = u16::try_from(lines.len()).unwrap_or(10) + 2;
    let popup = centered(area, w, h);
    let block = Block::bordered()
        .border_style(Style::default().fg(theme::ORANGE))
        .title_top(Line::from(" keys ").style(theme::title()))
        .style(theme::base());
    frame.render_widget(Clear, popup);
    frame.render_widget(Paragraph::new(lines).block(block), popup);
}

fn centered(area: Rect, w: u16, h: u16) -> Rect {
    let [row] = area.layout(&Layout::vertical([Constraint::Length(h)]).flex(Flex::Center));
    let [cell] = row.layout(&Layout::horizontal([Constraint::Length(w)]).flex(Flex::Center));
    cell
}

// ---------------------------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------------------------

fn fmt_bytes(n: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    let n = n as f64;
    if n >= GIB {
        format!("{:.1} GiB", n / GIB)
    } else {
        format!("{:.0} MiB", n / MIB)
    }
}

/// Token counts, abbreviated: 262144 -> `256K`.
fn fmt_count(n: u64) -> String {
    match n {
        n if n >= 1 << 20 => format!("{}M", n >> 20),
        n if n >= 1 << 10 => format!("{}K", n >> 10),
        n => n.to_string(),
    }
}

/// Shrink an error to fit, keeping both ends.
///
/// Anyhow chains put the request context at the front and the root cause at the back —
/// `GET http://…/health — is the dispatcher running?: … : Connection refused (os error 111)`.
/// Plain truncation drops exactly the half that says what went wrong, so elide the middle.
fn elide_middle(s: &str, max: usize) -> String {
    let n = s.chars().count();
    if n <= max {
        return s.to_string();
    }
    if max <= 1 {
        return "…".chars().take(max).collect();
    }
    let keep = max - 1;
    let tail = keep * 2 / 3;
    let head = keep - tail;
    let chars: Vec<char> = s.chars().collect();
    chars[..head].iter().collect::<String>() + "…" + &chars[n - tail..].iter().collect::<String>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(spans: &[Span<'_>]) -> String {
        spans.iter().map(|s| s.content.as_ref()).collect()
    }

    fn hist(vals: &[Option<f64>]) -> VecDeque<Option<f64>> {
        vals.iter().copied().collect()
    }

    #[test]
    fn spark_is_right_aligned_and_padded_to_width() {
        let s = spark(&hist(&[Some(1.0), Some(2.0)]), 6, theme::GREEN);
        let rendered = text(&s);
        assert_eq!(rendered.chars().count(), 6);
        assert!(rendered.starts_with("    "), "newest sample sits at the right edge");
    }

    #[test]
    fn spark_scales_to_the_window_maximum() {
        let s = spark(&hist(&[Some(0.0), Some(5.0), Some(10.0)]), 3, theme::GREEN);
        assert_eq!(text(&s), "▁▅█");
    }

    #[test]
    fn gaps_render_distinctly_from_zero() {
        let s = spark(&hist(&[Some(0.0), None, Some(10.0)]), 3, theme::GREEN);
        let rendered = text(&s);
        // A zero is a floor bar; a break in the series is not.
        assert_eq!(rendered.chars().next(), Some('▁'));
        assert_eq!(rendered.chars().nth(1), Some(GAP));
        assert_eq!(rendered.chars().nth(2), Some('█'));
    }

    #[test]
    fn spark_keeps_only_the_newest_samples_when_history_exceeds_width() {
        let vals: Vec<Option<f64>> = (0..50).map(|i| Some(f64::from(i))).collect();
        let s = spark(&hist(&vals), 4, theme::GREEN);
        // Last four of 0..49 scaled against max 49 — all near the top of the ramp.
        assert_eq!(text(&s).chars().count(), 4);
        assert_eq!(text(&s), "████");
    }

    #[test]
    fn spark_of_an_all_zero_window_is_flat_not_full() {
        let s = spark(&hist(&[Some(0.0); 4]), 4, theme::GREEN);
        assert_eq!(text(&s), "▁▁▁▁");
    }

    #[test]
    fn empty_history_renders_as_blank_of_the_right_width() {
        let s = spark(&hist(&[]), 5, theme::GREEN);
        assert_eq!(text(&s), "     ");
        assert!(spark(&hist(&[Some(1.0)]), 0, theme::GREEN).is_empty());
    }

    #[test]
    fn bar_fills_proportionally_and_clamps() {
        assert_eq!(text(&bar(0.5, 10, theme::AQUA)), "█████░░░░░");
        assert_eq!(text(&bar(0.0, 4, theme::AQUA)), "░░░░");
        assert_eq!(text(&bar(1.0, 4, theme::AQUA)), "████");
        // Out-of-range input must not panic or overflow the width.
        assert_eq!(text(&bar(9.0, 4, theme::AQUA)), "████");
        assert_eq!(text(&bar(-1.0, 4, theme::AQUA)), "░░░░");
    }

    #[test]
    fn byte_formatting_switches_units() {
        assert_eq!(fmt_bytes(35_765_489_664), "33.3 GiB");
        assert_eq!(fmt_bytes(600 * 1024 * 1024), "600 MiB");
    }

    #[test]
    fn count_formatting_abbreviates_powers_of_two() {
        assert_eq!(fmt_count(262_144), "256K");
        assert_eq!(fmt_count(4096), "4K");
        assert_eq!(fmt_count(2 << 20), "2M");
        assert_eq!(fmt_count(512), "512");
    }

    // ── rendering smoke tests ────────────────────────────────────────────────────────────

    use crate::config::Config;
    use crate::metrics::Sample;
    use crate::models::{ModelMeta, Props};
    use crate::scrape::{ModelScrape, ServerSnapshot};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use std::time::{Duration, Instant};

    fn loaded_sample(predicted: f64, secs: f64) -> Sample {
        Sample {
            prompt_tokens: 127_308.0,
            prompt_seconds: 154.697,
            predicted_tokens: predicted,
            predicted_seconds: secs,
            n_decode: predicted / 2.6,
            draft_tokens: predicted * 0.8,
            draft_accepted: predicted * 0.62,
            drafts: predicted * 0.4,
            accepted_per_pos: vec![predicted * 0.34, predicted * 0.28],
            busy_slots_per_decode: 1.047,
            ..Sample::default()
        }
    }

    fn populated_app() -> App {
        let mut app = App::new(&Config::default());
        let base = Instant::now();
        for tick in 0u32..4 {
            app.apply(ServerSnapshot {
                index: 0,
                health: Ok(()),
                total_models: 5,
                models: vec![ModelScrape {
                    id: "qwen3.6-35B-A3B-UD-Q8_K_XL".to_string(),
                    at: base + Duration::from_secs(u64::from(tick) + 1),
                    meta: Some(ModelMeta {
                        n_ctx: 262_144,
                        n_params: 35_000_000_000,
                        size: 39_088_456_192,
                        ftype: "Q8_0".to_string(),
                    }),
                    sample: Some(loaded_sample(f64::from(tick) * 250.0, f64::from(tick) * 4.5)),
                    slots: serde_json::from_str(&format!(
                        r#"[{{"id":0,"n_ctx":262144,"speculative":true,"is_processing":true,
                             "n_prompt_tokens":36000,"n_prompt_tokens_processed":35900,
                             "n_prompt_tokens_cache":9000,
                             "next_token":[{{"has_next_token":true,"n_remain":163,"n_decoded":{}}}]}},
                            {{"id":1,"n_ctx":262144,"speculative":true,"is_processing":false}}]"#,
                        tick * 55
                    ))
                    .unwrap(),
                    props: Some(Props {
                        total_slots: 4,
                        model_ftype: "Q8_0".to_string(),
                        build_info: "b10327-69bf64379".to_string(),
                        endpoint_metrics: true,
                        endpoint_slots: true,
                        is_sleeping: false,
                    }),
                    error: None,
                    stalled: false,
                }],
            });
        }
        // Second dispatcher up with nothing resident.
        app.apply(ServerSnapshot { index: 1, health: Ok(()), total_models: 22, models: Vec::new() });
        app
    }

    fn draw(app: &mut App, w: u16, h: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        terminal.draw(|frame| render(frame, app)).unwrap();
        let buf = terminal.backend().buffer().clone();
        (0..buf.area.height)
            .map(|y| {
                (0..buf.area.width)
                    .map(|x| buf[(x, y)].symbol().to_string())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn renders_a_populated_dashboard() {
        let mut app = populated_app();
        let out = draw(&mut app, 78, 20);
        println!("\n{out}\n");
        assert!(out.contains("llama-dashboard"));
        assert!(out.contains("qwen3.6-35B-A3B-UD-Q8_K_XL"));
        assert!(out.contains("b10327-69bf64379"), "build info in the title");
        assert!(out.contains("decode") && out.contains("prefill"));
        assert!(out.contains("(nothing loaded)"), "idle dispatcher is called out");
        assert!(out.contains("tok/dec"));
    }

    #[test]
    fn a_stalled_scrape_is_a_header_mark_not_a_row() {
        let mut app = populated_app();
        let before = draw(&mut app, 96, 30);
        app.servers[0].models[0].stalled = true;
        let after = draw(&mut app, 96, 30);
        println!("\n{after}\n");
        assert!(after.contains(STALLED), "the stall is marked in the header");
        // A model load can take a minute; spending a row on it would push the traces around.
        assert_eq!(
            before.lines().filter(|l| !l.trim().is_empty()).count(),
            after.lines().filter(|l| !l.trim().is_empty()).count(),
            "the mark must not cost a row"
        );
    }

    #[test]
    fn the_scrollbar_never_eats_content() {
        let mut app = populated_app();
        // Force overflow so the scrollbar is drawn.
        let out = draw(&mut app, 96, 9);
        assert!(app.max_scroll() > 0, "fixture must overflow for this to mean anything");
        // The readouts on the right-hand edge survive intact.
        assert!(out.contains("tok/s"), "rate unit clipped by the gutter");
        assert!(out.contains("ctx"), "context column clipped by the gutter");
        // And the bar itself is present, in the reserved gutter.
        assert!(out.contains('█') || out.contains('▲'));
    }

    #[test]
    fn renders_degraded_states_without_panicking() {
        let mut app = App::new(&Config::default());
        // Never answered.
        let out = draw(&mut app, 78, 14);
        assert!(out.contains("connecting"));

        app.apply(ServerSnapshot {
            index: 0,
            health: Err("error sending request for url (http://127.0.0.1:11435/health):                          tcp connect error: Connection refused (os error 111)"
                .to_string()),
            total_models: 0,
            models: Vec::new(),
        });
        let out = draw(&mut app, 78, 14);
        println!("\n{out}\n");
        assert!(out.contains("unreachable"));
        // The error is shown, truncated to fit rather than wrapped or dropped.
        assert!(out.contains("Connection refused") || out.contains('…'));
    }

    #[test]
    fn survives_absurd_terminal_sizes() {
        let mut app = populated_app();
        // Each of these has bitten a TUI before: no room for borders, no room for content, and a
        // single column.
        for (w, h) in [(1, 1), (2, 2), (3, 40), (20, 3), (200, 4), (300, 80)] {
            let _ = draw(&mut app, w, h);
        }
        app.show_help = true;
        for (w, h) in [(1, 1), (10, 5), (78, 20), (300, 80)] {
            let _ = draw(&mut app, w, h);
        }
    }

    #[test]
    fn help_overlay_lists_the_keys_and_the_read_only_promise() {
        let mut app = populated_app();
        app.show_help = true;
        let out = draw(&mut app, 78, 20);
        println!("\n{out}\n");
        assert!(out.contains("keys"));
        assert!(out.contains("pause polling"));
        assert!(out.contains("never loads or unloads"));
    }

    #[test]
    fn elide_middle_keeps_the_root_cause_visible() {
        assert_eq!(elide_middle("short", 10), "short");

        let err = "GET http://127.0.0.1:19999/health — is the dispatcher running?: \
                   error sending request for url (http://127.0.0.1:19999/health): \
                   tcp connect error: Connection refused (os error 111)";
        let out = elide_middle(err, 90);
        assert_eq!(out.chars().count(), 90);
        // Both what was attempted and why it failed survive.
        assert!(out.starts_with("GET http"));
        assert!(out.ends_with("Connection refused (os error 111)"));
        assert!(out.contains('…'));
    }

    #[test]
    fn elide_middle_survives_degenerate_budgets() {
        for max in 0..4 {
            let out = elide_middle("abcdefghij", max);
            assert!(out.chars().count() <= max.max(1), "max={max} out={out:?}");
        }
    }
}
