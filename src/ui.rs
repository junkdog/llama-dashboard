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

use crate::app::{
    App, GpuState, Health, LoomState, ModelState, NoticeKind, Overlay, PendingState, ServerState,
};
use crate::models::{Phase, Slot};
use crate::scrape::ModelMemory;
use crate::theme::{self, THEMES};

/// Ramp used for both sparklines and bar fills.
const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
/// Marks a break in a series: the first tick of a run, or a counter reset. Deliberately not a
/// zero-height bar, which would read as "idle" rather than "no data".
const GAP: char = '╌';
const FILLED: char = '█';
const TROUGH: char = '░';
const BUSY_SLOT: char = '▓';
/// Header mark for a dispatcher that didn't answer in time — it is busy loading. Doubles as the
/// notice glyph for an unload still in flight: both mean "waiting on the dispatcher".
const STALLED: char = '⋯';
const NOTICE_OK: char = '✓';
const NOTICE_FAIL: char = '✗';

const INDENT: &str = "  ";
/// `"  " + "prefill "` — the widest row label.
const LABEL_W: usize = 10;
/// `" 1234.5 tok/s"`.
const RATE_W: usize = 13;
/// `"  reuse 100%"` — the prompt-cache column on the prefill row.
const REUSE_W: usize = 12;

/// The bottom border's key hints, as `(key, label)`.
const SHORTCUTS: &[(&str, &str)] = &[
    ("q", "quit"),
    ("jk", "scroll"),
    ("p", "pause"),
    ("r", "refresh"),
    ("u", "unload"),
    ("T", "theme"),
    ("?", "help"),
];

/// ` quit · jk scroll · pause · … `, with each key in the bright key style and the rest dim. A
/// one-letter key that is a letter of its label is drawn inside the label rather than ahead of it
/// (`quit`), taking the key's case when only the case differs (`T` → `Theme`, so the hint still
/// says shift). Any other key goes before the label (`jk scroll`, `? help`).
fn shortcut_bar(shortcuts: &[(&str, &str)]) -> Line<'static> {
    let mut spans = vec![Span::styled(" ", theme::dim())];
    for (i, (key, label)) in shortcuts.iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled(" · ", theme::dim()));
        }
        let mut chars = key.chars();
        let single = chars.next().filter(|_| chars.next().is_none());
        let at = single.and_then(|k| {
            label.find(k).or_else(|| {
                label.char_indices().find(|(_, c)| c.eq_ignore_ascii_case(&k)).map(|(i, _)| i)
            })
        });
        match (single, at) {
            (Some(k), Some(at)) => {
                let rest = &label[at + k.len_utf8()..];
                spans.push(Span::styled(label[..at].to_string(), theme::dim()));
                spans.push(Span::styled(k.to_string(), theme::key()));
                spans.push(Span::styled(rest.to_string(), theme::dim()));
            }
            _ => {
                spans.push(Span::styled((*key).to_string(), theme::key()));
                spans.push(Span::styled(format!(" {label}"), theme::dim()));
            }
        }
    }
    spans.push(Span::styled(" ", theme::dim()));
    Line::from(spans)
}

pub fn render(frame: &mut Frame, app: &mut App) {
    // First, before any style is built: every `theme::` accessor below reads the active palette.
    theme::activate(app.theme);
    let area = frame.area();
    frame.render_widget(Block::new().style(theme::base()), area);

    let mut block = Block::bordered()
        .border_style(theme::border())
        // Keep content off the border; the right-aligned columns otherwise sit flush against it.
        .padding(Padding::horizontal(1))
        .title_top(Line::from(" llama-dashboard ").style(theme::title()))
        .title_bottom(shortcut_bar(SHORTCUTS));
    if let Some(build) = app.common_build() {
        block = block.title_top(Line::from(format!(" {build} ")).right_aligned().style(theme::dim()));
    }
    let inner = block.inner(area);
    frame.render_widget(block, area);

    // The GPU line takes a row of its own: on the chips row it would crowd out the dispatchers
    // and the notice. Whether it is there is settled by the first read and doesn't flicker after.
    let header_rows = 2 + u16::from(app.gpu.is_some());
    let [chips, body] =
        inner.layout(&Layout::vertical([Constraint::Length(header_rows), Constraint::Fill(1)]));

    // The scrollbar gutter is reserved unconditionally. Claiming it only when the content
    // overflows would reflow every line the moment a model loads, and drawing the bar over the
    // content eats the last column of every row.
    let [content, gutter] =
        body.layout(&Layout::horizontal([Constraint::Fill(1), Constraint::Length(1)]));

    frame.render_widget(Paragraph::new(chip_lines(app, chips.width)), chips);

    app.expire_notice();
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

    match &app.overlay {
        Overlay::None => {}
        Overlay::Help => render_help(frame, area),
        Overlay::Picker { cursor } => render_picker(frame, area, app, *cursor),
        Overlay::Theme { cursor, .. } => render_theme_picker(frame, area, *cursor),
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
            Health::Up => ("●", Style::default().fg(theme::green())),
            Health::Down(_) => ("●", Style::default().fg(theme::red())),
            Health::Unknown => ("○", theme::dim()),
        };
        spans.push(Span::styled(dot, style));
        spans.push(Span::styled(format!(" {}", server.name), theme::header()));
        spans.push(Span::styled(format!(" {}", server.host_label), theme::dim()));
        spans.push(Span::styled(
            format!(" {}/{}", server.loaded_count(), server.total_models),
            theme::value(),
        ));
        // Only when the title can't speak for every dispatcher at once.
        if let Some(build) = app.chip_build(server) {
            spans.push(Span::styled(format!(" {build}"), theme::dim()));
        }
    }
    if app.paused {
        spans.push(Span::raw("   "));
        spans.push(Span::styled(
            "PAUSED",
            Style::default().fg(theme::bg()).bg(theme::yellow()),
        ));
    }
    if let Some(notice) = &app.notice {
        // The chips row is the only line already reserved for transient global state, so a notice
        // costs no body rows and cannot reflow the traces underneath it.
        let used: usize = spans.iter().map(|s| s.content.chars().count()).sum();
        let room = (width as usize).saturating_sub(used + 5);
        let (glyph, color) = match notice.kind {
            NoticeKind::Pending => (STALLED, theme::yellow()),
            NoticeKind::Done => (NOTICE_OK, theme::green()),
            NoticeKind::Failed => (NOTICE_FAIL, theme::red()),
        };
        spans.push(Span::raw("   "));
        spans.push(Span::styled(
            format!("{glyph} {}", elide_middle(&notice.text, room)),
            Style::default().fg(color),
        ));
    }
    let mut lines = vec![Line::from(spans)];
    if let Some(gpu) = &app.gpu {
        lines.push(gpu_line(gpu, width as usize));
    }
    lines.push(rule(width));
    lines
}

/// `gpu 87% · 2900 MHz · 64 W · 41°C · GTT 36.0/124 GiB · VRAM 441/512 MiB`, plus the idle-peg
/// alarm as a red badge.
///
/// Fields that don't fit are dropped least useful first: VRAM (a 512 MiB carve-out on a UMA part
/// says little), then temperature, power, clock and last GTT. Busy and the alarm always stay.
fn gpu_line(gpu: &GpuState, width: usize) -> Line<'static> {
    let s = &gpu.sample;
    let alarm = gpu.pegged_for.is_some();
    // (drop rank — higher goes first, text, style), in display order.
    let mut fields: Vec<(u8, String, Style)> = Vec::new();
    if let Some(b) = s.busy {
        let style = if alarm { Style::default().fg(theme::red()) } else { theme::value() };
        fields.push((0, format!("{b}%"), style));
    }
    if let Some(mhz) = s.sclk_mhz {
        fields.push((3, format!("{mhz} MHz"), theme::value()));
    }
    if let Some(w) = s.power_w {
        fields.push((4, format!("{w:.0} W"), theme::value()));
    }
    if let Some(c) = s.temp_c {
        fields.push((5, format!("{c:.0}°C"), theme::value()));
    }
    if let Some((used, total)) = s.gtt {
        fields.push((1, format!("GTT {}", fmt_used_of(used, total)), theme::value()));
    }
    if let Some((used, total)) = s.vram {
        fields.push((6, format!("VRAM {}", fmt_used_of(used, total)), theme::value()));
    }

    const LABEL: &str = "gpu ";
    const SEP: &str = " · ";
    let badge =
        gpu.pegged_for.map(|d| format!(" GPU busy, nothing serving {}s ", d.as_secs()));
    let used = |fields: &[(u8, String, Style)]| {
        LABEL.len()
            + fields.iter().map(|(_, t, _)| t.chars().count()).sum::<usize>()
            + SEP.chars().count() * fields.len().saturating_sub(1)
            + badge.as_ref().map_or(0, |b| 2 + b.chars().count())
    };
    while used(&fields) > width {
        let droppable = fields.iter().enumerate().filter(|(_, f)| f.0 > 0);
        let Some((i, _)) = droppable.max_by_key(|(_, f)| f.0) else {
            break;
        };
        fields.remove(i);
    }

    let mut spans = vec![Span::styled(LABEL, theme::label())];
    for (i, (_, text, style)) in fields.into_iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled(SEP, theme::dim()));
        }
        spans.push(Span::styled(text, style));
    }
    if let Some(b) = badge {
        spans.push(Span::raw("  "));
        spans.push(Span::styled(b, Style::default().fg(theme::bg()).bg(theme::red())));
    }
    Line::from(spans)
}

/// `36.0/124 GiB`, or `441/512 MiB` when the total is under a GiB.
fn fmt_used_of(used: u64, total: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if total as f64 >= GIB {
        format!("{:.1}/{:.0} GiB", used as f64 / GIB, total as f64 / GIB)
    } else {
        format!("{:.0}/{:.0} MiB", used as f64 / MIB, total as f64 / MIB)
    }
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
    let empty = server.models.is_empty() && server.pending.is_empty();
    match &server.health {
        Health::Unknown => out.push(status_line(server, "connecting…", theme::dim())),
        Health::Down(err) => {
            let note = server.down_since.map_or_else(
                || "unreachable".to_string(),
                |since| format!("unreachable · {}", fmt_age(since.elapsed().as_secs_f64())),
            );
            out.push(status_line(server, &note, Style::default().fg(theme::red())));
            out.push(Line::from(Span::styled(
                format!("{INDENT}{}", elide_middle(err, width.saturating_sub(2) as usize)),
                theme::dim(),
            )));
            if !empty {
                // What it last reported, kept so one timeout doesn't cost the history. Drawn
                // dimmed throughout: none of it is a current reading.
                let from = out.len();
                out.push(Line::default());
                server_body(server, width, out);
                for line in &mut out[from..] {
                    for span in &mut line.spans {
                        span.style = theme::dim();
                    }
                }
            }
        }
        Health::Up if empty => {
            out.push(status_line(server, "(nothing loaded)", theme::dim()));
        }
        Health::Up => server_body(server, width, out),
    }
}

/// The panes, then one status line per model on its way in or out.
fn server_body(server: &ServerState, width: u16, out: &mut Vec<Line<'static>>) {
    for (i, model) in server.models.iter().enumerate() {
        if i > 0 {
            out.push(Line::default());
        }
        model_lines(server, model, width, out);
    }
    if !server.models.is_empty() && !server.pending.is_empty() {
        out.push(Line::default());
    }
    out.extend(server.pending.iter().map(|p| pending_line(server, p, width as usize)));
}

/// `▏rocm · qwen3.8-27B-UD-Q8_K_XL  loading 12s                                 256K ctx`
///
/// A model that isn't serving gets one line, not a pane: it is never scraped, so there is nothing
/// to draw a trace from. The age is since the dashboard first saw that state, and only where the
/// state is a wait — a failure or a sleep doesn't get more interesting with time.
fn pending_line(server: &ServerState, p: &PendingState, w: usize) -> Line<'static> {
    let age = || fmt_age(p.since.elapsed().as_secs_f64());
    let (note, style) = match p.phase {
        Phase::Loading => (format!("loading {}", age()), Style::default().fg(theme::yellow())),
        Phase::Downloading => (format!("downloading {}", age()), Style::default().fg(theme::aqua())),
        Phase::Sleeping => ("sleeping".to_string(), theme::dim()),
        Phase::Failed { exit_code: Some(c) } => {
            (format!("failed (exit {c})"), Style::default().fg(theme::red()))
        }
        Phase::Failed { exit_code: None } => ("failed".to_string(), Style::default().fg(theme::red())),
    };
    let name = if p.phase == Phase::Sleeping { theme::dim() } else { theme::model_name() };
    let mut spans = vec![
        Span::styled("▏", theme::border()),
        Span::styled(server.name.clone(), theme::header()),
        Span::styled(" · ", theme::dim()),
        Span::styled(p.id.clone(), name),
        Span::styled(format!("  {note}"), style),
    ];
    if let Some(n_ctx) = p.n_ctx {
        let used: usize = spans.iter().map(|s| s.content.chars().count()).sum();
        let right = format!("{} ctx", fmt_count(n_ctx));
        let pad = w.saturating_sub(used + right.chars().count()).max(1);
        spans.push(Span::raw(" ".repeat(pad)));
        spans.push(Span::styled(right, theme::dim()));
    }
    Line::from(spans)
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
            Style::default().fg(theme::red()),
        )));
    }

    if !model.metrics_available() {
        out.push(Line::from(Span::styled(
            format!("{INDENT}metrics endpoint disabled for this model"),
            theme::dim(),
        )));
        return;
    }

    // Both rate rows share one spark width, or the two traces stop being comparable — so the
    // reuse column is reserved on both even though only prefill fills it.
    let reserved = LABEL_W + RATE_W + model.prompt_reuse().map_or(0, |_| REUSE_W);
    let spark_w = w.saturating_sub(reserved).clamp(4, 96);
    // Live figures come from `/slots` while a request is in flight; once it finishes, fall back
    // to the exact per-request rate the `/metrics` counters commit at completion.
    out.push(rate_line(
        "decode",
        model.decode_history(),
        model.live_decode_tps.filter(|_| model.processing),
        model.held.decode_tps,
        theme::decode(),
        spark_w,
    ));
    let mut prefill = rate_line(
        "prefill",
        model.prefill_history(),
        model.live_prefill_tps.filter(|_| model.processing),
        model.held.prefill_tps,
        theme::prefill(),
        spark_w,
    );
    // Prompt reuse rides the prefill row because the prefix cache is precisely the prefill that
    // didn't have to happen — a low rate here is the reason a high prompt count is cheap.
    if let Some(reuse) = model.prompt_reuse() {
        prefill.spans.push(Span::styled("  reuse ", theme::label()));
        prefill.spans.push(Span::styled(format!("{:>3.0}%", reuse * 100.0), theme::value()));
    }
    out.push(prefill);

    // Loom has no slots and no per-request completion figures; it has utilization, an admission
    // queue and row states instead. Same two-row footprint, so panes still line up.
    if let Some(loom) = &model.loom {
        out.push(loom_work_line(model, loom));
        out.push(loom_rows_line(loom));
        return;
    }

    // No row at all without a drafter: a permanent `— tok/dec 1.00` would read as speculation
    // that never pays off.
    if let Some(label) = model.spec_label() {
        out.push(spec_line(model, &label, w));
    }
    if model.slots_available() {
        out.push(slots_line(model));
        // Only a slot that is actually processing has meaningful occupancy; an idle one still
        // carries the previous request's numbers.
        out.extend(
            model
                .active_slots()
                .into_iter()
                .map(|slot| slot_line(slot, model.slot_decode_tps(slot.id), w)),
        );
    }
}

/// `▏rocm · <id>  Q8_0  ⋯             gpu 41.2 GiB · peak 36K/256K ctx`
fn model_header(server: &ServerState, model: &ModelState, w: usize) -> Line<'static> {
    // Activity marker: lit while the last interval actually decoded tokens.
    let activity = if model.is_idle() {
        Span::styled("▏", theme::border())
    } else {
        Span::styled("▏", Style::default().fg(theme::green()))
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
    // Loom admission closed: what is in flight finishes, anything new is turned away.
    if model.loom.as_ref().is_some_and(|l| l.cur.is_draining()) {
        spans.push(Span::styled("  draining", Style::default().fg(theme::yellow())));
        used += 10;
    }
    // A timed-out scrape is the dispatcher loading a model, not a fault: mark it in the header
    // and let the readings hold, rather than spending a row on an error that clears itself.
    if model.stalled {
        spans.push(Span::styled(format!("  {STALLED}"), Style::default().fg(theme::yellow())));
        used += 3;
    }

    // What the model holds on the GPU, labelled by where the figure comes from. Without a reading,
    // the weights' size from the inventory, unlabelled as before: a floor, not the footprint.
    let (mem_label, mut right) = match model.memory.filter(|m| m.bytes() > 0) {
        Some(ModelMemory::Process(b)) => ("gpu ", fmt_bytes(b)),
        Some(ModelMemory::Pool { bytes, shared }) => {
            (if shared { "shared pool " } else { "pool " }, fmt_bytes(bytes))
        }
        None => {
            let size = model.meta.as_ref().map(|m| m.size).filter(|n| *n > 0);
            ("", size.map_or_else(String::new, fmt_bytes))
        }
    };
    if let Some(n_ctx) = model.context_size() {
        if !right.is_empty() {
            right.push_str(" · ");
        }
        // The high-water mark says little alone; against the window it says how much of the
        // context this model has ever actually needed.
        match model.peak_tokens() {
            Some(peak) => right.push_str(&format!("peak {}/{} ctx", fmt_count(peak), fmt_count(n_ctx))),
            None => right.push_str(&format!("{} ctx", fmt_count(n_ctx))),
        }
    }
    if !right.is_empty() {
        let pad = w.saturating_sub(used + mem_label.len() + right.chars().count()).max(1);
        spans.push(Span::raw(" ".repeat(pad)));
        if !mem_label.is_empty() {
            spans.push(Span::styled(mem_label, theme::dim()));
        }
        spans.push(Span::styled(right, theme::value()));
    }
    Line::from(spans)
}

/// `  decode  ▂▃▅▇▆▅▃▂   55.8 tok/s`, with `  reuse  41%` appended on the prefill row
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

/// `  DSpark   16.2%  pos 57 29 14 7 3 2 1  tok/dec 2.13`
///
/// Per-position acceptance is integer percent, one column per position: a DSpark drafter goes 7
/// deep, and the old `pos0 84.3%` form ran that to ~120 columns and clipped `tok/dec` — the
/// end-to-end figure, and the one that has to survive. Positions that don't fit are dropped from
/// the deep end, which is where acceptance has already collapsed anyway.
fn spec_line(model: &ModelState, label: &str, w: usize) -> Line<'static> {
    let live = &model.rates;
    let held = &model.held;
    // Between requests the counters stop advancing, so every spec figure would otherwise blank
    // out at once. Fall back to the held reading and dim it.
    let stale = live.accept_rate.is_none();
    let rate_style =
        |v: f64| if stale { theme::dim() } else { Style::default().fg(theme::accept_color(v)) };

    let mut head = vec![Span::styled(format!("{INDENT}{label:<8}"), theme::label())];
    match live.accept_rate.or(held.accept_rate) {
        Some(v) => head.push(Span::styled(format!(" {:>5.1}%", v * 100.0), rate_style(v))),
        // Absent is not zero: the per-position series don't exist until spec decoding has run.
        None => head.push(Span::styled("     —", theme::dim())),
    }

    // Session-scoped, so it stays put between requests rather than going stale with the rest.
    let mut tail = vec![Span::styled("  tok/dec ", theme::label())];
    match model.tokens_per_decode {
        Some(v) => tail.push(Span::styled(format!("{v:.2}"), theme::value())),
        None => tail.push(Span::styled("—", theme::dim())),
    }
    if stale && held.accept_rate.is_some() {
        tail.push(Span::styled("   (last)", theme::dim()));
    }

    let per_pos = if live.accept_per_pos.is_empty() { &held.accept_per_pos } else { &live.accept_per_pos };
    let width = |spans: &[Span<'_>]| spans.iter().map(|s| s.content.chars().count()).sum::<usize>();
    let mut room = w.saturating_sub(width(&head) + width(&tail));
    let cells: Vec<String> = per_pos.iter().map(|v| format!(" {:.0}", v * 100.0)).collect();
    let all: usize = cells.iter().map(|c| c.chars().count()).sum();

    let mut spans = head;
    const POS: &str = "  pos";
    const MORE: &str = " …";
    if !cells.is_empty() && room >= POS.len() + all {
        spans.push(Span::styled(POS, theme::label()));
        spans.extend(per_pos.iter().zip(cells).map(|(v, c)| Span::styled(c, rate_style(*v))));
    } else if !cells.is_empty() && room > POS.len() + MORE.chars().count() {
        // Some, not all: mark the cut so a short list isn't read as a shallow drafter.
        room -= POS.len() + MORE.chars().count();
        spans.push(Span::styled(POS, theme::label()));
        for (v, c) in per_pos.iter().zip(cells) {
            let n = c.chars().count();
            if n > room {
                break;
            }
            room -= n;
            spans.push(Span::styled(c, rate_style(*v)));
        }
        spans.push(Span::styled(MORE, theme::dim()));
    }
    spans.extend(tail);
    Line::from(spans)
}

/// `  slots ▓▓░░ 2/4   queue 0   avg busy/dec 1.05`
fn slots_line(model: &ModelState) -> Line<'static> {
    let busy = model.busy_slots();
    let total = model.total_slots();
    let mut spans = vec![Span::styled(format!("{INDENT}slots "), theme::label())];
    if total > 0 {
        spans.push(Span::styled(
            BUSY_SLOT.to_string().repeat(busy),
            Style::default().fg(theme::aqua()),
        ));
        spans.push(Span::styled(
            TROUGH.to_string().repeat(total.saturating_sub(busy)),
            Style::default().fg(theme::bg3()),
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
            Style::default().fg(theme::yellow())
        } else {
            theme::value()
        },
    ));
    if let Some(busy_slots) = model.cur.as_ref().map(|s| s.busy_slots_per_decode) {
        spans.push(Span::styled("   avg busy/dec ", theme::label()));
        spans.push(Span::styled(format!("{busy_slots:.2}"), theme::value()));
    }
    Line::from(spans)
}

/// `  busy  87%   draft 44.1%   ttft p50 280ms p95 1.2s   failed 2`
///
/// `busy` is the share of wall-clock the model spent executing — loom's `model_duration` counter,
/// and the one utilization figure llama-server has no equivalent of.
fn loom_work_line(model: &ModelState, loom: &LoomState) -> Line<'static> {
    let mut spans = vec![Span::styled(format!("{INDENT}busy "), theme::label())];
    match loom.busy {
        Some(b) => spans.push(Span::styled(
            format!("{:>3.0}%", b * 100.0),
            if model.processing { Style::default().fg(theme::aqua()) } else { theme::dim() },
        )),
        None => spans.push(Span::styled("    —", theme::dim())),
    }

    // Only on a deployment that has drafted. Loom emits the draft series at zero without a
    // drafter, and a permanent `draft —` would read as speculation that never pays off.
    if loom.cur.is_speculative() {
        spans.push(Span::styled("   draft ", theme::label()));
        match (model.rates.accept_rate, model.held.accept_rate) {
            (Some(v), _) => spans.push(Span::styled(
                format!("{:.1}%", v * 100.0),
                Style::default().fg(theme::accept_color(v)),
            )),
            (None, Some(v)) => spans.push(Span::styled(format!("({:.1}%)", v * 100.0), theme::dim())),
            (None, None) => spans.push(Span::styled("—", theme::dim())),
        }
    }

    // Quantiles over the TTFT window; parenthesized once the window has emptied out, like every
    // other held reading.
    spans.push(Span::styled("   ttft ", theme::label()));
    match loom.ttft {
        Some(t) => {
            let text = format!("p50 {} p95 {}", fmt_secs(t.p50), fmt_secs(t.p95));
            if loom.ttft_live {
                spans.push(Span::styled(text, theme::value()));
            } else {
                spans.push(Span::styled(format!("({text})"), theme::dim()));
            }
        }
        None => spans.push(Span::styled("—", theme::dim())),
    }

    // Since the dashboard started (or the deployment re-registered), and only once non-zero: a
    // permanent `failed 0` is a column nobody reads until it matters. A cancel is the client
    // hanging up, so it warns rather than alarms.
    let o = loom.outcomes;
    let red = Style::default().fg(theme::red());
    for (label, n, style) in [
        ("failed", o.failed, red),
        ("rejected", o.rejected, red),
        ("cancelled", o.cancelled, Style::default().fg(theme::yellow())),
    ] {
        if n > 0.0 {
            spans.push(Span::styled(format!("   {label} {n:.0}"), style));
        }
    }
    Line::from(spans)
}

/// `  rows ▓░░░ 1/4  decode 1 · prefill 0 · oldest 6s   queue 1 (40s)   kv 21K/32K`
///
/// Loom's rows are llama-server's slots under another name, so the line is laid out the same way.
/// `kv` is the token pool, which between requests is mostly the prefix cache. The ages say how
/// long the oldest request has been in flight and waiting: a queue of 1 for 0.2 s and for 40 s
/// are different situations.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn loom_rows_line(loom: &LoomState) -> Line<'static> {
    let s = &loom.cur;
    let warn = |v: f64| if v > 0.0 { Style::default().fg(theme::yellow()) } else { theme::value() };
    let busy = (s.decode_rows + s.prefill_rows).max(0.0) as usize;
    let total = s.session_capacity.max(0.0) as usize;

    let mut spans = vec![Span::styled(format!("{INDENT}rows "), theme::label())];
    if total > 0 {
        spans.push(Span::styled(
            BUSY_SLOT.to_string().repeat(busy.min(total)),
            Style::default().fg(theme::aqua()),
        ));
        spans.push(Span::styled(
            TROUGH.to_string().repeat(total.saturating_sub(busy)),
            Style::default().fg(theme::bg3()),
        ));
        spans.push(Span::styled(format!(" {busy}/{total}"), theme::value()));
    } else {
        spans.push(Span::styled(format!("{busy}"), theme::value()));
    }
    spans.extend([
        Span::styled("  decode ", theme::dim()),
        Span::styled(format!("{:.0}", s.decode_rows), Style::default().fg(theme::decode())),
        Span::styled(" · prefill ", theme::dim()),
        Span::styled(format!("{:.0}", s.prefill_rows), Style::default().fg(theme::prefill())),
    ]);
    // Rows the scheduler wants to run but can't — only worth a column when it is happening.
    if s.backpressured_rows > 0.0 {
        spans.push(Span::styled(" · backpressured ", theme::dim()));
        spans.push(Span::styled(format!("{:.0}", s.backpressured_rows), warn(s.backpressured_rows)));
    }
    if s.active > 0.0 && s.oldest_active_age > 0.0 {
        spans.push(Span::styled(" · oldest ", theme::dim()));
        spans.push(Span::styled(fmt_age(s.oldest_active_age), theme::value()));
    }
    spans.push(Span::styled("   queue ", theme::label()));
    spans.push(Span::styled(format!("{:.0}", s.queued), warn(s.queued)));
    if s.queued > 0.0 && s.oldest_queued_age > 0.0 {
        spans.push(Span::styled(format!(" ({})", fmt_age(s.oldest_queued_age)), warn(s.queued)));
    }
    if s.pool_capacity > 0.0 {
        spans.push(Span::styled("   kv ", theme::label()));
        spans.push(Span::styled(
            format!(
                "{}/{}",
                fmt_count(s.pool_resident.max(0.0) as u64),
                fmt_count(s.pool_capacity as u64)
            ),
            theme::value(),
        ));
    }
    Line::from(spans)
}

/// `  slot 3 ██████░░░░  187 / 4096   cache 25%   gen 35%   41.2 tok/s`, or `gen 1234` without a
/// token limit. The rate is this slot's own, once it is generating: beside its neighbors it shows
/// a request being starved, which the aggregate decode row sums away.
fn slot_line(slot: &Slot, decode_tps: Option<f64>, w: usize) -> Line<'static> {
    let (used, total) = slot.context_fill().unwrap_or((0, 0));
    let ratio = if total == 0 { 0.0 } else { used as f64 / total as f64 };

    let mut tail = format!("  {used} / {total}");
    if let Some(hit) = slot.cache_hit_rate() {
        tail.push_str(&format!("   cache {:.0}%", hit * 100.0));
    }
    // A request with no `max_tokens` has no end to measure against — most chat clients send
    // none — so it gets the count instead of a percentage.
    match (slot.progress(), slot.decoded()) {
        (Some(p), _) => tail.push_str(&format!("   gen {:.0}%", p * 100.0)),
        (None, Some(n)) if n > 0 => tail.push_str(&format!("   gen {n}")),
        _ => {}
    }

    let rate = decode_tps.map(|v| format!("   {v:.1} tok/s"));

    let head = format!("{INDENT}slot {} ", slot.id);
    let tail_w = tail.chars().count() + rate.as_ref().map_or(0, |r| r.chars().count());
    let bar_w = w.saturating_sub(head.chars().count() + tail_w).clamp(4, 48);
    let mut spans = vec![Span::styled(head, theme::label())];
    spans.extend(bar(ratio, bar_w, theme::fill_color(ratio)));
    spans.push(Span::styled(tail, theme::value()));
    if let Some(rate) = rate {
        spans.push(Span::styled(rate, Style::default().fg(theme::decode())));
    }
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
            Style::default().fg(theme::bg3()),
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
    ("u", "unload a model"),
    ("T", "pick a theme"),
    ("q, Esc", "quit"),
];

fn render_help(frame: &mut Frame, area: Rect) {
    let mut lines: Vec<Line<'static>> = HELP
        .iter()
        .map(|(k, d)| {
            Line::from(vec![
                Span::styled(format!(" {k:<20}"), Style::default().fg(theme::aqua())),
                Span::styled((*d).to_string(), theme::value()),
            ])
        })
        .collect();
    lines.push(Line::default());
    lines.push(Line::from(vec![
        Span::styled(format!(" {STALLED}  "), Style::default().fg(theme::yellow())),
        Span::styled("scrape timed out — the dispatcher is busy loading", theme::dim()),
    ]));
    lines.push(Line::from(vec![
        Span::styled(" u  ", Style::default().fg(theme::orange())),
        Span::styled("the only write path — polling itself stays GET-only", theme::dim()),
    ]));
    lines.push(Line::from(Span::styled(
        "    and carries autoload=false, so it can never load a model",
        theme::dim(),
    )));

    let w = 66;
    let h = u16::try_from(lines.len()).unwrap_or(10) + 2;
    let popup = centered(area, w, h);
    let block = Block::bordered()
        .border_style(Style::default().fg(theme::orange()))
        .title_top(Line::from(" keys ").style(theme::title()))
        .style(theme::base());
    frame.render_widget(Clear, popup);
    frame.render_widget(Paragraph::new(lines).block(block), popup);
}

// ---------------------------------------------------------------------------------------------
// Unload overlays
// ---------------------------------------------------------------------------------------------

/// The picker: every loaded model on every dispatcher, in body order.
///
/// The list is read fresh from `app` on each frame rather than captured when the overlay opened,
/// so a model that goes away under the cursor disappears from the list instead of being offered.
///
/// Picking a row unloads it outright — there is no confirm step, so the busy-slot count has to be
/// on the row itself, and in red, to be read before the choice rather than after it.
fn render_picker(frame: &mut Frame, area: Rect, app: &App, cursor: usize) {
    let targets = app.unload_targets();
    if targets.is_empty() {
        return;
    }
    let cursor = cursor.min(targets.len() - 1);

    // Border (2) + a blank row + the key legend. Whatever is left is the list, and it has to hold
    // at least the cursor — a picker that scrolls the selection out of sight is worse than a short
    // one.
    let rows = usize::from(area.height.saturating_sub(4)).clamp(1, targets.len());
    let first = cursor.saturating_sub(rows - 1).min(targets.len() - rows);

    let body: Vec<Row> = targets[first..first + rows]
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let n = first + i;
            let busy = t.model.busy_slots();
            Row {
                left: format!("{}  {} · {}", n + 1, t.server_name, t.model.id),
                // What the unload costs, spelled out on the row that would cause it.
                right: if busy > 0 { format!("busy {busy}") } else { "idle".to_string() },
                busy: busy > 0,
                selected: n == cursor,
            }
        })
        .collect();

    let legend = if targets.len() > rows {
        format!(" jk select · Enter unload · Esc cancel      {}/{} ", cursor + 1, targets.len())
    } else {
        " jk select · Enter unload · Esc cancel ".to_string()
    };
    struct Row {
        left: String,
        right: String,
        busy: bool,
        selected: bool,
    }
    let widest = body
        .iter()
        .map(|r| r.left.chars().count() + 3 + r.right.chars().count())
        .chain(std::iter::once(legend.chars().count()))
        .max()
        .unwrap_or(40);
    let w = u16::try_from(widest + 4).unwrap_or(u16::MAX).min(area.width);
    let inner = usize::from(w).saturating_sub(2);

    let mut lines: Vec<Line<'static>> = body
        .into_iter()
        .map(|row| {
            let left = elide_middle(&row.left, inner.saturating_sub(row.right.chars().count() + 4));
            let pad = inner.saturating_sub(left.chars().count() + row.right.chars().count() + 2);
            // The selection is an inverse bar, so it owns both spans; only an unselected row can
            // afford to colour the busy marker on its own.
            let (left_style, right_style) = if row.selected {
                let bar = Style::default().fg(theme::bg()).bg(theme::orange());
                (bar, bar)
            } else if row.busy {
                (theme::value(), Style::default().fg(theme::red()))
            } else {
                (theme::value(), theme::dim())
            };
            Line::from(vec![
                Span::styled(format!(" {left}{}", " ".repeat(pad)), left_style),
                Span::styled(format!("{} ", row.right), right_style),
            ])
        })
        .collect();
    lines.push(Line::default());
    lines.push(Line::from(Span::styled(legend, theme::dim())));

    let h = u16::try_from(lines.len()).unwrap_or(u16::MAX).saturating_add(2);
    popup(frame, centered(area, w, h), " unload ", lines);
}

// ---------------------------------------------------------------------------------------------
// Theme picker
// ---------------------------------------------------------------------------------------------

/// One row per theme: its number, its name, and a swatch of its semantic hues painted on its own
/// background — so every row previews itself, not just the one under the cursor.
fn render_theme_picker(frame: &mut Frame, area: Rect, cursor: usize) {
    const SWATCH: &str = "██";
    let name_w = THEMES.iter().map(|p| p.name.chars().count()).max().unwrap_or(0);

    let mut lines: Vec<Line<'static>> = THEMES
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let name_style = if i == cursor {
                Style::default().fg(theme::bg()).bg(theme::orange())
            } else {
                theme::value()
            };
            let mut spans = vec![
                Span::styled(format!(" {}  {:<name_w$} ", i + 1, p.name), name_style),
                Span::styled(" ", Style::default().bg(p.bg)),
            ];
            for c in [p.red, p.green, p.yellow, p.blue, p.aqua, p.orange, p.fg] {
                spans.push(Span::styled(SWATCH, Style::default().fg(c).bg(p.bg)));
            }
            spans.push(Span::styled(" ", Style::default().bg(p.bg)));
            Line::from(spans)
        })
        .collect();
    let legend = " jk preview · Enter keep · Esc revert ";
    lines.push(Line::default());
    lines.push(Line::from(Span::styled(legend, theme::dim())));

    // " n  name " + the swatch run, or the legend, whichever is wider; plus the border.
    let row_w = 5 + name_w + 7 * SWATCH.chars().count() + 2;
    let w = u16::try_from(row_w.max(legend.chars().count()) + 2).unwrap_or(u16::MAX).min(area.width);
    let h = u16::try_from(lines.len()).unwrap_or(u16::MAX).saturating_add(2);
    popup(frame, centered(area, w, h), " theme ", lines);
}

/// The shared overlay frame: clear what is underneath, then draw a titled box.
fn popup(frame: &mut Frame, at: Rect, title: &'static str, lines: Vec<Line<'static>>) {
    let block = Block::bordered()
        .border_style(Style::default().fg(theme::orange()))
        .title_top(Line::from(title).style(theme::title()))
        .style(theme::base());
    frame.render_widget(Clear, at);
    frame.render_widget(Paragraph::new(lines).block(block), at);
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

/// `850ms`, `2.4s`, `12s` — TTFT spans all three. Interpolated out of buckets that go 1, 2.5, 5
/// per decade, so a second decimal would be precision the histogram doesn't have.
fn fmt_secs(s: f64) -> String {
    match s {
        s if s < 1.0 => format!("{:.0}ms", s * 1000.0),
        s if s < 10.0 => format!("{s:.1}s"),
        s => format!("{s:.0}s"),
    }
}

/// A request's age: `6s`, `40s`, `3m12s`. Whole seconds; at a glance only the magnitude matters.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn fmt_age(s: f64) -> String {
    let s = s.max(0.0).round() as u64;
    if s < 120 { format!("{s}s") } else { format!("{}m{:02}s", s / 60, s % 60) }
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
    use crate::client::Unloaded;
    use crate::unload::UnloadOutcome;

    fn text(spans: &[Span<'_>]) -> String {
        spans.iter().map(|s| s.content.as_ref()).collect()
    }

    fn hist(vals: &[Option<f64>]) -> VecDeque<Option<f64>> {
        vals.iter().copied().collect()
    }

    #[test]
    fn spark_is_right_aligned_and_padded_to_width() {
        let s = spark(&hist(&[Some(1.0), Some(2.0)]), 6, theme::green());
        let rendered = text(&s);
        assert_eq!(rendered.chars().count(), 6);
        assert!(rendered.starts_with("    "), "newest sample sits at the right edge");
    }

    #[test]
    fn spark_scales_to_the_window_maximum() {
        let s = spark(&hist(&[Some(0.0), Some(5.0), Some(10.0)]), 3, theme::green());
        assert_eq!(text(&s), "▁▅█");
    }

    #[test]
    fn gaps_render_distinctly_from_zero() {
        let s = spark(&hist(&[Some(0.0), None, Some(10.0)]), 3, theme::green());
        let rendered = text(&s);
        // A zero is a floor bar; a break in the series is not.
        assert_eq!(rendered.chars().next(), Some('▁'));
        assert_eq!(rendered.chars().nth(1), Some(GAP));
        assert_eq!(rendered.chars().nth(2), Some('█'));
    }

    #[test]
    fn spark_keeps_only_the_newest_samples_when_history_exceeds_width() {
        let vals: Vec<Option<f64>> = (0..50).map(|i| Some(f64::from(i))).collect();
        let s = spark(&hist(&vals), 4, theme::green());
        // Last four of 0..49 scaled against max 49 — all near the top of the ramp.
        assert_eq!(text(&s).chars().count(), 4);
        assert_eq!(text(&s), "████");
    }

    #[test]
    fn spark_of_an_all_zero_window_is_flat_not_full() {
        let s = spark(&hist(&[Some(0.0); 4]), 4, theme::green());
        assert_eq!(text(&s), "▁▁▁▁");
    }

    #[test]
    fn empty_history_renders_as_blank_of_the_right_width() {
        let s = spark(&hist(&[]), 5, theme::green());
        assert_eq!(text(&s), "     ");
        assert!(spark(&hist(&[Some(1.0)]), 0, theme::green()).is_empty());
    }

    #[test]
    fn bar_fills_proportionally_and_clamps() {
        assert_eq!(text(&bar(0.5, 10, theme::aqua())), "█████░░░░░");
        assert_eq!(text(&bar(0.0, 4, theme::aqua())), "░░░░");
        assert_eq!(text(&bar(1.0, 4, theme::aqua())), "████");
        // Out-of-range input must not panic or overflow the width.
        assert_eq!(text(&bar(9.0, 4, theme::aqua())), "████");
        assert_eq!(text(&bar(-1.0, 4, theme::aqua())), "░░░░");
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
    use crate::gpu::GpuSample;
    use crate::metrics::Sample;
    use crate::models::{ModelMeta, Props};
    use crate::scrape::{ModelScrape, ServerSnapshot};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use std::time::{Duration, Instant};

    fn loaded_sample(predicted: f64, secs: f64) -> Sample {
        Sample {
            prompt_tokens: 127_308.0,
            prompt_cached: Some(88_000.0),
            prompt_seconds: 154.697,
            n_tokens_max: 36_000.0,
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
        let mut app = App::new(&Config::fixture());
        let base = Instant::now();
        for tick in 0u32..4 {
            app.apply(ServerSnapshot {
                index: 0,
                health: Ok(()),
                total_models: 5,
                pending: Vec::new(),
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
                             "params":{{"speculative.types":"none,draft-mtp"}},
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
                    }),
                    memory: None,
                    loom: None,
                    error: None,
                    stalled: false,
                }],
            });
        }
        // Second dispatcher up with nothing resident.
        app.apply(ServerSnapshot { index: 1, health: Ok(()), total_models: 22, pending: Vec::new(), models: Vec::new() });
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
    fn shortcut_keys_merge_into_their_labels_and_are_drawn_bright() {
        let line = shortcut_bar(SHORTCUTS);
        let text: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(text, " quit · jk scroll · pause · refresh · unload · Theme · ? help ");
        let keys: Vec<&str> = line
            .spans
            .iter()
            .filter(|s| s.style == theme::key())
            .map(|s| s.content.as_ref())
            .collect();
        assert_eq!(keys, ["q", "jk", "p", "r", "u", "T", "?"]);
        // A letter inside the label, not the first one, is still the one picked out.
        let mid = shortcut_bar(&[("x", "next")]);
        let parts: Vec<&str> = mid.spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(parts, [" ", "ne", "x", "t", " "]);
    }

    #[test]
    fn model_header_shows_the_gpu_footprint_and_falls_back_to_the_weights() {
        let mut app = populated_app();
        let header = |app: &mut App| {
            let out = draw(app, 100, 20);
            out.lines().find(|l| l.contains("qwen3.6-35B")).unwrap().to_string()
        };
        // No reading: the inventory's weights size, unlabelled.
        let line = header(&mut app);
        assert!(line.contains(" 36.4 GiB · "), "{line}");
        assert!(!line.contains("gpu "), "{line}");

        app.servers[0].models[0].memory = Some(ModelMemory::Process(44_291_850_240));
        let line = header(&mut app);
        assert!(line.contains("gpu 41.2 GiB · "), "{line}");
        assert!(!line.contains("36.4 GiB"), "{line}");

        let pool = ModelMemory::Pool { bytes: 32_556_208_128, shared: true };
        app.servers[0].models[0].memory = Some(pool);
        assert!(header(&mut app).contains("shared pool 30.3 GiB · "));
    }

    #[test]
    fn renders_a_populated_dashboard() {
        let mut app = populated_app();
        let out = draw(&mut app, 78, 20);
        println!("\n{out}\n");
        assert!(out.contains("llama-dashboard"));
        assert!(out.contains("qwen3.6-35B-A3B-UD-Q8_K_XL"));
        // vulkan has reported no build, so rocm's goes on rocm's chip and not in the title.
        let chips = out.lines().nth(1).unwrap();
        assert!(chips.contains("rocm :11435 1/5 b10327"), "{chips}");
        assert!(!out.lines().next().unwrap().contains("b10327"), "not claimed for every dispatcher");
        assert!(out.contains("decode") && out.contains("prefill"));
        assert!(out.contains("(nothing loaded)"), "idle dispatcher is called out");
        assert!(out.contains("tok/dec"));
        // The drafter named from the slot's `speculative.types`, positions in the compact form.
        assert!(out.contains("  MTP       77.5%  pos 85 70  tok/dec"), "spec row:\n{out}");
        // Session prompt-cache reuse rides the prefill row: 88000 / (88000 + 127308).
        assert!(out.contains("reuse  41%"), "prompt reuse on the prefill row");
        // High-water context against the window, in the header.
        assert!(out.contains("peak 35K/256K ctx"), "context high-water in the header");
    }

    /// One vulkan model on dispatcher 1, three ticks apart, drafting `pos_shares` of each
    /// verification step per position. An empty `pos_shares` is a model that never drafts.
    fn one_model(slots: &str, pos_shares: &[f64]) -> App {
        let mut app = App::new(&Config::fixture());
        let base = Instant::now();
        for tick in 0u32..3 {
            let mut sample = loaded_sample(f64::from(tick) * 250.0, f64::from(tick) * 4.5);
            if pos_shares.is_empty() {
                // Present at zero, as on the live non-speculative humanizer-12b at b12858.
                (sample.draft_tokens, sample.draft_accepted, sample.drafts) = (0.0, 0.0, 0.0);
                sample.accepted_per_pos.clear();
            } else {
                sample.accepted_per_pos = pos_shares.iter().map(|s| sample.drafts * s).collect();
            }
            app.apply(ServerSnapshot {
                index: 1,
                health: Ok(()),
                total_models: 22,
                pending: Vec::new(),
                models: vec![ModelScrape {
                    id: "MiniCPM5-2B-Q8_0".to_string(),
                    at: base + Duration::from_secs(u64::from(tick) + 1),
                    meta: None,
                    sample: Some(sample),
                    slots: serde_json::from_str(slots).unwrap(),
                    props: None,
                    memory: None,
                    loom: None,
                    error: None,
                    stalled: false,
                }],
            });
        }
        app
    }

    /// MiniCPM5's DSpark slot at b12858, mid-generation on a request with no `max_tokens`.
    const DSPARK_UNLIMITED: &str = r#"[
        {"id":0,"n_ctx":131072,"speculative":true,"is_processing":true,
         "n_prompt_tokens":114,"n_prompt_tokens_processed":26,"n_prompt_tokens_cache":0,
         "params":{"speculative.types":"none,draft-dspark"},
         "next_token":[{"has_next_token":true,"n_remain":-1,"n_decoded":81}]},
        {"id":1,"n_ctx":131072,"speculative":true,"is_processing":false}]"#;

    const SEVEN_DEEP: [f64; 7] = [0.88, 0.78, 0.65, 0.52, 0.41, 0.30, 0.22];

    #[test]
    fn a_seven_deep_drafter_fits_eighty_columns_with_tok_dec_intact() {
        let mut app = one_model(DSPARK_UNLIMITED, &SEVEN_DEEP);
        let out = draw(&mut app, 80, 24);
        println!("\n{out}\n");
        let row = out.lines().find(|l| l.contains("DSpark")).expect("spec row labeled DSpark");
        assert!(row.contains("pos 88 78 65 52 41 30 22"), "every position: {row}");
        assert!(row.contains("tok/dec 2.60"), "tok/dec survives: {row}");
        assert!(!out.contains("MTP"), "not mislabeled");
    }

    #[test]
    fn a_narrow_pane_drops_deep_positions_before_tok_dec() {
        let mut app = one_model(DSPARK_UNLIMITED, &SEVEN_DEEP);
        let out = draw(&mut app, 52, 24);
        println!("\n{out}\n");
        let row = out.lines().find(|l| l.contains("DSpark")).expect("spec row");
        assert!(row.contains("pos 88 78"), "shallow positions kept: {row}");
        assert!(!row.contains(" 22 "), "deepest position dropped: {row}");
        assert!(row.contains('…'), "the cut is marked: {row}");
        assert!(row.contains("tok/dec 2.60"), "tok/dec survives: {row}");
    }

    #[test]
    fn an_unlimited_request_counts_tokens_instead_of_reading_full() {
        let mut app = one_model(DSPARK_UNLIMITED, &SEVEN_DEEP);
        let out = draw(&mut app, 80, 24);
        let slot = out.lines().find(|l| l.contains("slot 0")).expect("slot row");
        assert!(slot.contains("gen 81"), "decoded count: {slot}");
        assert!(!slot.contains("gen 100%"), "no false 100 %: {slot}");
    }

    #[test]
    fn each_generating_slot_shows_its_own_decode_rate() {
        // `one_model` doesn't move the slot counters, so drive two slots by hand: slot 0 at
        // 30 tok/s, slot 1 starved to 2.
        let mut app = App::new(&Config::fixture());
        let base = Instant::now();
        for tick in 0u32..3 {
            let slots = format!(
                r#"[{{"id":0,"n_ctx":4096,"speculative":false,"is_processing":true,
                     "n_prompt_tokens":100,"n_prompt_tokens_processed":100,
                     "next_token":[{{"n_remain":-1,"n_decoded":{}}}]}},
                    {{"id":1,"n_ctx":4096,"speculative":false,"is_processing":true,
                     "n_prompt_tokens":100,"n_prompt_tokens_processed":100,
                     "next_token":[{{"n_remain":-1,"n_decoded":{}}}]}}]"#,
                10 + tick * 30,
                10 + tick * 2
            );
            app.apply(ServerSnapshot {
                index: 1,
                health: Ok(()),
                total_models: 22,
                pending: Vec::new(),
                models: vec![ModelScrape {
                    id: "m".to_string(),
                    at: base + Duration::from_secs(u64::from(tick) + 1),
                    meta: None,
                    sample: None,
                    slots: serde_json::from_str(&slots).unwrap(),
                    props: None,
                    memory: None,
                    loom: None,
                    error: None,
                    stalled: false,
                }],
            });
        }
        let out = draw(&mut app, 80, 24);
        println!("\n{out}\n");
        let row = |id: &str| out.lines().find(|l| l.contains(&format!("slot {id} "))).unwrap().to_string();
        assert!(row("0").contains("gen 70   30.0 tok/s"), "{}", row("0"));
        assert!(row("1").contains("gen 14   2.0 tok/s"), "{}", row("1"));
    }

    #[test]
    fn a_model_without_a_drafter_has_no_spec_row() {
        // humanizer-12b at b12858: speculative false, types "none", spec counters at zero.
        let slots = r#"[{"id":0,"n_ctx":32768,"speculative":false,"is_processing":true,
            "n_prompt_tokens":120,"n_prompt_tokens_processed":98,
            "params":{"speculative.types":"none"},
            "next_token":[{"has_next_token":true,"n_remain":-1,"n_decoded":22}]}]"#;
        let mut app = one_model(slots, &[]);
        let out = draw(&mut app, 80, 24);
        println!("\n{out}\n");
        assert!(out.contains("decode") && out.contains("slots"));
        assert!(!out.contains("tok/dec") && !out.contains("MTP"), "no spec row:\n{out}");
    }

    #[test]
    fn a_speculating_model_that_has_not_served_yet_is_labeled_generically() {
        // Never-used slots carry no params, so the drafter can't be named yet.
        let slots = r#"[{"id":0,"n_ctx":32768,"speculative":true,"is_processing":false}]"#;
        let mut app = one_model(slots, &[]);
        let out = draw(&mut app, 80, 24);
        assert!(out.contains("│   spec         —  tok/dec"), "generic row:\n{out}");
    }

    #[test]
    fn renders_a_loom_model_with_its_own_rows() {
        use crate::loom::{LoomSample, Outcomes};
        let mut app = populated_app();
        let base = Instant::now();
        for tick in 0u32..3 {
            let t = f64::from(tick);
            app.apply(ServerSnapshot {
                index: 2,
                health: Ok(()),
                total_models: 1,
                pending: Vec::new(),
                models: vec![ModelScrape {
                    id: "thinkingmachines/Inkling-2-Mini".to_string(),
                    at: base + Duration::from_secs(u64::from(tick) + 1),
                    meta: Some(ModelMeta {
                        n_ctx: 32_768,
                        n_params: 0,
                        size: 0,
                        ftype: String::new(),
                    }),
                    sample: None,
                    slots: None,
                    props: None,
                    memory: None,
                    loom: Some(LoomSample {
                        incarnation: Some(1),
                        decode_tokens: t * 32.0,
                        prefill_tokens: 512.0,
                        model_ns: t * 1e9,
                        epochs: Some(t * 32.0),
                        // Present at zero, as on the live non-speculative card.
                        draft_proposed: Some(0.0),
                        draft_accepted: Some(0.0),
                        first_output_count: t,
                        first_output_buckets: vec![(0.1, 0.0), (0.5, t), (f64::INFINITY, t)],
                        active: 1.0,
                        queued: 2.0,
                        oldest_active_age: 6.36,
                        oldest_queued_age: 40.4,
                        admission_open: Some(0.0),
                        // The cancel predates the dashboard; the failure happens while it watches.
                        outcomes: Outcomes { cancelled: 1.0, failed: t.min(1.0), rejected: 0.0 },
                        decode_rows: 1.0,
                        session_capacity: 4.0,
                        pool_resident: 22_080.0,
                        pool_capacity: 32_768.0,
                        ..LoomSample::default()
                    }),
                    error: None,
                    stalled: false,
                }],
            });
        }
        let out = draw(&mut app, 96, 40);
        println!("\n{out}\n");
        assert!(out.contains("loom · thinkingmachines/Inkling-2-Mini"));
        assert!(out.contains("32K ctx"), "context window from /v1/models");
        assert!(out.contains("32.0 tok/s"), "decode from the live counters");
        assert!(out.contains("busy 100%"));
        // Two first outputs inside the window, both in the 0.1–0.5 s bucket.
        assert!(out.contains("ttft p50 300ms p95 480ms"), "ttft quantiles:\n{out}");
        assert!(out.contains("   failed 1"), "a failure since the dashboard started");
        assert!(!out.contains("cancelled"), "a cancel from before it started is not news");
        assert!(out.contains("Inkling-2-Mini  draining"), "admission closed, in the header");
        assert!(out.contains(
            "rows ▓░░░ 1/4  decode 1 · prefill 0 · oldest 6s   queue 2 (40s)   kv 21K/32K"
        ));
        // Series present but never moved: no drafter, so no draft column — and none of the
        // llama-only rows.
        assert!(!out.contains("draft"));
        let loom_pane = out.split("Inkling").nth(1).unwrap();
        assert!(!loom_pane.contains("MTP") && !loom_pane.contains("slots"));
    }

    #[test]
    fn an_older_build_shows_the_window_without_a_reuse_column() {
        // No `prompt_tokens_cached_total` before b10548. The column disappears rather than
        // reading 0 %, and the sparkline reclaims its width.
        let mut app = populated_app();
        let with_reuse = draw(&mut app, 96, 30);
        for model in &mut app.servers[0].models {
            if let Some(cur) = model.cur.as_mut() {
                cur.prompt_cached = None;
                cur.n_tokens_max = 0.0;
            }
        }
        let without = draw(&mut app, 96, 30);
        assert!(with_reuse.contains("reuse") && !without.contains("reuse"));
        // And an unserved model has no high-water yet, so the header falls back to the window.
        assert!(without.contains("256K ctx") && !without.contains("peak"));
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
        let mut app = App::new(&Config::fixture());
        // Never answered.
        let out = draw(&mut app, 78, 14);
        assert!(out.contains("connecting"));

        app.apply(ServerSnapshot {
            index: 0,
            health: Err("error sending request for url (http://127.0.0.1:11435/health):                          tcp connect error: Connection refused (os error 111)"
                .to_string()),
            total_models: 0,
            pending: Vec::new(),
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
        for overlay in [
            Overlay::Help,
            // A cursor past the end of the list: the clamp is what stops this indexing into thin
            // air on a terminal too short to show the row it names.
            Overlay::Picker { cursor: 99 },
        ] {
            app.overlay = overlay;
            for (w, h) in [(1, 1), (10, 5), (78, 20), (300, 80)] {
                let _ = draw(&mut app, w, h);
            }
        }
    }

    #[test]
    fn help_overlay_lists_the_keys_and_scopes_the_write_path() {
        let mut app = populated_app();
        app.overlay = Overlay::Help;
        let out = draw(&mut app, 78, 20);
        println!("\n{out}\n");
        assert!(out.contains("keys"));
        assert!(out.contains("pause polling"));
        // The promise narrowed rather than disappeared: `u` is the one write, and polling still
        // cannot load a model. All three halves have to stay on screen.
        assert!(out.contains("unload"), "the one write path is named");
        assert!(out.contains("autoload=false"), "the read path's guard is still stated");
        assert!(out.contains("never load"), "polling still cannot load a model");
    }

    /// `populated_app` leaves the second dispatcher empty; the picker needs two rows to have a
    /// cursor worth moving.
    fn two_loaded() -> App {
        let mut app = populated_app();
        app.apply(ServerSnapshot {
            index: 1,
            health: Ok(()),
            total_models: 22,
            pending: Vec::new(),
            models: vec![ModelScrape {
                id: "LFM2.5-2.6B-Q8_0".to_string(),
                at: Instant::now(),
                meta: None,
                sample: None,
                slots: Some(Vec::new()),
                props: None,
                memory: None,
                loom: None,
                error: None,
                stalled: false,
            }],
        });
        app
    }

    #[test]
    fn models_on_their_way_in_or_out_get_one_line_each() {
        use crate::scrape::PendingModel;
        let mut app = populated_app();
        let pending = |id: &str, phase, n_ctx| PendingModel { id: id.into(), phase, n_ctx };
        // rocm mid role switch (`--models-max 1`): the old model gone, the next one loading.
        let mut snap = ServerSnapshot {
            index: 0,
            health: Ok(()),
            total_models: 5,
            pending: vec![pending("qwen3.8-27B-UD-Q8_K_XL", Phase::Loading, Some(262_144))],
            models: Vec::new(),
        };
        let first = draw(&mut app, 96, 40);
        app.apply(snap);
        // vulkan: nothing loaded, but a failure and a sleeper that the count alone would hide.
        snap = ServerSnapshot {
            index: 1,
            health: Ok(()),
            total_models: 22,
            pending: vec![
                pending("humanizer-12b-Q8_0", Phase::Failed { exit_code: Some(1) }, Some(262_144)),
                pending("MiniCPM5-2B-Q8_0", Phase::Sleeping, Some(131_072)),
                pending("fresh-pull", Phase::Downloading, None),
            ],
            models: Vec::new(),
        };
        app.apply(snap);
        let out = draw(&mut app, 96, 40);
        println!("\n{out}\n");
        assert!(first.contains("(nothing loaded)"));
        let line = |id: &str| out.lines().find(|l| l.contains(id)).unwrap_or_else(|| panic!("{id}:\n{out}"));
        assert!(line("qwen3.8-27B").contains("rocm · qwen3.8-27B-UD-Q8_K_XL  loading 0s"));
        assert!(line("qwen3.8-27B").trim_end_matches('│').trim_end().ends_with("256K ctx"));
        assert!(line("humanizer").contains("humanizer-12b-Q8_0  failed (exit 1)"));
        assert!(line("MiniCPM5").contains("MiniCPM5-2B-Q8_0  sleeping"));
        assert!(line("fresh-pull").contains("fresh-pull  downloading 0s"));
        assert!(!line("fresh-pull").contains("ctx"), "no window known, none shown");
        // A dispatcher with only pending models is not "nothing loaded".
        assert!(!out.contains("(nothing loaded)"), "{out}");
    }

    #[test]
    fn an_unreachable_dispatcher_keeps_its_panes_dimmed_under_the_outage() {
        let mut app = populated_app();
        app.apply(ServerSnapshot {
            index: 0,
            health: Err("operation timed out".to_string()),
            total_models: 0,
            pending: Vec::new(),
            models: Vec::new(),
        });
        let mut terminal = Terminal::new(TestBackend::new(96, 30)).unwrap();
        terminal.draw(|frame| render(frame, &mut app)).unwrap();
        let out = draw(&mut app, 96, 30);
        println!("\n{out}\n");
        assert!(out.contains("rocm · unreachable · 0s"), "{out}");
        assert!(out.contains("operation timed out"));
        // The pane and its readings are still there, as the last thing it reported.
        assert!(out.contains("qwen3.6-35B-A3B-UD-Q8_K_XL"));
        assert!(out.contains("decode") && out.contains("tok/dec"));
        // A per-slot rate is a live figure, and nothing here is live.
        let slot = out.lines().find(|l| l.contains("slot 0")).unwrap();
        assert!(!slot.contains("tok/s"), "{slot}");
        // All of it dimmed: find the model id's cell and check its color.
        let buf = terminal.backend().buffer();
        let (x, y) = (0..buf.area.height)
            .find_map(|y| {
                let row: String = (0..buf.area.width).map(|x| buf[(x, y)].symbol().to_string()).collect();
                row.find("qwen3.6").map(|i| (row[..i].chars().count() as u16, y))
            })
            .unwrap();
        assert_eq!(buf[(x, y)].style().fg, theme::dim().fg);
    }

    #[test]
    fn the_picker_lists_every_loaded_model_with_a_busy_marker() {
        let mut app = two_loaded();
        app.overlay = Overlay::Picker { cursor: 0 };
        let out = draw(&mut app, 84, 20);
        println!("\n{out}\n");
        assert!(out.contains("unload"));
        // Both dispatchers are represented, named, and numbered for the digit shortcuts.
        assert!(out.contains("1  rocm"));
        assert!(out.contains("2  vulkan"));
        assert!(out.contains("LFM2.5-2.6B-Q8_0"));
        // The fixture's first model has one slot mid-request and the second has none. With no
        // confirm step behind Enter, this marker is the only warning there is.
        assert!(out.contains("busy 1"));
        assert!(out.contains("idle"));
        assert!(out.contains("Esc cancel"));
    }

    /// `card1` as read on 2026-11-30, with the busy share swapped in.
    fn gpu_sample(busy: u8) -> GpuSample {
        GpuSample {
            card: "card1".into(),
            busy: Some(busy),
            sclk_mhz: Some(2900),
            power_w: Some(64.2),
            temp_c: Some(41.0),
            gtt: Some((38_652_542_976, 133_143_986_176)),
            vram: Some((460_558_336, 536_870_912)),
        }
    }

    #[test]
    fn the_gpu_strip_sits_under_the_chips_once_a_read_lands() {
        let mut app = populated_app();
        let before = draw(&mut app, 120, 20);
        assert!(!before.contains("gpu "), "no strip before the first read:\n{before}");

        app.apply_gpu(gpu_sample(87), Instant::now());
        let out = draw(&mut app, 120, 20);
        println!("\n{out}\n");
        let line = out.lines().nth(2).unwrap();
        assert!(
            line.contains("gpu 87% · 2900 MHz · 64 W · 41°C · GTT 36.0/124 GiB · VRAM 439/512 MiB"),
            "{line}"
        );
        assert!(!out.contains("nothing serving"));
        // The rule moves down a row rather than the strip overwriting it.
        assert!(out.lines().nth(3).is_some_and(|l| l.contains('─')), "{out}");
    }

    #[test]
    fn a_narrow_strip_keeps_busy_gtt_and_the_alarm() {
        let mut app = App::new(&Config::fixture());
        let t0 = Instant::now();
        for s in 0..=10 {
            // Every dispatcher answers each second with nothing resident.
            for i in 0..app.servers.len() {
                app.apply(ServerSnapshot {
                    index: i,
                    health: Ok(()),
                    total_models: 1,
                    pending: Vec::new(),
                    models: Vec::new(),
                });
            }
            app.apply_gpu(gpu_sample(100), t0 + Duration::from_secs(s));
        }
        let out = draw(&mut app, 64, 12);
        println!("\n{out}\n");
        let line = out.lines().nth(2).unwrap();
        assert!(line.contains("gpu 100%"), "{line}");
        assert!(line.contains("GTT 36.0/124 GiB"), "{line}");
        assert!(line.contains("GPU busy, nothing serving 10s"), "{line}");
        // VRAM goes first, then temperature, power and the clock.
        assert!(!line.contains("VRAM") && !line.contains("°C"), "{line}");
    }

    #[test]
    fn the_notice_rides_the_chips_row_without_costing_a_body_row() {
        let mut app = populated_app();
        // Wide enough that the message is not elided; the elide path has its own test below.
        let before = draw(&mut app, 140, 20).lines().filter(|l| !l.trim().is_empty()).count();

        app.apply_unload(&UnloadOutcome {
            server: 0,
            id: "qwen3.6-35B-A3B-UD-Q8_K_XL".to_string(),
            result: Ok(Unloaded::Done),
        });
        let out = draw(&mut app, 140, 20);
        println!("\n{out}\n");
        assert!(out.contains("unloaded qwen3.6"));
        // Same principle as the stalled header mark: a transient message must not reflow the
        // traces underneath it.
        assert_eq!(out.lines().filter(|l| !l.trim().is_empty()).count(), before);
    }

    #[test]
    fn a_long_unload_error_is_elided_not_wrapped() {
        let mut app = populated_app();
        app.apply_unload(&UnloadOutcome {
            server: 0,
            id: "m".to_string(),
            result: Err("x".repeat(300)),
        });
        let out = draw(&mut app, 78, 20);
        println!("\n{out}\n");
        // The chips region is a fixed two rows; an unelided error would push the rule off it.
        assert!(out.lines().nth(2).is_some_and(|l| l.contains('─')), "{out}");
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
