//! Dashboard state and the derivations feeding the UI. No terminal IO lives here, so every
//! transition below is unit-testable in isolation.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use crate::config::{Backend, Config, ServerConfig};
use crate::gpu::GpuSample;
use crate::client::Unloaded;
use crate::loom::{self, LoomSample, Outcomes, Ttft, bucket_delta};
use crate::metrics::{Rates, Sample, rates, tokens_per_decode};
use crate::models::{ModelMeta, Phase, Props, Slot};
use crate::scrape::{ModelMemory, ServerSnapshot};
use crate::theme::ThemeId;
use crate::trace::{Grid, Trace};
use crate::unload::{PendingUnload, UnloadOutcome};

pub struct App {
    pub servers: Vec<ServerState>,
    pub should_quit: bool,
    pub paused: bool,
    pub overlay: Overlay,
    /// The palette `ui::render` activates each frame. The theme picker writes it as the cursor
    /// moves, so the whole dashboard is the preview.
    pub theme: ThemeId,
    /// What the config file holds, so keeping the theme it already has writes nothing.
    config_theme: ThemeId,
    /// A kept theme waiting for `main` to write it into the config file. Same indirection as
    /// [`Self::outbox`]: `event` stays free of IO, so `cargo test` never rewrites a real config.
    pub theme_save: Option<ThemeId>,
    /// The one transient message slot. `None` most of the time.
    pub notice: Option<Notice>,
    /// Chosen unloads waiting for `main` to hand them to the [`crate::unload::Unloader`].
    ///
    /// The indirection is not ceremony: it is what keeps `event` free of IO. Its test fixture is
    /// `Config::fixture()`, which points at the real loopback dispatchers, so a key handler that
    /// dialled directly would make `cargo test` fire live unloads at whatever is listening.
    pub outbox: Vec<PendingUnload>,
    pub scroll: u16,
    /// Rendered body height, published by the UI each frame so scrolling can be clamped.
    pub content_height: u16,
    pub viewport_height: u16,
    /// The GPU strip. `None` until a sample with anything readable in it lands, and for good when
    /// there is no card to read.
    pub gpu: Option<GpuState>,
    /// Shared by every trace, so one column is the same instant in every pane.
    grid: Grid,
}

/// The latest GPU read and the alarm built on top of it.
pub struct GpuState {
    pub sample: GpuSample,
    /// When the current run of "pegged while nothing is serving" reads began.
    pegged_since: Option<Instant>,
    /// How long that run has lasted, once it has lasted [`PEG_HOLD`]. This is the alarm.
    pub pegged_for: Option<Duration>,
}

/// Busy share at or above which an idle GPU counts as pegged. The ROCm bug reads a flat 100 %; a
/// genuinely idle GPU sits at 1–2 %.
pub const PEG_BUSY: u8 = 90;
/// How long the GPU has to stay pegged with nothing serving before it is flagged. The bug is a
/// persistent state, minutes long, so a generous hold costs nothing — and it outlasts the blind
/// spots: a request that starts between two scrapes, or a prefill batch holding a dispatcher's
/// endpoints for up to 8 s on an older build.
pub const PEG_HOLD: Duration = Duration::from_secs(10);
/// GPU reads a dispatcher may go without a completed poll and still count as seen. Past this its
/// poll is overdue, which means it is blocked serving something: not quiet.
const STALE_READS: u32 = 3;

pub struct ServerState {
    pub name: String,
    pub host_label: String,
    /// Decides how a scrape is folded in, and whether its models may be unloaded at all.
    pub kind: Backend,
    pub health: Health,
    /// When the current run of failed polls began; `None` while the dispatcher answers.
    pub down_since: Option<Instant>,
    /// Every real id in the inventory, loaded or not — the `1/5` in the status chip.
    pub total_models: usize,
    /// Models loading, sleeping, downloading or failed on the last poll that answered.
    pub pending: Vec<PendingState>,
    /// The panes. Kept through a failed poll — see [`ModelState::mark_unreachable`].
    pub models: Vec<ModelState>,
    /// The last build any of this dispatcher's models reported in `/props`. Kept after they
    /// unload: the binary doesn't change under a running router.
    pub build: Option<String>,
    /// GPU reads since this dispatcher's last completed poll; see [`STALE_READS`].
    reads_unseen: u32,
}

/// A model in a transitional state, and since when it has been in it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingState {
    pub id: String,
    pub phase: Phase,
    pub n_ctx: Option<u64>,
    /// First poll that saw it in this phase. A dashboard started mid-load counts from there.
    pub since: Instant,
}

/// What, if anything, is drawn over the body. Only ever one at a time; nothing nests.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Overlay {
    #[default]
    None,
    Help,
    /// `cursor` indexes [`App::unload_targets`], which is rebuilt from live state on every read —
    /// so it is clamped on use, never trusted. A model can go away under the cursor at any tick.
    ///
    /// There is no confirm step behind this: picking a named row out of a modal list is intent
    /// enough, and a second dialog only trains the reflex that dismisses it. The row carries the
    /// busy-slot count so the cost of the choice is on screen at the moment it is made.
    Picker { cursor: usize },
    /// `T`. `cursor` indexes [`crate::theme::THEMES`] and is applied as it moves; `original` is
    /// what `Esc` goes back to.
    Theme { cursor: usize, original: ThemeId },
}

/// A one-line transient message in the chips row. Deliberately not a body row: an unload notice
/// must not reflow the traces underneath it, for the same reason a stalled scrape is a header mark
/// rather than a line of its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Notice {
    pub text: String,
    pub kind: NoticeKind,
    at: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoticeKind {
    /// A POST is in flight. Holds until the outcome lands, with a ceiling so a lost thread cannot
    /// pin it on screen forever.
    Pending,
    Done,
    Failed,
}

impl NoticeKind {
    const fn ttl(self) -> Duration {
        match self {
            NoticeKind::Pending => Duration::from_secs(300),
            NoticeKind::Done => Duration::from_secs(6),
            // An error is the one thing worth reading twice; it outlives a glance away.
            NoticeKind::Failed => Duration::from_secs(30),
        }
    }
}

impl Notice {
    fn now(text: impl Into<String>, kind: NoticeKind) -> Self {
        Notice { text: text.into(), kind, at: Instant::now() }
    }
}

/// One row of the unload picker: a loaded model, and where it lives.
pub struct UnloadTarget<'a> {
    /// Position in [`App::servers`], which is also the index the scrapers and the unloader key on.
    pub server: usize,
    pub server_name: &'a str,
    pub model: &'a ModelState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Health {
    /// No answer yet; the first tick hasn't landed.
    Unknown,
    Up,
    Down(String),
}

pub struct ModelState {
    pub id: String,
    pub meta: Option<ModelMeta>,
    pub props: Option<Props>,
    /// GPU footprint from the last poll; `None` when it couldn't be read (a remote dispatcher, a
    /// child not found, a loom `/v1/status` that failed).
    pub memory: Option<ModelMemory>,
    pub slots: Vec<Slot>,
    pub error: Option<String>,
    /// A per-model endpoint timed out on the last tick — the dispatcher is loading something.
    /// Rendered as a header decoration; the readings simply hold until it answers again.
    pub stalled: bool,
    prev: Option<Sample>,
    /// First sample of the current run, for ratios whose counters update on different schedules.
    /// Re-anchored on a counter reset.
    baseline: Option<Sample>,
    pub cur: Option<Sample>,
    /// Tokens per `llama_decode()` call, measured from [`Self::baseline`] rather than tick to
    /// tick — see [`crate::metrics::tokens_per_decode`].
    pub tokens_per_decode: Option<f64>,
    /// Rates over the most recent interval. Fields are `None` where nothing moved.
    pub rates: Rates,
    /// The same fields, but each holding its last observed value — so a model between requests
    /// still shows what it was doing. Rendered de-emphasised, and cleared on a counter reset
    /// because the readings belong to the previous run.
    pub held: Rates,
    /// The sparkline series, bucketed on wall-clock rather than on ticks — see [`crate::trace`].
    trace: Trace,
    /// Throughput measured from `/slots` between scrapes. Unlike the `/metrics` counters this
    /// moves *during* a request, so it is what drives the traces.
    pub live_decode_tps: Option<f64>,
    pub live_prefill_tps: Option<f64>,
    /// Previous scrape's per-slot counters, restricted to slots that were processing at the time.
    prev_slots: BTreeMap<u32, SlotCounters>,
    prev_slots_at: Option<Instant>,
    /// Seconds of reads that saw the prefill counter standing still, waiting for the batch in
    /// flight to land. The batch is rated over this plus the current interval, so it is credited
    /// to the span it was actually computed over instead of to the read that happened to see it.
    prefill_pending_secs: f64,
    /// Each processing slot's own decode rate, keyed by slot id. The aggregate hides a slot being
    /// starved by the one beside it; this is the per-slot reading that shows it.
    slot_decode: BTreeMap<u32, SlotDecode>,
    /// True while any slot is mid-request, which is when the live rates mean anything.
    pub processing: bool,
    /// The loom-serve readings, present only on a loom model. The fields above that loom can
    /// supply — the live rates, `held`, `rates.accept_rate`, `processing`, the trace — are filled
    /// from it, so the decode and prefill rows render the same for both servers.
    pub loom: Option<LoomState>,
}

/// What a loom-serve model carries beyond the shared fields.
#[derive(Debug, Default)]
pub struct LoomState {
    /// The previous read and when it landed, for deltas. Survives a read that never came back.
    prev: Option<(LoomSample, Instant)>,
    pub cur: LoomSample,
    /// Seconds of reads that landed inside one epoch. The epoch that ends the wait is spread over
    /// this plus its own interval in the trace, the same treatment llama prefill batches get.
    pending_secs: f64,
    /// `(when, model_duration ns)` for the reads inside [`BUSY_WINDOW`], oldest first.
    busy_window: VecDeque<(Instant, f64)>,
    /// Share of wall-clock the model spent executing over [`BUSY_WINDOW`].
    pub busy: Option<f64>,
    /// `(when, first_output_seconds buckets)` for the reads inside [`TTFT_WINDOW`], oldest first.
    ttft_window: VecDeque<(Instant, Vec<(f64, f64)>)>,
    /// Server-side time to first output, p50/p95 over the first outputs in [`TTFT_WINDOW`]. Holds
    /// the last window that had any; seeded from the incarnation's whole histogram on the first
    /// read, so a dashboard started on a quiet model still has something to show.
    pub ttft: Option<Ttft>,
    /// Whether [`Self::ttft`] covers first outputs inside the window right now, or is held.
    pub ttft_live: bool,
    /// Request outcomes at the first read of this incarnation, the zero the counts run from.
    outcome_base: Option<Outcomes>,
    /// Rejected / cancelled / failed requests since [`Self::outcome_base`].
    pub outcomes: Outcomes,
}

/// How far back the loom TTFT quantiles look. There is one observation per request, so at an
/// interactive pace a minute holds one or two; five gives p95 something to be a tail of while
/// still forgetting a cold start within a coffee break.
const TTFT_WINDOW: Duration = Duration::from_secs(300);

/// How far back the loom busy share looks. `model_duration` lands a whole epoch at a time (a
/// 512-token prefill chunk is ~0.4 s), so over one second the share swings 77 % → 121 % on a model
/// that is flat out the whole time. Over five — loom's own dashboard's window — the error is one
/// epoch in twelve.
const BUSY_WINDOW: Duration = Duration::from_secs(5);

/// The two `/slots` counters that advance in real time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotCounters {
    decoded: i64,
    prefilled: u64,
}

/// One slot's decode rate, under the aggregate's rules: measured only between two reads that both
/// saw the slot processing, and held — not zeroed — across reads where its counter stood still.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct SlotDecode {
    /// `None` until the slot has been seen generating: before that it is prefilling, or still
    /// reporting the previous request's `n_decoded`.
    tps: Option<f64>,
    /// Seconds of reads where a generating slot's counter didn't move, folded into the interval
    /// that sees it move again. A slot starved by a neighbor's prefill batch then reads the rate
    /// it actually got — one token over the whole batch — rather than holding its old one.
    pending_secs: f64,
}

impl SlotDecode {
    fn advance(&mut self, decoded: f64, dt: f64) {
        if decoded > 0.0 {
            self.tps = Some(decoded / (self.pending_secs + dt));
            self.pending_secs = 0.0;
        } else if self.tps.is_some() {
            self.pending_secs += dt;
        }
    }
}

impl App {
    pub fn new(cfg: &Config) -> Self {
        App {
            servers: cfg.servers.iter().map(ServerState::new).collect(),
            should_quit: false,
            paused: false,
            overlay: Overlay::None,
            theme: cfg.theme,
            config_theme: cfg.theme,
            theme_save: None,
            notice: None,
            outbox: Vec::new(),
            scroll: 0,
            content_height: 0,
            viewport_height: 0,
            gpu: None,
            grid: Grid::new(
                Instant::now(),
                Duration::from_millis(cfg.bucket_ms),
                cfg.history,
            ),
        }
    }

    /// Merge a completed poll into state, preserving per-model history across ticks.
    pub fn apply(&mut self, snap: ServerSnapshot) {
        let grid = self.grid;
        let now = Instant::now();
        let Some(server) = self.servers.get_mut(snap.index) else {
            return;
        };
        server.reads_unseen = 0;
        match snap.health {
            Ok(()) => {
                server.health = Health::Up;
                server.down_since = None;
            }
            Err(e) => {
                // A failed poll carries no inventory, which is not the same as an empty one. One
                // timed-out `/health` used to rebuild the model list from nothing and throw away
                // every trace and held reading with it. Keep the panes, dimmed, until a poll that
                // answers reconciles them: an unload is in its inventory, and a restart trips the
                // counter-reset guard on its first read.
                if !matches!(server.health, Health::Down(_)) {
                    server.down_since = Some(now);
                }
                server.health = Health::Down(e);
                for m in &mut server.models {
                    m.mark_unreachable();
                }
                return;
            }
        }
        server.total_models = snap.total_models;
        server.pending = snap
            .pending
            .into_iter()
            .map(|p| {
                let since = server
                    .pending
                    .iter()
                    .find(|o| o.id == p.id && o.phase == p.phase)
                    .map_or(now, |o| o.since);
                PendingState { id: p.id, phase: p.phase, n_ctx: p.n_ctx, since }
            })
            .collect();

        let mut carried: Vec<ModelState> = Vec::new();
        for scrape in snap.models {
            // Reuse the existing state only when it describes the same child process; a changed
            // `created` means a reload, and the old history belongs to a different run.
            // Identity is the id alone. `created` looks like a load generation but is the
            // response wall-clock on this build, so keying on it would discard the history every
            // single tick; a genuine reload is caught by the counter-reset guard instead.
            let existing = server.models.iter().position(|m| m.id == scrape.id);
            let mut state = match existing {
                Some(i) => server.models.remove(i),
                None => ModelState::new(&scrape.id, grid),
            };
            state.meta = scrape.meta;
            state.props = scrape.props;
            state.memory = scrape.memory;
            state.error = scrape.error;
            state.stalled = scrape.stalled;
            if server.kind == Backend::Loom {
                state.push_loom(scrape.loom, scrape.at);
                carried.push(state);
                continue;
            }
            let reset = scrape
                .sample
                .as_ref()
                .zip(state.prev.as_ref())
                .is_some_and(|(cur, prev)| cur.is_reset_from(prev));
            state.push_slots(scrape.slots, scrape.at, reset);
            if let Some(sample) = scrape.sample {
                state.push_sample(sample);
            }
            carried.push(state);
        }
        server.models = carried;
        if let Some(build) = server
            .models
            .iter()
            .filter_map(|m| m.props.as_ref())
            .map(|p| p.build_info.as_str())
            .find(|b| !b.is_empty())
        {
            server.build = Some(build.to_string());
        }
    }

    /// The build for the title: only when every llama-server dispatcher has reported one and they
    /// all agree. The dispatchers run separate toolboxes that drift apart on an upgrade, and one
    /// that hasn't reported can't be vouched for. Loom has no build to report, so it is left out.
    pub fn common_build(&self) -> Option<&str> {
        let mut builds =
            self.servers.iter().filter(|s| s.kind == Backend::Llama).map(|s| s.build.as_deref());
        let first = builds.next()??;
        builds.all(|b| b == Some(first)).then_some(first)
    }

    /// The build for one dispatcher's chip, when the title can't speak for it. The release tag
    /// alone (`b12858`) unless another dispatcher runs the same tag from a different commit.
    pub fn chip_build<'a>(&'a self, server: &'a ServerState) -> Option<&'a str> {
        if self.common_build().is_some() {
            return None;
        }
        let tag = |b: &'_ str| -> usize { b.find('-').unwrap_or(b.len()) };
        let full = server.build.as_deref()?;
        let short = &full[..tag(full)];
        let ambiguous = self
            .servers
            .iter()
            .filter_map(|s| s.build.as_deref())
            .any(|b| b != full && &b[..tag(b)] == short);
        Some(if ambiguous { full } else { short })
    }

    pub fn max_scroll(&self) -> u16 {
        self.content_height.saturating_sub(self.viewport_height)
    }

    pub fn scroll_by(&mut self, delta: i32) {
        let next = i32::from(self.scroll) + delta;
        self.scroll = next.clamp(0, i32::from(self.max_scroll())) as u16;
    }

    pub fn scroll_to_top(&mut self) {
        self.scroll = 0;
    }

    pub fn scroll_to_bottom(&mut self) {
        self.scroll = self.max_scroll();
    }

    /// Re-clamp after a resize or after models unload and the content shrinks.
    pub fn clamp_scroll(&mut self) {
        self.scroll = self.scroll.min(self.max_scroll());
    }

    // ------------------------------------------------------------------------------------------
    // Unload
    // ------------------------------------------------------------------------------------------

    /// The loaded set of every llama-server dispatcher, flattened in body order.
    ///
    /// Rebuilt on demand rather than cached when the picker opens: the overlay stays up across
    /// ticks, and a cached list would go on offering ids that have since gone away.
    ///
    /// Loom models are never offered. Loom has no unload that only frees: deactivating weights
    /// needs elastic pool backing (the cards recommend fixed, which refuses), and `unregister`
    /// removes the deployment until something re-registers it — a different, irreversible act.
    ///
    /// Nor are the panes kept on an unreachable dispatcher: they are what it last reported, not
    /// what it has loaded now.
    pub fn unload_targets(&self) -> Vec<UnloadTarget<'_>> {
        self.servers
            .iter()
            .enumerate()
            .filter(|(_, s)| s.kind == Backend::Llama && s.health == Health::Up)
            .flat_map(|(server, s)| {
                s.models.iter().map(move |model| UnloadTarget {
                    server,
                    server_name: &s.name,
                    model,
                })
            })
            .collect()
    }

    /// `u`. An empty modal is worse than no modal, so with nothing loaded this says so instead.
    pub fn open_picker(&mut self) {
        if self.unload_targets().is_empty() {
            let shown = |kind: Backend, up: bool| {
                self.servers
                    .iter()
                    .any(|s| s.kind == kind && (s.health == Health::Up) == up && !s.models.is_empty())
            };
            let text = if shown(Backend::Llama, false) {
                "nothing unloadable is loaded — the dispatcher is unreachable"
            } else if shown(Backend::Loom, true) {
                "nothing unloadable is loaded — loom models are read-only here"
            } else {
                "nothing is loaded"
            };
            self.notice = Some(Notice::now(text, NoticeKind::Done));
        } else {
            self.overlay = Overlay::Picker { cursor: 0 };
        }
    }

    /// `T`. Opens on the theme in use, which is also what cancelling restores.
    pub fn open_theme_picker(&mut self) {
        self.overlay = Overlay::Theme { cursor: self.theme.index(), original: self.theme };
    }

    /// Cursor moved: the row under it becomes the live theme. Out-of-range is ignored.
    pub fn preview_theme(&mut self, cursor: usize, original: ThemeId) {
        if let Some(id) = ThemeId::nth(cursor) {
            self.theme = id;
            self.overlay = Overlay::Theme { cursor, original };
        }
    }

    /// Chosen. A theme other than the config's is queued for `main` to save; previewing never
    /// writes, only keeping does.
    pub fn keep_theme(&mut self, id: ThemeId) {
        self.theme = id;
        if id != self.config_theme {
            self.theme_save = Some(id);
        }
    }

    /// Fold in the outcome of writing `id` to the config file.
    pub fn apply_theme_save(&mut self, id: ThemeId, result: anyhow::Result<()>) {
        // Short on purpose: these share the chips row with every dispatcher.
        let notice = match result {
            // The line written, not the file: the file is the one you started with.
            Ok(()) => {
                self.config_theme = id;
                Notice::now(format!("saved theme = \"{}\"", id.name()), NoticeKind::Done)
            }
            // The theme still applies for this session; only making it stick failed.
            Err(e) => Notice::now(format!("theme not saved: {e:#}"), NoticeKind::Failed),
        };
        self.notice = Some(notice);
    }

    /// First run wrote a commented config; say where, since the defaults are now in use.
    pub fn note_config_created(&mut self, path: &std::path::Path) {
        let text = format!("wrote {} — add your servers there", tilde(path));
        self.notice = Some(Notice::now(text, NoticeKind::Done));
    }

    /// Chosen. Issuing the POST is `main`'s job — see [`Self::outbox`].
    pub fn queue_unload(&mut self, server: usize, id: String) {
        self.notice = Some(Notice::now(format!("unloading {id}…"), NoticeKind::Pending));
        self.outbox.push(PendingUnload { server, id });
    }

    /// Fold one finished request into the notice slot.
    pub fn apply_unload(&mut self, done: &UnloadOutcome) {
        let name = self.servers.get(done.server).map_or("", |s| s.name.as_str());
        let id = &done.id;
        let (text, kind) = match &done.result {
            Ok(Unloaded::Done) => (format!("{name} · unloaded {id}"), NoticeKind::Done),
            // Racing another client to the same unload leaves the user where they wanted to be.
            Ok(Unloaded::NotLoaded) => {
                (format!("{name} · {id} was already unloaded"), NoticeKind::Done)
            }
            // The router serialises the unload behind the request in flight, so a silent deadline
            // is "still going". Reporting it as a failure would be a lie the next tick corrects.
            Ok(Unloaded::TimedOut) => (
                format!("{name} · {id}: no answer yet — the unload is still running"),
                NoticeKind::Pending,
            ),
            Err(e) => (format!("{name} · unloading {id} failed: {e}"), NoticeKind::Failed),
        };
        self.notice = Some(Notice::now(text, kind));
    }

    /// Drop the notice once it has had its time on screen. Never cleared by a keypress — a message
    /// must not vanish while it is being read.
    pub fn expire_notice(&mut self) {
        if let Some(n) = &self.notice
            && n.at.elapsed() >= n.kind.ttl()
        {
            self.notice = None;
        }
    }

    /// Fold in a GPU read taken at `at`, and decide the alarm.
    ///
    /// The alarm is the ROCm idle-peg (two resident HIP processes hold the GPU at 100 % / 2900 MHz
    /// with nothing to do): busy at or above [`PEG_BUSY`] on every read for [`PEG_HOLD`] while no
    /// dispatcher is serving, loading or overdue. It is a hint, not a verdict — a standalone probe
    /// or any other GPU client reads exactly the same from here.
    pub fn apply_gpu(&mut self, sample: GpuSample, at: Instant) {
        for s in &mut self.servers {
            s.reads_unseen = s.reads_unseen.saturating_add(1);
        }
        if sample.is_empty() {
            self.gpu = None;
            return;
        }
        let pegged = sample.busy.is_some_and(|b| b >= PEG_BUSY)
            && self.servers.iter().all(ServerState::is_quiet);
        let prior = self.gpu.as_ref().and_then(|g| g.pegged_since);
        let pegged_since = pegged.then(|| prior.unwrap_or(at));
        let pegged_for = pegged_since
            .map(|since| at.saturating_duration_since(since))
            .filter(|d| *d >= PEG_HOLD);
        self.gpu = Some(GpuState { sample, pegged_since, pegged_for });
    }
}

impl LoomState {
    /// Fold one read's TTFT histogram into the window, and take the quantiles over what the window
    /// saw. A window with no first outputs holds the last quantiles rather than blanking them.
    fn update_ttft(&mut self, at: Instant, buckets: &[(f64, f64)]) {
        if buckets.is_empty() {
            // A build without the histogram: nothing to take quantiles of.
            self.ttft_live = false;
            return;
        }
        let first_read = self.ttft_window.is_empty();
        self.ttft_window.push_back((at, buckets.to_vec()));
        while self.ttft_window.len() > 1
            && self.ttft_window.front().is_some_and(|(t, _)| at.duration_since(*t) > TTFT_WINDOW)
        {
            self.ttft_window.pop_front();
        }
        let windowed = match self.ttft_window.front().and_then(|(_, b)| bucket_delta(b, buckets)) {
            Some(delta) => Ttft::from_buckets(&delta),
            None => {
                // The layout changed under a constant incarnation; restart the window on it.
                self.ttft_window.clear();
                self.ttft_window.push_back((at, buckets.to_vec()));
                None
            }
        };
        self.ttft_live = windowed.is_some();
        if windowed.is_some() {
            self.ttft = windowed;
        } else if first_read && self.ttft.is_none() {
            // Everything the incarnation has served so far, shown as a held reading.
            self.ttft = Ttft::from_buckets(buckets);
        }
    }
}

impl ServerState {
    fn new(cfg: &ServerConfig) -> Self {
        ServerState {
            name: cfg.name.clone(),
            host_label: cfg.host_label(),
            kind: cfg.kind,
            health: Health::Unknown,
            down_since: None,
            total_models: 0,
            pending: Vec::new(),
            models: Vec::new(),
            build: None,
            reads_unseen: 0,
        }
    }

    /// Nothing on this dispatcher is using the GPU, as far as it can be seen: it has answered
    /// recently, nothing is loading, and no model is mid-request or blocking its endpoints.
    fn is_quiet(&self) -> bool {
        self.health != Health::Unknown
            && self.reads_unseen <= STALE_READS
            && !self.pending.iter().any(|p| p.phase == Phase::Loading)
            && self.models.iter().all(|m| !m.processing && !m.stalled)
    }

    pub fn loaded_count(&self) -> usize {
        self.models.len()
    }
}

impl ModelState {
    fn new(id: &str, grid: Grid) -> Self {
        ModelState {
            id: id.to_string(),
            meta: None,
            props: None,
            memory: None,
            slots: Vec::new(),
            error: None,
            stalled: false,
            prev: None,
            baseline: None,
            cur: None,
            tokens_per_decode: None,
            rates: Rates::default(),
            held: Rates::default(),
            trace: Trace::new(grid),
            live_decode_tps: None,
            live_prefill_tps: None,
            prev_slots: BTreeMap::new(),
            prev_slots_at: None,
            prefill_pending_secs: 0.0,
            slot_decode: BTreeMap::new(),
            processing: false,
            loom: None,
        }
    }

    /// The dispatcher stopped answering. Everything measured stays — the traces, the held
    /// readings, the baselines the next read diffs against — but nothing is live any more: the
    /// activity mark goes dark, the rate rows fall back to their held figures, and the per-slot
    /// rates go. The slots are left as last read, and drawn dimmed with the rest of the pane.
    fn mark_unreachable(&mut self) {
        self.processing = false;
        self.stalled = false;
        self.live_decode_tps = None;
        self.live_prefill_tps = None;
        self.slot_decode.clear();
    }

    /// A processing slot's own decode rate, once it has been seen generating. Held through reads
    /// where it didn't move — see [`SlotDecode`].
    pub fn slot_decode_tps(&self, id: u32) -> Option<f64> {
        self.slot_decode.get(&id).and_then(|s| s.tps)
    }

    pub fn decode_history(&self) -> &VecDeque<Option<f64>> {
        self.trace.decode()
    }

    pub fn prefill_history(&self) -> &VecDeque<Option<f64>> {
        self.trace.prefill()
    }

    /// Fold one `/slots` read into the live traces.
    ///
    /// This is the series the sparklines show. The `/metrics` counters only commit when a request
    /// *completes*, so a trace built from them is a single spike per request; `/slots` moves token
    /// by token, which is what "is this thing working right now" actually looks like.
    ///
    /// An interval is only measured against slots that were processing at the previous scrape too:
    /// a slot entering a request still reports the last one's `n_decoded` (observed: 1041) until
    /// generation starts, so there is nothing to diff it against. That, and the mid-batch reads
    /// that move no counter at all, are what [`measure`] decides — a series it cannot measure
    /// holds its last value instead of publishing a zero it never observed.
    fn push_slots(&mut self, slots: Option<Vec<Slot>>, at: Instant, reset: bool) {
        let Some(slots) = slots else {
            // The endpoint gave us nothing this tick — almost always llama-server refusing to
            // answer until the prefill batch in flight finishes. Leave `prev_slots`/`prev_slots_at`
            // alone: clearing them would leave the next successful read with no baseline to diff
            // against, and a prefill long enough to stall the endpoint is exactly the one worth
            // measuring. The trace is untouched too — the interval isn't over, it just hasn't been
            // measured yet, and the read that eventually lands will fill it in. `slots` and
            // `processing` hold so the slot row doesn't blink out mid-request.
            self.live_decode_tps = None;
            self.live_prefill_tps = None;
            return;
        };
        let counters = |s: &Slot| SlotCounters {
            decoded: s.decoded().unwrap_or(0),
            prefilled: s.prefilled().unwrap_or(0),
        };
        let cur: BTreeMap<u32, SlotCounters> =
            slots.iter().filter(|s| s.is_processing).map(|s| (s.id, counters(s))).collect();
        // Every slot this interval can be measured over, which is every slot that had a baseline
        // at the previous read — including the ones that have finished since. A finished slot
        // still carries the counters its request ended on (the same residue that makes a
        // *starting* slot unmeasurable), so its closing tokens are measurable exactly once, here.
        // Dropping them would shave the tail off every request; with four slots in flight a
        // request completes every few ticks, and the sum reads low the whole time.
        let spans: Vec<Span> = slots
            .iter()
            .filter_map(|s| {
                let prev = *self.prev_slots.get(&s.id)?;
                Some(Span { prev, cur: counters(s), busy: s.is_processing })
            })
            .collect();
        self.processing = !cur.is_empty();
        self.slots = slots;

        let since = self.prev_slots_at.filter(|_| !reset);
        match since.filter(|p| at.duration_since(*p).as_secs_f64() > 1e-3) {
            Some(prev_at) => {
                let dt = at.duration_since(prev_at).as_secs_f64();
                // A series this interval couldn't measure keeps the reading it had: the row and
                // its sparkline have to agree, and the trace repeats an uncovered bucket. Only
                // the stall path blanks them, and only because the header marks that tick as one
                // where nothing at all was read.
                let (decoded, prefilled) = measure(&spans, self.processing);
                if let Some(decoded) = decoded {
                    self.live_decode_tps = Some(decoded / dt);
                }
                // Prefill is rated over the span since the counter last moved rather than since
                // the last read. Holding the reading across a mid-batch read is only half of it:
                // the read that finally sees the batch would still credit all 2048 tokens to its
                // own second, reading several times the rate the batch actually ran at.
                let span = self.prefill_pending_secs + dt;
                let prefill_tps = prefilled.map(|prefilled| prefilled / span);
                self.prefill_pending_secs = match (decoded, prefill_tps) {
                    // Measured, or nothing before this read was comparable anyway: start over.
                    (_, Some(_)) | (None, None) => 0.0,
                    // Mid-batch: carry the wait into the span the batch will be rated over.
                    (Some(_), None) => span,
                };
                if let Some(prefill_tps) = prefill_tps {
                    self.live_prefill_tps = Some(prefill_tps);
                }
                // The tokens belong to the whole interval, not to the instant it was read at.
                // Prefill goes in as its rate over this interval — the tokens themselves belong to
                // buckets that have already closed, and a closed bucket can't be backfilled.
                self.trace.add(prev_at, at, decoded, prefill_tps.map(|tps| tps * dt));

                // Per slot, the same baseline rule as the aggregate: a slot that wasn't processing
                // at the last read has nothing to diff against yet. Slots that went idle drop out;
                // their closing tokens are in the aggregate, and they have no line to show it on.
                let mut per_slot = BTreeMap::new();
                for s in self.slots.iter().filter(|s| s.is_processing) {
                    let Some(prev) = self.prev_slots.get(&s.id) else {
                        continue;
                    };
                    let decoded = s.decoded().unwrap_or(0);
                    // Backwards: the slot picked up a new request between the reads.
                    let mut st = match self.slot_decode.get(&s.id) {
                        Some(st) if decoded >= prev.decoded => *st,
                        _ => SlotDecode::default(),
                    };
                    st.advance((decoded - prev.decoded).max(0) as f64, dt);
                    per_slot.insert(s.id, st);
                }
                self.slot_decode = per_slot;
            }
            None => {
                // First read of a run, or the model reloaded: nothing comparable to measure.
                self.live_decode_tps = None;
                self.live_prefill_tps = None;
                self.prefill_pending_secs = 0.0;
                self.slot_decode.clear();
            }
        }
        self.prev_slots = cur;
        self.prev_slots_at = Some(at);
    }

    /// Fold one `/metrics` scrape in, keeping the exact per-request figures it commits.
    fn push_sample(&mut self, sample: Sample) {
        match self.prev.as_ref().and_then(|p| rates(p, &sample)) {
            Some(r) => {
                self.held.hold(&r);
                self.rates = r;
            }
            None => {
                if self.prev.is_some() {
                    self.rates = Rates::default();
                    self.held = Rates::default();
                }
                // Re-anchor: counters from before the restart aren't comparable.
                self.baseline = Some(sample.clone());
                self.tokens_per_decode = None;
            }
        }
        let baseline = self.baseline.get_or_insert_with(|| sample.clone());
        self.tokens_per_decode = tokens_per_decode(baseline, &sample).or(self.tokens_per_decode);
        self.prev = Some(sample.clone());
        self.cur = Some(sample);
    }

    /// Fold one loom-serve `/metrics` read in.
    ///
    /// Loom's counters move as the model works, so this is the whole live path — there is no slot
    /// read beside it, and no completion-time figure to fall back on.
    ///
    /// **The readouts are rated per second of model time, not wall-clock.** Every counter lands a
    /// whole epoch at a time, and `model_duration` lands with them, so Δtokens / Δ`model_duration`
    /// is exact however the reads fall. Over wall-clock the same prefill reads 1024 or 1536 tok/s
    /// depending on whether two or three 0.4 s chunks happened to land inside the second (live,
    /// 2026-11-30) — and it is the same convention llama's held rates use: decode seconds, so the
    /// idle tail of a request doesn't dilute it. The trace, which has to share an x-axis with
    /// every other pane, stays on wall-clock.
    ///
    /// A read that lands inside one long epoch sees nothing commit even though the model is flat
    /// out. That read holds, and its wait is carried into the span the epoch is spread over in the
    /// trace once it lands — the treatment a llama prefill batch gets.
    fn push_loom(&mut self, read: Option<LoomSample>, at: Instant) {
        let st = self.loom.get_or_insert_with(LoomState::default);
        let Some(cur) = read else {
            // The read didn't land. Keep `prev` as the baseline the next one diffs against, and
            // leave the trace alone: the interval isn't over, it just hasn't been measured.
            self.live_decode_tps = None;
            self.live_prefill_tps = None;
            return;
        };
        if st.prev.as_ref().is_some_and(|(_, p)| at.duration_since(*p).as_secs_f64() <= 1e-3) {
            return;
        }
        self.processing = cur.is_busy();
        let prev = st.prev.take();
        let reset = prev.as_ref().is_some_and(|(p, _)| cur.is_reset_from(p));
        if reset {
            st.busy_window.clear();
            st.ttft_window.clear();
            st.ttft = None;
            st.outcome_base = None;
        }
        st.busy = busy_share(&mut st.busy_window, at, cur.model_ns);
        st.outcomes = cur.outcomes.since(st.outcome_base.get_or_insert(cur.outcomes));
        st.update_ttft(at, &cur.first_output_buckets);
        let measured = prev.as_ref().filter(|_| !reset).and_then(|(p, prev_at)| {
            Some((loom::delta(p, &cur)?, *prev_at, at.duration_since(*prev_at).as_secs_f64()))
        });

        match measured {
            Some((d, prev_at, dt)) if d.landed || !self.processing => {
                let span = st.pending_secs + dt;
                st.pending_secs = 0.0;
                // Model time when the series moved; wall-clock only on a build without it.
                let clock = if d.model_ns > 0.0 { d.model_ns / 1e9 } else { span };
                let decode_tps = d.decoded / clock;
                let prefill_tps = d.prefilled / clock;
                self.live_decode_tps = Some(decode_tps);
                self.live_prefill_tps = Some(prefill_tps);
                if self.processing {
                    // Held figures are what the model did while it had work. Prefill and decode
                    // alternate within a request, so a zero here is the other phase, not a reading.
                    if decode_tps > 0.0 {
                        self.held.decode_tps = Some(decode_tps);
                    }
                    if prefill_tps > 0.0 {
                        self.held.prefill_tps = Some(prefill_tps);
                    }
                }
                self.rates.accept_rate =
                    (d.draft_proposed > 0.0).then(|| d.draft_accepted / d.draft_proposed);
                self.held.accept_rate = self.rates.accept_rate.or(self.held.accept_rate);
                // Wall-clock tokens, spread at the span's rate over this interval only: earlier
                // buckets have closed and repeated the last value, which is the right picture of
                // a model mid-epoch.
                let share = dt / span;
                self.trace.add(prev_at, at, Some(d.decoded * share), Some(d.prefilled * share));
            }
            Some((_, prev_at, dt)) => {
                st.pending_secs += dt;
                self.trace.add(prev_at, at, None, None);
            }
            None => {
                if reset {
                    // A new incarnation: the held readings describe a process that is gone.
                    self.rates = Rates::default();
                    self.held = Rates::default();
                }
                self.live_decode_tps = None;
                self.live_prefill_tps = None;
                st.pending_secs = 0.0;
            }
        }
        st.prev = Some((cur.clone(), at));
        st.cur = cur;
    }

    /// True when no slot is mid-request.
    pub fn is_idle(&self) -> bool {
        !self.processing
    }

    pub fn busy_slots(&self) -> usize {
        self.slots.iter().filter(|s| s.is_processing).count()
    }

    /// Slot count from `/props` when known, else whatever `/slots` returned.
    pub fn total_slots(&self) -> usize {
        match self.props.as_ref().map(|p| p.total_slots as usize) {
            Some(n) if n > 0 => n,
            _ => self.slots.len(),
        }
    }

    /// Every slot mid-request, fullest first — one bar each. The `n/m` in the slots row counts
    /// these, so showing only one of them contradicts the line directly above it.
    ///
    /// Idle slots are excluded deliberately: they retain the previous request's counters, so
    /// including them would report occupancy for a slot that finished long ago.
    pub fn active_slots(&self) -> Vec<&Slot> {
        let mut busy: Vec<&Slot> = self.slots.iter().filter(|s| s.is_processing).collect();
        // Fullest first, then by id so the row order is stable between ticks.
        busy.sort_by_key(|s| (std::cmp::Reverse(s.context_fill().map_or(0, |(used, _)| used)), s.id));
        busy
    }

    /// Quantisation, from `/props` when it has arrived and the inventory meta otherwise.
    pub fn ftype(&self) -> Option<&str> {
        self.props
            .as_ref()
            .map(|p| p.model_ftype.as_str())
            .or_else(|| self.meta.as_ref().map(|m| m.ftype.as_str()))
            .filter(|s| !s.is_empty())
    }

    /// Largest context the model has held since it loaded, in tokens — the `/metrics` high-water
    /// mark, not a live reading. `None` until it has served a request.
    pub fn peak_tokens(&self) -> Option<u64> {
        self.cur
            .as_ref()
            .map(|s| s.n_tokens_max as u64)
            .filter(|n| *n > 0)
    }

    /// Share of prompt tokens the prefix cache has served since the model loaded — see
    /// [`crate::metrics::Sample::prompt_reuse`]. Distinct from the per-slot `cache` figure, which
    /// is one request's hit rate.
    pub fn prompt_reuse(&self) -> Option<f64> {
        self.cur.as_ref()?.prompt_reuse()
    }

    /// Trained context window, for the header. Independent of what any slot is currently using.
    pub fn context_size(&self) -> Option<u64> {
        self.meta.as_ref().map(|m| m.n_ctx).filter(|n| *n > 0)
    }

    /// Whether any slot is running speculative decoding.
    pub fn is_speculative(&self) -> bool {
        self.slots.iter().any(|s| s.speculative)
    }

    /// The label for the speculation row, or `None` when there is no row to draw.
    ///
    /// Gated on the slots' `speculative` flag: a model without a drafter still exports the
    /// `spec_decode_*` counters, at zero (verified at b12858), so their presence proves nothing.
    /// The drafter's name comes from whichever slot has served a request; before any has, the row
    /// says `spec`. With the slots endpoint off, drafts that have actually happened are the only
    /// evidence left.
    pub fn spec_label(&self) -> Option<String> {
        let drafted = self.cur.as_ref().is_some_and(|s| s.drafts > 0.0);
        if !self.is_speculative() && !drafted {
            return None;
        }
        Some(self.slots.iter().find_map(Slot::spec_label).unwrap_or_else(|| "spec".to_string()))
    }

    pub fn queue_depth(&self) -> f64 {
        self.cur.as_ref().map_or(0.0, |s| s.requests_deferred)
    }

    /// Whether the throughput panel has data to show. `/props` can report the metrics endpoint as
    /// unavailable, in which case the panel is greyed rather than shown empty.
    pub fn metrics_available(&self) -> bool {
        self.props.as_ref().is_none_or(|p| p.endpoint_metrics)
    }

    pub fn slots_available(&self) -> bool {
        self.props.as_ref().is_none_or(|p| p.endpoint_slots)
    }
}

/// Record one `model_duration` reading and return the executing share of wall-clock across the
/// window, or `None` until two reads span some time. Clamped: an epoch that started before the
/// window's first read lands its whole duration inside it, and past 100 % is that boundary, not a
/// reading.
fn busy_share(window: &mut VecDeque<(Instant, f64)>, at: Instant, model_ns: f64) -> Option<f64> {
    window.push_back((at, model_ns));
    while window.len() > 2 && window.front().is_some_and(|(t, _)| at.duration_since(*t) > BUSY_WINDOW)
    {
        window.pop_front();
    }
    let (t0, ns0) = *window.front()?;
    let secs = at.duration_since(t0).as_secs_f64();
    (secs > 1e-3).then(|| ((model_ns - ns0) / (secs * 1e9)).clamp(0.0, 1.0))
}

/// One slot's counters at both ends of an interval, and whether it is still mid-request.
///
/// A slot only has a span once it has been processing at two consecutive reads: before that both
/// its counters carry the previous request's values and there is nothing to diff against.
#[derive(Debug, Clone, Copy)]
struct Span {
    prev: SlotCounters,
    cur: SlotCounters,
    busy: bool,
}

impl Span {
    /// The slot's advance over the interval. A counter that went *backwards* means the slot picked
    /// up a new request; that field contributes nothing rather than being counted from zero, which
    /// would attribute a whole new request to one interval.
    fn advance(&self, field: impl Fn(&SlotCounters) -> f64) -> f64 {
        let (p, c) = (field(&self.prev), field(&self.cur));
        if c >= p { c - p } else { 0.0 }
    }
}

/// What the interval actually measured, per series: `None` where it could not measure that series
/// at all, so the reading holds rather than reading as a zero it never observed.
///
/// The decision is per *slot*, not per interval. A dispatcher serving several slots at once has a
/// request starting or ending most ticks, and one slot without a baseline says nothing about the
/// three that have one — blanking the whole interval for it would freeze the aggregate on a busy
/// dispatcher, which is exactly when it is worth reading.
///
/// Two things leave a series unmeasurable:
///
/// * **No slot with a baseline at all.** Every busy slot only just picked up its request, so both
///   counters are still the previous one's residue — see [`Span`]. With nothing running at all
///   there is no residue to mistake and zero is the honest reading.
/// * **A read that landed inside a physical prefill batch.** `n_prompt_tokens_processed` advances
///   a whole batch at a time (2048), and since `b10548` (upstream #27041) `/slots` is served
///   *during* the batch instead of blocking until it ends — so two reads a second apart routinely
///   land inside one batch and diff to zero, and the batch that follows spikes into a single
///   interval. A slot whose decode counter didn't move either isn't generating, so that zero is
///   an unfinished measurement rather than a measurement of nothing; holding until the counter
///   steps attributes the batch to the whole span it was computed over. Once generation starts,
///   the decode counter moves every tick and a flat prefill counter is the truth.
fn measure(spans: &[Span], processing: bool) -> (Option<f64>, Option<f64>) {
    if spans.is_empty() {
        return if processing { (None, None) } else { (Some(0.0), Some(0.0)) };
    }
    let decoded: f64 = spans.iter().map(|s| s.advance(|c| c.decoded as f64)).sum();
    // A slot that has left processing says nothing about prefill: its batches either finished
    // earlier in the request, or belong to whatever it picked up next. Its decode advance is
    // still real tokens, so only this series drops it.
    let prefilled: f64 =
        spans.iter().filter(|s| s.busy).map(|s| s.advance(|c| c.prefilled as f64)).sum();
    let mid_batch = spans
        .iter()
        .any(|s| s.busy && s.cur.decoded <= s.prev.decoded && s.cur.prefilled <= s.prev.prefilled);
    (Some(decoded), (prefilled > 0.0 || !mid_batch).then_some(prefilled))
}

/// `~/.config/…` rather than the whole home path: notices share one row.
fn tilde(path: &std::path::Path) -> String {
    dirs::home_dir()
        .and_then(|home| path.strip_prefix(home).ok())
        .map_or_else(|| path.display().to_string(), |rel| format!("~/{}", rel.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scrape::{ModelScrape, PendingModel};
    use crate::unload::UnloadOutcome;
    use std::time::Duration;

    fn sample(predicted: f64, predicted_secs: f64) -> Sample {
        Sample { predicted_tokens: predicted, predicted_seconds: predicted_secs, ..Sample::default() }
    }

    /// A slot mid-request, with the two counters that advance live.
    fn busy(id: u32, decoded: i64, prefilled: u64) -> Slot {
        serde_json::from_str(&format!(
            r#"{{"id":{id},"n_ctx":4096,"speculative":true,"is_processing":true,
                 "n_prompt_tokens":{},"n_prompt_tokens_processed":{prefilled},
                 "n_prompt_tokens_cache":0,
                 "next_token":[{{"n_remain":10,"n_decoded":{decoded}}}]}}"#,
            prefilled + decoded.max(0) as u64
        ))
        .unwrap()
    }

    /// An idle slot still carrying the previous request's counters.
    fn idle(id: u32, residue_decoded: i64) -> Slot {
        serde_json::from_str(&format!(
            r#"{{"id":{id},"n_ctx":4096,"speculative":true,"is_processing":false,
                 "n_prompt_tokens":0,"n_prompt_tokens_processed":9147,
                 "next_token":[{{"n_remain":0,"n_decoded":{residue_decoded}}}]}}"#
        ))
        .unwrap()
    }

    /// Drives an `App` one scrape at a time, one second apart.
    struct Ticker {
        app: App,
        base: Instant,
        n: u64,
    }

    impl Ticker {
        /// One-second buckets, so a tick maps to a cell and these tests stay about the slot
        /// deltas. Bucketing itself is covered in [`crate::trace`].
        fn new() -> Self {
            Self::with(&Config { bucket_ms: 1000, ..Config::fixture() })
        }

        fn with(cfg: &Config) -> Self {
            let app = App::new(cfg);
            // Tick on the grid's own boundaries; a tick straddling two buckets is the trace
            // module's business, not this one's.
            let base = app.grid.epoch;
            Ticker { app, base, n: 0 }
        }

        fn tick(&mut self, sample: Option<Sample>, slots: Vec<Slot>) {
            self.scrape(sample, Some(slots), false);
        }

        /// A tick where the `/slots` request never came back — llama-server mid-prefill-batch.
        fn stalled_tick(&mut self) {
            self.scrape(None, None, true);
        }

        fn scrape(&mut self, sample: Option<Sample>, slots: Option<Vec<Slot>>, stalled: bool) {
            self.n += 1;
            self.app.apply(ServerSnapshot {
                index: 0,
                health: Ok(()),
                total_models: 5,
                pending: Vec::new(),
                models: vec![ModelScrape {
                    id: "m".to_string(),
                    at: self.base + Duration::from_secs(self.n),
                    meta: None,
                    sample,
                    slots,
                    props: None,
                    memory: None,
                    loom: None,
                    error: None,
                    stalled,
                }],
            });
        }

        fn model(&self) -> &ModelState {
            &self.app.servers[0].models[0]
        }

        /// The fixture's loom-serve entry.
        fn loom_index(&self) -> usize {
            self.app.servers.iter().position(|s| s.kind == Backend::Loom).unwrap()
        }

        /// One loom `/metrics` read, a second after the last. `None` is a read that never landed.
        fn loom_tick(&mut self, read: Option<LoomSample>) {
            self.n += 1;
            let index = self.loom_index();
            self.app.apply(ServerSnapshot {
                index,
                health: Ok(()),
                total_models: 1,
                pending: Vec::new(),
                models: vec![ModelScrape {
                    id: "inkling".to_string(),
                    at: self.base + Duration::from_secs(self.n),
                    meta: None,
                    sample: None,
                    slots: None,
                    props: None,
                    memory: None,
                    stalled: read.is_none(),
                    loom: read,
                    error: None,
                }],
            });
        }

        fn loom_model(&self) -> &ModelState {
            &self.app.servers[self.loom_index()].models[0]
        }
    }

    /// A loom read with one request in flight. `epochs` is the scheduler steps completed so far.
    fn loom(epochs: f64, decoded: f64, prefilled: f64, model_secs: f64) -> LoomSample {
        LoomSample {
            incarnation: Some(1),
            decode_tokens: decoded,
            prefill_tokens: prefilled,
            model_ns: model_secs * 1e9,
            epochs: Some(epochs),
            active: 1.0,
            decode_rows: 1.0,
            ..LoomSample::default()
        }
    }

    fn idle_loom(s: LoomSample) -> LoomSample {
        LoomSample { active: 0.0, decode_rows: 0.0, prefill_rows: 0.0, ..s }
    }

    #[test]
    fn loom_rates_come_straight_from_the_metrics_counters() {
        // No /slots on loom, and none needed: its counters move token by token.
        let mut t = Ticker::new();
        t.loom_tick(Some(loom(100.0, 0.0, 512.0, 0.0)));
        t.loom_tick(Some(loom(132.0, 32.0, 512.0, 1.0)));
        t.loom_tick(Some(loom(162.0, 62.0, 512.0, 1.9)));
        let m = t.loom_model();
        assert!(m.processing);
        // 30 tokens in 0.9 s of model time: the readout is the model's pace...
        let tps = m.live_decode_tps.unwrap();
        assert!((tps - 30.0 / 0.9).abs() < 1e-9, "got {tps}");
        assert_eq!(m.live_prefill_tps, Some(0.0));
        // ...while the trace is tokens per wall-clock second, comparable with every other pane.
        assert_eq!(m.decode_history(), &vec![Some(32.0), Some(30.0)]);
        let busy = m.loom.as_ref().unwrap().busy.unwrap();
        assert!((busy - 0.95).abs() < 1e-9, "1.9 s of model time over 2 s: {busy}");
        // The llama-only readings stay empty rather than being invented.
        assert!(m.cur.is_none() && m.slots.is_empty());
    }

    #[test]
    fn loom_prefill_reads_steady_however_the_chunks_fall_into_the_reads() {
        // Live, 2026-11-30: 512-token chunks landing every ~0.4 s, so one-second wall-clock deltas
        // alternate 1024 / 1536 tok/s on a model prefilling at a dead steady ~1280. Rated by the
        // model time that landed with them, every read says the same thing.
        let mut t = Ticker::new();
        let at = |chunks: f64| LoomSample {
            prefill_rows: 1.0,
            decode_rows: 0.0,
            ..loom(chunks, 0.0, chunks * 512.0, chunks * 0.4)
        };
        t.loom_tick(Some(at(0.0)));
        for chunks in [2.0, 5.0, 7.0, 10.0] {
            t.loom_tick(Some(at(chunks)));
            let rate = t.loom_model().live_prefill_tps.unwrap();
            assert!((rate - 1280.0).abs() < 1e-6, "after {chunks} chunks: {rate}");
        }
        // The trace stays wall-clock: what actually got prefilled in each second.
        assert_eq!(
            t.loom_model().prefill_history(),
            &vec![Some(1024.0), Some(1536.0), Some(1024.0), Some(1536.0)]
        );
        let busy = t.loom_model().loom.as_ref().unwrap().busy.unwrap();
        assert!(busy > 0.99, "flat out over the window: {busy}");
    }

    #[test]
    fn a_loom_read_inside_one_epoch_holds_and_the_epoch_is_spread_over_its_wait() {
        // A 512-token prefill chunk deep in a long context can outlast the poll interval. Reads
        // inside it see no counter move; that is an unfinished measurement, not 0 tok/s.
        let mut t = Ticker::new();
        let chunk = |epochs, prefilled, model_secs| LoomSample {
            prefill_rows: 1.0,
            decode_rows: 0.0,
            ..loom(epochs, 0.0, prefilled, model_secs)
        };
        t.loom_tick(Some(chunk(10.0, 0.0, 0.0)));
        t.loom_tick(Some(chunk(11.0, 512.0, 1.0)));
        assert_eq!(t.loom_model().live_prefill_tps, Some(512.0));

        t.loom_tick(Some(chunk(11.0, 512.0, 1.0)));
        t.loom_tick(Some(chunk(11.0, 512.0, 1.0)));
        let m = t.loom_model();
        assert_eq!(m.live_prefill_tps, Some(512.0), "the last measured rate stands");
        assert_eq!(m.prefill_history(), &vec![Some(512.0); 3], "and the trace repeats it");

        // The epoch lands having run 3 s: the readout is its own pace, and the trace gets the
        // span's rate rather than 512 tokens spiked into the second that saw them.
        t.loom_tick(Some(chunk(12.0, 1024.0, 4.0)));
        let m = t.loom_model();
        let rate = m.live_prefill_tps.unwrap();
        assert!((rate - 512.0 / 3.0).abs() < 1e-9, "got {rate}");
        let last = m.prefill_history().back().copied().flatten().unwrap();
        assert!((last - 512.0 / 3.0).abs() < 1e-9, "got {last}");
    }

    #[test]
    fn an_idle_loom_model_reads_zero_and_holds_what_it_last_did() {
        let mut t = Ticker::new();
        t.loom_tick(Some(loom(0.0, 0.0, 0.0, 0.0)));
        t.loom_tick(Some(loom(40.0, 40.0, 0.0, 1.0)));
        // Finished: nothing in flight and no epoch completing is a true zero, not a hold.
        t.loom_tick(Some(idle_loom(loom(40.0, 40.0, 0.0, 1.0))));
        t.loom_tick(Some(idle_loom(loom(40.0, 40.0, 0.0, 1.0))));
        let m = t.loom_model();
        assert!(m.is_idle());
        assert_eq!(m.live_decode_tps, Some(0.0));
        assert_eq!(m.decode_history().back(), Some(&Some(0.0)));
        assert_eq!(m.held.decode_tps, Some(40.0), "the readout keeps what the request ran at");
        // One busy second out of three, and falling as the window slides past the request.
        let busy = m.loom.as_ref().unwrap().busy.unwrap();
        assert!((busy - 1.0 / 3.0).abs() < 1e-9, "got {busy}");
    }

    #[test]
    fn a_loom_read_that_never_lands_keeps_its_baseline() {
        let mut t = Ticker::new();
        t.loom_tick(Some(loom(0.0, 0.0, 0.0, 0.0)));
        t.loom_tick(None);
        t.loom_tick(None);
        assert!(t.loom_model().stalled);
        assert!(t.loom_model().decode_history().is_empty(), "the interval is unmeasured, not idle");
        t.loom_tick(Some(loom(90.0, 90.0, 0.0, 3.0)));
        let m = t.loom_model();
        assert_eq!(m.live_decode_tps, Some(30.0), "90 tokens over the 3 s since the last read");
        assert_eq!(m.decode_history(), &vec![Some(30.0); 3]);
    }

    #[test]
    fn a_loom_re_registration_drops_the_old_process_readings() {
        let mut t = Ticker::new();
        let drafting = |epochs, decoded, proposed, accepted| LoomSample {
            draft_proposed: Some(proposed),
            draft_accepted: Some(accepted),
            first_output_count: 1.0,
            first_output_buckets: ttft_hist(&[(0.5, 1.0)]),
            outcomes: Outcomes { failed: 1.0, ..Outcomes::default() },
            ..loom(epochs, decoded, 0.0, 0.0)
        };
        t.loom_tick(Some(drafting(0.0, 0.0, 0.0, 0.0)));
        t.loom_tick(Some(LoomSample {
            first_output_count: 3.0,
            first_output_buckets: ttft_hist(&[(0.5, 3.0)]),
            outcomes: Outcomes { failed: 2.0, ..Outcomes::default() },
            ..drafting(10.0, 30.0, 40.0, 30.0)
        }));
        {
            let m = t.loom_model();
            assert_eq!(m.rates.accept_rate, Some(0.75));
            let st = m.loom.as_ref().unwrap();
            // Two first outputs in the window, both under 0.5 s: the median sits mid-bucket.
            assert_eq!(st.ttft.map(|q| q.p50), Some(0.25));
            assert!(st.ttft_live);
            assert_eq!(st.outcomes.failed, 1.0, "one failure since the dashboard started");
        }
        // Re-registered: a new incarnation, its counters already past the old ones.
        t.loom_tick(Some(LoomSample {
            incarnation: Some(2),
            first_output_buckets: ttft_hist(&[(2.5, 4.0)]),
            outcomes: Outcomes { failed: 3.0, ..Outcomes::default() },
            ..drafting(50.0, 100.0, 90.0, 80.0)
        }));
        let m = t.loom_model();
        assert_eq!(m.live_decode_tps, None, "nothing comparable across two processes");
        assert_eq!(m.held.decode_tps, None);
        assert_eq!(m.held.accept_rate, None);
        let st = m.loom.as_ref().unwrap();
        // The new process's own history, held: nothing of the old one's window survives.
        assert_eq!(st.ttft.map(|q| q.p50), Some(1.25));
        assert!(!st.ttft_live);
        assert_eq!(st.outcomes, Outcomes::default(), "counted from the new process's first read");
    }

    /// A `first_output_seconds` histogram with all its observations in the given buckets, `+Inf`
    /// closing it.
    fn ttft_hist(buckets: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let total = buckets.last().map_or(0.0, |b| b.1);
        buckets.iter().copied().chain([(f64::INFINITY, total)]).collect()
    }

    #[test]
    fn loom_ttft_quantiles_cover_the_window_and_hold_once_it_empties() {
        let mut t = Ticker::new();
        let at = |n: f64| LoomSample {
            first_output_count: n,
            first_output_buckets: ttft_hist(&[(0.1, 0.0), (0.5, n * 0.9), (5.0, n)]),
            ..idle_loom(loom(0.0, 0.0, 0.0, 0.0))
        };
        // Started on a model that has served 10 requests: their quantiles, shown as held.
        t.loom_tick(Some(at(10.0)));
        let st = t.loom_model().loom.as_ref().unwrap();
        let seeded = st.ttft.unwrap();
        assert!(!st.ttft_live);
        assert_eq!(seeded.count, 10.0);
        assert!((seeded.p50 - (0.1 + 0.4 * 5.0 / 9.0)).abs() < 1e-9, "p50 {}", seeded.p50);

        // Ten more inside the window: the tail is what p95 is for.
        t.loom_tick(Some(LoomSample {
            first_output_count: 20.0,
            first_output_buckets: ttft_hist(&[(0.1, 0.0), (0.5, 9.0), (5.0, 20.0)]),
            ..at(10.0)
        }));
        let st = t.loom_model().loom.as_ref().unwrap();
        let q = st.ttft.unwrap();
        assert!(st.ttft_live);
        assert_eq!(q.count, 10.0, "only the window's own first outputs");
        // All ten new ones were slow: 0.5–5 s, the p95 near the top of it.
        assert!((q.p50 - (0.5 + 4.5 * 0.5)).abs() < 1e-9, "p50 {}", q.p50);
        assert!((q.p95 - (0.5 + 4.5 * 0.95)).abs() < 1e-9, "p95 {}", q.p95);

        // Quiet for longer than the window: the reading holds, marked as no longer live.
        let quiet = LoomSample {
            first_output_count: 20.0,
            first_output_buckets: ttft_hist(&[(0.1, 0.0), (0.5, 9.0), (5.0, 20.0)]),
            ..at(10.0)
        };
        for _ in 0..TTFT_WINDOW.as_secs() + 2 {
            t.loom_tick(Some(quiet.clone()));
        }
        let st = t.loom_model().loom.as_ref().unwrap();
        assert!(!st.ttft_live);
        assert_eq!(st.ttft, Some(q), "the last window's quantiles stand");
        assert!(st.ttft_window.len() <= TTFT_WINDOW.as_secs() as usize + 1, "the window is bounded");
    }

    #[test]
    fn loom_failures_count_from_the_first_read_not_the_process_start() {
        let mut t = Ticker::new();
        let with = |failed, rejected, cancelled| LoomSample {
            outcomes: Outcomes { failed, rejected, cancelled },
            ..idle_loom(loom(0.0, 0.0, 0.0, 0.0))
        };
        // An hour-old cancel and rejection, from before the dashboard was watching.
        t.loom_tick(Some(with(0.0, 3.0, 1.0)));
        assert_eq!(t.loom_model().loom.as_ref().unwrap().outcomes, Outcomes::default());
        t.loom_tick(Some(with(2.0, 3.0, 2.0)));
        assert_eq!(
            t.loom_model().loom.as_ref().unwrap().outcomes,
            Outcomes { failed: 2.0, rejected: 0.0, cancelled: 1.0 }
        );
    }

    #[test]
    fn loom_models_are_never_offered_for_unloading() {
        let mut t = Ticker::new();
        t.loom_tick(Some(loom(0.0, 0.0, 0.0, 0.0)));
        assert!(t.app.unload_targets().is_empty());
        t.app.open_picker();
        assert_eq!(t.app.overlay, Overlay::None);
        // Not "nothing is loaded": something is, it just isn't ours to unload.
        assert!(t.app.notice.as_ref().unwrap().text.contains("read-only"));
    }

    #[test]
    fn live_throughput_comes_from_slots_during_a_request() {
        // The whole point: /metrics commits nothing until the request ends, so the trace has to be
        // driven by the slot counters, which move token by token.
        let mut t = Ticker::new();
        let flat = sample(0.0, 0.0);
        t.tick(Some(flat.clone()), vec![busy(0, 0, 16)]);
        t.tick(Some(flat.clone()), vec![busy(0, 12, 16)]);
        t.tick(Some(flat.clone()), vec![busy(0, 25, 16)]);

        let m = t.model();
        assert!(m.processing);
        assert_eq!(m.live_decode_tps, Some(13.0), "25 - 12 tokens in one second");
        // Two measured intervals so far; the first read had no baseline, so it opened no bucket.
        assert_eq!(m.decode_history().back(), Some(&Some(13.0)));
        assert_eq!(m.decode_history().len(), 2);
        assert_eq!(m.decode_history()[0], Some(12.0));
        // The aggregate counters have committed nothing, and must not be invented.
        assert!(m.rates.decode_tps.is_none());
    }

    #[test]
    fn prefill_is_measured_live_in_batch_steps() {
        let mut t = Ticker::new();
        let flat = sample(0.0, 0.0);
        t.tick(Some(flat.clone()), vec![busy(0, 0, 2048)]);
        t.tick(Some(flat.clone()), vec![busy(0, 0, 4096)]);
        let m = t.model();
        assert_eq!(m.live_prefill_tps, Some(2048.0));
        // Nothing generated yet during prefill — a truthful zero, not a gap.
        assert_eq!(m.live_decode_tps, Some(0.0));
    }

    #[test]
    fn a_read_inside_a_prefill_batch_holds_rather_than_reading_zero() {
        // Since b10548 /slots answers *during* a physical batch, so reads land inside one and see
        // an unchanged n_prompt_tokens_processed. Nothing decoded either, so the batch is still
        // being computed: publishing 0 tok/s would blink the readout off mid-prefill and notch the
        // trace, and the batch that follows would spike into whichever second it landed in.
        let mut t = Ticker::new();
        let flat = sample(0.0, 0.0);
        t.tick(Some(flat.clone()), vec![busy(0, 0, 2048)]);
        t.tick(Some(flat.clone()), vec![busy(0, 0, 4096)]);
        assert_eq!(t.model().live_prefill_tps, Some(2048.0));

        // Two seconds inside the next batch: no counter moved.
        t.tick(Some(flat.clone()), vec![busy(0, 0, 4096)]);
        t.tick(Some(flat.clone()), vec![busy(0, 0, 4096)]);
        let m = t.model();
        assert_eq!(m.live_prefill_tps, Some(2048.0), "the last measured rate stands");
        assert_eq!(m.prefill_history(), &vec![Some(2048.0); 3], "and the trace repeats it");
        // Decode stays measurable throughout: nothing is being generated during prefill.
        assert_eq!(m.live_decode_tps, Some(0.0));
        assert_eq!(m.decode_history(), &vec![Some(0.0); 3]);

        // The batch lands: 2048 tokens over the three seconds it was computed over, rather than
        // spiked into the second it happened to be observed in.
        t.tick(Some(flat.clone()), vec![busy(0, 0, 6144)]);
        assert_eq!(t.model().live_prefill_tps, Some(2048.0 / 3.0));

        // Once generation starts the decode counter moves every tick, so a flat prefill counter
        // means prefill really is over and zero is the truth.
        t.tick(Some(flat.clone()), vec![busy(0, 20, 6144)]);
        t.tick(Some(flat), vec![busy(0, 45, 6144)]);
        let m = t.model();
        assert_eq!(m.live_decode_tps, Some(25.0));
        assert_eq!(m.live_prefill_tps, Some(0.0));
        assert_eq!(m.prefill_history().back(), Some(&Some(0.0)));
    }

    #[test]
    fn a_stalled_slots_read_keeps_the_baseline_it_will_need() {
        // llama-server answers /slots between physical batches, so a prefill over a long context
        // stalls the endpoint for seconds. Dropping the baseline on those ticks left the next
        // successful read with nothing to diff against, and the whole prefill read as 0 tok/s.
        let mut t = Ticker::new();
        let flat = sample(0.0, 0.0);
        t.tick(Some(flat.clone()), vec![busy(0, 0, 2048)]);
        t.stalled_tick();
        t.stalled_tick();
        {
            let m = t.model();
            assert!(m.stalled);
            // The stalled interval isn't over — it just hasn't been measured — so the trace
            // holds rather than publishing anything for it.
            assert!(m.prefill_history().is_empty());
            // The slot row holds rather than blinking out mid-request.
            assert!(m.processing);
            assert_eq!(m.slots.len(), 1);
        }
        t.tick(Some(flat), vec![busy(0, 0, 8192)]);
        let m = t.model();
        // 6144 tokens across the three seconds since the last read that landed...
        assert_eq!(m.live_prefill_tps, Some(2048.0));
        // ...spread evenly over those three seconds rather than spiked into the last one.
        assert_eq!(m.prefill_history(), &vec![Some(2048.0); 3]);
    }

    #[test]
    fn a_slot_entering_a_request_does_not_count_its_residue() {
        // A slot beginning prefill still reports the previous request's n_decoded (observed live
        // at 1041). Counting that as one second of generation would spike the trace, and calling
        // it zero would punch a false lull into the trace at the start of every request — the
        // interval simply has no baseline for that slot.
        let mut t = Ticker::new();
        let flat = sample(0.0, 0.0);
        t.tick(Some(flat.clone()), vec![idle(0, 1041)]);
        t.tick(Some(flat.clone()), vec![busy(0, 1041, 2048)]);
        let m = t.model();
        assert_eq!(m.live_decode_tps, None, "residue must not be counted");
        assert_eq!(m.live_prefill_tps, None);

        // And when generation actually starts the counter restarts low; that tick is skipped
        // rather than being read as a negative rate.
        t.tick(Some(flat.clone()), vec![busy(0, 34, 15018)]);
        assert_eq!(t.model().live_decode_tps, Some(0.0));
        t.tick(Some(flat), vec![busy(0, 60, 15018)]);
        assert_eq!(t.model().live_decode_tps, Some(26.0));
    }

    #[test]
    fn going_idle_records_zero_and_holds_the_completed_figure() {
        let mut t = Ticker::new();
        t.tick(Some(sample(0.0, 0.0)), vec![busy(0, 0, 16)]);
        t.tick(Some(sample(0.0, 0.0)), vec![busy(0, 100, 16)]);
        // Request completes: the counters commit all at once and the slot goes idle.
        t.tick(Some(sample(100.0, 2.0)), vec![idle(0, 100)]);

        let m = t.model();
        assert!(!m.processing && m.is_idle());
        // The trace shows the lull truthfully...
        assert_eq!(m.decode_history().back(), Some(&Some(0.0)));
        // ...and the exact per-request rate is retained for the readout.
        assert_eq!(m.held.decode_tps, Some(50.0));
    }

    #[test]
    fn concurrent_slots_are_summed() {
        let mut t = Ticker::new();
        let flat = sample(0.0, 0.0);
        t.tick(Some(flat.clone()), vec![busy(0, 10, 16), busy(1, 5, 16)]);
        t.tick(Some(flat), vec![busy(0, 30, 16), busy(1, 20, 16)]);
        assert_eq!(t.model().live_decode_tps, Some(35.0), "20 + 15");
        assert_eq!(t.model().busy_slots(), 2);
    }


    #[test]
    fn a_slot_joining_does_not_blank_the_slots_already_generating() {
        // The newcomer has no baseline, but the slot beside it does. On a dispatcher running
        // several slots a request starts most ticks, so treating one slot's missing baseline as
        // the whole interval's would freeze the aggregate for as long as traffic keeps arriving.
        let mut t = Ticker::new();
        let flat = sample(0.0, 0.0);
        t.tick(Some(flat.clone()), vec![busy(0, 10, 16), idle(1, 1041)]);
        t.tick(Some(flat.clone()), vec![busy(0, 40, 16), idle(1, 1041)]);
        assert_eq!(t.model().live_decode_tps, Some(30.0));

        // Slot 1 picks up a request while slot 0 keeps generating: slot 0 is measured, and slot
        // 1 contributes neither its residual n_decoded nor its first prefill batch.
        t.tick(Some(flat), vec![busy(0, 90, 16), busy(1, 1041, 2048)]);
        let m = t.model();
        assert_eq!(m.live_decode_tps, Some(50.0), "slot 0 is still measurable");
        assert_eq!(m.live_prefill_tps, Some(0.0), "slot 1 has no prefill baseline yet");
        assert_eq!(m.busy_slots(), 2);
    }

    #[test]
    fn a_finishing_slot_still_contributes_its_closing_tokens() {
        // A slot that completed since the last read carries the counters its request ended on, so
        // the tokens it generated on the way out are measurable exactly once. Counting only the
        // slots still processing would shave the tail off every request, and with several slots
        // in flight a request completes every few ticks.
        let mut t = Ticker::new();
        let flat = sample(0.0, 0.0);
        t.tick(Some(flat.clone()), vec![busy(0, 10, 16), busy(1, 10, 16)]);
        t.tick(Some(flat.clone()), vec![busy(0, 40, 16), busy(1, 40, 16)]);
        assert_eq!(t.model().live_decode_tps, Some(60.0));

        // Slot 1 finishes 20 tokens later; slot 0 keeps going at its own rate.
        t.tick(Some(flat.clone()), vec![busy(0, 70, 16), idle(1, 60)]);
        let m = t.model();
        assert_eq!(m.live_decode_tps, Some(50.0), "30 from slot 0, 20 from slot 1");
        // Its prefill residue is *not* folded in: a slot that has left processing says nothing
        // about prefill, and an idle slot's `n_prompt_tokens_processed` is last-request noise.
        assert_eq!(m.live_prefill_tps, Some(0.0));

        // And exactly once: the next interval sees an idle slot with nothing left to give.
        t.tick(Some(flat), vec![busy(0, 100, 16), idle(1, 60)]);
        assert_eq!(t.model().live_decode_tps, Some(30.0));
    }

    #[test]
    fn each_slot_reads_its_own_decode_rate_and_a_starved_one_shows() {
        let mut t = Ticker::new();
        let flat = sample(0.0, 0.0);
        t.tick(Some(flat.clone()), vec![busy(0, 100, 500), busy(1, 50, 500)]);
        t.tick(Some(flat.clone()), vec![busy(0, 130, 500), busy(1, 80, 500)]);
        assert_eq!(t.model().slot_decode_tps(0), Some(30.0));
        assert_eq!(t.model().slot_decode_tps(1), Some(30.0));

        // Slot 1 stops moving while slot 0 carries on. A read where it stood still holds...
        t.tick(Some(flat.clone()), vec![busy(0, 160, 500), busy(1, 80, 500)]);
        assert_eq!(t.model().slot_decode_tps(1), Some(30.0), "held, not a zero it never measured");
        // ...and the token that finally lands is rated over the whole wait: starved, and it shows.
        t.tick(Some(flat.clone()), vec![busy(0, 190, 500), busy(1, 81, 500)]);
        let m = t.model();
        assert_eq!(m.slot_decode_tps(0), Some(30.0));
        assert_eq!(m.slot_decode_tps(1), Some(0.5), "one token over two seconds");
        assert_eq!(m.live_decode_tps, Some(31.0), "the aggregate alone would hide it");

        // A stalled read keeps every slot's baseline; the next one rates over both seconds.
        t.stalled_tick();
        t.tick(Some(flat), vec![busy(0, 250, 500), busy(1, 141, 500)]);
        assert_eq!(t.model().slot_decode_tps(0), Some(30.0));
        assert_eq!(t.model().slot_decode_tps(1), Some(30.0));
    }

    #[test]
    fn a_slot_has_no_rate_until_it_is_seen_generating() {
        let mut t = Ticker::new();
        let flat = sample(0.0, 0.0);
        t.tick(Some(flat.clone()), vec![idle(0, 1041)]);
        // Entering a request with the last one's 1041 still on it: nothing to diff against.
        t.tick(Some(flat.clone()), vec![busy(0, 1041, 0)]);
        assert_eq!(t.model().slot_decode_tps(0), None);
        // Prefilling: a baseline now, but no decode to rate.
        t.tick(Some(flat.clone()), vec![busy(0, 1041, 2048)]);
        assert_eq!(t.model().slot_decode_tps(0), None);
        // Generation starts and the counter drops to the new request's count: still no span.
        t.tick(Some(flat.clone()), vec![busy(0, 5, 2048)]);
        assert_eq!(t.model().slot_decode_tps(0), None);
        t.tick(Some(flat.clone()), vec![busy(0, 35, 2048)]);
        assert_eq!(t.model().slot_decode_tps(0), Some(30.0));
        // Finished: the slot leaves the active set and its rate with it.
        t.tick(Some(flat), vec![idle(0, 40)]);
        assert_eq!(t.model().slot_decode_tps(0), None);
    }

    #[test]
    fn counter_reset_breaks_the_series_instead_of_going_negative() {
        let mut t = Ticker::new();
        t.tick(Some(sample(0.0, 0.0)), vec![busy(0, 0, 16)]);
        t.tick(Some(sample(100.0, 10.0)), vec![busy(0, 100, 16)]);
        assert_eq!(t.model().rates.decode_tps, Some(10.0));

        // The child restarted: counters back near zero.
        t.tick(Some(sample(5.0, 0.5)), vec![busy(0, 5, 16)]);
        let m = t.model();
        // A reset leaves the interval unmeasured, so the trace repeats rather than inventing a
        // rate across two different processes.
        assert_eq!(m.decode_history().back(), Some(&Some(100.0)));
        assert!(m.rates.decode_tps.is_none());
        assert_eq!(m.held.decode_tps, None, "held readings describe a process that is gone");

        // The next interval re-baselines cleanly off the post-reset counters.
        t.tick(Some(sample(25.0, 2.5)), vec![busy(0, 25, 16)]);
        assert_eq!(t.model().rates.decode_tps, Some(10.0));
    }

    #[test]
    fn tokens_per_decode_spans_the_whole_session() {
        let mut t = Ticker::new();
        let s = |pred: f64, dec: f64| Sample { predicted_tokens: pred, n_decode: dec, ..Sample::default() };
        t.tick(Some(s(0.0, 0.0)), vec![]);
        t.tick(Some(s(0.0, 124.0)), vec![]); // decoding; tokens not committed yet
        t.tick(Some(s(300.0, 137.0)), vec![]); // request completes, tokens land
        let v = t.model().tokens_per_decode.unwrap();
        // Not 300/13 = 23.08, which a tick-to-tick delta would produce.
        assert!((v - 300.0 / 137.0).abs() < 1e-9, "got {v}");
    }

    #[test]
    fn history_accumulates_across_ticks_and_is_capped() {
        // Regression: identity was once keyed on `created`, which this build sets to the response
        // wall-clock rather than a load time — so every tick looked like a new model.
        let cfg = Config::from_toml_str("history = 4\n").unwrap();
        let mut t = Ticker::with(&cfg);
        for i in 0..10 {
            t.tick(Some(sample(0.0, 0.0)), vec![busy(0, i * 10, 16)]);
        }
        assert_eq!(t.app.servers[0].models.len(), 1, "one model, not ten");
        assert_eq!(t.model().decode_history().len(), 4);
        assert_eq!(t.model().live_decode_tps, Some(10.0));
    }

    #[test]
    fn unloaded_models_disappear_and_health_is_tracked() {
        let mut t = Ticker::new();
        t.tick(Some(sample(0.0, 0.0)), vec![busy(0, 0, 16)]);
        assert_eq!(t.app.servers[0].loaded_count(), 1);
        assert_eq!(t.app.servers[0].health, Health::Up);

        t.app.apply(ServerSnapshot { index: 0, health: Ok(()), total_models: 5, pending: Vec::new(), models: Vec::new() });
        assert_eq!(t.app.servers[0].loaded_count(), 0);
        assert_eq!(t.app.servers[0].total_models, 5);

        t.app.apply(ServerSnapshot {
            index: 0,
            health: Err("connection refused".to_string()),
            total_models: 0,
            pending: Vec::new(),
            models: Vec::new(),
        });
        assert!(matches!(t.app.servers[0].health, Health::Down(_)));
    }

    fn down(index: usize) -> ServerSnapshot {
        ServerSnapshot {
            index,
            health: Err("operation timed out".to_string()),
            total_models: 0,
            pending: Vec::new(),
            models: Vec::new(),
        }
    }

    #[test]
    fn a_failed_poll_keeps_the_panes_and_their_history() {
        let mut t = Ticker::new();
        t.tick(Some(sample(0.0, 0.0)), vec![busy(0, 0, 16)]);
        t.tick(Some(sample(100.0, 2.0)), vec![busy(0, 30, 16)]);
        let history = t.model().decode_history().clone();
        assert_eq!(t.model().live_decode_tps, Some(30.0));

        // One `/health` timeout used to rebuild the list from an empty inventory.
        t.app.apply(down(0));
        let s = &t.app.servers[0];
        assert!(matches!(s.health, Health::Down(_)));
        assert_eq!(s.loaded_count(), 1, "the pane survives");
        assert_eq!(s.total_models, 5, "and so does the inventory count");
        let since = s.down_since.expect("the outage is timed");
        let m = t.model();
        assert_eq!(m.decode_history(), &history, "the trace survives");
        assert_eq!(m.held.decode_tps, Some(50.0), "the held reading survives");
        // Nothing about it is live any more.
        assert!(!m.processing && m.live_decode_tps.is_none());

        t.app.apply(down(0));
        assert_eq!(t.app.servers[0].down_since, Some(since), "timed from the first failure");

        // It answers again: the baseline from before the outage is still there, so the first
        // read rates the request across it — 60 tokens over the 2 s since the last read landed.
        t.n += 1;
        t.tick(Some(sample(100.0, 2.0)), vec![busy(0, 90, 16)]);
        let s = &t.app.servers[0];
        assert_eq!(s.health, Health::Up);
        assert_eq!(s.down_since, None);
        assert_eq!(t.model().live_decode_tps, Some(30.0));
    }

    #[test]
    fn the_next_inventory_that_answers_reconciles_the_kept_panes() {
        let mut t = Ticker::new();
        t.tick(Some(sample(0.0, 0.0)), vec![busy(0, 0, 16)]);
        t.app.apply(down(0));
        assert!(t.app.unload_targets().is_empty(), "a kept pane is not something to unload");
        t.app.open_picker();
        assert!(t.app.notice.as_ref().unwrap().text.contains("unreachable"));
        // Unloaded while it was unreachable: gone on the first poll that can say so.
        t.app.apply(snapshot(0, &[]));
        assert_eq!(t.app.servers[0].loaded_count(), 0);
    }

    #[test]
    fn a_pending_model_keeps_its_first_sighting_until_its_phase_changes() {
        let mut app = App::new(&Config::fixture());
        let with = |phase| {
            let mut snap = snapshot(0, &[]);
            snap.pending = vec![PendingModel { id: "big".into(), phase, n_ctx: Some(262_144) }];
            snap
        };
        app.apply(with(Phase::Loading));
        let first = app.servers[0].pending[0].since;
        app.apply(with(Phase::Loading));
        assert_eq!(app.servers[0].pending[0].since, first, "still the same load");
        std::thread::sleep(Duration::from_millis(2));
        app.apply(with(Phase::Failed { exit_code: Some(1) }));
        assert!(app.servers[0].pending[0].since > first, "a new state starts its own clock");
        // Loaded: it leaves the pending list and gets a pane instead.
        app.apply(snapshot(0, &["big"]));
        assert!(app.servers[0].pending.is_empty());
        assert_eq!(app.servers[0].loaded_count(), 1);
    }

    fn with_build(index: usize, build: &str) -> ServerSnapshot {
        let mut snap = snapshot(index, &["m"]);
        snap.models[0].props = Some(Props {
            total_slots: 1,
            model_ftype: String::new(),
            build_info: build.to_string(),
            endpoint_metrics: true,
            endpoint_slots: true,
        });
        snap
    }

    #[test]
    fn the_title_build_needs_every_llama_dispatcher_to_agree() {
        let mut app = App::new(&Config::fixture());
        app.apply(with_build(0, "b12858-bf062c601"));
        // vulkan hasn't reported: rocm's build can't be claimed for it.
        assert_eq!(app.common_build(), None);
        assert_eq!(app.chip_build(&app.servers[0]), Some("b12858"));
        assert_eq!(app.chip_build(&app.servers[1]), None);

        app.apply(with_build(1, "b12858-bf062c601"));
        assert_eq!(app.common_build(), Some("b12858-bf062c601"), "loom has no build to disagree");
        assert!(app.servers.iter().all(|s| app.chip_build(s).is_none()));

        // vulkan upgraded: each chip carries its own.
        app.apply(with_build(1, "b13001-0123abc"));
        assert_eq!(app.common_build(), None);
        assert_eq!(app.chip_build(&app.servers[0]), Some("b12858"));
        assert_eq!(app.chip_build(&app.servers[1]), Some("b13001"));

        // Same tag, different commits: the tag alone wouldn't tell them apart.
        app.apply(with_build(1, "b12858-0123abc"));
        assert_eq!(app.chip_build(&app.servers[1]), Some("b12858-0123abc"));

        // The build outlives the model that reported it.
        app.apply(snapshot(1, &[]));
        assert_eq!(app.servers[1].build.as_deref(), Some("b12858-0123abc"));
    }

    #[test]
    fn every_busy_slot_gets_a_bar_fullest_first() {
        // `slots 2/4` in the row above counts the busy slots, so rendering only one of them
        // contradicts it.
        let mut t = Ticker::new();
        t.tick(Some(sample(0.0, 0.0)), vec![busy(0, 10, 100), busy(2, 10, 900), idle(1, 9000)]);
        let m = t.model();
        assert_eq!(m.busy_slots(), 2);
        assert_eq!(m.active_slots().iter().map(|s| s.id).collect::<Vec<_>>(), vec![2, 0]);
    }

    #[test]
    fn context_fill_tracks_the_busiest_processing_slot() {
        let mut t = Ticker::new();
        t.tick(Some(sample(0.0, 0.0)), vec![busy(0, 100, 500), idle(1, 9000)]);
        // 500 prefilled + 100 generated, and the idle slot's residue is ignored.
        let active = t.model().active_slots();
        assert_eq!(active.len(), 1, "the idle slot's residue is not occupancy");
        assert_eq!(active[0].context_fill(), Some((600, 4096)));
        assert_eq!(active[0].id, 0);
    }

    #[test]
    fn scroll_is_clamped_to_the_rendered_content() {
        let mut app = App::new(&Config::fixture());
        app.content_height = 40;
        app.viewport_height = 10;
        app.scroll_by(1000);
        assert_eq!(app.scroll, 30);
        app.scroll_by(-5);
        assert_eq!(app.scroll, 25);
        app.scroll_by(-1000);
        assert_eq!(app.scroll, 0);
        app.scroll_to_bottom();
        assert_eq!(app.scroll, 30);
        // Models unload, content shrinks below the current offset.
        app.content_height = 12;
        app.clamp_scroll();
        assert_eq!(app.scroll, 2);
        app.content_height = 5;
        app.clamp_scroll();
        assert_eq!(app.scroll, 0);
    }

    #[test]
    fn a_snapshot_for_an_unknown_server_is_ignored() {
        let mut app = App::new(&Config::fixture());
        app.apply(ServerSnapshot {
            index: 99,
            health: Ok(()),
            total_models: 1,
            pending: Vec::new(),
            models: vec![ModelScrape {
                id: "m".to_string(),
                at: Instant::now(),
                meta: None,
                sample: Some(sample(1.0, 1.0)),
                slots: Some(Vec::new()),
                props: None,
                memory: None,
                loom: None,
                error: None,
                stalled: false,
            }],
        });
        assert!(app.servers.iter().all(|s| s.models.is_empty()));
    }

    // ------------------------------------------------------------------------------------------
    // Unload
    // ------------------------------------------------------------------------------------------

    fn snapshot(index: usize, ids: &[&str]) -> ServerSnapshot {
        ServerSnapshot {
            index,
            health: Ok(()),
            total_models: 9,
            pending: Vec::new(),
            models: ids
                .iter()
                .map(|id| ModelScrape {
                    id: (*id).to_string(),
                    at: Instant::now(),
                    meta: None,
                    sample: None,
                    slots: Some(Vec::new()),
                    props: None,
                    memory: None,
                    loom: None,
                    error: None,
                    stalled: false,
                })
                .collect(),
        }
    }

    #[test]
    fn unload_targets_flatten_every_dispatcher_in_body_order() {
        let mut app = App::new(&Config::fixture());
        app.apply(snapshot(0, &["a", "b"]));
        app.apply(snapshot(1, &["c"]));

        let got: Vec<(usize, &str)> = app
            .unload_targets()
            .iter()
            .map(|t| (t.server, t.model.id.as_str()))
            .collect();
        // The `server` a row carries has to be the index the scrapers and the unloader key on —
        // it is what routes the POST at the right dispatcher.
        assert_eq!(got, vec![(0, "a"), (0, "b"), (1, "c")]);
    }

    #[test]
    fn an_unload_result_becomes_a_notice_and_ages_out() {
        let mut app = App::new(&Config::fixture());
        app.apply_unload(&UnloadOutcome {
            server: 0,
            id: "a".to_string(),
            result: Ok(Unloaded::Done),
        });
        let notice = app.notice.clone().expect("a finished unload says so");
        assert_eq!(notice.kind, NoticeKind::Done);
        assert!(notice.text.contains("unloaded a"));

        // Still on screen a second later, gone once it has had its time.
        app.notice.as_mut().unwrap().at = Instant::now() - Duration::from_secs(1);
        app.expire_notice();
        assert!(app.notice.is_some());
        app.notice.as_mut().unwrap().at = Instant::now() - Duration::from_secs(60);
        app.expire_notice();
        assert!(app.notice.is_none());
    }

    #[test]
    fn a_failure_outlives_a_glance_away() {
        let mut app = App::new(&Config::fixture());
        app.apply_unload(&UnloadOutcome {
            server: 0,
            id: "a".to_string(),
            result: Err("connection refused".to_string()),
        });
        assert_eq!(app.notice.as_ref().unwrap().kind, NoticeKind::Failed);
        // An error is the one thing worth reading twice, so it must still be there long after a
        // `Done` would have cleared.
        app.notice.as_mut().unwrap().at = Instant::now() - Duration::from_secs(10);
        app.expire_notice();
        assert!(app.notice.is_some());
    }

    #[test]
    fn an_already_unloaded_id_reads_as_done_not_as_a_failure() {
        // Racing another client to the same unload leaves the user exactly where they wanted.
        let mut app = App::new(&Config::fixture());
        app.apply_unload(&UnloadOutcome {
            server: 0,
            id: "a".to_string(),
            result: Ok(Unloaded::NotLoaded),
        });
        let notice = app.notice.as_ref().unwrap();
        assert_eq!(notice.kind, NoticeKind::Done);
        assert!(notice.text.contains("already unloaded"));
    }

    #[test]
    fn a_timed_out_unload_is_still_running_not_failed() {
        // The router serialises the unload behind the request in flight; a silent deadline is not
        // a rejection, and reporting one would be a lie the next tick corrects.
        let mut app = App::new(&Config::fixture());
        app.apply_unload(&UnloadOutcome {
            server: 0,
            id: "a".to_string(),
            result: Ok(Unloaded::TimedOut),
        });
        assert_eq!(app.notice.as_ref().unwrap().kind, NoticeKind::Pending);
    }

    #[test]
    fn a_queued_unload_carries_the_dispatcher_index() {
        let mut app = App::new(&Config::fixture());
        app.queue_unload(1, "a".to_string());
        assert_eq!(app.outbox.len(), 1);
        assert_eq!(app.outbox[0].server, 1);
        assert_eq!(app.notice.as_ref().unwrap().kind, NoticeKind::Pending);
    }

    // ------------------------------------------------------------------------------------------
    // GPU
    // ------------------------------------------------------------------------------------------

    fn gpu(busy: u8) -> GpuSample {
        GpuSample { card: "card1".into(), busy: Some(busy), ..Default::default() }
    }

    /// Every default dispatcher has answered with nothing resident.
    fn quiet_app() -> App {
        let mut app = App::new(&Config::fixture());
        for i in 0..app.servers.len() {
            app.apply(snapshot(i, &[]));
        }
        app
    }

    /// One GPU read a second, re-polling every dispatcher in between unless `poll` says not to.
    fn feed(app: &mut App, base: Instant, secs: std::ops::Range<u64>, busy: u8, poll: bool) {
        for s in secs {
            if poll {
                for i in 0..app.servers.len() {
                    let ids: Vec<String> =
                        app.servers[i].models.iter().map(|m| m.id.clone()).collect();
                    let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
                    app.apply(snapshot(i, &ids));
                }
            }
            app.apply_gpu(gpu(busy), base + Duration::from_secs(s));
        }
    }

    fn alarm(app: &App) -> Option<Duration> {
        app.gpu.as_ref().and_then(|g| g.pegged_for)
    }

    #[test]
    fn a_gpu_pegged_while_nothing_serves_is_flagged_after_the_hold() {
        let mut app = quiet_app();
        let t0 = Instant::now();
        feed(&mut app, t0, 0..10, 100, true);
        assert_eq!(alarm(&app), None, "9 s pegged is inside the hold");
        feed(&mut app, t0, 10..12, 100, true);
        assert_eq!(alarm(&app), Some(Duration::from_secs(11)));
    }

    #[test]
    fn one_read_below_the_threshold_restarts_the_hold() {
        let mut app = quiet_app();
        let t0 = Instant::now();
        feed(&mut app, t0, 0..9, 100, true);
        feed(&mut app, t0, 9..10, 2, true);
        feed(&mut app, t0, 10..20, 100, true);
        assert_eq!(alarm(&app), None, "the hold restarted at 10 s");
        feed(&mut app, t0, 20..21, 100, true);
        assert_eq!(alarm(&app), Some(PEG_HOLD));
    }

    #[test]
    fn a_busy_gpu_with_a_request_in_flight_is_not_an_alarm() {
        let mut app = quiet_app();
        let mut snap = snapshot(0, &["m"]);
        snap.models[0].slots = Some(vec![busy(0, 10, 100)]);
        app.apply(snap);
        assert!(app.servers[0].models[0].processing);
        // No re-polls: the busy model stays busy, and nothing goes stale inside STALE_READS...
        let t0 = Instant::now();
        for s in 0..3 {
            app.apply_gpu(gpu(100), t0 + Duration::from_secs(s * 5));
        }
        assert!(app.gpu.as_ref().unwrap().pegged_since.is_none());
    }

    #[test]
    fn a_loading_model_or_an_overdue_poll_is_not_quiet() {
        let t0 = Instant::now();

        let mut app = quiet_app();
        let mut snap = snapshot(0, &[]);
        snap.pending = vec![PendingModel { id: "big".into(), phase: Phase::Loading, n_ctx: None }];
        app.apply(snap);
        feed(&mut app, t0, 0..20, 100, false);
        assert_eq!(alarm(&app), None, "a model being loaded explains the GPU");

        // A dispatcher that stops answering is blocked on something — most likely a prefill
        // batch on an older build. Its last poll said idle, but that is no longer known.
        let mut app = quiet_app();
        feed(&mut app, t0, 0..20, 100, false);
        assert_eq!(alarm(&app), None);
        assert!(app.servers.iter().all(|s| !s.is_quiet()));
    }

    #[test]
    fn a_dispatcher_that_has_not_answered_yet_is_not_quiet() {
        let mut app = App::new(&Config::fixture());
        app.apply(snapshot(0, &[]));
        app.apply(snapshot(1, &[]));
        // Server 2 has never reported.
        let t0 = Instant::now();
        for s in 0..20 {
            app.apply(snapshot(0, &[]));
            app.apply(snapshot(1, &[]));
            app.apply_gpu(gpu(100), t0 + Duration::from_secs(s));
        }
        assert_eq!(alarm(&app), None);
    }

    #[test]
    fn an_unreadable_sample_hides_the_strip() {
        let mut app = quiet_app();
        app.apply_gpu(gpu(1), Instant::now());
        assert!(app.gpu.is_some());
        app.apply_gpu(GpuSample { card: "card1".into(), ..Default::default() }, Instant::now());
        assert!(app.gpu.is_none());
    }
}
