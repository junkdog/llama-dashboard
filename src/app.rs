//! Dashboard state and the derivations feeding the UI. No terminal IO lives here, so every
//! transition below is unit-testable in isolation.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

use crate::config::{Config, ServerConfig};
use crate::client::Unloaded;
use crate::metrics::{Rates, Sample, rates, tokens_per_decode};
use crate::models::{ModelMeta, Props, Slot};
use crate::scrape::ServerSnapshot;
use crate::trace::{Grid, Trace};
use crate::unload::{PendingUnload, UnloadOutcome};

pub struct App {
    pub servers: Vec<ServerState>,
    pub should_quit: bool,
    pub paused: bool,
    pub overlay: Overlay,
    /// The one transient message slot. `None` most of the time.
    pub notice: Option<Notice>,
    /// Chosen unloads waiting for `main` to hand them to the [`crate::unload::Unloader`].
    ///
    /// The indirection is not ceremony: it is what keeps `event` free of IO. Its test fixture is
    /// `Config::default()`, which points at the real loopback dispatchers, so a key handler that
    /// dialled directly would make `cargo test` fire live unloads at whatever is listening.
    pub outbox: Vec<PendingUnload>,
    pub scroll: u16,
    /// Rendered body height, published by the UI each frame so scrolling can be clamped.
    pub content_height: u16,
    pub viewport_height: u16,
    /// Shared by every trace, so one column is the same instant in every pane.
    grid: Grid,
}

pub struct ServerState {
    pub name: String,
    pub host_label: String,
    pub health: Health,
    /// Every real id in the inventory, loaded or not — the `1/5` in the status chip.
    pub total_models: usize,
    pub models: Vec<ModelState>,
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
    /// True while any slot is mid-request, which is when the live rates mean anything.
    pub processing: bool,
}

/// The two `/slots` counters that advance in real time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotCounters {
    decoded: i64,
    prefilled: u64,
}

impl App {
    pub fn new(cfg: &Config) -> Self {
        App {
            servers: cfg.servers.iter().map(ServerState::new).collect(),
            should_quit: false,
            paused: false,
            overlay: Overlay::None,
            notice: None,
            outbox: Vec::new(),
            scroll: 0,
            content_height: 0,
            viewport_height: 0,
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
        let Some(server) = self.servers.get_mut(snap.index) else {
            return;
        };
        server.health = match snap.health {
            Ok(()) => Health::Up,
            Err(e) => Health::Down(e),
        };
        server.total_models = snap.total_models;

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
            state.error = scrape.error;
            state.stalled = scrape.stalled;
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
    }

    /// The build string, taken from whichever model has reported `/props`. Uniform in practice —
    /// both dispatchers run the same binary.
    pub fn build_info(&self) -> Option<&str> {
        self.servers
            .iter()
            .flat_map(|s| &s.models)
            .filter_map(|m| m.props.as_ref())
            .map(|p| p.build_info.as_str())
            .find(|b| !b.is_empty())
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

    /// The loaded set of every dispatcher, flattened in body order.
    ///
    /// Rebuilt on demand rather than cached when the picker opens: the overlay stays up across
    /// ticks, and a cached list would go on offering ids that have since gone away.
    pub fn unload_targets(&self) -> Vec<UnloadTarget<'_>> {
        self.servers
            .iter()
            .enumerate()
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
            self.notice = Some(Notice::now("nothing is loaded", NoticeKind::Done));
        } else {
            self.overlay = Overlay::Picker { cursor: 0 };
        }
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
}

impl ServerState {
    fn new(cfg: &ServerConfig) -> Self {
        ServerState {
            name: cfg.name.clone(),
            host_label: cfg.host_label(),
            health: Health::Unknown,
            total_models: 0,
            models: Vec::new(),
        }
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
            processing: false,
        }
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
            }
            None => {
                // First read of a run, or the model reloaded: nothing comparable to measure.
                self.live_decode_tps = None;
                self.live_prefill_tps = None;
                self.prefill_pending_secs = 0.0;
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

    /// Resident but parked by `--sleep-idle-seconds`, as opposed to resident and serving.
    pub fn is_sleeping(&self) -> bool {
        self.props.as_ref().is_some_and(|p| p.is_sleeping)
    }

    /// Whether any slot is running speculative decoding.
    pub fn is_speculative(&self) -> bool {
        self.slots.iter().any(|s| s.speculative)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scrape::ModelScrape;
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
            Self::with(&Config::from_toml_str("bucket_ms = 1000\n").unwrap())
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
                models: vec![ModelScrape {
                    id: "m".to_string(),
                    at: self.base + Duration::from_secs(self.n),
                    meta: None,
                    sample,
                    slots,
                    props: None,
                    error: None,
                    stalled,
                }],
            });
        }

        fn model(&self) -> &ModelState {
            &self.app.servers[0].models[0]
        }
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

        t.app.apply(ServerSnapshot { index: 0, health: Ok(()), total_models: 5, models: Vec::new() });
        assert_eq!(t.app.servers[0].loaded_count(), 0);
        assert_eq!(t.app.servers[0].total_models, 5);

        t.app.apply(ServerSnapshot {
            index: 0,
            health: Err("connection refused".to_string()),
            total_models: 0,
            models: Vec::new(),
        });
        assert!(matches!(t.app.servers[0].health, Health::Down(_)));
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
        let mut app = App::new(&Config::default());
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
        let mut app = App::new(&Config::default());
        app.apply(ServerSnapshot {
            index: 99,
            health: Ok(()),
            total_models: 1,
            models: vec![ModelScrape {
                id: "m".to_string(),
                at: Instant::now(),
                meta: None,
                sample: Some(sample(1.0, 1.0)),
                slots: Some(Vec::new()),
                props: None,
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
            models: ids
                .iter()
                .map(|id| ModelScrape {
                    id: (*id).to_string(),
                    at: Instant::now(),
                    meta: None,
                    sample: None,
                    slots: Some(Vec::new()),
                    props: None,
                    error: None,
                    stalled: false,
                })
                .collect(),
        }
    }

    #[test]
    fn unload_targets_flatten_every_dispatcher_in_body_order() {
        let mut app = App::new(&Config::default());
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
        let mut app = App::new(&Config::default());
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
        let mut app = App::new(&Config::default());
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
        let mut app = App::new(&Config::default());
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
        let mut app = App::new(&Config::default());
        app.apply_unload(&UnloadOutcome {
            server: 0,
            id: "a".to_string(),
            result: Ok(Unloaded::TimedOut),
        });
        assert_eq!(app.notice.as_ref().unwrap().kind, NoticeKind::Pending);
    }

    #[test]
    fn a_queued_unload_carries_the_dispatcher_index() {
        let mut app = App::new(&Config::default());
        app.queue_unload(1, "a".to_string());
        assert_eq!(app.outbox.len(), 1);
        assert_eq!(app.outbox[0].server, 1);
        assert_eq!(app.notice.as_ref().unwrap().kind, NoticeKind::Pending);
    }
}
