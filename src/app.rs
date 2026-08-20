//! Dashboard state and the derivations feeding the UI. No terminal IO lives here, so every
//! transition below is unit-testable in isolation.

use std::collections::VecDeque;

use crate::config::{Config, ServerConfig};
use crate::metrics::{Rates, Sample, rates, tokens_per_decode};
use crate::models::{ModelMeta, Props, Slot};
use crate::scrape::ServerSnapshot;

pub struct App {
    pub servers: Vec<ServerState>,
    pub should_quit: bool,
    pub paused: bool,
    pub show_help: bool,
    pub scroll: u16,
    /// Rendered body height, published by the UI each frame so scrolling can be clamped.
    pub content_height: u16,
    pub viewport_height: u16,
    history: usize,
}

pub struct ServerState {
    pub name: String,
    pub host_label: String,
    pub health: Health,
    /// Every real id in the inventory, loaded or not — the `1/5` in the status chip.
    pub total_models: usize,
    pub models: Vec<ModelState>,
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
    /// `None` marks a break in the series — the first tick, or a counter reset — and renders as a
    /// gap rather than a fake zero.
    pub decode_history: VecDeque<Option<f64>>,
    pub prefill_history: VecDeque<Option<f64>>,
    history: usize,
}

impl App {
    pub fn new(cfg: &Config) -> Self {
        App {
            servers: cfg.servers.iter().map(ServerState::new).collect(),
            should_quit: false,
            paused: false,
            show_help: false,
            scroll: 0,
            content_height: 0,
            viewport_height: 0,
            history: cfg.history,
        }
    }

    /// Merge a completed poll into state, preserving per-model history across ticks.
    pub fn apply(&mut self, snap: ServerSnapshot) {
        let history = self.history;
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
                None => ModelState::new(&scrape.id, history),
            };
            state.meta = scrape.meta;
            state.props = scrape.props;
            state.slots = scrape.slots;
            state.error = scrape.error;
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
    fn new(id: &str, history: usize) -> Self {
        ModelState {
            id: id.to_string(),
            meta: None,
            props: None,
            slots: Vec::new(),
            error: None,
            prev: None,
            baseline: None,
            cur: None,
            tokens_per_decode: None,
            rates: Rates::default(),
            held: Rates::default(),
            decode_history: VecDeque::new(),
            prefill_history: VecDeque::new(),
            history,
        }
    }

    /// Fold one scrape into the series.
    ///
    /// A counter reset re-baselines and records a gap; an interval where nothing was decoded
    /// records a truthful zero, so the trace shows activity rather than pretending the last rate
    /// persisted.
    fn push_sample(&mut self, sample: Sample) {
        match self.prev.as_ref().and_then(|p| rates(p, &sample)) {
            Some(r) => {
                self.held.hold(&r);
                push_capped(&mut self.decode_history, Some(r.decode_tps.unwrap_or(0.0)), self.history);
                push_capped(&mut self.prefill_history, Some(r.prefill_tps.unwrap_or(0.0)), self.history);
                self.rates = r;
            }
            None => {
                // Either the first sample of a run, or a reset. Both are breaks in the series.
                push_capped(&mut self.decode_history, None, self.history);
                push_capped(&mut self.prefill_history, None, self.history);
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

    /// True when the most recent interval produced no decoding at all.
    pub fn is_idle(&self) -> bool {
        self.rates.decode_tps.is_none()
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

    /// The processing slot with the most context in play — the one worth showing a bar for.
    ///
    /// Idle slots are excluded deliberately: they retain the previous request's counters, so
    /// including them would report occupancy for a slot that finished long ago.
    pub fn active_slot(&self) -> Option<&Slot> {
        self.slots
            .iter()
            .filter(|s| s.is_processing)
            .max_by_key(|s| s.context_fill().map_or(0, |(used, _)| used))
    }

    /// Quantisation, from `/props` when it has arrived and the inventory meta otherwise.
    pub fn ftype(&self) -> Option<&str> {
        self.props
            .as_ref()
            .map(|p| p.model_ftype.as_str())
            .or_else(|| self.meta.as_ref().map(|m| m.ftype.as_str()))
            .filter(|s| !s.is_empty())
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

fn push_capped(buf: &mut VecDeque<Option<f64>>, v: Option<f64>, cap: usize) {
    if buf.len() == cap {
        buf.pop_front();
    }
    buf.push_back(v);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scrape::ModelScrape;

    fn sample(predicted: f64, predicted_secs: f64) -> Sample {
        Sample {
            predicted_tokens: predicted,
            predicted_seconds: predicted_secs,
            ..Sample::default()
        }
    }

    fn snapshot(index: usize, id: &str, sample: Option<Sample>) -> ServerSnapshot {
        ServerSnapshot {
            index,
            health: Ok(()),
            total_models: 5,
            models: vec![ModelScrape {
                id: id.to_string(),
                meta: None,
                sample,
                slots: Vec::new(),
                props: None,
                error: None,
            }],
        }
    }

    fn app() -> App {
        App::new(&Config::default())
    }

    #[test]
    fn first_sample_records_a_gap_then_rates_follow() {
        let mut app = app();
        app.apply(snapshot(0, "m", Some(sample(0.0, 0.0))));
        let m = &app.servers[0].models[0];
        // Nothing to difference against yet.
        assert_eq!(m.decode_history.as_slices().0, &[None]);
        assert!(m.rates.decode_tps.is_none());

        app.apply(snapshot(0, "m", Some(sample(100.0, 10.0))));
        let m = &app.servers[0].models[0];
        assert_eq!(m.rates.decode_tps, Some(10.0));
        assert_eq!(m.decode_history.len(), 2);
        assert_eq!(m.decode_history[1], Some(10.0));
        assert_eq!(m.held.decode_tps, Some(10.0));
    }

    #[test]
    fn idle_interval_records_zero_but_holds_the_last_rate() {
        let mut app = app();
        app.apply(snapshot(0, "m", Some(sample(0.0, 0.0))));
        app.apply(snapshot(0, "m", Some(sample(100.0, 10.0))));
        // Nothing decoded this tick.
        app.apply(snapshot(0, "m", Some(sample(100.0, 10.0))));
        let m = &app.servers[0].models[0];
        assert!(m.is_idle());
        // The trace shows the lull truthfully...
        assert_eq!(m.decode_history.back(), Some(&Some(0.0)));
        // ...while the label can still say what it was last doing.
        assert_eq!(m.held.decode_tps, Some(10.0));
    }

    #[test]
    fn tokens_per_decode_spans_the_whole_session() {
        let mut app = app();
        let s = |pred: f64, dec: f64| Sample {
            predicted_tokens: pred,
            n_decode: dec,
            ..Sample::default()
        };
        app.apply(snapshot(0, "m", Some(s(0.0, 0.0))));
        app.apply(snapshot(0, "m", Some(s(0.0, 124.0)))); // decoding, tokens not committed yet
        app.apply(snapshot(0, "m", Some(s(300.0, 137.0)))); // request completes, tokens land
        let v = app.servers[0].models[0].tokens_per_decode.unwrap();
        // Not 300/13 = 23.08, which a tick-to-tick delta would produce.
        assert!((v - 300.0 / 137.0).abs() < 1e-9, "got {v}");
    }

    #[test]
    fn held_values_are_cleared_by_a_reset() {
        let mut app = app();
        app.apply(snapshot(0, "m", Some(sample(0.0, 0.0))));
        app.apply(snapshot(0, "m", Some(sample(100.0, 10.0))));
        assert_eq!(app.servers[0].models[0].held.decode_tps, Some(10.0));
        // The counters restarted: the held reading describes a process that no longer exists.
        app.apply(snapshot(0, "m", Some(sample(1.0, 0.1))));
        assert_eq!(app.servers[0].models[0].held.decode_tps, None);
    }

    #[test]
    fn counter_reset_breaks_the_series_instead_of_going_negative() {
        let mut app = app();
        app.apply(snapshot(0, "m", Some(sample(0.0, 0.0))));
        app.apply(snapshot(0, "m", Some(sample(100.0, 10.0))));
        // The child restarted in place: same load generation, counters back near zero.
        app.apply(snapshot(0, "m", Some(sample(5.0, 0.5))));
        let m = &app.servers[0].models[0];
        assert_eq!(m.decode_history.back(), Some(&None), "reset must record a gap");
        assert!(m.rates.decode_tps.is_none());
        // And the next interval re-baselines cleanly off the post-reset counters.
        app.apply(snapshot(0, "m", Some(sample(25.0, 2.5))));
        assert_eq!(app.servers[0].models[0].rates.decode_tps, Some(10.0));
    }

    #[test]
    fn history_accumulates_across_ticks() {
        // Regression: identity was once keyed on `created`, which this build sets to the response
        // wall-clock rather than a load time — so every tick looked like a new model and the
        // history never grew past one sample.
        let mut app = app();
        for i in 0..5 {
            app.apply(snapshot(0, "m", Some(sample(f64::from(i) * 100.0, f64::from(i) * 10.0))));
        }
        let m = &app.servers[0].models[0];
        assert_eq!(m.decode_history.len(), 5);
        assert_eq!(m.rates.decode_tps, Some(10.0));
    }

    #[test]
    fn history_is_capped_at_the_configured_depth() {
        let cfg = Config::from_toml_str("history = 3\n").unwrap();
        let mut app = App::new(&cfg);
        for i in 0..10 {
            app.apply(snapshot(0, "m", Some(sample(f64::from(i) * 10.0, f64::from(i)))));
        }
        assert_eq!(app.servers[0].models[0].decode_history.len(), 3);
    }

    #[test]
    fn unloaded_models_disappear_and_health_is_tracked() {
        let mut app = app();
        app.apply(snapshot(0, "m", Some(sample(0.0, 0.0))));
        assert_eq!(app.servers[0].loaded_count(), 1);
        assert_eq!(app.servers[0].health, Health::Up);

        app.apply(ServerSnapshot {
            index: 0,
            health: Ok(()),
            total_models: 5,
            models: Vec::new(),
        });
        assert_eq!(app.servers[0].loaded_count(), 0);
        assert_eq!(app.servers[0].total_models, 5);

        app.apply(ServerSnapshot {
            index: 0,
            health: Err("connection refused".to_string()),
            total_models: 0,
            models: Vec::new(),
        });
        assert!(matches!(app.servers[0].health, Health::Down(_)));
    }

    #[test]
    fn scroll_is_clamped_to_the_rendered_content() {
        let mut app = app();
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
        // Content that fits has nowhere to scroll.
        app.content_height = 5;
        app.clamp_scroll();
        assert_eq!(app.scroll, 0);
    }

    #[test]
    fn a_snapshot_for_an_unknown_server_is_ignored() {
        let mut app = app();
        app.apply(snapshot(99, "m", Some(sample(1.0, 1.0))));
        assert!(app.servers.iter().all(|s| s.models.is_empty()));
    }
}
