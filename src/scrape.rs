//! One scraper thread per dispatcher, feeding the UI thread over an `mpsc` channel. A loom-serve
//! dispatcher is polled by [`poll_loom`] instead: one `/metrics` covers all of its models.
//!
//! No async runtime: a tick is a handful of loopback requests (at most one loaded model on a
//! `--models-max 1` dispatcher, four on the other), so `std::thread::scope` for the per-model
//! fan-out is enough and keeps `tokio` out of the tree entirely.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc::Sender};
use std::thread;
use std::time::{Duration, Instant};

use crate::client::{Scraped, ServerClient};
use crate::config::{Backend, ServerConfig};
use crate::loom::{self, LoomSample};
use crate::metrics::Sample;
use crate::models::{LoomModelEntry, ModelEntry, Phase, Props, Slot};
use crate::procmem::{self, ChildFinder, ChildKey};

/// Shared control surface for the scraper threads: pause, force-refresh, shutdown.
#[derive(Default)]
pub struct Control {
    paused: AtomicBool,
    /// Bumped to wake every sleeping thread for an immediate scrape.
    refresh: AtomicU64,
    quit: AtomicBool,
}

impl Control {
    pub fn toggle_pause(&self) -> bool {
        let now = !self.paused.load(Ordering::Relaxed);
        self.paused.store(now, Ordering::Relaxed);
        now
    }

    pub fn refresh(&self) {
        self.refresh.fetch_add(1, Ordering::Relaxed);
    }

    pub fn quit(&self) {
        self.quit.store(true, Ordering::Relaxed);
        self.refresh();
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    pub fn is_quit(&self) -> bool {
        self.quit.load(Ordering::Relaxed)
    }

    /// Sleep until `deadline` in short steps, so pause, refresh and quit stay responsive.
    pub fn sleep_until(&self, deadline: Instant) {
        const STEP: Duration = Duration::from_millis(50);
        let seen = self.refresh.load(Ordering::Relaxed);
        while Instant::now() < deadline {
            thread::sleep(STEP.min(deadline.saturating_duration_since(Instant::now())));
            if self.is_quit() || self.refresh.load(Ordering::Relaxed) != seen {
                return;
            }
        }
    }
}

/// A completed poll of one dispatcher.
pub struct ServerSnapshot {
    pub index: usize,
    /// `Ok` when `/health` answered; `Err` carries the message for the status chip.
    pub health: Result<(), String>,
    /// Every real id in the inventory (`DEFAULT` already dropped), loaded or not.
    pub total_models: usize,
    /// Models loading, sleeping, downloading or failed, in inventory order. Never scraped: each is
    /// a status line, and the GPU alarm reads "something is loading" off it.
    pub pending: Vec<PendingModel>,
    pub models: Vec<ModelScrape>,
}

/// An inventory entry in a transitional state, as the inventory reported it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingModel {
    pub id: String,
    pub phase: Phase,
    pub n_ctx: Option<u64>,
}

/// A model's GPU footprint. The two servers can't report the same thing: a llama-server model is a
/// process of its own, while loom serves every model from one process and one or more pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelMemory {
    /// GTT + VRAM resident in the llama-server child, from its DRM fdinfo: weights, KV cache and
    /// compute buffers together ([`crate::procmem`]).
    Process(u64),
    /// Committed storage of the loom pool the model is deployed in. `shared` when other ready
    /// models sit in the same pool, so the figure isn't this model's alone.
    Pool { bytes: u64, shared: bool },
}

impl ModelMemory {
    pub const fn bytes(self) -> u64 {
        match self {
            ModelMemory::Process(b) | ModelMemory::Pool { bytes: b, .. } => b,
        }
    }
}

/// One loaded model's scrape. `metrics` and `slots` are independently optional — a model can
/// support one endpoint and not the other.
pub struct ModelScrape {
    pub id: String,
    /// When the per-model endpoints were read, for wall-clock live rates.
    pub at: Instant,
    pub meta: Option<crate::models::ModelMeta>,
    pub sample: Option<Sample>,
    /// `None` when the endpoint did not answer at all, which is *not* the same as "no slots":
    /// llama-server will not service `/slots` until the physical batch it is chewing on finishes,
    /// so a long prefill routinely stalls it for seconds. Folding that in as an empty slot set
    /// would throw away the counters the next read has to diff against.
    pub slots: Option<Vec<Slot>>,
    pub props: Option<Props>,
    /// What the model holds on the GPU, when that can be read at all.
    pub memory: Option<ModelMemory>,
    /// Set on a loom-serve model in place of `sample`/`slots`/`props`, which stay `None` there.
    /// `None` on a loom model means its read didn't land this tick, exactly as `slots: None` does
    /// for llama-server.
    pub loom: Option<LoomSample>,
    /// A real failure worth showing, as opposed to a "not loaded" skip.
    pub error: Option<String>,
    /// A per-model endpoint timed out — the dispatcher is busy, almost always loading a model.
    /// Transient by nature, so it is decorated rather than reported as an error.
    pub stalled: bool,
}

/// Spawn one thread per configured dispatcher. Threads exit on [`Control::quit`].
pub fn spawn_all(
    servers: &[ServerConfig],
    control: &Arc<Control>,
    interval: Duration,
    tx: &Sender<ServerSnapshot>,
) -> Vec<thread::JoinHandle<()>> {
    servers
        .iter()
        .enumerate()
        .map(|(index, cfg)| {
            let cfg = cfg.clone();
            let control = Arc::clone(control);
            let tx = tx.clone();
            thread::Builder::new()
                .name(format!("scrape-{}", cfg.name))
                .spawn(move || scrape_loop(index, &cfg, &control, interval, &tx))
                .expect("spawning scraper thread")
        })
        .collect()
}

fn scrape_loop(
    index: usize,
    cfg: &ServerConfig,
    control: &Control,
    interval: Duration,
    tx: &Sender<ServerSnapshot>,
) {
    // A client that won't build is a permanent condition; report it once and stop.
    let client = match ServerClient::new(cfg) {
        Ok(c) => c,
        Err(e) => {
            let _ = tx.send(ServerSnapshot {
                index,
                health: Err(format!("{e:#}")),
                total_models: 0,
                pending: Vec::new(),
                models: Vec::new(),
            });
            return;
        }
    };

    // `/props` is static per model, so it is fetched once when a model appears in the loaded set
    // and dropped when it leaves — not re-fetched every tick.
    let mut props_cache: Vec<(String, Props)> = Vec::new();
    // Children are looked up in /proc only for a dispatcher on this machine.
    let mut finder = cfg.is_local().then(|| ChildFinder::new(procmem::PROC_ROOT));

    while !control.is_quit() {
        // The deadline is measured from the *start* of the tick, not from when the poll returns.
        // A busy model can hold its endpoints for seconds, and sleeping a full interval on top of
        // that stretched the period to `poll + interval` — enough for one dispatcher's trace to
        // fall visibly behind another's over the same wall-clock. An overrunning poll simply
        // re-ticks immediately, so the thread paces itself to whatever the server can serve.
        let deadline = Instant::now() + interval;
        if !control.is_paused() {
            let snapshot = match cfg.kind {
                Backend::Llama => poll_once(index, &client, &mut props_cache, finder.as_mut()),
                Backend::Loom => poll_loom(index, &client),
            };
            if tx.send(snapshot).is_err() {
                return; // UI is gone.
            }
        }
        control.sleep_until(deadline);
    }
}

fn poll_once(
    index: usize,
    client: &ServerClient,
    props_cache: &mut Vec<(String, Props)>,
    finder: Option<&mut ChildFinder>,
) -> ServerSnapshot {
    if let Err(e) = client.health() {
        return ServerSnapshot {
            index,
            health: Err(format!("{e:#}")),
            total_models: 0,
            pending: Vec::new(),
            models: Vec::new(),
        };
    }

    let inventory = match client.models() {
        Ok(v) => v,
        Err(e) => {
            return ServerSnapshot {
                index,
                health: Err(format!("{e:#}")),
                total_models: 0,
                pending: Vec::new(),
                models: Vec::new(),
            };
        }
    };
    let total_models = inventory.len();
    // Shown, never touched: a request to a sleeping child wakes it, and to an unloaded one loads it.
    let pending: Vec<PendingModel> = inventory
        .iter()
        .filter_map(|m| {
            Some(PendingModel { id: m.id.clone(), phase: m.phase()?, n_ctx: m.n_ctx() })
        })
        .collect();

    // Only loaded ids are touched. Scraping the rest would be pointless traffic at best, and the
    // whole autoload footgun at worst.
    let loaded: Vec<&ModelEntry> = inventory.iter().filter(|m| m.status.value.is_loaded()).collect();

    let models: Vec<ModelScrape> = thread::scope(|scope| {
        let handles: Vec<_> = loaded
            .iter()
            .map(|entry| scope.spawn(|| scrape_model(client, entry)))
            .collect();
        handles
            .into_iter()
            .filter_map(|h| h.join().ok())
            .collect()
    });

    // Attach cached /props, refreshing only when a model appears or is restarted.
    let mut models = models;
    for m in &mut models {
        match props_cache.iter().find(|(id, _)| id == &m.id) {
            Some((_, p)) => m.props = Some(p.clone()),
            None => {
                if let Ok(Scraped::Ok(p)) = client.props(&m.id) {
                    props_cache.push((m.id.clone(), p.clone()));
                    m.props = Some(p);
                }
            }
        }
    }
    // Drop entries for models that are no longer loaded, so the cache can't grow without bound.
    props_cache.retain(|(id, _)| models.iter().any(|m| &m.id == id));

    if let Some(finder) = finder {
        attach_process_memory(finder, &loaded, &mut models);
    }

    ServerSnapshot { index, health: Ok(()), total_models, pending, models }
}

/// Each loaded model's child, found by the `--alias`/`--port` its router launched it with, and
/// what that child holds on the GPU. A model whose child can't be found simply has no reading.
fn attach_process_memory(
    finder: &mut ChildFinder,
    loaded: &[&ModelEntry],
    models: &mut [ModelScrape],
) {
    let wanted: Vec<(&str, ChildKey)> = loaded
        .iter()
        .filter_map(|e| Some((e.id.as_str(), ChildKey::from_args(&e.status.args)?)))
        .collect();
    let pids = finder.find(&wanted, Instant::now());
    for ((id, _), pid) in wanted.iter().zip(pids) {
        if let Some(m) = models.iter_mut().find(|m| m.id == *id) {
            m.memory = pid.and_then(|p| finder.gpu_resident(p)).map(ModelMemory::Process);
        }
    }
}

fn scrape_model(client: &ServerClient, entry: &ModelEntry) -> ModelScrape {
    // Issued together, not one after the other. Both endpoints are answered between physical
    // batches, so against a model mid-prefill each one blocks for the length of a batch —
    // sequentially that is two batches of latency per tick, and half the samples in the traces.
    // Concurrently they wait out the same batch.
    let (metrics_read, slots_read) = thread::scope(|scope| {
        let metrics = scope.spawn(|| client.metrics(&entry.id));
        let slots = scope.spawn(|| client.slots(&entry.id));
        // A panicking child here is a bug in this crate, not a server condition.
        (
            metrics.join().expect("metrics scrape thread panicked"),
            slots.join().expect("slots scrape thread panicked"),
        )
    });

    let mut error = None;
    let mut stalled = false;
    let mut note = |e: anyhow::Error| {
        if error.is_none() {
            error = Some(format!("{e:#}"));
        }
    };

    let sample = match metrics_read {
        Ok(Scraped::Ok(body)) => Some(Sample::parse(&body)),
        // Raced with an unload — skip, don't surface.
        Ok(Scraped::NotLoaded) => None,
        Ok(Scraped::TimedOut) => {
            stalled = true;
            None
        }
        Err(e) => {
            note(e);
            None
        }
    };
    let slots = match slots_read {
        Ok(Scraped::Ok(s)) => Some(s),
        Ok(Scraped::NotLoaded) => None,
        Ok(Scraped::TimedOut) => {
            stalled = true;
            None
        }
        Err(e) => {
            note(e);
            None
        }
    };

    ModelScrape {
        id: entry.id.clone(),
        at: Instant::now(),
        meta: entry.meta.clone(),
        sample,
        slots,
        props: None,
        memory: None,
        loom: None,
        error,
        stalled,
    }
}

/// One tick against loom-serve: liveness, inventory, and a single `/metrics` read for every ready
/// model at once. There is no per-model fan-out to do — the server labels its series instead of
/// routing them — and nothing to cache, since `/props` has no loom counterpart.
fn poll_loom(index: usize, client: &ServerClient) -> ServerSnapshot {
    let down = |e: anyhow::Error| ServerSnapshot {
        index,
        health: Err(format!("{e:#}")),
        total_models: 0,
        pending: Vec::new(),
        models: Vec::new(),
    };
    if let Err(e) = client.health() {
        return down(e);
    }
    let inventory = match client.loom_models() {
        Ok(v) => v,
        Err(e) => return down(e),
    };
    let total_models = inventory.len();
    let pending: Vec<PendingModel> = inventory
        .iter()
        .filter_map(|m| {
            let n_ctx = Some(m.context_length).filter(|n| *n > 0);
            Some(PendingModel { id: m.id.clone(), phase: m.phase()?, n_ctx })
        })
        .collect();
    let ready: Vec<_> = inventory.into_iter().filter(LoomModelEntry::is_ready).collect();
    if ready.is_empty() {
        return ServerSnapshot { index, health: Ok(()), total_models, pending, models: Vec::new() };
    }

    let read = client.loom_metrics();
    let at = Instant::now();
    let (mut samples, failure, stalled) = match read {
        Ok(Scraped::Ok(body)) => (loom::parse(&body), None, false),
        Ok(Scraped::TimedOut) => (Default::default(), None, true),
        // `loom_metrics` never classifies a response as not-loaded; there is no such signal here.
        Ok(Scraped::NotLoaded) => (Default::default(), None, false),
        Err(e) => (Default::default(), Some(format!("{e:#}")), false),
    };
    // Every tick, not once: an `elastic` pool's commitment moves with activation. A failed read
    // only drops the figure — it is a header decoration, not worth an error row.
    let status = client.loom_status().ok();
    let pool_memory = |pool: &str| {
        let bytes = status.as_ref()?.committed(pool).filter(|b| *b > 0)?;
        let shared = ready.iter().filter(|e| e.loom.pool == pool).count() > 1;
        Some(ModelMemory::Pool { bytes, shared })
    };
    let memory: Vec<Option<ModelMemory>> =
        ready.iter().map(|e| pool_memory(&e.loom.pool)).collect();

    let models = ready
        .into_iter()
        .zip(memory)
        .map(|(entry, memory)| {
            let sample = samples.remove(&entry.id);
            // A ready model with no series at all means the `model` label isn't the id
            // `/v1/models` reports — say so rather than drawing a model that never moves.
            let error = failure.clone().or_else(|| {
                (sample.is_none() && !stalled)
                    .then(|| format!("/metrics has no series labelled model=\"{}\"", entry.id))
            });
            ModelScrape {
                meta: Some(entry.meta()),
                id: entry.id,
                at,
                sample: None,
                slots: None,
                props: None,
                memory,
                loom: sample,
                error,
                stalled,
            }
        })
        .collect();
    ServerSnapshot { index, health: Ok(()), total_models, pending, models }
}
