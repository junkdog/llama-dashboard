//! One scraper thread per dispatcher, feeding the UI thread over an `mpsc` channel.
//!
//! No async runtime: a tick is a handful of loopback requests (at most one loaded model on a
//! `--models-max 1` dispatcher, four on the other), so `std::thread::scope` for the per-model
//! fan-out is enough and keeps `tokio` out of the tree entirely.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc::Sender};
use std::thread;
use std::time::{Duration, Instant};

use crate::client::{Scraped, ServerClient};
use crate::config::ServerConfig;
use crate::metrics::Sample;
use crate::models::{ModelEntry, Props, Slot};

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
}

/// A completed poll of one dispatcher.
pub struct ServerSnapshot {
    pub index: usize,
    /// `Ok` when `/health` answered; `Err` carries the message for the status chip.
    pub health: Result<(), String>,
    /// Every real id in the inventory (`DEFAULT` already dropped), loaded or not.
    pub total_models: usize,
    pub models: Vec<ModelScrape>,
}

/// One loaded model's scrape. `metrics` and `slots` are independently optional — a model can
/// support one endpoint and not the other.
pub struct ModelScrape {
    pub id: String,
    /// When the per-model endpoints were read, for wall-clock live rates.
    pub at: Instant,
    pub meta: Option<crate::models::ModelMeta>,
    pub sample: Option<Sample>,
    pub slots: Vec<Slot>,
    pub props: Option<Props>,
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
                models: Vec::new(),
            });
            return;
        }
    };

    // `/props` is static per model, so it is fetched once when a model appears in the loaded set
    // and dropped when it leaves — not re-fetched every tick.
    let mut props_cache: Vec<(String, Props)> = Vec::new();

    while !control.quit.load(Ordering::Relaxed) {
        if !control.paused.load(Ordering::Relaxed) {
            let snapshot = poll_once(index, &client, &mut props_cache);
            if tx.send(snapshot).is_err() {
                return; // UI is gone.
            }
        }
        sleep_until_tick(control, interval);
    }
}

/// Sleep out the interval in short steps so pause, refresh and quit stay responsive.
fn sleep_until_tick(control: &Control, interval: Duration) {
    const STEP: Duration = Duration::from_millis(50);
    let deadline = Instant::now() + interval;
    let seen = control.refresh.load(Ordering::Relaxed);
    while Instant::now() < deadline {
        thread::sleep(STEP.min(deadline.saturating_duration_since(Instant::now())));
        if control.quit.load(Ordering::Relaxed)
            || control.refresh.load(Ordering::Relaxed) != seen
        {
            return;
        }
    }
}

fn poll_once(
    index: usize,
    client: &ServerClient,
    props_cache: &mut Vec<(String, Props)>,
) -> ServerSnapshot {
    if let Err(e) = client.health() {
        return ServerSnapshot {
            index,
            health: Err(format!("{e:#}")),
            total_models: 0,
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
                models: Vec::new(),
            };
        }
    };
    let total_models = inventory.len();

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

    ServerSnapshot { index, health: Ok(()), total_models, models }
}

fn scrape_model(client: &ServerClient, entry: &ModelEntry) -> ModelScrape {
    let mut error = None;
    let mut stalled = false;
    let mut note = |e: anyhow::Error| {
        if error.is_none() {
            error = Some(format!("{e:#}"));
        }
    };

    let sample = match client.metrics(&entry.id) {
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
    let slots = match client.slots(&entry.id) {
        Ok(Scraped::Ok(s)) => s,
        Ok(Scraped::NotLoaded) => Vec::new(),
        Ok(Scraped::TimedOut) => {
            stalled = true;
            Vec::new()
        }
        Err(e) => {
            note(e);
            Vec::new()
        }
    };

    ModelScrape {
        id: entry.id.clone(),
        at: Instant::now(),
        meta: entry.meta.clone(),
        sample,
        slots,
        props: None,
        error,
        stalled,
    }
}
