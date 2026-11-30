//! The dashboard's one write path: `POST /models/unload`.
//!
//! Deliberately its own module and its own thread. An unload must not ride a scraper thread: a
//! poll blocks for the length of a physical batch (measured at 8 s with another slot decoding) and
//! `scrape_loop` only reaches a drain point *between* polls, so a queued request would land
//! seconds after the keystroke — and the dispatcher most likely to need an unload is exactly the
//! one that is blocking. A paused scraper would never drain it at all. The unload itself blocks
//! too: the router serialises it behind whatever the model is doing.

use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use crate::client::{ServerClient, Unloaded};
use crate::config::{Backend, Config, ServerConfig};
use crate::scrape::Control;

/// One request, produced by `event` when a picker row is chosen and drained by `main`.
///
/// The id is carried by value rather than as a row: `App::apply` rebuilds the model list every
/// tick, so a row index handed across threads would retarget.
pub struct PendingUnload {
    /// Position in `cfg.servers`, which is also the position in `App::servers` and the `index`
    /// [`crate::app::App::apply`] routes on.
    pub server: usize,
    pub id: String,
}

/// What one request came back as.
pub struct UnloadOutcome {
    pub server: usize,
    pub id: String,
    pub result: Result<Unloaded, String>,
}

pub struct Unloader {
    /// Positionally aligned with `App::servers`, so an index is all a request has to carry.
    targets: Vec<ServerConfig>,
    tx: Sender<UnloadOutcome>,
}

impl Unloader {
    pub fn new(cfg: &Config) -> (Self, Receiver<UnloadOutcome>) {
        let (tx, rx) = mpsc::channel();
        (Unloader { targets: cfg.servers.clone(), tx }, rx)
    }

    /// Hand one request to a detached thread. Returns immediately, so the draw loop never waits on
    /// a POST that can take minutes.
    ///
    /// The thread is never joined: quitting mid-request cancels it if the bytes have not reached
    /// the kernel yet. That is a smaller cost than letting `q` block for [`UNLOAD_TIMEOUT`].
    pub fn spawn(&self, control: &Arc<Control>, req: PendingUnload) {
        // A stale index cannot dial anything. `App::servers` is built positionally from this same
        // list and neither is ever mutated, so this only fires if the two ever drift.
        let Some(cfg) = self.targets.get(req.server).cloned() else {
            return;
        };
        // `App::unload_targets` never offers a loom model; this is the second lock on the same
        // door, so the write path stays llama-server-only even if the picker ever drifts.
        if cfg.kind != Backend::Llama {
            let _ = self.tx.send(UnloadOutcome {
                server: req.server,
                id: req.id,
                result: Err("loom-serve models are read-only here".to_string()),
            });
            return;
        }
        let tx = self.tx.clone();
        let control = Arc::clone(control);
        let spawned = thread::Builder::new()
            .name(format!("unload-{}", cfg.name))
            .spawn(move || {
                // A fresh client per request. `ServerClient` is single-owner-per-thread everywhere
                // else in this crate and an unload is human-paced, so the build is cheaper than
                // the reasoning a shared one would cost.
                let result = ServerClient::new(&cfg)
                    .and_then(|c| c.unload(&req.id))
                    .map_err(|e| format!("{e:#}"));
                // Pull the disappearance forward instead of waiting out the interval. A scraper
                // already mid-poll misses this bump and catches up on the next tick; a *paused*
                // scraper ignores it entirely, and the notice is what tells the truth there.
                control.refresh();
                let _ = tx.send(UnloadOutcome { server: req.server, id: req.id, result });
            });
        if let Err(e) = spawned {
            let _ = self.tx.send(UnloadOutcome {
                server: req.server,
                id: String::new(),
                result: Err(format!("spawning the unload thread: {e}")),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_dispatcher_index_is_dropped_not_dialled() {
        // Nothing to dial, so nothing may be dialled — a stale index must not fall through to
        // some *other* dispatcher's config.
        let cfg = Config { servers: Vec::new(), ..Config::default() };
        let (unloader, rx) = Unloader::new(&cfg);
        unloader.spawn(
            &Arc::new(Control::default()),
            PendingUnload { server: 99, id: "ghost".to_string() },
        );
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn a_loom_target_is_refused_without_dialling() {
        // The default config's third server is loom-serve on loopback. Nothing may be sent to it:
        // the outcome comes back synchronously, from this thread, as a refusal.
        let cfg = Config::default();
        let loom = cfg.servers.iter().position(|s| s.kind == Backend::Loom).unwrap();
        let (unloader, rx) = Unloader::new(&cfg);
        unloader.spawn(
            &Arc::new(Control::default()),
            PendingUnload { server: loom, id: "thinkingmachines/Inkling-2-Mini".to_string() },
        );
        let outcome = rx.try_recv().expect("refused synchronously, before any thread");
        assert!(outcome.result.is_err());
    }
}
