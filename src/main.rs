//! `llama-dashboard` — a Gruvbox-dark ratatui dashboard for llama-server throughput.
//!
//! Polls every configured dispatcher for its loaded models and shows live decode/prefill
//! throughput, MTP speculative-decode acceptance, slot occupancy and context fill. There is no
//! router-level aggregate `/metrics` (ggml-org/llama.cpp#19197), so one scrape is fanned out per
//! loaded model id.
//!
//! Polling is strictly read-only: every scrape is a GET carrying `autoload=false`, so it can never
//! load a model — and therefore never evict the resident one on a `--models-max 1` dispatcher.
//! `u` is the one deliberate write, and it only ever unloads.
//!
//! A `[[server]]` with `kind = "loom"` is AMD's loom-serve instead: one process, one `/metrics`
//! for every model, and nothing the dashboard will write to.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use ratatui::crossterm::event as term_event;

mod app;
mod client;
mod config;
mod event;
mod gpu;
mod loom;
mod metrics;
mod models;
mod procmem;
mod scrape;
mod theme;
mod trace;
mod ui;
mod unload;

use app::App;
use config::{Config, DEFAULT_CONFIG};
use scrape::Control;
use unload::Unloader;

/// UI poll granularity. Independent of the scrape cadence: keystrokes stay responsive even with a
/// slow `poll_interval_ms`.
const TICK: Duration = Duration::from_millis(100);

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args = Args::parse(std::env::args().skip(1))?;
    if args.help {
        print_usage();
        return Ok(());
    }
    if args.print_default_config {
        print!("{DEFAULT_CONFIG}");
        return Ok(());
    }

    let loaded = Config::load(args.config.as_ref())?;
    let cfg = loaded.config;
    if cfg.servers.is_empty() {
        bail!("no servers configured; see --print-default-config");
    }

    let control = Arc::new(Control::default());
    let (tx, rx) = mpsc::channel();
    let handles = scrape::spawn_all(
        &cfg.servers,
        &control,
        Duration::from_millis(cfg.poll_interval_ms),
        &tx,
    );
    // The scraper threads hold their own clones; dropping this one lets `recv` see a disconnect
    // if they all exit.
    drop(tx);

    // The write path. Its own channel rather than a `ServerSnapshot` field: an unload runs on a
    // detached thread at human pace, and routing it through `scrape` would couple two independent
    // cadences.
    let (unloader, unloaded) = Unloader::new(&cfg);

    // GPU telemetry, on its own channel for the same reason: sysfs reads share nothing with a
    // dispatcher poll. `None` when there is no card to read; the strip then never appears.
    let (gpu_tx, gpu_rx) = mpsc::channel();
    let gpu_handle = gpu::spawn(
        cfg.gpu.as_deref(),
        &control,
        Duration::from_millis(cfg.poll_interval_ms),
        gpu_tx,
    );

    let mut app = App::new(&cfg);
    if loaded.created
        && let Some(path) = &loaded.path
    {
        app.note_config_created(path);
    }
    let res = ratatui::run(|terminal| -> Result<()> {
        while !app.should_quit {
            terminal.draw(|frame| ui::render(frame, &mut app))?;

            // Drain everything the scrapers produced since the last frame.
            while let Ok(snapshot) = rx.try_recv() {
                app.apply(snapshot);
            }
            while let Ok(done) = unloaded.try_recv() {
                app.apply_unload(&done);
            }
            while let Ok(sample) = gpu_rx.try_recv() {
                app.apply_gpu(sample, Instant::now());
            }

            if term_event::poll(TICK)?
                && let Some(key) = term_event::read()?.as_key_press_event()
            {
                event::handle(&mut app, &control, key);
                // `event` never touches the network — it queues, and the POST is issued here.
                // That is what lets the key path be unit-tested with nothing listening.
                for req in app.outbox.drain(..) {
                    unloader.spawn(&control, req);
                }
                // Same for a kept theme: a few hundred bytes written in place, so on this thread.
                if let Some(id) = app.theme_save.take() {
                    let saved = match &loaded.path {
                        Some(path) => config::save_theme(path, id),
                        None => Err(anyhow::anyhow!("there is no config file to save it to")),
                    };
                    app.apply_theme_save(id, saved);
                }
            }
        }
        Ok(())
    });

    control.quit();
    for h in handles.into_iter().chain(gpu_handle) {
        let _ = h.join();
    }
    res
}

#[derive(Default)]
struct Args {
    config: Option<PathBuf>,
    print_default_config: bool,
    help: bool,
}

impl Args {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self> {
        let mut out = Args::default();
        let mut it = args;
        while let Some(a) = it.next() {
            match a.as_str() {
                "-h" | "--help" => out.help = true,
                "--print-default-config" => out.print_default_config = true,
                "--config" => {
                    let p = it.next().ok_or_else(|| anyhow::anyhow!("--config needs a path"))?;
                    out.config = Some(PathBuf::from(p));
                }
                other if other.starts_with("--config=") => {
                    out.config = Some(PathBuf::from(&other["--config=".len()..]));
                }
                other => bail!("unknown argument: {other} (try --help)"),
            }
        }
        Ok(out)
    }
}

fn print_usage() {
    println!(
        "llama-dashboard — live llama-server throughput across multiple dispatchers\n\n\
         USAGE:\n  \
           llama-dashboard [--config <path>]\n  \
           llama-dashboard --print-default-config\n\n\
         Config is read from $LLAMA_DASHBOARD_CONFIG, else $XDG_CONFIG_HOME/llama-dashboard.toml,\n\
         else ~/.config/llama-dashboard.toml. With no file there, the first run writes a commented\n\
         template to that path and polls one llama-server on 127.0.0.1:8080.\n\n\
         Polling is read-only and can never load a model; `u` picks a llama-server model to\n\
         unload.\n\n\
         KEYS: jk/↓↑ scroll · f/b page · g/G top/bottom · p pause · r refresh\n      \
         u unload · T theme · ? help · q quit"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Args> {
        Args::parse(args.iter().map(|s| (*s).to_string()))
    }

    #[test]
    fn parses_the_supported_flags() {
        let a = parse(&["--config", "/tmp/x.toml"]).unwrap();
        assert_eq!(a.config, Some(PathBuf::from("/tmp/x.toml")));
        let a = parse(&["--config=/tmp/y.toml"]).unwrap();
        assert_eq!(a.config, Some(PathBuf::from("/tmp/y.toml")));
        assert!(parse(&["--print-default-config"]).unwrap().print_default_config);
        assert!(parse(&["-h"]).unwrap().help);
        assert!(parse(&[]).unwrap().config.is_none());
    }

    #[test]
    fn rejects_bad_invocations() {
        assert!(parse(&["--config"]).is_err());
        assert!(parse(&["--nope"]).is_err());
    }
}
