//! `llama-dashboard` — a Gruvbox-dark ratatui dashboard for llama-server throughput.
//!
//! Polls every configured dispatcher for its loaded models and shows live decode/prefill
//! throughput, MTP speculative-decode acceptance, slot occupancy and context fill. There is no
//! router-level aggregate `/metrics` (ggml-org/llama.cpp#19197), so one scrape is fanned out per
//! loaded model id.
//!
//! Strictly read-only: every request is a GET carrying `autoload=false`, so polling can never
//! load a model — and therefore never evict the resident one on a `--models-max 1` dispatcher.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use anyhow::{Result, bail};
use ratatui::crossterm::event as term_event;

mod app;
mod client;
mod config;
mod event;
mod metrics;
mod models;
mod scrape;
mod theme;
mod trace;
mod ui;

use app::App;
use config::{Config, DEFAULT_CONFIG};
use scrape::Control;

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

    let cfg = Config::load(args.config.as_ref())?;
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

    let mut app = App::new(&cfg);
    let res = ratatui::run(|terminal| -> Result<()> {
        while !app.should_quit {
            terminal.draw(|frame| ui::render(frame, &mut app))?;

            // Drain everything the scrapers produced since the last frame.
            while let Ok(snapshot) = rx.try_recv() {
                app.apply(snapshot);
            }

            if term_event::poll(TICK)?
                && let Some(key) = term_event::read()?.as_key_press_event()
            {
                event::handle(&mut app, &control, key);
            }
        }
        Ok(())
    });

    control.quit();
    for h in handles {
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
         else ~/.config/llama-dashboard.toml. With no file at all it polls 127.0.0.1:11435 and\n\
         :11437.\n\n\
         The dashboard is read-only: it never loads or unloads a model.\n\n\
         KEYS: jk/↓↑ scroll · f/b page · g/G top/bottom · p pause · r refresh · ? help · q quit"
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
