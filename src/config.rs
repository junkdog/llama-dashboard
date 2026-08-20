//! Load `~/.config/llama-dashboard.toml`.
//!
//! Every field is defaulted, so the config file is optional — with no file at all the dashboard
//! comes up pointing at the two local dispatchers. A present-but-malformed file is still fatal:
//! silently falling back to defaults would hide a typo'd host and look like a dead server.

use std::path::PathBuf;

use anyhow::{Context, Result};
use serde::Deserialize;

/// Commented template emitted by `--print-default-config`. Kept in sync with [`Config::default`]
/// by the `template_matches_defaults` test.
pub const DEFAULT_CONFIG: &str = r#"# llama-dashboard configuration.
#
# Lookup order: $LLAMA_DASHBOARD_CONFIG, else $XDG_CONFIG_HOME/llama-dashboard.toml,
# else ~/.config/llama-dashboard.toml. Every key is optional.

# How often each dispatcher is scraped, in milliseconds.
poll_interval_ms = 1000

# Wall-clock width of one sparkline cell, and how many cells are kept. Buckets are deliberately
# decoupled from the scrape cadence: a model mid-prefill holds its endpoints for the length of a
# physical batch, so its ticks stretch to seconds while an idle dispatcher keeps to the interval.
# Each read's tokens are spread over the buckets its interval covers, so one column is the same
# slice of real time in every pane. 2000 x 120 is four minutes of history.
bucket_ms = 2000
history   = 120

# One [[server]] block per llama-server dispatcher. Defining any block replaces this list
# wholesale. `name` and `url` are required; `timeout_ms` defaults to 20000. It has to be far
# longer than the poll interval: llama-server only services /slots and /metrics between physical
# batches, so a prefill over a long context blocks them for seconds at a time. A timeout short
# enough to trip on that turns the whole prefill into a run of gaps.

[[server]]
name = "rocm"
url  = "http://127.0.0.1:11435"

[[server]]
name = "vulkan"
url  = "http://127.0.0.1:11437"
"#;

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Scrape cadence per dispatcher.
    pub poll_interval_ms: u64,
    /// Wall-clock width of one sparkline cell. Independent of the scrape cadence on purpose: a
    /// busy dispatcher answers far more slowly than an idle one, and bucketing on real time is
    /// what keeps their traces readable against each other.
    pub bucket_ms: u64,
    /// Ring-buffer depth backing each sparkline, in buckets.
    pub history: usize,
    /// The dispatchers to poll. `[[server]]` in TOML.
    #[serde(rename = "server")]
    pub servers: Vec<ServerConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    /// Short label shown in the status chip and on every model row.
    pub name: String,
    /// Router base URL, e.g. `http://127.0.0.1:11435`. No trailing path.
    pub url: String,
    /// Per-request wall-clock cap. Has to outlast one physical batch — see [`default_timeout_ms`].
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            poll_interval_ms: default_poll_interval_ms(),
            bucket_ms: default_bucket_ms(),
            history: default_history(),
            servers: vec![
                ServerConfig {
                    name: "rocm".to_string(),
                    url: "http://127.0.0.1:11435".to_string(),
                    timeout_ms: default_timeout_ms(),
                },
                ServerConfig {
                    name: "vulkan".to_string(),
                    url: "http://127.0.0.1:11437".to_string(),
                    timeout_ms: default_timeout_ms(),
                },
            ],
        }
    }
}

const fn default_poll_interval_ms() -> u64 {
    1000
}
const fn default_bucket_ms() -> u64 {
    2_000
}
const fn default_history() -> usize {
    120
}
/// Deliberately much longer than the poll interval. A per-model request is answered between
/// physical batches, so it stalls for as long as the batch in flight takes — measured at 3.5 s
/// per 2048-token batch against an otherwise idle GPU, and 8.0 s while another slot was decoding
/// alongside it. Timing out mid-prefill is what a stalled request usually means, not a broken
/// endpoint, so this is sized with margin over the worst block observed.
const fn default_timeout_ms() -> u64 {
    20_000
}

impl Config {
    /// Resolve the config path and load it. A missing file yields [`Config::default`].
    pub fn load(override_path: Option<&PathBuf>) -> Result<Self> {
        let path = match override_path {
            Some(p) => p.clone(),
            None => Self::path()?,
        };
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            // Only the *default* path may be absent. An explicit --config that doesn't exist is a
            // typo, not a request for defaults.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && override_path.is_none() => {
                return Ok(Config::default());
            }
            Err(e) => return Err(e).with_context(|| format!("reading config {}", path.display())),
        };
        Self::from_toml_str(&text).with_context(|| format!("failed to parse {}", path.display()))
    }

    /// Where [`Config::load`] looks when no `--config` is given.
    pub fn path() -> Result<PathBuf> {
        if let Ok(p) = std::env::var("LLAMA_DASHBOARD_CONFIG") {
            return Ok(PathBuf::from(p));
        }
        let dir = dirs::config_dir()
            .context("could not determine config dir ($XDG_CONFIG_HOME / ~/.config)")?;
        Ok(dir.join("llama-dashboard.toml"))
    }

    /// Parse raw TOML (no filesystem). Split out for unit tests.
    pub fn from_toml_str(text: &str) -> Result<Self> {
        let cfg: Config = toml::from_str(text)?;
        if cfg.poll_interval_ms == 0 {
            anyhow::bail!("poll_interval_ms must be > 0");
        }
        if cfg.history == 0 {
            anyhow::bail!("history must be > 0");
        }
        if cfg.bucket_ms == 0 {
            anyhow::bail!("bucket_ms must be > 0");
        }
        Ok(cfg)
    }
}

impl ServerConfig {
    /// `:11435` — the compact host label for the status chip. Falls back to the whole URL when
    /// there is no port to pick out.
    pub fn host_label(&self) -> String {
        let after_scheme = self.url.split_once("//").map_or(self.url.as_str(), |(_, r)| r);
        let authority = after_scheme.split('/').next().unwrap_or(after_scheme);
        match authority.rsplit_once(':') {
            Some((_, port)) if port.chars().all(|c| c.is_ascii_digit()) => format!(":{port}"),
            _ => self.url.clone(),
        }
    }

    /// Base with any trailing slash removed, so `format!("{base}/metrics")` is always well-formed.
    pub fn base(&self) -> &str {
        self.url.trim_end_matches('/')
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_config_is_all_defaults() {
        let cfg = Config::from_toml_str("").unwrap();
        assert_eq!(cfg.poll_interval_ms, 1000);
        assert_eq!(cfg.history, 120);
        assert_eq!(cfg.servers.len(), 2);
        assert_eq!(cfg.servers[0].name, "rocm");
        assert_eq!(cfg.servers[1].url, "http://127.0.0.1:11437");
        assert_eq!(cfg.servers[0].timeout_ms, 20_000);
    }

    #[test]
    fn explicit_servers_replace_the_defaults() {
        let cfg = Config::from_toml_str(
            r#"
            poll_interval_ms = 500
            history = 60

            [[server]]
            name = "only"
            url = "http://10.0.0.2:8080/"
            timeout_ms = 750
        "#,
        )
        .unwrap();
        assert_eq!(cfg.poll_interval_ms, 500);
        assert_eq!(cfg.history, 60);
        assert_eq!(cfg.servers.len(), 1);
        assert_eq!(cfg.servers[0].timeout_ms, 750);
        // Trailing slash is trimmed so URL joins stay well-formed.
        assert_eq!(cfg.servers[0].base(), "http://10.0.0.2:8080");
    }

    #[test]
    fn host_label_extracts_the_port() {
        let mk = |url: &str| ServerConfig {
            name: "n".to_string(),
            url: url.to_string(),
            timeout_ms: 2000,
        };
        assert_eq!(mk("http://127.0.0.1:11435").host_label(), ":11435");
        assert_eq!(mk("http://localhost:11437/").host_label(), ":11437");
        // No port to pick out: fall back to the full URL rather than inventing one.
        assert_eq!(mk("http://example.test").host_label(), "http://example.test");
    }

    #[test]
    fn malformed_toml_errors() {
        assert!(Config::from_toml_str("poll_interval_ms = =\n").is_err());
        // A typo'd key must not be silently ignored.
        assert!(Config::from_toml_str("poll_interval_msec = 500\n").is_err());
        // A server without a url is incomplete, not defaulted.
        assert!(Config::from_toml_str("[[server]]\nname = \"x\"\n").is_err());
    }

    #[test]
    fn zero_valued_knobs_are_rejected() {
        // A zero interval would spin the scraper threads flat out against the dispatchers.
        assert!(Config::from_toml_str("poll_interval_ms = 0\n").is_err());
        assert!(Config::from_toml_str("history = 0\n").is_err());
    }

    #[test]
    fn template_matches_defaults() {
        // The printed template must round-trip to exactly what a missing file would produce,
        // otherwise `--print-default-config > ~/.config/...` would silently change behaviour.
        let from_template = Config::from_toml_str(DEFAULT_CONFIG).unwrap();
        let defaults = Config::default();
        assert_eq!(from_template.poll_interval_ms, defaults.poll_interval_ms);
        assert_eq!(from_template.history, defaults.history);
        let names: Vec<&str> = from_template.servers.iter().map(|s| s.name.as_str()).collect();
        let want: Vec<&str> = defaults.servers.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, want);
        for (a, b) in from_template.servers.iter().zip(&defaults.servers) {
            assert_eq!(a.url, b.url);
            assert_eq!(a.timeout_ms, b.timeout_ms);
        }
    }
}
