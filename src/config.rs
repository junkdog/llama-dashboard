//! Load `~/.config/llama-dashboard.toml`.
//!
//! Every field is defaulted, so the config file is optional — with no file at all the dashboard
//! comes up pointing at a stock llama-server on `127.0.0.1:8080`. The machine-specific setup lives
//! in the file, not here, so the binary carries nothing about any one box. A present-but-malformed
//! file is still fatal: silently falling back to defaults would hide a typo'd host and look like a
//! dead server.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::theme::ThemeId;

/// Commented template emitted by `--print-default-config`. Kept in sync with [`Config::default`]
/// by the `template_matches_defaults` test.
pub const DEFAULT_CONFIG: &str = r#"# llama-dashboard configuration.
#
# Lookup order: $LLAMA_DASHBOARD_CONFIG, else $XDG_CONFIG_HOME/llama-dashboard.toml,
# else ~/.config/llama-dashboard.toml. Every key is optional.

# How often each dispatcher is scraped, in milliseconds.
poll_interval_ms = 1000

# Startup theme: "gruvbox-dark" or "tokyonight-night". Picking one with `T` rewrites this line.
theme = "gruvbox-dark"

# Wall-clock width of one sparkline cell, and how many cells are kept. Buckets are deliberately
# decoupled from the scrape cadence: a model mid-prefill holds its endpoints for the length of a
# physical batch, so its ticks stretch to seconds while an idle dispatcher keeps to the interval.
# Each read's tokens are spread over the buckets its interval covers, so one column is the same
# slice of real time in every pane. 2000 x 120 is four minutes of history.
bucket_ms = 2000
history   = 120

# The GPU strip: busy, SCLK, power, temperature and GTT, read from amdgpu sysfs. Auto-detected as
# the first /sys/class/drm/card* with a gpu_busy_percent; name one to pin it, or "off" to hide
# the strip. Its alarm flags a GPU pegged above 90 % for 10 s while no dispatcher is serving or
# loading anything (the ROCm idle-peg with two resident HIP processes).
# gpu = "card1"

# One [[server]] block per dispatcher. Defining any block replaces this list wholesale. `name`
# and `url` are required; `timeout_ms` defaults to 20000. It has to be far longer than the poll
# interval: llama-server only services /slots and /metrics between physical batches, so a prefill
# over a long context blocks them for seconds at a time. A timeout short enough to trip on that
# turns the whole prefill into a run of gaps.
#
# `kind` is "llama" (the default: a llama-server router) or "loom" (AMD's loom-serve: one process
# serving every registered model, read through /healthz, /v1/models and one /metrics per tick).
# Loom models are shown but never offered for unloading.
#
# `url` may also be `unix:<path>` to talk to a server's unix socket directly (loom-serve's
# `--listen=unix:path`), with `%t` standing for $XDG_RUNTIME_DIR as in systemd units.
#
# The default is one llama-server on its stock port. A box with several dispatchers lists each:
#
#   [[server]]
#   name = "rocm"
#   url  = "http://127.0.0.1:11435"
#
#   [[server]]
#   name       = "vulkan"
#   url        = "http://127.0.0.1:11437"
#   timeout_ms = 20000
#
#   [[server]]
#   name = "loom"
#   url  = "unix:%t/loom/loom.sock"
#   kind = "loom"

[[server]]
name = "llama"
url  = "http://127.0.0.1:8080"
"#;

/// [`DEFAULT_CONFIG`] with every setting commented out: what a first run writes. It parses to
/// exactly the defaults, so creating it changes nothing until it is edited — but the knobs and
/// their explanations are already in the file the user will open.
pub fn first_run_config() -> String {
    DEFAULT_CONFIG
        .lines()
        .map(|l| {
            if l.is_empty() || l.starts_with('#') {
                format!("{l}\n")
            } else {
                format!("# {l}\n")
            }
        })
        .collect()
}

/// The URL base requests are built on when the transport is a unix socket: reqwest ignores the
/// host and dials the socket, so only the path matters.
const UNIX_BASE: &str = "http://localhost";

/// Which server a `[[server]]` block points at. The two share nothing below the HTTP layer:
/// different inventory shapes, different health semantics, and a different live-rate source.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// A `llama-server` router: per-model `?model=` endpoints, `/slots` for live rates.
    #[default]
    Llama,
    /// AMD HRX Loom's `loom-serve`: no per-model URLs, live `/metrics` counters labelled by model.
    Loom,
}

impl Backend {
    /// Liveness of the server itself, independent of whether anything is loaded. Loom's `/health`
    /// is the wrong one: it answers 503 until a deployment accepts inference, which would paint a
    /// running server with nothing ready as unreachable. `/healthz` is its management liveness.
    pub const fn health_path(self) -> &'static str {
        match self {
            Backend::Llama => "/health",
            Backend::Loom => "/healthz",
        }
    }
}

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
    /// The DRM card to read GPU telemetry from (`"card1"`), `"off"`, or `None` to auto-detect.
    pub gpu: Option<String>,
    /// The palette the dashboard starts in. `T` switches it for the session only.
    pub theme: ThemeId,
    /// The dispatchers to poll. `[[server]]` in TOML.
    #[serde(rename = "server")]
    pub servers: Vec<ServerConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    /// Short label shown in the status chip and on every model row.
    pub name: String,
    /// Base URL, e.g. `http://127.0.0.1:11435`, no trailing path — or `unix:<path>` for a server's
    /// own unix socket, `%t` standing for `$XDG_RUNTIME_DIR`.
    pub url: String,
    /// Per-request wall-clock cap. Has to outlast one physical batch — see [`default_timeout_ms`].
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// What is listening at `url`. Defaults to llama-server.
    #[serde(default)]
    pub kind: Backend,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            poll_interval_ms: default_poll_interval_ms(),
            bucket_ms: default_bucket_ms(),
            history: default_history(),
            gpu: None,
            theme: ThemeId::default(),
            servers: vec![ServerConfig {
                name: "llama".to_string(),
                url: "http://127.0.0.1:8080".to_string(),
                timeout_ms: default_timeout_ms(),
                kind: Backend::Llama,
            }],
        }
    }
}

#[cfg(test)]
impl Config {
    /// Two llama dispatchers and a loom, the layout the `app`, `event` and `ui` tests are written
    /// against. Nothing dials these: `event` is IO-free and the tests feed snapshots by hand.
    pub fn fixture() -> Self {
        let server = |name: &str, port: u16, kind: Backend| ServerConfig {
            name: name.to_string(),
            url: format!("http://127.0.0.1:{port}"),
            timeout_ms: default_timeout_ms(),
            kind,
        };
        Config {
            servers: vec![
                server("rocm", 11435, Backend::Llama),
                server("vulkan", 11437, Backend::Llama),
                server("loom", 11439, Backend::Loom),
            ],
            ..Config::default()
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
    /// Resolve the config path and load it. A missing file yields [`Config::default`], and on the
    /// default path it is also created from [`first_run_config`].
    pub fn load(override_path: Option<&PathBuf>) -> Result<Loaded> {
        let path = match override_path {
            Some(p) => p.clone(),
            None => Self::path()?,
        };
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            // Only the *default* path may be absent. An explicit --config that doesn't exist is a
            // typo, not a request for defaults.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && override_path.is_none() => {
                // Failing to write it is not worth refusing to start over: a read-only home still
                // runs on the defaults, it just doesn't get the file.
                let created = write_first_run(&path).is_ok();
                return Ok(Loaded {
                    config: Config::default(),
                    path: created.then_some(path),
                    created,
                });
            }
            Err(e) => return Err(e).with_context(|| format!("reading config {}", path.display())),
        };
        let config = Self::from_toml_str(&text)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        Ok(Loaded { config, path: Some(path), created: false })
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
    /// there is no port to pick out. A unix socket is labelled by its file name.
    pub fn host_label(&self) -> String {
        if let Some(path) = self.url.strip_prefix(UNIX_PREFIX) {
            return path.rsplit('/').next().unwrap_or(path).to_string();
        }
        let after_scheme = self.url.split_once("//").map_or(self.url.as_str(), |(_, r)| r);
        let authority = after_scheme.split('/').next().unwrap_or(after_scheme);
        match authority.rsplit_once(':') {
            Some((_, port)) if port.chars().all(|c| c.is_ascii_digit()) => format!(":{port}"),
            _ => self.url.clone(),
        }
    }

    /// Whether the dispatcher runs on this machine — a unix socket, or a loopback host — so its
    /// processes are ours to look up in `/proc`. A LAN address naming this same box reads as
    /// remote: the cost is a missing reading, where the opposite mistake would attribute a local
    /// process to a remote model.
    pub fn is_local(&self) -> bool {
        if self.url.starts_with(UNIX_PREFIX) {
            return true;
        }
        let after_scheme = self.url.split_once("//").map_or(self.url.as_str(), |(_, r)| r);
        let authority = after_scheme.split('/').next().unwrap_or(after_scheme);
        let host = match authority.strip_prefix('[') {
            Some(v6) => v6.split(']').next().unwrap_or(v6),
            None => authority.rsplit_once(':').map_or(authority, |(h, _)| h),
        };
        host.eq_ignore_ascii_case("localhost")
            || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
    }

    /// Base with any trailing slash removed, so `format!("{base}/metrics")` is always well-formed.
    /// For a unix socket only the path of a request matters, so this is a fixed placeholder host.
    pub fn base(&self) -> &str {
        if self.url.starts_with(UNIX_PREFIX) {
            return UNIX_BASE;
        }
        self.url.trim_end_matches('/')
    }

    /// The socket to dial for a `unix:` URL, with `%t` expanded to `$XDG_RUNTIME_DIR`. `Ok(None)`
    /// for plain TCP. Resolved when the client is built rather than when the config is parsed, so
    /// a missing runtime dir is that one server's error, not a fatal config.
    pub fn unix_socket(&self) -> Result<Option<PathBuf>> {
        let Some(path) = self.url.strip_prefix(UNIX_PREFIX) else {
            return Ok(None);
        };
        if !path.contains("%t") {
            return Ok(Some(PathBuf::from(path)));
        }
        let runtime = dirs::runtime_dir()
            .context("`%t` in a unix: url needs $XDG_RUNTIME_DIR, which is not set")?;
        Ok(Some(PathBuf::from(path.replace("%t", &runtime.to_string_lossy()))))
    }
}

/// What [`Config::load`] found.
pub struct Loaded {
    pub config: Config,
    /// The file the config came from, which is also where a theme pick is saved. `None` only when
    /// there was no file and the first-run one couldn't be written.
    pub path: Option<PathBuf>,
    /// This run wrote `path` from [`first_run_config`], so the UI can say so.
    pub created: bool,
}

/// Set the top-level `theme` in the config at `path`, leaving every other byte of the file alone.
///
/// The edit is line-based rather than a TOML re-serialization, which would drop the comments the
/// file is mostly made of. It is checked before anything is written: the edited text has to
/// parse, and to parse to `theme`, or the file is left as it was. The write goes to a sibling
/// temp file renamed over the original, so a crash never leaves half a config. The target is the
/// canonical path, so a symlinked config (a dotfiles checkout) stays a symlink.
pub fn save_theme(path: &Path, theme: ThemeId) -> Result<()> {
    let path = std::fs::canonicalize(path)
        .with_context(|| format!("resolving {}", path.display()))?;
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading {}", path.display()))?;
    let edited = with_theme(&text, theme);
    match Config::from_toml_str(&edited) {
        Ok(cfg) if cfg.theme == theme => {}
        Ok(_) => anyhow::bail!("could not place `theme` in {}; left it alone", path.display()),
        Err(e) => return Err(e.context(format!("editing {} would break it", path.display()))),
    }
    let mut tmp = path.clone().into_os_string();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let perms = std::fs::metadata(&path)?.permissions();
    std::fs::write(&tmp, edited).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::set_permissions(&tmp, perms)?;
    std::fs::rename(&tmp, &path).with_context(|| format!("replacing {}", path.display()))
}

/// `text` with its top-level `theme` set to `theme`, by the first rule that applies:
///
/// 1. an active `theme = …` line before the first table header is rewritten in place, keeping its
///    indentation, its spacing around `=` and any trailing comment;
/// 2. else a commented-out `# theme = …` there (the first-run file's) is uncommented the same way;
/// 3. else `theme = "…"` goes in after the file's leading comment block. The top of the file is
///    always top-level, which the space just above a `[[server]]` (often its comment) is not.
fn with_theme(text: &str, theme: ThemeId) -> String {
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    let root = lines.iter().position(|l| l.trim_start().starts_with('[')).unwrap_or(lines.len());
    let value = format!("\"{}\"", theme.name());

    let active = |l: &str| theme_assignment(l).map(|a| a.with(&value));
    // Only a commented line whose value is a string: `# theme = whatever you like` is prose.
    let commented = |l: &str| {
        let line = l.trim_start().strip_prefix('#')?.trim_start_matches('#').trim_start();
        theme_assignment(line).filter(|a| a.quoted).map(|a| a.with(&value))
    };
    let edit = (0..root)
        .find_map(|i| active(&lines[i]).map(|l| (i, l)))
        .or_else(|| (0..root).find_map(|i| commented(&lines[i]).map(|l| (i, l))));

    if let Some((i, line)) = edit {
        lines[i] = line;
    } else {
        let at = lines
            .iter()
            .position(|l| !l.trim_start().starts_with('#'))
            .unwrap_or(lines.len());
        let mut insert = vec![format!("theme = {value}")];
        // After a comment block, a blank line keeps the block reading as the file's header.
        if at > 0 {
            insert.insert(0, String::new());
        }
        // Next to other top-level keys it joins their group; a table header gets its own space.
        if lines.get(at).is_some_and(|l| l.trim_start().starts_with('[')) {
            insert.push(String::new());
        }
        lines.splice(at..at, insert);
    }
    let mut out = lines.join("\n");
    if text.ends_with('\n') || text.is_empty() {
        out.push('\n');
    }
    out
}

/// A `theme = …` line, split around its value.
struct Assignment<'a> {
    /// Indentation, key, `=` and the spacing around it: kept, so aligned configs stay aligned.
    head: &'a str,
    /// Whatever follows a quoted value's closing quote: spacing and a comment, kept.
    tail: &'a str,
    /// The value is a string (either quote style).
    quoted: bool,
}

impl Assignment<'_> {
    fn with(&self, value: &str) -> String {
        format!("{}{value}{}", self.head, self.tail)
    }
}

/// `None` for any line that doesn't assign the bare key `theme`.
fn theme_assignment(line: &str) -> Option<Assignment<'_>> {
    let rest = line.trim_start().strip_prefix("theme")?;
    let value = rest.trim_start().strip_prefix('=')?.trim_start();
    let head = &line[..line.len() - value.len()];
    let quote = value.chars().next().filter(|c| matches!(c, '"' | '\''));
    let tail = quote
        .and_then(|q| value[1..].find(q).map(|i| &value[i + 2..]))
        .unwrap_or("");
    Some(Assignment { head, tail, quoted: quote.is_some() })
}

/// `create_new`, so a file that appeared since the read is never overwritten.
fn write_first_run(path: &Path) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?
        .write_all(first_run_config().as_bytes())
}

/// Spelled the way `loom-serve --listen=unix:path` spells it.
const UNIX_PREFIX: &str = "unix:";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_config_is_all_defaults() {
        let cfg = Config::from_toml_str("").unwrap();
        assert_eq!(cfg.poll_interval_ms, 1000);
        assert_eq!(cfg.history, 120);
        assert_eq!(cfg.theme, ThemeId::default());
        // Nothing machine-specific: one stock llama-server.
        assert_eq!(cfg.servers.len(), 1);
        assert_eq!(cfg.servers[0].name, "llama");
        assert_eq!(cfg.servers[0].url, "http://127.0.0.1:8080");
        assert_eq!(cfg.servers[0].timeout_ms, 20_000);
        assert_eq!(cfg.servers[0].kind, Backend::Llama);
    }

    #[test]
    fn theme_is_read_by_name_and_a_typo_is_fatal() {
        let cfg = Config::from_toml_str("theme = \"tokyonight-night\"\n").unwrap();
        assert_eq!(cfg.theme.name(), "tokyonight-night");
        let err = format!("{:#}", Config::from_toml_str("theme = \"tokyonight\"\n").unwrap_err());
        assert!(err.contains("gruvbox-dark, tokyonight-night"), "{err}");
    }

    #[test]
    fn the_first_run_file_is_all_comments_and_parses_to_the_defaults() {
        let text = first_run_config();
        assert!(text.lines().all(|l| l.is_empty() || l.starts_with('#')), "{text}");
        let cfg = Config::from_toml_str(&text).unwrap();
        assert_eq!(cfg.servers[0].url, Config::default().servers[0].url);
        // Uncommenting a key is the whole edit: the setting lines keep their exact spelling.
        assert!(text.contains("\n# theme = \"gruvbox-dark\"\n"));
    }

    fn night() -> ThemeId {
        ThemeId::by_name("tokyonight-night").unwrap()
    }

    #[test]
    fn an_active_theme_line_is_rewritten_in_place() {
        let text = "# mine\nhistory          = 60\ntheme            = \"gruvbox-dark\"  # pick\n\n\
                    [[server]]\nname = \"a\"\nurl = \"http://x:1\"\n";
        let want = text.replace("\"gruvbox-dark\"  # pick", "\"tokyonight-night\"  # pick");
        assert_eq!(with_theme(text, night()), want);
        // Single quotes are a string too, and the comment after them survives.
        assert_eq!(
            with_theme("theme = 'gruvbox-dark' # x\n", night()),
            "theme = \"tokyonight-night\" # x\n"
        );
    }

    #[test]
    fn the_first_run_files_commented_theme_is_uncommented() {
        let edited = with_theme(&first_run_config(), night());
        assert!(edited.contains("\ntheme = \"tokyonight-night\"\n"), "{edited}");
        // Exactly one line changed.
        let changed = first_run_config().lines().zip(edited.lines()).filter(|(a, b)| a != b).count();
        assert_eq!(changed, 1);
        assert_eq!(Config::from_toml_str(&edited).unwrap().theme, night());
    }

    #[test]
    fn a_missing_theme_goes_after_the_leading_comments_never_into_a_table() {
        let text = "# header\n# more\n\n[[server]]\nname = \"a\"\nurl = \"http://x:1\"\ntheme_x = 1\n";
        let edited = with_theme(text, night());
        assert_eq!(edited, text.replace("# more\n", "# more\n\ntheme = \"tokyonight-night\"\n"));

        // A theme key inside a table is not the top-level one.
        let in_table = "[[server]]\nname = \"a\"\nurl = \"http://x:1\"\n# theme = \"gruvbox-dark\"\n";
        assert!(with_theme(in_table, night()).starts_with("theme = \"tokyonight-night\"\n\n[[server]]"));

        assert_eq!(with_theme("", night()), "theme = \"tokyonight-night\"\n");
        // Prose in a comment is not a commented-out setting.
        assert_eq!(
            with_theme("# theme = whatever you like\n", night()),
            "# theme = whatever you like\n\ntheme = \"tokyonight-night\"\n"
        );
    }

    #[test]
    fn saving_a_theme_writes_through_a_symlink_and_refuses_to_break_a_file() {
        let dir = std::env::temp_dir().join(format!("llama-dashboard-save-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let real = dir.join("real.toml");
        let link = dir.join("link.toml");
        std::fs::write(&real, "# keep me\nhistory = 60\n").unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();

        save_theme(&link, night()).unwrap();
        assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
        let text = std::fs::read_to_string(&real).unwrap();
        assert_eq!(text, "# keep me\n\ntheme = \"tokyonight-night\"\nhistory = 60\n");
        assert_eq!(Config::from_toml_str(&text).unwrap().theme, night());

        // A file that no longer parses is not "fixed" by a save: it is left exactly as it was.
        std::fs::write(&real, "history = =\n").unwrap();
        assert!(save_theme(&real, night()).is_err());
        assert_eq!(std::fs::read_to_string(&real).unwrap(), "history = =\n");
        assert!(!dir.join("real.toml.tmp").exists());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_first_run_file_is_created_once_and_never_overwritten() {
        let dir = std::env::temp_dir()
            .join(format!("llama-dashboard-test-{}", std::process::id()))
            .join("nested");
        let path = dir.join("llama-dashboard.toml");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());

        write_first_run(&path).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), first_run_config());
        std::fs::write(&path, "history = 7\n").unwrap();
        assert!(write_first_run(&path).is_err(), "an existing file must not be replaced");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "history = 7\n");

        std::fs::remove_dir_all(dir.parent().unwrap()).unwrap();
    }

    #[test]
    fn kind_defaults_to_llama_and_rejects_unknown_backends() {
        let cfg = Config::from_toml_str(
            "[[server]]\nname = \"a\"\nurl = \"http://x:1\"\n\
             [[server]]\nname = \"b\"\nurl = \"http://x:2\"\nkind = \"loom\"\n",
        )
        .unwrap();
        assert_eq!(cfg.servers[0].kind, Backend::Llama);
        assert_eq!(cfg.servers[1].kind, Backend::Loom);
        // A typo'd kind must not quietly become llama-server and poll the wrong endpoints.
        assert!(
            Config::from_toml_str("[[server]]\nname = \"a\"\nurl = \"http://x:1\"\nkind = \"lom\"\n")
                .is_err()
        );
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
            kind: Backend::Llama,
        };
        assert_eq!(mk("http://127.0.0.1:11435").host_label(), ":11435");
        assert_eq!(mk("http://localhost:11437/").host_label(), ":11437");
        // No port to pick out: fall back to the full URL rather than inventing one.
        assert_eq!(mk("http://example.test").host_label(), "http://example.test");
        assert_eq!(mk("unix:%t/loom/loom.sock").host_label(), "loom.sock");
    }

    #[test]
    fn only_loopback_and_unix_sockets_are_local() {
        let mk = |url: &str| ServerConfig {
            name: "n".to_string(),
            url: url.to_string(),
            timeout_ms: 2000,
            kind: Backend::Llama,
        };
        for local in [
            "http://127.0.0.1:11435",
            "http://127.0.0.2:8080/",
            "http://localhost:11437",
            "http://LOCALHOST",
            "http://[::1]:8080",
            "unix:%t/loom/loom.sock",
        ] {
            assert!(mk(local).is_local(), "{local}");
        }
        for remote in ["http://192.168.1.20:8080", "http://gpu-box:8080", "http://[fe80::1]:80"] {
            assert!(!mk(remote).is_local(), "{remote}");
        }
    }

    #[test]
    fn a_unix_url_dials_the_socket_with_runtime_dir_expanded() {
        let mk = |url: &str| ServerConfig {
            name: "n".to_string(),
            url: url.to_string(),
            timeout_ms: 2000,
            kind: Backend::Loom,
        };
        let tcp = mk("http://127.0.0.1:11439/");
        assert_eq!(tcp.unix_socket().unwrap(), None);
        assert_eq!(tcp.base(), "http://127.0.0.1:11439");

        let fixed = mk("unix:/run/loom/loom.sock");
        assert_eq!(fixed.unix_socket().unwrap(), Some(PathBuf::from("/run/loom/loom.sock")));
        // The host is a placeholder; requests are still built as ordinary URLs on it.
        assert_eq!(fixed.base(), UNIX_BASE);

        if let Some(runtime) = dirs::runtime_dir() {
            let expanded = mk("unix:%t/loom/loom.sock").unix_socket().unwrap().unwrap();
            assert_eq!(expanded, runtime.join("loom/loom.sock"));
        }
    }

    #[test]
    fn the_gpu_card_is_auto_detected_unless_named() {
        assert_eq!(Config::from_toml_str("").unwrap().gpu, None);
        assert_eq!(Config::from_toml_str("gpu = \"card1\"\n").unwrap().gpu.as_deref(), Some("card1"));
        assert_eq!(Config::from_toml_str("gpu = \"off\"\n").unwrap().gpu.as_deref(), Some("off"));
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
        assert_eq!(from_template.bucket_ms, defaults.bucket_ms);
        assert_eq!(from_template.theme, defaults.theme);
        assert_eq!(from_template.gpu, defaults.gpu);
        let names: Vec<&str> = from_template.servers.iter().map(|s| s.name.as_str()).collect();
        let want: Vec<&str> = defaults.servers.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, want);
        for (a, b) in from_template.servers.iter().zip(&defaults.servers) {
            assert_eq!(a.url, b.url);
            assert_eq!(a.timeout_ms, b.timeout_ms);
            assert_eq!(a.kind, b.kind);
        }
    }
}
