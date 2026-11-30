//! `loom-serve` (AMD HRX Loom) `/metrics`: label-aware parsing into per-model samples, and the
//! interval deltas the live readings come from.
//!
//! Loom is not llama-server with different names. One process serves every registered model off
//! one listener, so there is no per-model URL and no `?model=` routing: a single `/metrics` scrape
//! carries every model's series, told apart by a `model` label. Label order is the server's
//! business, so this parses labels properly rather than keying on the raw `name{labels}` string the
//! llama parser gets away with.
//!
//! **The counters move token by token** (verified live on hrx-loom 0.3.0: two scrapes a second
//! apart mid-decode moved `decode_tokens` +32 and `model_duration` +1.0e9 ns). So unlike
//! llama-server, where `/metrics` commits at request completion and `/slots` has to supply the live
//! rate, `/metrics` alone is the live source here. They do still advance one scheduler *epoch* at a
//! time: an epoch that outlasts the poll interval — a 512-token prefill chunk deep into a long
//! context — leaves a read with nothing moved, which is an unfinished measurement rather than a
//! measured zero. `completed_epochs` is what tells the two apart; see [`Delta::landed`].
//!
//! Reference: `vault-docs/loom-serve-api.md` §6.

use std::collections::HashMap;

/// Every per-model series starts with this; the `loom_serve_server_*` twins are not read.
const MODEL_PREFIX: &str = "loom_serve_model_";

/// One model's counters and gauges out of a single `/metrics` scrape.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LoomSample {
    /// Bumped when the deployment is re-registered. Counters restart with it, so a change is a
    /// reset even if every counter happens to have climbed past its old value.
    pub incarnation: Option<u64>,
    /// `observation_total{field="decode_tokens"}`.
    pub decode_tokens: f64,
    /// `observation_total{field="prefill_tokens"}`. Advances one prefill chunk per epoch.
    pub prefill_tokens: f64,
    /// `observation_total{field="model_duration"}`: nanoseconds the model was executing.
    /// Δ over Δwall is the busy share — the one utilization figure either server exposes.
    pub model_ns: f64,
    /// `observation_total{field="completed_epochs"}`. `None` if this build doesn't emit it, in
    /// which case every read is taken at face value.
    pub epochs: Option<f64>,
    /// `draft_proposed_tokens` / `draft_accepted_inputs`. Emitted at zero by a deployment with no
    /// drafter at all (verified on the non-speculative Inkling `chat-q8` card), so "has ever
    /// proposed" is the speculation test, not presence.
    pub draft_proposed: Option<f64>,
    pub draft_accepted: Option<f64>,
    /// `first_output_seconds` histogram: receipt to first output, i.e. server-side TTFT.
    pub first_output_sum: f64,
    pub first_output_count: f64,
    pub queued: f64,
    /// Requests owned by the active invocation. Not hardware utilization — that is `model_ns`.
    pub active: f64,
    /// `observation{field=…}` gauges: the closest thing loom has to slot states.
    pub prefill_rows: f64,
    pub decode_rows: f64,
    pub backpressured_rows: f64,
    /// `observation{field="session_capacity"}`: how many rows the deployment runs at once — the
    /// analog of llama-server's slot count. Zero when not reported.
    pub session_capacity: f64,
    /// `observation{field="pool_resident|pool_capacity"}`, in tokens: the KV pool, which holds
    /// the prefix cache between requests (live idle: 22080 of 32768 resident with 4 prefixes).
    pub pool_resident: f64,
    pub pool_capacity: f64,
}

impl LoomSample {
    /// True while anything is admitted and in flight.
    pub fn is_busy(&self) -> bool {
        self.active > 0.0 || self.prefill_rows > 0.0 || self.decode_rows > 0.0
    }

    /// Whether this deployment has ever drafted. See [`Self::draft_proposed`].
    pub fn is_speculative(&self) -> bool {
        self.draft_proposed.is_some_and(|p| p > 0.0)
    }

    fn counters(&self) -> [f64; 7] {
        [
            self.decode_tokens,
            self.prefill_tokens,
            self.model_ns,
            self.epochs.unwrap_or(0.0),
            self.draft_proposed.unwrap_or(0.0),
            self.draft_accepted.unwrap_or(0.0),
            self.first_output_count,
        ]
    }

    /// A new incarnation, or any counter going backwards.
    pub fn is_reset_from(&self, prev: &LoomSample) -> bool {
        let reincarnated = matches!(
            (self.incarnation, prev.incarnation),
            (Some(cur), Some(prev)) if cur != prev
        );
        reincarnated || self.counters().iter().zip(prev.counters()).any(|(c, p)| *c < p)
    }
}

/// What moved between two scrapes of the same incarnation.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Delta {
    pub decoded: f64,
    pub prefilled: f64,
    pub model_ns: f64,
    pub draft_proposed: f64,
    pub draft_accepted: f64,
    pub first_output_sum: f64,
    pub first_output_count: f64,
    /// Whether any epoch completed in the interval. The counters are committed per epoch, so a
    /// read that lands inside a long one sees nothing move even though the model is working
    /// flat out — that interval is unmeasured, not idle. Always true on a build without the
    /// `completed_epochs` series.
    pub landed: bool,
}

/// `None` on a reset: the caller re-baselines rather than publishing a negative rate.
pub fn delta(prev: &LoomSample, cur: &LoomSample) -> Option<Delta> {
    if cur.is_reset_from(prev) {
        return None;
    }
    let opt = |c: Option<f64>, p: Option<f64>| c.unwrap_or(0.0) - p.unwrap_or(0.0);
    Some(Delta {
        decoded: cur.decode_tokens - prev.decode_tokens,
        prefilled: cur.prefill_tokens - prev.prefill_tokens,
        model_ns: cur.model_ns - prev.model_ns,
        draft_proposed: opt(cur.draft_proposed, prev.draft_proposed),
        draft_accepted: opt(cur.draft_accepted, prev.draft_accepted),
        first_output_sum: cur.first_output_sum - prev.first_output_sum,
        first_output_count: cur.first_output_count - prev.first_output_count,
        landed: match (cur.epochs, prev.epochs) {
            (Some(c), Some(p)) => c > p,
            _ => true,
        },
    })
}

/// Split one `/metrics` body into a sample per `model` label value.
///
/// A model is keyed by its label value, which is the same id `/v1/models` reports. If one scrape
/// carries two incarnations of a model (a re-registration racing the render), the newer wins
/// outright rather than mixing two processes' counters into one sample.
pub fn parse(body: &str) -> HashMap<String, LoomSample> {
    let mut out: HashMap<String, LoomSample> = HashMap::new();
    for series in body.lines().filter_map(Series::parse) {
        let Some(name) = series.name.strip_prefix(MODEL_PREFIX) else {
            continue;
        };
        let Some(model) = series.label("model") else {
            continue;
        };
        let incarnation = series.label("incarnation").and_then(|v| v.parse::<u64>().ok());
        let sample = out.entry(model.to_string()).or_default();
        match (sample.incarnation, incarnation) {
            (Some(have), Some(new)) if new < have => continue,
            (Some(have), Some(new)) if new > have => *sample = LoomSample::default(),
            _ => {}
        }
        sample.incarnation = sample.incarnation.or(incarnation);

        let v = series.value;
        match (name, series.label("field")) {
            ("observation_total", Some("decode_tokens")) => sample.decode_tokens = v,
            ("observation_total", Some("prefill_tokens")) => sample.prefill_tokens = v,
            ("observation_total", Some("model_duration")) => sample.model_ns = v,
            ("observation_total", Some("completed_epochs")) => sample.epochs = Some(v),
            ("observation_total", Some("draft_proposed_tokens")) => sample.draft_proposed = Some(v),
            ("observation_total", Some("draft_accepted_inputs")) => sample.draft_accepted = Some(v),
            ("observation", Some("prefill_rows")) => sample.prefill_rows = v,
            ("observation", Some("decode_rows")) => sample.decode_rows = v,
            ("observation", Some("backpressured_rows")) => sample.backpressured_rows = v,
            ("observation", Some("session_capacity")) => sample.session_capacity = v,
            ("observation", Some("pool_resident")) => sample.pool_resident = v,
            ("observation", Some("pool_capacity")) => sample.pool_capacity = v,
            ("queued_requests", _) => sample.queued = v,
            ("active_requests", _) => sample.active = v,
            ("first_output_seconds_sum", _) => sample.first_output_sum = v,
            ("first_output_seconds_count", _) => sample.first_output_count = v,
            _ => {}
        }
    }
    out
}

/// One exposition line: `name{k="v",…} value [timestamp]`.
struct Series<'a> {
    name: &'a str,
    labels: Vec<(&'a str, String)>,
    value: f64,
}

impl<'a> Series<'a> {
    fn parse(line: &'a str) -> Option<Self> {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            return None;
        }
        let name_end = line.find(|c: char| c == '{' || c.is_whitespace())?;
        let name = &line[..name_end];
        let mut rest = &line[name_end..];
        let mut labels = Vec::new();
        if let Some(body) = rest.strip_prefix('{') {
            (labels, rest) = parse_labels(body)?;
        }
        // A trailing timestamp is legal in the text format; the value is the first token.
        let value = rest.split_whitespace().next()?.parse().ok()?;
        Some(Series { name, labels, value })
    }

    fn label(&self, key: &str) -> Option<&str> {
        self.labels.iter().find(|(k, _)| *k == key).map(|(_, v)| v.as_str())
    }
}

/// Parse `k="v",k2="v2"}` (the opening brace already consumed), honoring `\"`, `\\` and `\n`
/// escapes. Returns the labels and whatever follows the closing brace. A model id is free text,
/// so a quote or comma inside one must not end the label early.
fn parse_labels(mut s: &str) -> Option<(Vec<(&str, String)>, &str)> {
    let mut out = Vec::new();
    loop {
        s = s.trim_start_matches([',', ' ']);
        if let Some(rest) = s.strip_prefix('}') {
            return Some((out, rest));
        }
        let (key, after) = s.split_once('=')?;
        let after = after.strip_prefix('"')?;
        let mut value = String::new();
        let mut chars = after.char_indices();
        let end = loop {
            let (i, c) = chars.next()?;
            match c {
                '\\' => {
                    let (_, escaped) = chars.next()?;
                    value.push(if escaped == 'n' { '\n' } else { escaped });
                }
                '"' => break i,
                c => value.push(c),
            }
        };
        out.push((key.trim(), value));
        s = &after[end + 1..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Captured live from loom-serve 0.3.0 (Inkling-2-Mini Q8 `chat-q8`) over its unix socket on
    /// 2026-11-30, idle after a few requests: every per-model series except the histogram buckets,
    /// one HELP/TYPE pair, and one server-scope line that must be skipped.
    const SCRAPE: &str = include_str!("../testdata/loom-0.3.0-metrics-idle.txt");

    const ID: &str = "thinkingmachines/Inkling-2-Mini";

    #[test]
    fn parses_one_model_out_of_the_labelled_series() {
        let all = parse(SCRAPE);
        assert_eq!(all.len(), 1, "server-scope series carry no model and are skipped");
        let s = &all[ID];
        assert_eq!(s.incarnation, Some(1));
        assert_eq!(s.decode_tokens, 4603.0);
        assert_eq!(s.prefill_tokens, 21_610.0);
        assert_eq!(s.model_ns, 164_106_948_629.0);
        assert_eq!(s.epochs, Some(4658.0));
        assert_eq!(s.first_output_count, 13.0);
        assert!((s.first_output_sum - 3.692_122_25).abs() < 1e-9);
        assert_eq!(s.session_capacity, 4.0);
        assert_eq!(s.pool_resident, 22_080.0);
        assert_eq!(s.pool_capacity, 32_768.0);
        assert!(!s.is_busy(), "idle: nothing active, no rows");
        // The card has no drafter, yet the series are there at zero. Presence is not the test.
        assert_eq!(s.draft_proposed, Some(0.0));
        assert!(!s.is_speculative());
    }

    #[test]
    fn label_order_and_escapes_do_not_matter() {
        let body = concat!(
            r#"loom_serve_model_observation_total{field="decode_tokens",incarnation="2",model="a \"quoted\", id"} 7 1700000000000"#,
            "\n",
            r#"loom_serve_model_active_requests{kind="text",model="b"} 2"#,
        );
        let all = parse(body);
        assert_eq!(all[r#"a "quoted", id"#].decode_tokens, 7.0, "timestamp ignored");
        assert_eq!(all[r#"a "quoted", id"#].incarnation, Some(2));
        assert_eq!(all["b"].active, 2.0);
    }

    #[test]
    fn a_newer_incarnation_in_the_same_scrape_wins_outright() {
        let body = r#"
loom_serve_model_observation_total{model="m",incarnation="1",field="decode_tokens"} 900
loom_serve_model_observation_total{model="m",incarnation="2",field="prefill_tokens"} 16
loom_serve_model_observation_total{model="m",incarnation="1",field="prefill_tokens"} 5000
"#;
        let s = &parse(body)["m"];
        assert_eq!(s.incarnation, Some(2));
        // Neither of the old process's counters leaks into the new one's sample.
        assert_eq!(s.decode_tokens, 0.0);
        assert_eq!(s.prefill_tokens, 16.0);
    }

    #[test]
    fn a_re_registration_is_a_reset_even_when_the_counters_climbed() {
        let prev = LoomSample { incarnation: Some(1), decode_tokens: 10.0, ..LoomSample::default() };
        let cur = LoomSample { incarnation: Some(2), decode_tokens: 500.0, ..LoomSample::default() };
        assert!(cur.is_reset_from(&prev));
        assert_eq!(delta(&prev, &cur), None);
        // And the ordinary case: a counter going backwards.
        let back = LoomSample { incarnation: Some(1), decode_tokens: 3.0, ..LoomSample::default() };
        assert!(back.is_reset_from(&prev));
    }

    #[test]
    fn an_interval_inside_one_epoch_has_not_landed() {
        let prev = parse(SCRAPE).remove(ID).unwrap();
        let same = prev;
        let d = delta(&prev, &same).unwrap();
        assert!(!d.landed, "no epoch completed: unmeasured, not zero");

        // Two live reads 1.003 s apart mid-decode (2026-11-30): one token per epoch, ~33 ms each.
        let (a, b) = (
            LoomSample { epochs: Some(4737.0), decode_tokens: 4673.0, model_ns: 170_091_241_291.0, ..prev },
            LoomSample { epochs: Some(4767.0), decode_tokens: 4703.0, model_ns: 171_090_144_187.0, ..prev },
        );
        let d = delta(&a, &b).unwrap();
        assert!(d.landed);
        assert_eq!(d.decoded, 30.0);
        let tps = d.decoded / (d.model_ns / 1e9);
        assert!((tps - 30.03).abs() < 0.01, "got {tps}");
        let (prev, next) = (a, b);

        // A build without the epoch series takes every read at face value.
        let (a, b) = (
            LoomSample { epochs: None, ..prev },
            LoomSample { epochs: None, ..next },
        );
        assert!(delta(&a, &b).unwrap().landed);
    }
}
