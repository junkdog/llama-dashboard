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
#[derive(Debug, Clone, Default, PartialEq)]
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
    pub first_output_count: f64,
    /// The same histogram's `_bucket` series as `(le, cumulative count)`, ascending, `+Inf` last.
    /// Quantiles come from deltas of these — see [`quantile`].
    pub first_output_buckets: Vec<(f64, f64)>,
    pub queued: f64,
    /// Requests owned by the active invocation. Not hardware utilization — that is `model_ns`.
    pub active: f64,
    /// `oldest_{queued,active}_age_seconds`: how long the oldest request has waited, or been in
    /// flight including its queue residence. Zero when there is none.
    pub oldest_queued_age: f64,
    pub oldest_active_age: f64,
    /// `admission_open`: 0 while the deployment is draining. `None` on a build without it, which
    /// reads as open.
    pub admission_open: Option<f64>,
    /// Request outcomes over the incarnation: `{rejected,cancelled,failed}_total`.
    pub outcomes: Outcomes,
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

    /// Admission is closed: the deployment finishes what it holds and takes nothing new.
    pub fn is_draining(&self) -> bool {
        self.admission_open.is_some_and(|v| v <= 0.0)
    }

    fn counters(&self) -> [f64; 10] {
        [
            self.decode_tokens,
            self.prefill_tokens,
            self.model_ns,
            self.epochs.unwrap_or(0.0),
            self.draft_proposed.unwrap_or(0.0),
            self.draft_accepted.unwrap_or(0.0),
            self.first_output_count,
            self.outcomes.rejected,
            self.outcomes.cancelled,
            self.outcomes.failed,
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
        landed: match (cur.epochs, prev.epochs) {
            (Some(c), Some(p)) => c > p,
            _ => true,
        },
    })
}

/// The ways a request ends other than completing. Counted from a session baseline in the app, so
/// a deployment that rejected requests an hour before the dashboard started doesn't read red.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Outcomes {
    /// Refused at admission: the queue or held-request credit ran out (429/503).
    pub rejected: f64,
    /// The client went away. Usually a closed chat tab, not a server fault.
    pub cancelled: f64,
    pub failed: f64,
}

impl Outcomes {
    /// What happened since `base`, floored at zero.
    pub fn since(&self, base: &Outcomes) -> Outcomes {
        Outcomes {
            rejected: (self.rejected - base.rejected).max(0.0),
            cancelled: (self.cancelled - base.cancelled).max(0.0),
            failed: (self.failed - base.failed).max(0.0),
        }
    }
}

/// Server-side TTFT quantiles out of a window of `first_output_seconds` bucket deltas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ttft {
    pub p50: f64,
    pub p95: f64,
    /// First outputs the quantiles were taken over.
    pub count: f64,
}

impl Ttft {
    /// `None` when the buckets hold no observation, or have no layout to interpolate in.
    pub fn from_buckets(buckets: &[(f64, f64)]) -> Option<Ttft> {
        let count = buckets.last()?.1;
        if count <= 0.0 {
            return None;
        }
        Some(Ttft { p50: quantile(buckets, 0.5)?, p95: quantile(buckets, 0.95)?, count })
    }
}

/// `cur - prev` per bucket, for two histograms with the same layout. A changed layout (a
/// different build re-registered) has nothing comparable, and a bucket going backwards is a reset.
pub fn bucket_delta(prev: &[(f64, f64)], cur: &[(f64, f64)]) -> Option<Vec<(f64, f64)>> {
    if prev.len() != cur.len() {
        return None;
    }
    prev.iter()
        .zip(cur)
        .map(|(&(le_p, p), &(le_c, c))| (le_p == le_c && c >= p).then_some((le_c, c - p)))
        .collect()
}

/// The `q` quantile of a cumulative histogram, interpolated linearly within the bucket it falls
/// in — Prometheus's `histogram_quantile`. Loom's buckets go 1, 2.5, 5, 10 per decade, so the
/// answer is only as sharp as that: a p95 of "between 2.5 and 5 s" is what the data holds, and
/// interpolation places it inside the bucket rather than claiming more.
///
/// A rank that lands in `+Inf` reports the highest finite bound, the only number there is.
pub fn quantile(buckets: &[(f64, f64)], q: f64) -> Option<f64> {
    let total = buckets.last()?.1;
    if total <= 0.0 {
        return None;
    }
    let rank = q * total;
    let mut lower = (0.0, 0.0);
    for &(le, cum) in buckets {
        if cum >= rank && cum > lower.1 {
            if le.is_infinite() {
                return Some(lower.0);
            }
            let share = (rank - lower.1) / (cum - lower.1);
            return Some(lower.0 + (le - lower.0) * share);
        }
        lower = (le, cum);
    }
    None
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
            ("oldest_queued_age_seconds", _) => sample.oldest_queued_age = v,
            ("oldest_active_age_seconds", _) => sample.oldest_active_age = v,
            ("admission_open", _) => sample.admission_open = Some(v),
            ("rejected_total", _) => sample.outcomes.rejected = v,
            ("cancelled_total", _) => sample.outcomes.cancelled = v,
            ("failed_total", _) => sample.outcomes.failed = v,
            ("first_output_seconds_count", _) => sample.first_output_count = v,
            ("first_output_seconds_bucket", _) => {
                if let Some(le) = series.label("le").and_then(parse_le) {
                    sample.first_output_buckets.push((le, v));
                }
            }
            _ => {}
        }
    }
    for sample in out.values_mut() {
        sample.first_output_buckets.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    out
}

/// A bucket bound: a number, or `+Inf`.
fn parse_le(le: &str) -> Option<f64> {
    match le {
        "+Inf" | "Inf" => Some(f64::INFINITY),
        n => n.parse().ok().filter(|v: &f64| v.is_finite()),
    }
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
        assert!(s.first_output_buckets.is_empty(), "the fixture carries no buckets");
        assert_eq!(s.admission_open, Some(1.0));
        assert!(!s.is_draining());
        assert_eq!(s.outcomes, Outcomes::default());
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
        let same = prev.clone();
        let d = delta(&prev, &same).unwrap();
        assert!(!d.landed, "no epoch completed: unmeasured, not zero");

        // Two live reads 1.003 s apart mid-decode (2026-11-30): one token per epoch, ~33 ms each.
        let (a, b) = (
            LoomSample { epochs: Some(4737.0), decode_tokens: 4673.0, model_ns: 170_091_241_291.0, ..prev.clone() },
            LoomSample { epochs: Some(4767.0), decode_tokens: 4703.0, model_ns: 171_090_144_187.0, ..prev.clone() },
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

    /// `first_output_seconds_bucket` as read live on 2026-11-30 (Inkling-2-Mini UD-Q8_K_XL,
    /// 35 first outputs): `(le, cumulative)`.
    const LIVE_TTFT: [(&str, f64); 20] = [
        ("0.001", 0.0), ("0.0025", 0.0), ("0.005", 0.0), ("0.01", 0.0), ("0.025", 0.0),
        ("0.05", 0.0), ("0.1", 0.0), ("0.25", 3.0), ("0.5", 5.0), ("1", 9.0), ("2.5", 18.0),
        ("5", 22.0), ("10", 34.0), ("25", 34.0), ("50", 35.0), ("100", 35.0), ("250", 35.0),
        ("500", 35.0), ("1000", 35.0), ("+Inf", 35.0),
    ];

    fn ttft_scrape(buckets: &[(&str, f64)]) -> String {
        // Reversed, so the parser has to put them in order itself.
        buckets
            .iter()
            .rev()
            .map(|(le, n)| {
                format!(
                    "loom_serve_model_first_output_seconds_bucket{{model=\"m\",kind=\"text\",incarnation=\"1\",le=\"{le}\"}} {n}\n"
                )
            })
            .collect()
    }

    #[test]
    fn ttft_buckets_parse_in_order_with_inf_last() {
        let s = &parse(&ttft_scrape(&LIVE_TTFT))["m"];
        assert_eq!(s.first_output_buckets.len(), 20);
        assert_eq!(s.first_output_buckets[0], (0.001, 0.0));
        assert_eq!(s.first_output_buckets[19], (f64::INFINITY, 35.0));
        // The request-duration histogram's buckets are a different series and stay out.
        let other = "loom_serve_model_request_duration_seconds_bucket{model=\"m\",outcome=\"completed\",le=\"1\"} 4\n";
        assert!(parse(other)["m"].first_output_buckets.is_empty());
    }

    #[test]
    fn ttft_quantiles_interpolate_inside_the_bucket() {
        let s = &parse(&ttft_scrape(&LIVE_TTFT))["m"];
        let t = Ttft::from_buckets(&s.first_output_buckets).unwrap();
        // Rank 17.5 of 35 falls 8.5/9 of the way through the 1–2.5 s bucket.
        assert!((t.p50 - (1.0 + 1.5 * 8.5 / 9.0)).abs() < 1e-9, "p50 {}", t.p50);
        // Rank 33.25 falls 11.25/12 of the way through 5–10 s.
        assert!((t.p95 - (5.0 + 5.0 * 11.25 / 12.0)).abs() < 1e-9, "p95 {}", t.p95);
        assert_eq!(t.count, 35.0);
    }

    #[test]
    fn a_rank_past_the_last_finite_bound_reports_that_bound() {
        let b = [(1.0, 1.0), (10.0, 1.0), (f64::INFINITY, 4.0)];
        assert_eq!(quantile(&b, 0.95), Some(10.0));
        assert_eq!(quantile(&b, 0.25), Some(1.0), "rank 1 is the top of the first bucket");
        assert_eq!(quantile(&[(1.0, 0.0), (f64::INFINITY, 0.0)], 0.5), None, "nothing observed");
        assert_eq!(Ttft::from_buckets(&[]), None);
    }

    #[test]
    fn bucket_deltas_need_one_layout_and_no_bucket_going_backwards() {
        let prev = [(1.0, 2.0), (f64::INFINITY, 3.0)];
        let cur = [(1.0, 5.0), (f64::INFINITY, 7.0)];
        assert_eq!(bucket_delta(&prev, &cur), Some(vec![(1.0, 3.0), (f64::INFINITY, 4.0)]));
        assert_eq!(bucket_delta(&prev, &cur[..1]), None, "layout changed");
        assert_eq!(bucket_delta(&cur, &prev), None, "a reset");
        assert_eq!(bucket_delta(&[(2.0, 0.0)], &[(1.0, 0.0)]), None, "different bounds");
    }

    #[test]
    fn admission_and_outcomes_parse_and_count_as_counters() {
        let body = r#"
loom_serve_model_admission_open{model="m",kind="text",incarnation="1"} 0
loom_serve_model_rejected_total{model="m",kind="text",incarnation="1"} 2
loom_serve_model_cancelled_total{model="m",kind="text",incarnation="1"} 1
loom_serve_model_failed_total{model="m",kind="text",incarnation="1"} 3
loom_serve_model_oldest_queued_age_seconds{model="m",kind="text",incarnation="1"} 40.5
loom_serve_model_oldest_active_age_seconds{model="m",kind="text",incarnation="1"} 6.35693237
"#;
        let s = &parse(body)["m"];
        assert!(s.is_draining());
        assert_eq!(s.outcomes, Outcomes { rejected: 2.0, cancelled: 1.0, failed: 3.0 });
        assert_eq!(s.oldest_queued_age, 40.5);
        assert!((s.oldest_active_age - 6.356_932_37).abs() < 1e-12);
        let base = Outcomes { rejected: 2.0, cancelled: 0.0, failed: 1.0 };
        assert_eq!(s.outcomes.since(&base), Outcomes { rejected: 0.0, cancelled: 1.0, failed: 2.0 });
        // A failure count going backwards is a restart like any other counter.
        let earlier = LoomSample { outcomes: Outcomes { failed: 5.0, ..s.outcomes }, ..s.clone() };
        assert!(s.is_reset_from(&earlier));
        // A build without the gate reads as open.
        assert!(!LoomSample::default().is_draining());
    }
}
