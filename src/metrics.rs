//! Prometheus text parsing for `GET /metrics`, and the live rates derived from counter deltas.
//!
//! **The counters do not all update on the same schedule.** Verified live, most recently on
//! build `b10548-a298422da`:
//!
//! - `n_decode_total`, `n_tokens_max` and `n_busy_slots_per_decode` advance once per
//!   `llama_decode()` call, i.e. continuously during generation (~25/s).
//! - `prompt_tokens_total` / `prompt_seconds_total` flush once per prompt *batch* (upstream
//!   #26920 tied them to the batch); they move during prefill rather than at the end of it.
//! - `prompt_tokens_cached_total` commits in full the moment a request starts processing.
//! - `tokens_predicted_*` and every `spec_decode_*` counter are committed in one lump when the
//!   slot is released, i.e. when the request *completes*.
//!
//! Ratios between two same-schedule counters (tok/s, MTP acceptance) are therefore exact over a
//! single tick; a ratio that mixes schedules — tokens per decode call — is not, and is computed
//! over a session baseline instead. See [`tokens_per_decode`].
//!
//! The payload is ~30 lines, so a hand-rolled parser is smaller and faster than a Prometheus
//! text-format crate. The map is keyed on the **full `name{labels}` string** so the labelled
//! `spec_decode_num_accepted_tokens_per_pos_total{position="N"}` series stay distinct.

use std::collections::HashMap;

const PROMPT_TOKENS: &str = "llamacpp:prompt_tokens_total";
const PROMPT_CACHED: &str = "llamacpp:prompt_tokens_cached_total";
const PROMPT_SECONDS: &str = "llamacpp:prompt_seconds_total";
const PREDICTED_TOKENS: &str = "llamacpp:tokens_predicted_total";
const PREDICTED_SECONDS: &str = "llamacpp:tokens_predicted_seconds_total";
const N_DECODE: &str = "llamacpp:n_decode_total";
const N_TOKENS_MAX: &str = "llamacpp:n_tokens_max";
const DRAFT_TOKENS: &str = "llamacpp:spec_decode_num_draft_tokens_total";
const DRAFT_ACCEPTED: &str = "llamacpp:spec_decode_num_accepted_tokens_total";
const DRAFTS: &str = "llamacpp:spec_decode_num_drafts_total";
const PER_POS_PREFIX: &str = "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"";
const AVG_PROMPT_TPS: &str = "llamacpp:prompt_tokens_seconds";
const AVG_PREDICTED_TPS: &str = "llamacpp:predicted_tokens_seconds";
const REQUESTS_PROCESSING: &str = "llamacpp:requests_processing";
const REQUESTS_DEFERRED: &str = "llamacpp:requests_deferred";
const BUSY_SLOTS: &str = "llamacpp:n_busy_slots_per_decode";

/// One scrape of one loaded model.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sample {
    /// Prompt tokens the model actually prefilled. Since build `b10548` (upstream #26920) this
    /// **excludes** tokens the prefix cache served — those are counted in [`Self::prompt_cached`]
    /// instead, so the two are disjoint and sum to the whole prompt.
    pub prompt_tokens: f64,
    /// Prompt tokens reused from the prefix cache. **`None` means the series is absent**, which a
    /// build older than `b10548` reports for every model — not the same as "no reuse".
    pub prompt_cached: Option<f64>,
    pub prompt_seconds: f64,
    pub predicted_tokens: f64,
    pub predicted_seconds: f64,
    pub n_decode: f64,
    /// Largest sequence length (prompt + generation) the child has ever held. A `std::max`
    /// high-water mark rather than a running total, so it climbs and then sits still — but it
    /// can only *fall* when the child restarts, which is what makes it a reset signal.
    pub n_tokens_max: f64,
    pub draft_tokens: f64,
    pub draft_accepted: f64,
    pub drafts: f64,
    /// Index == draft position. **Empty means the series is absent** (spec decoding hasn't run),
    /// which is not the same as all-zero.
    pub accepted_per_pos: Vec<f64>,
    /// The throughput gauges, parsed but deliberately unused.
    ///
    /// Their meaning changed under us: through `b10327` they were lifetime averages, exactly
    /// `total / seconds_total`, so plotting them drew a flat line that never reacted to the
    /// current request. Since `b10548` (upstream #26920) they are averaged over the window
    /// *between two scrapes* — and the `/metrics` handler empties the window as it renders it, so
    /// two scrapers polling the same model steal each other's readings. The counter deltas below
    /// are correct in both worlds and independent of who else is scraping; these stay unread.
    pub avg_prompt_tps: f64,
    pub avg_predicted_tps: f64,
    pub requests_processing: f64,
    pub requests_deferred: f64,
    pub busy_slots_per_decode: f64,
}

/// Split a Prometheus exposition body into `name{labels} -> value`.
fn parse_raw(body: &str) -> HashMap<String, f64> {
    body.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| l.rsplit_once(' '))
        .filter_map(|(k, v)| Some((k.trim().to_owned(), v.trim().parse().ok()?)))
        .collect()
}

/// Collect the labelled per-position series into a dense `Vec` indexed by position.
///
/// Positions are sparse in principle, so this sizes to the highest index seen and leaves gaps at
/// zero. An entirely absent series yields an empty `Vec`.
fn parse_per_pos(raw: &HashMap<String, f64>) -> Vec<f64> {
    let mut pairs: Vec<(usize, f64)> = raw
        .iter()
        .filter_map(|(k, v)| {
            let rest = k.strip_prefix(PER_POS_PREFIX)?;
            let (idx, _) = rest.split_once('"')?;
            Some((idx.parse().ok()?, *v))
        })
        .collect();
    if pairs.is_empty() {
        return Vec::new();
    }
    pairs.sort_unstable_by_key(|(i, _)| *i);
    let len = pairs.last().map_or(0, |(i, _)| i + 1);
    let mut out = vec![0.0; len];
    for (i, v) in pairs {
        out[i] = v;
    }
    out
}

impl Sample {
    pub fn parse(body: &str) -> Sample {
        let raw = parse_raw(body);
        let g = |k: &str| raw.get(k).copied().unwrap_or(0.0);
        Sample {
            prompt_tokens: g(PROMPT_TOKENS),
            // Deliberately not `g`: absent and zero mean different things here.
            prompt_cached: raw.get(PROMPT_CACHED).copied(),
            prompt_seconds: g(PROMPT_SECONDS),
            predicted_tokens: g(PREDICTED_TOKENS),
            predicted_seconds: g(PREDICTED_SECONDS),
            n_decode: g(N_DECODE),
            n_tokens_max: g(N_TOKENS_MAX),
            draft_tokens: g(DRAFT_TOKENS),
            draft_accepted: g(DRAFT_ACCEPTED),
            drafts: g(DRAFTS),
            accepted_per_pos: parse_per_pos(&raw),
            avg_prompt_tps: g(AVG_PROMPT_TPS),
            avg_predicted_tps: g(AVG_PREDICTED_TPS),
            requests_processing: g(REQUESTS_PROCESSING),
            requests_deferred: g(REQUESTS_DEFERRED),
            busy_slots_per_decode: g(BUSY_SLOTS),
        }
    }

    /// The monotone counters, for reset detection. `n_tokens_max` is included despite not being
    /// a running total — a high-water mark never decreases either. A `prompt_cached` the build
    /// doesn't emit reads as zero on both sides, which is inert.
    fn counters(&self) -> [f64; 10] {
        [
            self.prompt_tokens,
            self.prompt_cached.unwrap_or(0.0),
            self.prompt_seconds,
            self.predicted_tokens,
            self.predicted_seconds,
            self.n_decode,
            self.n_tokens_max,
            self.draft_tokens,
            self.draft_accepted,
            self.drafts,
        ]
    }

    /// Share of the prompt tokens seen so far that the prefix cache served.
    ///
    /// Lifetime rather than per-tick, so it stays put between requests instead of blanking out
    /// with the rates. The two counters commit at slightly different moments — the cached count
    /// lands whole when a request starts processing, the processed count accumulates batch by
    /// batch through prefill — so mid-prefill the figure reads high and settles as the prefill
    /// completes. Over a session that skew is one request's worth. `None` when the build doesn't
    /// emit the counter (anything before `b10548`), or when no prompt has been seen yet.
    pub fn prompt_reuse(&self) -> Option<f64> {
        let cached = self.prompt_cached?;
        ratio(cached, cached + self.prompt_tokens)
    }

    /// True when any counter went backwards, i.e. the child process restarted.
    ///
    /// On :11435 with `--models-max 1` this fires every time the resident model is evicted.
    pub fn is_reset_from(&self, prev: &Sample) -> bool {
        self.counters()
            .iter()
            .zip(prev.counters())
            .any(|(cur, prev)| *cur < prev)
    }
}

/// Live rates over one interval. Every field is `None` when the corresponding denominator didn't
/// advance — nothing decoded, nothing drafted — rather than being reported as zero.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rates {
    pub decode_tps: Option<f64>,
    pub prefill_tps: Option<f64>,
    pub accept_rate: Option<f64>,
    /// Acceptance at each draft position over the interval. Empty when the series is absent.
    pub accept_per_pos: Vec<f64>,
    pub accepted_per_draft: Option<f64>,
}

/// Guard against dividing by a denominator that barely moved. Below this the ratio is noise.
const EPS: f64 = 1e-6;

impl Rates {
    /// Carry forward the last value observed for each field.
    ///
    /// llama.cpp updates the metric counters when a request *completes*, so between requests every
    /// derived rate goes quiet at once. Holding the previous reading keeps the headline numbers —
    /// throughput, MTP acceptance — on screen; the UI renders held values de-emphasised so they
    /// are never mistaken for live ones.
    pub fn hold(&mut self, new: &Rates) {
        self.decode_tps = new.decode_tps.or(self.decode_tps);
        self.prefill_tps = new.prefill_tps.or(self.prefill_tps);
        self.accept_rate = new.accept_rate.or(self.accept_rate);
        self.accepted_per_draft = new.accepted_per_draft.or(self.accepted_per_draft);
        if !new.accept_per_pos.is_empty() {
            self.accept_per_pos.clone_from(&new.accept_per_pos);
        }
    }
}

fn ratio(num: f64, den: f64) -> Option<f64> {
    (den > EPS).then(|| num / den)
}

/// Derive live rates from two successive scrapes.
///
/// Returns `None` on a counter reset — the caller drops the sample and re-baselines rather than
/// emitting a negative rate.
pub fn rates(prev: &Sample, cur: &Sample) -> Option<Rates> {
    if cur.is_reset_from(prev) {
        return None;
    }
    let d_drafts = cur.drafts - prev.drafts;
    let accept_per_pos = if cur.accepted_per_pos.is_empty() || d_drafts <= EPS {
        Vec::new()
    } else {
        cur.accepted_per_pos
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let p = prev.accepted_per_pos.get(i).copied().unwrap_or(0.0);
                (c - p) / d_drafts
            })
            .collect()
    };
    Some(Rates {
        // Divided by *decode seconds*, not wall clock, so idle gaps between requests don't
        // dilute the reading.
        decode_tps: ratio(
            cur.predicted_tokens - prev.predicted_tokens,
            cur.predicted_seconds - prev.predicted_seconds,
        ),
        prefill_tps: ratio(
            cur.prompt_tokens - prev.prompt_tokens,
            cur.prompt_seconds - prev.prompt_seconds,
        ),
        accept_rate: ratio(
            cur.draft_accepted - prev.draft_accepted,
            cur.draft_tokens - prev.draft_tokens,
        ),
        accept_per_pos,
        accepted_per_draft: ratio(cur.draft_accepted - prev.draft_accepted, d_drafts),
    })
}

/// Tokens produced per `llama_decode()` call — the end-to-end speculative-decode multiplier.
/// Without speculation this is 1.0.
///
/// Computed against a **session baseline**, not the previous tick, because its two counters are
/// on different update schedules: `n_decode_total` ticks up throughout a request while
/// `tokens_predicted_total` lands all at once when the request finishes. A one-second delta
/// therefore divides a whole request's tokens by the handful of decode calls that happened to
/// fall in the final tick — observed reporting 23.08 where the true figure was 2.19.
///
/// `n_decode_total` does not advance while the model is idle (verified), so a baseline that spans
/// idle periods is not diluted by them.
pub fn tokens_per_decode(base: &Sample, cur: &Sample) -> Option<f64> {
    if cur.is_reset_from(base) {
        return None;
    }
    let tokens = cur.predicted_tokens - base.predicted_tokens;
    // Mid-request the denominator is already climbing while the numerator is still zero, which
    // would read as a hard 0.00 tokens per decode. Report nothing until a request has committed.
    if tokens <= EPS {
        return None;
    }
    ratio(tokens, cur.n_decode - base.n_decode)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference doc's Appendix sample (§ "verified samples").
    const APPENDIX: &str = "\
llamacpp:prompt_tokens_total 46
llamacpp:prompt_seconds_total 1.007
llamacpp:tokens_predicted_total 650
llamacpp:tokens_predicted_seconds_total 47.532
llamacpp:n_decode_total 248
llamacpp:n_tokens_max 425
llamacpp:spec_decode_num_draft_tokens_total 485
llamacpp:spec_decode_num_accepted_tokens_total 404
llamacpp:spec_decode_num_drafts_total 243
llamacpp:prompt_tokens_seconds 45.6802
llamacpp:predicted_tokens_seconds 13.675
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:n_busy_slots_per_decode 1
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 215
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"1\"} 189
";

    /// Captured live from :11435 on 2026-08-20, HELP/TYPE comments included.
    const LIVE: &str = "\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 127308
# HELP llamacpp:prompt_seconds_total Prompt process time
# TYPE llamacpp:prompt_seconds_total counter
llamacpp:prompt_seconds_total 154.697
llamacpp:tokens_predicted_total 15841
llamacpp:tokens_predicted_seconds_total 283.879
llamacpp:n_decode_total 6029
llamacpp:n_tokens_max 37173
llamacpp:spec_decode_num_draft_tokens_total 12432
llamacpp:spec_decode_num_accepted_tokens_total 9624
llamacpp:spec_decode_num_drafts_total 6216
llamacpp:prompt_tokens_seconds 822.951
llamacpp:predicted_tokens_seconds 55.8019
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:n_busy_slots_per_decode 1.04694
# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft position
# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 5239
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"1\"} 4385
";

    #[test]
    fn parses_the_appendix_sample() {
        let s = Sample::parse(APPENDIX);
        assert_eq!(s.prompt_tokens, 46.0);
        assert_eq!(s.predicted_tokens, 650.0);
        assert_eq!(s.predicted_seconds, 47.532);
        assert_eq!(s.n_decode, 248.0);
        assert_eq!(s.draft_accepted, 404.0);
        assert_eq!(s.busy_slots_per_decode, 1.0);
        // The two labelled series must land as distinct entries, not collide on the bare name.
        assert_eq!(s.accepted_per_pos, vec![215.0, 189.0]);
    }

    #[test]
    fn parses_the_live_scrape_and_skips_comments() {
        let s = Sample::parse(LIVE);
        assert_eq!(s.prompt_tokens, 127_308.0);
        assert_eq!(s.predicted_tokens, 15_841.0);
        assert_eq!(s.drafts, 6216.0);
        assert_eq!(s.accepted_per_pos, vec![5239.0, 4385.0]);
        assert_eq!(s.avg_predicted_tps, 55.8019);
        // HELP/TYPE lines end in a word, not a number, and must not become metrics.
        assert_eq!(s.busy_slots_per_decode, 1.04694);
    }

    /// Captured live from :11435 on 2026-08-21, build `b10548-a298422da` — the first build here
    /// to carry `prompt_tokens_cached_total` and to window the two throughput gauges. Comments
    /// stripped for length; the parser is exercised against a commented body by [`LIVE`].
    const LIVE_B10548: &str = "\
llamacpp:prompt_tokens_total 6317
llamacpp:prompt_tokens_cached_total 6602
llamacpp:prompt_seconds_total 17.1167
llamacpp:tokens_predicted_total 567
llamacpp:tokens_predicted_seconds_total 36.2226
llamacpp:n_decode_total 292
llamacpp:n_tokens_max 6886
llamacpp:spec_decode_num_draft_tokens_total 568
llamacpp:spec_decode_num_accepted_tokens_total 285
llamacpp:spec_decode_num_drafts_total 284
llamacpp:prompt_tokens_seconds 0
llamacpp:predicted_tokens_seconds 0
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:n_busy_slots_per_decode 1
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 178
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"1\"} 107
";

    #[test]
    fn prompt_reuse_is_the_cache_share_of_the_whole_prompt() {
        let s = Sample::parse(LIVE_B10548);
        assert_eq!(s.prompt_cached, Some(6602.0));
        assert_eq!(s.n_tokens_max, 6886.0);
        // `prompt_tokens_total` counts only what was actually prefilled, so the whole prompt is
        // the sum of the two: 6602 / (6602 + 6317) = 51.1 %. Both gauges read 0 in this capture
        // because the preceding scrape emptied their window — which is exactly why they are not
        // the throughput source.
        let reuse = s.prompt_reuse().unwrap();
        assert!((reuse - 6602.0 / 12_919.0).abs() < 1e-9, "got {reuse}");
        assert_eq!(s.avg_prompt_tps, 0.0);
    }

    #[test]
    fn absent_cache_counter_reads_as_unknown_not_as_no_reuse() {
        // Anything before b10548 never emits the series. Reporting 0 % reuse there would be a
        // measurement the server never made.
        let old = Sample::parse(LIVE);
        assert_eq!(old.prompt_cached, None);
        assert_eq!(old.prompt_reuse(), None);
        // ... and a build that emits it with nothing cached yet does mean zero.
        let fresh = Sample::parse(
            "llamacpp:prompt_tokens_total 40\nllamacpp:prompt_tokens_cached_total 0\n",
        );
        assert_eq!(fresh.prompt_reuse(), Some(0.0));
    }

    #[test]
    fn a_high_water_mark_that_drops_is_a_reset() {
        // `n_tokens_max` is a running max, so the only way it falls is a fresh child process —
        // which makes it a reset signal even though it is not a running total.
        let prev = Sample::parse(LIVE_B10548);
        let cur = Sample { n_tokens_max: 12.0, ..prev.clone() };
        assert!(cur.is_reset_from(&prev));
        assert_eq!(rates(&prev, &cur), None);
    }

    #[test]
    fn absent_per_pos_series_is_empty_not_zeroed() {
        // The per-pos series don't exist until spec decoding has run. Absent != zero.
        let s = Sample::parse("llamacpp:tokens_predicted_total 10\n");
        assert!(s.accepted_per_pos.is_empty());
        assert_eq!(s.predicted_tokens, 10.0);
    }

    #[test]
    fn live_rates_come_from_deltas_not_lifetime_gauges() {
        // The doc's verified two-generation pair: the gauge drifts 13.4354 -> 13.6750 while the
        // interval itself ran at 250 tokens / 17.76 s = 14.08 tok/s.
        let prev = Sample::parse(
            "llamacpp:tokens_predicted_total 400\n\
             llamacpp:tokens_predicted_seconds_total 29.772\n\
             llamacpp:predicted_tokens_seconds 13.4354\n",
        );
        let cur = Sample::parse(
            "llamacpp:tokens_predicted_total 650\n\
             llamacpp:tokens_predicted_seconds_total 47.532\n\
             llamacpp:predicted_tokens_seconds 13.675\n",
        );
        let r = rates(&prev, &cur).unwrap();
        let tps = r.decode_tps.unwrap();
        assert!((tps - 250.0 / 17.76).abs() < 1e-3, "got {tps}");
        // Emphatically not the lifetime average.
        assert!((tps - cur.avg_predicted_tps).abs() > 0.4);
    }

    #[test]
    fn idle_interval_yields_none_rather_than_zero() {
        let s = Sample::parse(APPENDIX);
        // Nothing moved between scrapes: no denominator, so no rate to report.
        let r = rates(&s, &s).unwrap();
        assert_eq!(r.decode_tps, None);
        assert_eq!(r.prefill_tps, None);
        assert_eq!(r.accept_rate, None);
        assert_eq!(tokens_per_decode(&s, &s), None);
        assert!(r.accept_per_pos.is_empty());
    }

    #[test]
    fn counter_reset_is_detected_and_drops_the_sample() {
        let prev = Sample::parse(APPENDIX);
        // A reload restarts the child, so every counter restarts near zero.
        let cur = Sample::parse(
            "llamacpp:prompt_tokens_total 5\n\
             llamacpp:tokens_predicted_total 12\n\
             llamacpp:tokens_predicted_seconds_total 0.9\n",
        );
        assert!(cur.is_reset_from(&prev));
        // Without the guard this would report a large negative rate.
        assert_eq!(rates(&prev, &cur), None);
    }

    #[test]
    fn spec_decode_derivations_match_the_documented_numbers() {
        let zero = Sample::default();
        let cur = Sample::parse(APPENDIX);
        let r = rates(&zero, &cur).unwrap();
        // 404 / 485 = 83.3 % acceptance.
        assert!((r.accept_rate.unwrap() - 404.0 / 485.0).abs() < 1e-9);
        // 404 / 243 = 1.66 accepted per verification step (ceiling 2.0).
        assert!((r.accepted_per_draft.unwrap() - 404.0 / 243.0).abs() < 1e-9);
        // 650 / 248 = 2.62 tokens per target decode call.
        assert!((tokens_per_decode(&zero, &cur).unwrap() - 650.0 / 248.0).abs() < 1e-9);
        // Per-position: 215/243 = 88.5 %, 189/243 = 77.8 %.
        assert!((r.accept_per_pos[0] - 215.0 / 243.0).abs() < 1e-9);
        assert!((r.accept_per_pos[1] - 189.0 / 243.0).abs() < 1e-9);
    }

    #[test]
    fn tokens_per_decode_uses_a_baseline_not_a_single_tick() {
        // Reproduces the live skew: n_decode advances every tick, but the token count lands in
        // one lump when the request completes.
        let base = Sample::default();
        let mid = Sample { n_decode: 124.0, ..Sample::default() };
        let done = Sample { predicted_tokens: 300.0, n_decode: 137.0, ..Sample::default() };

        // Against the previous tick this reads 300/13 = 23.08 — the artifact seen live.
        let per_tick = (done.predicted_tokens - mid.predicted_tokens) / (done.n_decode - mid.n_decode);
        assert!((per_tick - 23.07).abs() < 0.02);

        // Against the session baseline it reads the truth: 300 tokens over 137 decode calls.
        let v = tokens_per_decode(&base, &done).unwrap();
        assert!((v - 300.0 / 137.0).abs() < 1e-9, "got {v}");
        assert!((v - 2.19).abs() < 0.01);
    }

    #[test]
    fn tokens_per_decode_is_absent_mid_request() {
        // n_decode advances during generation; the token count lands only at the end. Dividing
        // one by the other in between reports 0.00, which reads as "speculation is doing nothing".
        let base = Sample::default();
        let mid = Sample { n_decode: 124.0, ..Sample::default() };
        assert_eq!(tokens_per_decode(&base, &mid), None);
    }

    #[test]
    fn tokens_per_decode_drops_a_reset_baseline() {
        let base = Sample::parse(APPENDIX);
        let after_reload = Sample { predicted_tokens: 10.0, n_decode: 4.0, ..Sample::default() };
        assert_eq!(tokens_per_decode(&base, &after_reload), None);
    }

    #[test]
    fn sparse_per_pos_positions_keep_their_index() {
        // Only position 2 present: it must land at index 2, not index 0.
        let s = Sample::parse(
            "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"2\"} 7\n",
        );
        assert_eq!(s.accepted_per_pos, vec![0.0, 0.0, 7.0]);
    }
}
