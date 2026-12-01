//! Serde types for the router's JSON endpoints: `/v1/models`, `/slots`, `/props` — and loom-serve's
//! `/v1/models`, which is OpenAI-shaped too but carries its readiness elsewhere.
//!
//! Deliberately partial — unknown fields are ignored, so the ~40-field sampler dump on each slot
//! and the multi-kilobyte chat template in `/props` are never materialised.

use serde::Deserialize;

// ---------------------------------------------------------------------------------------------
// GET /v1/models
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct ModelsResponse {
    pub data: Vec<ModelEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    /// Unix seconds.
    ///
    /// The upstream docs describe this as the model's load time, which would make it a useful
    /// generation counter. On build `b10327-69bf64379` it is not: every entry — loaded, unloaded,
    /// and the synthetic `DEFAULT` — carries the *response* wall-clock, changing on every poll.
    /// Reload detection therefore comes from the metric counters going backwards
    /// ([`crate::metrics::Sample::is_reset_from`]), not from this field.
    #[allow(dead_code, reason = "wall-clock on this build, not a load time; see doc comment")]
    #[serde(default)]
    pub created: i64,
    #[serde(default)]
    pub status: ModelStatus,
    /// `null` unless the model is loaded.
    #[serde(default)]
    pub meta: Option<ModelMeta>,
    /// The section's context window, on every entry since b12858 — loaded or not. The only size
    /// figure an entry that isn't loaded carries.
    #[serde(default)]
    pub context_length: Option<u64>,
}

impl ModelEntry {
    /// The transitional state worth a status line, or `None` for `loaded` (which gets a pane) and
    /// plain `unloaded` (which is only counted).
    pub fn phase(&self) -> Option<Phase> {
        let st = &self.status;
        match st.value {
            Status::Loading => Some(Phase::Loading),
            Status::Sleeping => Some(Phase::Sleeping),
            // `downloaded` is the instant between the last byte and the router's next reload.
            Status::Downloading | Status::Downloaded => Some(Phase::Downloading),
            Status::Failed => Some(Phase::Failed { exit_code: st.exit_code }),
            // The router has no `failed` value of its own: a load that died is `unloaded` with
            // `failed: true` and the child's exit code (llama.cpp `server-models.cpp`,
            // `is_failed()`). A clean unload exits 0 and carries neither.
            Status::Unloaded if st.failed || st.exit_code.is_some_and(|c| c != 0) => {
                Some(Phase::Failed { exit_code: st.exit_code })
            }
            Status::Unloaded | Status::Loaded | Status::Unknown => None,
        }
    }

    /// The context window, from the entry itself or else from the loaded meta.
    pub fn n_ctx(&self) -> Option<u64> {
        self.context_length
            .or_else(|| self.meta.as_ref().map(|m| m.n_ctx))
            .filter(|n| *n > 0)
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ModelStatus {
    #[serde(default)]
    pub value: Status,
    /// The child's exit status. Present with [`Self::failed`] on a load that died.
    #[serde(default)]
    pub exit_code: Option<i64>,
    #[serde(default)]
    pub failed: bool,
    /// The child's argv, as the router launches it: `--alias <id>` and `--port <n>` among it.
    /// [`crate::procmem`] finds the child's PID by these.
    #[serde(default)]
    pub args: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    #[default]
    Unloaded,
    Loading,
    Loaded,
    /// Parked by `--sleep-idle-seconds`: the child is still running, and any request to it —
    /// a `/slots` read included — wakes it. So it is never scraped.
    Sleeping,
    Downloading,
    Downloaded,
    /// Listed by the upstream docs; the router reports a failed load as `unloaded` + `failed`.
    Failed,
    /// Forward-compatibility: a state this build doesn't know about must not fail the whole
    /// inventory parse.
    #[serde(other)]
    Unknown,
}

impl Status {
    /// Only `loaded` ids may be scraped. Everything else is skipped so a poll can never touch —
    /// and therefore never autoload, or wake — a model that isn't serving.
    pub const fn is_loaded(self) -> bool {
        matches!(self, Status::Loaded)
    }
}

/// A model on its way in or out, shown as a status line rather than a pane. Never scraped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// llama-server `loading`, or a loom deployment `preparing`.
    Loading,
    Sleeping,
    /// The router's `/v1/models` carries no download progress (it is only on `/models/sse`).
    Downloading,
    Failed { exit_code: Option<i64> },
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelMeta {
    #[serde(default)]
    pub n_ctx: u64,
    #[allow(dead_code, reason = "part of the documented meta payload; not surfaced")]
    #[serde(default)]
    pub n_params: u64,
    /// The weights' bytes. The only memory figure the API offers, and a floor: the KV cache and
    /// compute buffers come on top. The whole footprint is read off the child itself, see
    /// [`crate::procmem`].
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub ftype: String,
}

/// The synthetic entry materialised from the `[DEFAULT]` ini section. Never loadable; must be
/// filtered out of every inventory.
pub const SYNTHETIC_DEFAULT_ID: &str = "DEFAULT";

// ---------------------------------------------------------------------------------------------
// GET /slots
// ---------------------------------------------------------------------------------------------

/// One slot of a loaded model.
///
/// Only the first four fields are guaranteed. A slot that has *served a request at some point*
/// keeps the rest populated even while idle (verified live: all four idle slots of
/// `qwen3.6-35B-A3B-UD-Q8_K_XL` carried `id_task`/`n_prompt_tokens`/`next_token`), while a
/// never-used slot carries only the minimal set — hence `Option` on everything else.
#[derive(Debug, Clone, Deserialize)]
pub struct Slot {
    pub id: u32,
    #[serde(default)]
    pub n_ctx: u64,
    #[serde(default)]
    pub speculative: bool,
    #[serde(default)]
    pub is_processing: bool,
    #[allow(dead_code, reason = "documents the payload; carries no display value")]
    #[serde(default)]
    pub id_task: Option<i64>,
    #[serde(default)]
    pub n_prompt_tokens: Option<u64>,
    /// Prefill progress. Live during prefill; retains the previous request's value while idle.
    #[serde(default)]
    pub n_prompt_tokens_processed: Option<u64>,
    #[serde(default)]
    pub n_prompt_tokens_cache: Option<u64>,
    /// The sampler dump. Only `speculative.types` is read; the other ~40 keys are skipped.
    #[serde(default)]
    pub params: Option<SlotParams>,
    /// An **array**, not an object — upstream docs disagree with this build. Read `[0]`.
    #[serde(default)]
    pub next_token: Option<Vec<NextToken>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct SlotParams {
    /// Comma-separated drafting modes: `"none,draft-mtp"`, `"none,draft-dspark"`, … — verified
    /// live at b12858. The per-slot value is the truthful one; `/props` defaults read `"none"`
    /// even on a speculating model. Carried by any slot that has served a request, and kept while
    /// it idles; a never-used slot has no `params` at all.
    #[serde(default, rename = "speculative.types")]
    pub speculative_types: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NextToken {
    #[allow(dead_code, reason = "documents the payload; is_processing is the signal used")]
    #[serde(default)]
    pub has_next_token: bool,
    #[serde(default)]
    pub n_remain: i64,
    #[serde(default)]
    pub n_decoded: i64,
}

impl Slot {
    fn next_token(&self) -> Option<&NextToken> {
        self.next_token.as_ref()?.first()
    }

    /// Tokens occupying the context window, and the window size.
    ///
    /// `n_prompt_tokens` is the occupancy directly — verified live, it tracks prefill batch by
    /// batch (2048 at a time) and then climbs one-for-one with each generated token. The doc's
    /// `(n_prompt_tokens + n_decoded) / n_ctx` therefore double-counts generation, and during
    /// prefill adds `n_decoded` left over from the *previous* request on top of that.
    ///
    /// Meaningful **only while processing**: an idle slot's residue reads `n_prompt_tokens = 0`
    /// alongside `n_prompt_tokens_processed = 9147`.
    pub fn context_fill(&self) -> Option<(u64, u64)> {
        if !self.is_processing || self.n_ctx == 0 {
            return None;
        }
        Some((self.n_prompt_tokens?, self.n_ctx))
    }

    /// Tokens generated so far on this slot, live. This is the counter that actually moves during
    /// generation — the aggregate `/metrics` token counters only commit when a request finishes.
    pub fn decoded(&self) -> Option<i64> {
        Some(self.next_token()?.n_decoded)
    }

    /// Prompt tokens prefilled so far, live. Advances in physical-batch steps during prefill and
    /// then holds flat for the rest of the request.
    pub fn prefilled(&self) -> Option<u64> {
        self.n_prompt_tokens_processed
    }

    /// Fraction of the prompt served from the prefix cache, while processing.
    pub fn cache_hit_rate(&self) -> Option<f64> {
        if !self.is_processing {
            return None;
        }
        let total = self.n_prompt_tokens?;
        let cached = self.n_prompt_tokens_cache?;
        (total > 0).then(|| cached as f64 / total as f64)
    }

    /// Generation progress, `decoded / (decoded + remaining)`.
    ///
    /// `None` on a request with no token limit: llama.cpp reports `n_remain: -1` for the whole
    /// request then (verified live at b12858 — 1140 tokens decoded, `-1` on every read), and
    /// clamping that to zero made `total == done`, so every chat client that omits `max_tokens`
    /// read `gen 100%` from its first token.
    pub fn progress(&self) -> Option<f64> {
        let nt = self.next_token()?;
        if nt.n_remain < 0 {
            return None;
        }
        let done = nt.n_decoded.max(0) as f64;
        let total = done + nt.n_remain as f64;
        (total > 0.0).then(|| done / total)
    }

    /// The drafter this slot speculates with, as a short label — see [`spec_label`]. `None` on a
    /// never-used slot, which carries no `params` yet.
    pub fn spec_label(&self) -> Option<String> {
        spec_label(self.params.as_ref()?.speculative_types.as_deref()?)
    }
}

/// Short label for a `speculative.types` value: `none` entries dropped, known modes renamed, the
/// rest kept verbatim, joined with `+` (`"none,draft-mtp,ngram-mod"` → `MTP+ngram`). `None` when
/// nothing but `none` is left.
pub fn spec_label(types: &str) -> Option<String> {
    let parts: Vec<&str> = types
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty() && *t != "none")
        .map(|t| match t {
            "draft-mtp" => "MTP",
            "draft-dspark" => "DSpark",
            "ngram-mod" => "ngram",
            other => other,
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("+"))
}

// ---------------------------------------------------------------------------------------------
// GET /props
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct Props {
    #[serde(default)]
    pub total_slots: u32,
    #[serde(default)]
    pub model_ftype: String,
    #[serde(default)]
    pub build_info: String,
    /// Capability probe: when false, grey the throughput panel out rather than erroring.
    #[serde(default = "yes")]
    pub endpoint_metrics: bool,
    #[serde(default = "yes")]
    pub endpoint_slots: bool,
}

const fn yes() -> bool {
    true
}

// ---------------------------------------------------------------------------------------------
// loom-serve: GET /v1/models
// ---------------------------------------------------------------------------------------------

/// Loom's inventory. OpenAI-shaped like the router's, but readiness lives in `loom.registration`
/// rather than `status.value`, and it lists prepared deployments only.
#[derive(Debug, Deserialize)]
pub struct LoomModelsResponse {
    pub data: Vec<LoomModelEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LoomModelEntry {
    pub id: String,
    #[serde(default)]
    pub context_length: u64,
    #[serde(default)]
    pub loom: LoomRegistration,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct LoomRegistration {
    /// `registered|preparing|ready|retiring|failed|release_failed`. Kept as text: a state this
    /// build doesn't know about must read as "not ready", not fail the inventory.
    #[serde(default)]
    pub registration: String,
    /// The memory pool the deployment lives in, keyed as `/v1/status` lists them. Several models
    /// can share one.
    #[serde(default)]
    pub pool: String,
}

// ---------------------------------------------------------------------------------------------
// loom-serve GET /v1/status — only the pools' committed storage is read
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
pub struct LoomStatus {
    #[serde(default)]
    pub server: LoomServer,
}

#[derive(Debug, Default, Deserialize)]
pub struct LoomServer {
    #[serde(default)]
    pub resources: LoomResources,
}

#[derive(Debug, Default, Deserialize)]
pub struct LoomResources {
    #[serde(default)]
    pub pools: Vec<LoomPool>,
}

#[derive(Debug, Deserialize)]
pub struct LoomPool {
    pub key: String,
    #[serde(default)]
    pub memory: LoomPoolMemory,
}

#[derive(Debug, Default, Deserialize)]
pub struct LoomPoolMemory {
    #[serde(default)]
    pub storage: LoomPoolStorage,
}

#[derive(Debug, Default, Deserialize)]
pub struct LoomPoolStorage {
    /// Device memory the pool holds for its models' weights and caches. With `fixed` backing it
    /// is committed up front and never moves; `elastic` grows and shrinks with activation.
    #[serde(default)]
    pub committed_bytes: u64,
}

impl LoomStatus {
    /// The pool's committed storage, or `None` for a pool `/v1/status` doesn't list.
    pub fn committed(&self, pool: &str) -> Option<u64> {
        let pools = &self.server.resources.pools;
        pools.iter().find(|p| p.key == pool).map(|p| p.memory.storage.committed_bytes)
    }
}

impl LoomModelEntry {
    /// Only a ready deployment is shown. Reads never activate weights on loom, so this is about
    /// what is worth drawing, not about a footgun.
    pub fn is_ready(&self) -> bool {
        self.loom.registration == "ready"
    }

    /// The header's context figure. Loom reports no resident size or quantization per model.
    pub fn meta(&self) -> ModelMeta {
        ModelMeta { n_ctx: self.context_length, n_params: 0, size: 0, ftype: String::new() }
    }

    /// A deployment on its way in, or one whose lifecycle failed. `registered` (not prepared)
    /// and `retiring` (on its way out) are neither serving nor using the GPU, so get no line.
    pub fn phase(&self) -> Option<Phase> {
        match self.loom.registration.as_str() {
            "preparing" => Some(Phase::Loading),
            "failed" | "release_failed" => Some(Phase::Failed { exit_code: None }),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Captured live from :11435 — an idle slot that has previously served a request. It carries
    /// the *full* key set, which the reference doc says only busy slots do. Modelling those fields
    /// as non-optional would fail here, and modelling context fill without the `is_processing`
    /// guard would report 0/262144 for a slot that just processed 9147 tokens.
    const IDLE_SLOT_WITH_RESIDUE: &str = r#"[{
        "id": 0, "n_ctx": 262144, "speculative": true, "is_processing": false,
        "id_task": 2572, "n_prompt_tokens": 0, "n_prompt_tokens_processed": 9147,
        "n_prompt_tokens_cache": 0,
        "params": {"seed": 4294967295, "temperature": 1.0, "top_k": 20},
        "next_token": [{"has_next_token": false, "has_new_line": true, "n_remain": 0, "n_decoded": 0}]
    }]"#;

    /// A never-used slot: the minimal key set the docs describe.
    const PRISTINE_SLOT: &str =
        r#"[{"id": 1, "n_ctx": 262144, "speculative": true, "is_processing": false}]"#;

    const BUSY_SLOT: &str = r#"[{
        "id": 3, "n_ctx": 4096, "speculative": true, "is_processing": true,
        "id_task": 159, "n_prompt_tokens": 100, "n_prompt_tokens_processed": 20,
        "n_prompt_tokens_cache": 25,
        "params": {"seed": 1},
        "next_token": [{"has_next_token": true, "has_new_line": true, "n_remain": 163, "n_decoded": 87}]
    }]"#;

    #[test]
    fn idle_slot_with_residue_parses_and_reports_no_fill() {
        let slots: Vec<Slot> = serde_json::from_str(IDLE_SLOT_WITH_RESIDUE).unwrap();
        let s = &slots[0];
        assert!(!s.is_processing);
        assert_eq!(s.id_task, Some(2572));
        assert_eq!(s.n_prompt_tokens_processed, Some(9147));
        // The residue must not be rendered as live context occupancy.
        assert_eq!(s.context_fill(), None);
        assert_eq!(s.cache_hit_rate(), None);
    }

    #[test]
    fn pristine_slot_parses_with_everything_absent() {
        let slots: Vec<Slot> = serde_json::from_str(PRISTINE_SLOT).unwrap();
        let s = &slots[0];
        assert_eq!(s.id, 1);
        assert_eq!(s.id_task, None);
        assert_eq!(s.n_prompt_tokens, None);
        assert!(s.next_token.is_none());
        assert_eq!(s.context_fill(), None);
        assert_eq!(s.progress(), None);
    }

    #[test]
    fn busy_slot_derives_fill_progress_and_cache() {
        let slots: Vec<Slot> = serde_json::from_str(BUSY_SLOT).unwrap();
        let s = &slots[0];
        // n_prompt_tokens is the occupancy already; adding n_decoded would report 187.
        assert_eq!(s.context_fill(), Some((100, 4096)));
        assert_eq!(s.decoded(), Some(87));
        assert_eq!(s.prefilled(), Some(20));
        assert_eq!(s.cache_hit_rate(), Some(0.25));
        let p = s.progress().unwrap();
        assert!((p - 87.0 / 250.0).abs() < 1e-9);
    }

    /// Captured live from MiniCPM5-2B-Q8_0 on :11437 at b12858, 2026-11-30: a chat request with no
    /// `max_tokens`, mid-generation. `n_remain` stays -1 for the whole request. `params` trimmed
    /// to the one key read plus a neighbor.
    const UNLIMITED_DSPARK_SLOTS: &str = r#"[
        {"id": 0, "n_ctx": 131072, "speculative": true, "is_processing": true,
         "id_task": 0, "n_prompt_tokens": 114, "n_prompt_tokens_processed": 26,
         "n_prompt_tokens_cache": 0,
         "params": {"seed": 4294967295, "speculative.types": "none,draft-dspark"},
         "next_token": [{"has_next_token": true, "has_new_line": true, "n_remain": -1, "n_decoded": 81}]},
        {"id": 1, "n_ctx": 131072, "speculative": true, "is_processing": false}
    ]"#;

    #[test]
    fn an_unlimited_request_has_no_progress_but_still_counts_tokens() {
        let slots: Vec<Slot> = serde_json::from_str(UNLIMITED_DSPARK_SLOTS).unwrap();
        let s = &slots[0];
        // Clamping -1 to 0 made this 81 / 81 = 100 %.
        assert_eq!(s.progress(), None);
        assert_eq!(s.decoded(), Some(81));
    }

    #[test]
    fn a_limited_request_that_has_finished_reads_complete() {
        let json = r#"[{"id":0,"n_ctx":4096,"speculative":false,"is_processing":true,
            "next_token":[{"n_remain":0,"n_decoded":250}]}]"#;
        let slots: Vec<Slot> = serde_json::from_str(json).unwrap();
        assert_eq!(slots[0].progress(), Some(1.0));
    }

    #[test]
    fn the_drafter_label_comes_from_the_slot_params() {
        let slots: Vec<Slot> = serde_json::from_str(UNLIMITED_DSPARK_SLOTS).unwrap();
        assert_eq!(slots[0].spec_label().as_deref(), Some("DSpark"));
        // A never-used slot has no params, so it can't say.
        assert_eq!(slots[1].spec_label(), None);
        // The residue slot carries params without the key: unknown, not an error.
        let idle: Vec<Slot> = serde_json::from_str(IDLE_SLOT_WITH_RESIDUE).unwrap();
        assert_eq!(idle[0].spec_label(), None);
    }

    #[test]
    fn spec_labels_rename_known_modes_and_keep_the_rest() {
        assert_eq!(spec_label("none,draft-mtp").as_deref(), Some("MTP"));
        assert_eq!(spec_label("none,draft-dspark").as_deref(), Some("DSpark"));
        assert_eq!(spec_label("none,ngram-mod").as_deref(), Some("ngram"));
        assert_eq!(spec_label("none,draft-mtp,ngram-mod").as_deref(), Some("MTP+ngram"));
        assert_eq!(spec_label("none,draft-eagle3").as_deref(), Some("draft-eagle3"));
        assert_eq!(spec_label("none"), None);
        assert_eq!(spec_label(""), None);
    }

    #[test]
    fn context_fill_does_not_double_count_generation() {
        // Captured shape from a live generation: n_prompt_tokens climbs one-for-one with
        // n_decoded off a 16-token prompt, so it already includes what has been generated.
        for (decoded, prompt) in [(4, 20), (117, 133), (244, 260)] {
            let json = format!(
                r#"[{{"id":0,"n_ctx":262144,"speculative":true,"is_processing":true,
                      "n_prompt_tokens":{prompt},"n_prompt_tokens_processed":16,
                      "next_token":[{{"n_remain":10,"n_decoded":{decoded}}}]}}]"#
            );
            let slots: Vec<Slot> = serde_json::from_str(&json).unwrap();
            assert_eq!(slots[0].context_fill(), Some((prompt, 262_144)));
        }
    }

    #[test]
    fn status_round_trips_and_tolerates_unknown_states() {
        let json = r#"{"data":[
            {"id":"DEFAULT","status":{"value":"unloaded"},"meta":null},
            {"id":"a","created":1,"status":{"value":"loaded"},
             "meta":{"n_ctx":262144,"n_params":27320697856,"size":35765489664,"ftype":"Q8_0"}},
            {"id":"b","status":{"value":"warp-speed"}}
        ]}"#;
        let r: ModelsResponse = serde_json::from_str(json).unwrap();
        assert_eq!(r.data[0].status.value, Status::Unloaded);
        assert!(r.data[0].meta.is_none());
        assert!(r.data[1].status.value.is_loaded());
        assert_eq!(r.data[1].meta.as_ref().unwrap().size, 35_765_489_664);
        // An unrecognised state degrades to Unknown instead of failing the inventory.
        assert_eq!(r.data[2].status.value, Status::Unknown);
        assert!(!r.data[2].status.value.is_loaded());
    }

    /// The status shapes `server-models.cpp` (c060ca974) emits. `loaded`/`unloaded` and
    /// `context_length` on unloaded entries are as read live at b12858; the rest are from source.
    const TRANSITIONAL: &str = r#"{"data":[
        {"id":"a","status":{"value":"loading","args":[]},"context_length":262144},
        {"id":"b","status":{"value":"unloaded","args":[],"exit_code":1,"failed":true},"context_length":131072},
        {"id":"c","status":{"value":"sleeping","args":[]},"context_length":32768,
         "meta":{"n_ctx":32768,"size":1000,"ftype":"Q8_0"}},
        {"id":"d","status":{"value":"downloading"}},
        {"id":"e","status":{"value":"downloaded"}},
        {"id":"f","status":{"value":"unloaded","args":[],"preset":"[f]\n"},"context_length":131072},
        {"id":"g","status":{"value":"failed","exit_code":139}},
        {"id":"h","status":{"value":"loaded"},"meta":{"n_ctx":4096,"size":1,"ftype":"Q8_0"}}
    ]}"#;

    #[test]
    fn transitional_states_map_to_phases_and_a_clean_unload_is_not_one() {
        let r: ModelsResponse = serde_json::from_str(TRANSITIONAL).unwrap();
        let phases: Vec<Option<Phase>> = r.data.iter().map(ModelEntry::phase).collect();
        assert_eq!(
            phases,
            vec![
                Some(Phase::Loading),
                // The router has no `failed` value: it is `unloaded` with the flag and the code.
                Some(Phase::Failed { exit_code: Some(1) }),
                Some(Phase::Sleeping),
                Some(Phase::Downloading),
                Some(Phase::Downloading),
                None,
                Some(Phase::Failed { exit_code: Some(139) }),
                // Loaded gets a pane, not a status line.
                None,
            ]
        );
        assert_eq!(r.data[0].n_ctx(), Some(262_144), "context without loading the model");
        assert_eq!(r.data[3].n_ctx(), None);
        // A sleeping model is never polled: one request would wake it.
        assert!(!r.data[2].status.value.is_loaded());
    }

    #[test]
    fn loom_registrations_that_are_not_ready_get_a_phase_only_when_they_matter() {
        let entry = |reg: &str| LoomModelEntry {
            id: "m".into(),
            context_length: 0,
            loom: LoomRegistration { registration: reg.into(), pool: String::new() },
        };
        assert_eq!(entry("preparing").phase(), Some(Phase::Loading));
        assert_eq!(entry("failed").phase(), Some(Phase::Failed { exit_code: None }));
        assert_eq!(entry("release_failed").phase(), Some(Phase::Failed { exit_code: None }));
        for quiet in ["ready", "registered", "retiring", ""] {
            assert_eq!(entry(quiet).phase(), None, "{quiet}");
        }
    }

    #[test]
    fn props_ignores_the_bulky_fields_and_defaults_capabilities() {
        let json = r#"{"total_slots":4,"model_alias":"m","model_ftype":"Q8_0",
            "chat_template":"a very long template","chat_template_caps":{"tools":true},
            "endpoint_metrics":true,"endpoint_slots":true,"is_sleeping":false,
            "build_info":"b10327-69bf64379"}"#;
        let p: Props = serde_json::from_str(json).unwrap();
        assert_eq!(p.total_slots, 4);
        assert_eq!(p.build_info, "b10327-69bf64379");
        assert!(p.endpoint_metrics && p.endpoint_slots);

        // Absent capability keys mean "supported", not "off" — otherwise every panel greys out.
        let bare: Props = serde_json::from_str("{}").unwrap();
        assert!(bare.endpoint_metrics && bare.endpoint_slots);
    }

    /// Captured live from loom-serve 0.3.0 on :11439, 2026-11-30.
    const LOOM_MODELS: &str = r#"{"object":"list","data":[
        {"object":"model","id":"thinkingmachines/Inkling-2-Mini","created":1796070755,"owned_by":"local",
         "input_modalities":["text"],"output_modalities":["text"],
         "reasoning":true,"supported_reasoning_levels":["none","minimal","low","medium","high","xhigh"],
         "default_reasoning_level":"high","context_length":32768,"limits":{"max_output_tokens":32768},
         "loom":{"kind":"text","endpoint":"/v1/chat/completions","tokenize":true,"input_tokens":true,
                 "variants":{"selected":1,"count":1},"incarnation":1,"registration":"ready",
                 "device":"device","pool":"pool"}},
        {"object":"model","id":"warming-up","loom":{"registration":"preparing"}},
        {"object":"model","id":"bare"}
    ]}"#;

    #[test]
    fn loom_inventory_reads_registration_not_router_status() {
        let r: LoomModelsResponse = serde_json::from_str(LOOM_MODELS).unwrap();
        assert_eq!(r.data.len(), 3);
        assert!(r.data[0].is_ready());
        assert_eq!(r.data[0].meta().n_ctx, 32_768);
        assert!(!r.data[1].is_ready(), "preparing is not ready");
        assert!(!r.data[2].is_ready(), "no registration at all is not ready either");
        assert_eq!(r.data[0].loom.pool, "pool");
    }

    /// The pool entry of loom-serve 0.3.0's `/v1/status` on :11439, 2026-12-01, serving
    /// inkling-2-mini at 32k context (workspace counters trimmed).
    const LOOM_STATUS: &str = r#"{"data":[],"server":{"worker_count":1,"resources":{"pools":[
        {"key":"pool","devices":[0],"idle":{"workspace_ms":0,"parameter_ms":0},
         "memory":{"backing":"fixed","retained":null,
                   "storage":{"reserved_bytes":32556208128,"committed_bytes":32556208128,"abandoned_bytes":0},
                   "workspace":{"reserved_bytes":0,"committed_bytes":1979711488,"free_bytes":1979711488}}}
    ]}}}"#;

    #[test]
    fn loom_status_reads_committed_storage_per_pool() {
        let s: LoomStatus = serde_json::from_str(LOOM_STATUS).unwrap();
        assert_eq!(s.committed("pool"), Some(32_556_208_128));
        assert_eq!(s.committed("other"), None);
        let bare: LoomStatus = serde_json::from_str("{}").unwrap();
        assert_eq!(bare.committed("pool"), None);
    }
}
