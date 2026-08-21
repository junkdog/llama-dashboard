# llama-server router API — throughput monitoring reference

Reference for building a throughput TUI (or any scraper) against the two local
`llama-server` dispatchers described in `CLAUDE.md`. Every endpoint, field, and
sample below was probed live against build **`b10327-69bf64379`** on 2026-08-18;
nothing here is inferred from upstream docs alone.

**Re-probed against `b10548-a298422da` on 2026-08-21.** The topology, routing and
autoload rules are unchanged; the `/metrics` payload is not. What moved is marked
inline and collected in §4.2.1 — one new counter, two counters that changed meaning,
and two gauges that stopped being lifetime averages.

Upstream reference: `tools/server/README.md` in ggml-org/llama.cpp.
Aggregated router-level metrics do not exist yet — see discussion
[#19197](https://github.com/ggml-org/llama.cpp/discussions/19197). Until that lands,
a monitor must fan out one scrape per *loaded* model id.

---

## 1. Topology

| Dispatcher | Port | Preset | `--models-max` | Backend |
|---|---|---|---|---|
| `llama-server.service` | 11435 | `models.ini` | **1** | ROCm/HIP, toolbox `llama-rocm-7.14` |
| `llama-server-vulkan.service` | 11437 | `models-vulkan.ini` | **4** | Vulkan radv, toolbox `llama-vulkan-radv` |

Both units already pass `--metrics`, so `/metrics` is live on every child. The router
propagates it into each model instance's argv (visible as `--metrics` in
`/v1/models[].status.args`).

Both bind `--host 0.0.0.0`; a monitor should still talk to `127.0.0.1`.

`--models-max 1` on 11435 is the single most important constraint for a monitor:
**at most one text model is resident there at a time**, and touching an unloaded id
can evict the resident one (see §3).

---

## 2. Routing rules

| Method | How the target model is selected |
|---|---|
| `POST` (`/v1/chat/completions`, `/v1/completions`, `/infill`) | `"model"` field in the JSON body |
| `GET` (`/props`, `/metrics`, `/slots`) | `?model=<id>` query parameter, URL-encoded |

Router-level endpoints that take **no** model: `/health`, `/v1/models`, `/models`,
`/models/sse`, `/models/load`, `/models/unload`.

Omitting `?model=` on a per-model GET is a hard error, not a fallback to "the loaded one":

```
$ curl -s http://127.0.0.1:11435/metrics
{"error":{"code":400,"message":"model name is missing from the request","type":"invalid_request_error"}}
```

An unknown id is a distinct error:

```
$ curl -s 'http://127.0.0.1:11435/metrics?model=does-not-exist'
{"error":{"code":400,"message":"model 'does-not-exist' not found","type":"invalid_request_error"}}
```

---

## 3. THE FOOTGUN: autoload

Auto-load is **on by default**. A bare `GET /metrics?model=<unloaded-id>` will *load
that model* — a multi-second stall, gigabytes into GTT, and on port 11435
(`--models-max 1`) it **evicts whatever was serving**. A naive "poll every model id
once a second" TUI would thrash both dispatchers into uselessness.

Every scrape MUST carry `autoload=false`:

```zsh
curl -s 'http://127.0.0.1:11437/metrics?model=qwen3.5-0.8B-UD-Q8_K_XL&autoload=false'
# {"error":{"code":400,"message":"model is not loaded","type":"invalid_request_error"}}  [http 400]
```

Verified: after that call every model on 11437 was still `unloaded`. The 400 is the
success path for a monitor — treat `"model is not loaded"` as "skip this id", not as
an error to surface.

Belt-and-braces: derive the poll set from `/v1/models` and scrape only ids whose
`status.value == "loaded"`. `--no-models-autoload` on the unit would make this
structural, but it would also break birb's on-demand model switching, so don't.

---

## 4. Endpoints

### 4.1 `GET /v1/models` (alias `GET /models`) — router inventory

No `?model=`. This is the discovery call; poll it at ~1 Hz to drive everything else.

```jsonc
{
  "data": [
    {
      "id": "qwen3.6-27B-UD-Q8_K_XL",     // == the [section] name in the .ini
      "aliases": [],
      "tags": [],
      "object": "model",
      "owned_by": "llamacpp",
      "created": 1787063316,               // unix seconds; load time for loaded models
      "status": {
        "value": "loaded",                 // see state list below
        "args": ["/usr/local/bin/llama-server", "--cache-reuse", "256", ...],
        "preset": "[DEFAULT]\ncache-reuse = 256\n..."   // raw ini text
        // "exit_code" present only on failed
        // "progress"  present only on downloading
      },
      "architecture": {
        "input_modalities": ["text"],      // ["text","image"] for the mmproj sections
        "output_modalities": ["text"]
      },
      "source": "preset",
      "can_remove": false,
      "meta": {                            // null unless loaded
        "vocab_type": 2,
        "n_vocab": 248320,
        "n_ctx": 262144,
        "n_ctx_train": 262144,
        "n_embd": 5120,
        "n_params": 27320697856,
        "size": 35765489664,               // bytes resident — good for a VRAM column
        "ftype": "Q8_0"
      }
    }
  ]
}
```

`status.value` ∈ `unloaded` | `loading` | `loaded` | `sleeping` | `downloading` | `failed`.

Notes:
- A synthetic **`DEFAULT`** entry appears on both ports, materialised from the `[DEFAULT]`
  ini section. It is never loadable — **filter it out** of any model list.
- `meta.size` is the only per-model memory figure the API offers; there is no VRAM/GTT
  reading. For actual GPU occupancy you need `rocm-smi` / `radeontop` out of band.
- `?reload=1` refreshes the list and unloads stale instances — destructive, never poll it.

Current inventory: 5 real ids on 11435, 22 on 11437.

### 4.2 `GET /metrics?model=<id>&autoload=false` — Prometheus text

The throughput source. Plain `text/plain` exposition format. Full metric set as
emitted by this build:

| Metric | Type | Semantics |
|---|---|---|
| `llamacpp:prompt_tokens_total` | counter | prompt tokens **prefilled**, lifetime of the child. Since `b10548` this excludes cache hits |
| `llamacpp:prompt_tokens_cached_total` | counter | prompt tokens served from the prefix cache. **`b10548` and later only** — absent, not zero, before that |
| `llamacpp:prompt_seconds_total` | counter | seconds spent in prefill |
| `llamacpp:tokens_predicted_total` | counter | generated tokens |
| `llamacpp:tokens_predicted_seconds_total` | counter | seconds spent decoding |
| `llamacpp:n_decode_total` | counter | `llama_decode()` calls, excluding speculative and multimodal decodes |
| `llamacpp:n_tokens_max` | counter | largest sequence length (prompt + generation) ever held. A `std::max` high-water mark — it never decreases within one child, so a drop *is* a restart |
| `llamacpp:spec_decode_num_draft_tokens_total` | counter | MTP tokens drafted |
| `llamacpp:spec_decode_num_accepted_tokens_total` | counter | drafted tokens accepted by the target |
| `llamacpp:spec_decode_num_drafts_total` | counter | verification steps |
| `llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="N"}` | counter | **labelled**; one series per draft slot |
| `llamacpp:prompt_tokens_seconds` | gauge | prefill tok/s — *lifetime average* through `b10327`, **window between two scrapes** from `b10548` |
| `llamacpp:predicted_tokens_seconds` | gauge | decode tok/s — same change |
| `llamacpp:requests_processing` | gauge | in-flight requests |
| `llamacpp:requests_deferred` | gauge | queued (all slots busy) |
| `llamacpp:n_busy_slots_per_decode` | gauge | mean busy slots per decode call |

**On `b10327` the two `*_tokens_seconds` gauges are lifetime aggregates, not instantaneous
rates.** Verified across two successive generations:

| after | `tokens_predicted_total` | `tokens_predicted_seconds_total` | ratio | `predicted_tokens_seconds` |
|---|---|---|---|---|
| gen 1 | 400 | 29.772 | 13.4354 | **13.4354** |
| gen 2 | 650 | 47.532 | 13.6750 | **13.6750** |

They are exactly `total / seconds_total`. A TUI that plots these directly will show a
flat, slowly-drifting line that never reacts to the current request. Compute live rates
from counter deltas instead (§5).

**On `b10548` they are no longer lifetime — and are worse, not better, for a monitor.**
See §4.2.1. Keep using the deltas.

#### 4.2.1 Build delta: `b10327` → `b10548`

Three upstream PRs landed between the two builds. All of them touch this document.

**[#26920](https://github.com/ggml-org/llama.cpp/pull/26920) — metrics refactor and
correctness fixes.** Read from `tools/server/server-task.cpp` and
`server-common.h`, confirmed against a live scrape:

- New counter `llamacpp:prompt_tokens_cached_total`; `prompt_tokens_total` now counts
  only tokens actually prefilled. The two are disjoint and sum to the whole prompt.
  They do not commit at the same instant: the cached count lands whole when a request
  starts processing, the processed count flushes batch by batch through prefill.
- `prompt_tokens_total` / `prompt_seconds_total` are now tied to the *batch*, so they
  advance during prefill rather than in one lump at the end of the request. The
  `tokens_predicted_*` and `spec_decode_*` counters still commit on slot release.
- The gauges now read from a bucket that `/metrics` **empties as it renders it** — the
  handler posts its metrics task with `metrics_reset_bucket = true`, so each gauge
  reports only what happened since the previous scrape *by anyone*. Two scrapers on one
  model split the readings between them; scrape twice in a row and the second reads 0.
  Observed exactly that: `prompt_tokens_total 6317` over `prompt_seconds_total 17.1167`
  (= 369 tok/s lifetime) alongside `prompt_tokens_seconds 0`.
- The rate now divides by decode *steps* and drops the first generated token, which is
  free — it comes from the last prompt batch's logits.
- Correctness fixes worth knowing if you compare old numbers to new: `t_prompt_processing`
  used to be counted once per slot for a batch several slots shared, and metrics were
  dropped entirely on slot fast-release, embedding and rerank paths.

**[#27041](https://github.com/ggml-org/llama.cpp/pull/27041) +
[#27133](https://github.com/ggml-org/llama.cpp/pull/27133) — `/metrics` and `/slots`
during `llama_decode()`.** `llama_decode()` moved to a worker thread; while it runs the
task loop still accepts metrics and slots tasks and declines everything else. This is
aimed squarely at §8.11 below — the multi-second stalls that dictate `timeout_ms`. Not
re-measured here.

**[#27376](https://github.com/ggml-org/llama.cpp/pull/27376) — `/metrics` during sleep.**
A sleeping model answers from cached metrics instead of blocking, relevant only if
`--sleep-idle-seconds` is ever enabled.

Unchanged: there is still no aggregated router-level `/metrics`
([#19197](https://github.com/ggml-org/llama.cpp/discussions/19197) is open and
unimplemented), and the API still exposes no GPU telemetry of any kind.

Parser requirements:
- Skip `#` lines (`HELP` / `TYPE`).
- Handle the labelled `{position="N"}` series — a naive `split_whitespace()` on the
  metric name works, but keying a map by the bare name will collide across positions.
- The `spec_decode_*_per_pos_total` series **do not exist until spec decoding has run**;
  they materialise on first draft. Absent ≠ zero.
- All values parse as `f64`; counters are emitted without a `_total` suffix convention
  mismatch — the names already end in `_total`.

### 4.3 `GET /slots?model=<id>&autoload=false` — per-slot state

Array, one object per slot (`--parallel`, default 4 here). Idle slot:

```json
{"id": 0, "n_ctx": 262144, "speculative": true, "is_processing": false}
```

Busy slot gains six fields — top-level key set is exactly:

```
["id","n_ctx","speculative","is_processing","id_task",
 "n_prompt_tokens","n_prompt_tokens_processed","n_prompt_tokens_cache","params","next_token"]
```

```jsonc
{
  "id": 3,
  "n_ctx": 262144,
  "speculative": true,
  "is_processing": true,
  "id_task": 159,
  "n_prompt_tokens": 106,            // total prompt length
  "n_prompt_tokens_processed": 20,   // actually prefilled this request
  "n_prompt_tokens_cache": 0,        // served from the prefix cache (--cache-reuse 256)
  "params": { /* full sampler dump, ~40 fields; see §4.4 */ },
  "next_token": [                    // NOTE: an ARRAY, not an object
    {"has_next_token": true, "has_new_line": true, "n_remain": 163, "n_decoded": 87}
  ]
}
```

`next_token` being an array is the one place upstream docs disagree with reality on this
build — model it as `Vec<NextToken>` and read `[0]`.

Useful derivations: context fill = `(n_prompt_tokens + next_token[0].n_decoded) / n_ctx`;
cache hit rate = `n_prompt_tokens_cache / n_prompt_tokens`; progress =
`n_decoded / (n_decoded + n_remain)`.

`params["speculative.types"]` reads `"none,draft-mtp"` on a slot running MTP self-spec,
versus `"none"` in `/props` defaults — the per-slot value is the truthful one.

### 4.4 `GET /props?model=<id>&autoload=false` — static model info

Poll once per load, not per tick. Non-sampler fields:

```
total_slots        4
model_alias        qwen3.6-27B-UD-Q8_K_XL
model_ftype        Q8_0
model_path         /home/junkdog/.../Qwen3.6-27B-UD-Q8_K_XL.gguf
modalities         {"vision": false, "video": false, "audio": false}
media_marker       <__media_…__>
endpoint_slots     true
endpoint_props     false
endpoint_metrics   true
ui                 true
chat_template      "…"        // large; skip
chat_template_caps {…}
bos_token          <|endoftext|>
eos_token          <|im_end|>
build_info         b10327-69bf64379
is_sleeping        false
cors_proxy_enabled false
```

`endpoint_metrics` / `endpoint_slots` are the capability probe — if either is false for a
model, grey out that panel instead of erroring. `is_sleeping` distinguishes a resident-but-
idle model (`--sleep-idle-seconds`, currently disabled) from an active one.

### 4.5 `GET /health` — router liveness

No `?model=` needed; returns `{"status":"ok"}` / 200 whether or not anything is loaded.
Use it to distinguish "dispatcher down" from "dispatcher up, nothing loaded".

### 4.6 `POST /models/load` · `POST /models/unload`

```zsh
curl -X POST http://127.0.0.1:11437/models/load \
  -H 'Content-Type: application/json' -d '{"model":"qwen3.5-2B-UD-Q8_K_XL"}'
# {"success": true}
```

Optional for a read-only monitor; needed if the TUI grows load/unload keybinds. On 11435
a load implicitly evicts the resident model (`--models-max 1`) — confirm before wiring
this to a keystroke.

### 4.7 `GET /models/sse` — model status stream

Server-sent events, `event:` types `model_status` and `download_progress`. Emits nothing
while idle (a 3 s sample produced zero bytes — no heartbeat, no initial snapshot), so it
cannot replace the `/v1/models` poll; it only makes load/unload transitions instant. Treat
as an optional enhancement, and don't block the UI waiting on first byte.

---

## 5. Derived quantities

Given two scrapes `prev`, `cur` of the same model:

**Live decode throughput** — divide by *decode seconds*, not wall clock, so idle gaps
between requests don't dilute the reading:

```rust
let dt = cur.tokens_predicted_seconds_total - prev.tokens_predicted_seconds_total;
let live_tps = (dt > 1e-6).then(|| {
    (cur.tokens_predicted_total - prev.tokens_predicted_total) / dt
});   // None => nothing decoded this interval; hold the last value or show idle
```

Same shape for prefill with `prompt_tokens_total` / `prompt_seconds_total`.

**Prompt cache reuse** (`b10548`+) — how much of the prompt never had to be prefilled:

```rust
let reuse = prompt_tokens_cached_total / (prompt_tokens_cached_total + prompt_tokens_total);
// observed: 6602 / (6602 + 6317) = 51.1 %
```

Lifetime rather than per-tick: the two counters commit at slightly different moments
(cached whole at request start, processed batch by batch), so a single tick mid-prefill
reads high, while the running figure is exact and stays put between requests. Distinct
from `/slots`' `n_prompt_tokens_cache / n_prompt_tokens`, which is one request's hit rate.

**MTP acceptance rate** — the headline number for this setup, since every section in both
inis runs `spec-type = draft-mtp`:

```rust
let accept = spec_decode_num_accepted_tokens_total / spec_decode_num_draft_tokens_total;
// observed: 404 / 485 = 83.3 %
```

**Mean accepted per verification step** — how much of the `spec-draft-n-max = 2` budget is
actually paying off:

```
spec_decode_num_accepted_tokens_total / spec_decode_num_drafts_total
= 404 / 243 = 1.66   (ceiling is 2.0)
```

**Per-position acceptance** — where the draft chain breaks down:

```
position 0: 215 / 243 = 88.5 %
position 1: 189 / 243 = 77.8 %
```

A collapsing position-1 rate is the signal that `spec-draft-n-max = 2` is no longer earning
its keep for a given workload.

**Tokens per target decode** — the end-to-end spec-decode win:

```
tokens_predicted_total / n_decode_total = 650 / 248 = 2.62
```

Without speculation this is 1.0 per decode call; 2.62 is the actual throughput multiplier
being bought.

Counters reset when a model unloads/reloads. **Detect resets** (`cur < prev`) and drop the
sample rather than emitting a negative rate — on port 11435 with `--models-max 1` this
happens every time birb switches roles.

---

## 6. Per-request timings (bonus source)

Non-streaming completion responses carry a `timings` object with exact per-request numbers
that `/metrics` only exposes in aggregate:

```json
{
  "cache_n": 0,
  "prompt_n": 26,
  "prompt_ms": 581.083,
  "prompt_per_token_ms": 22.349,
  "prompt_per_second": 44.744,
  "predicted_n": 400,
  "predicted_ms": 29772.264,
  "predicted_per_token_ms": 74.431,
  "predicted_per_second": 13.435,
  "draft_n": 305,
  "draft_n_accepted": 246
}
```

With `"timings_per_token": true` in the request, these also arrive on each SSE chunk.
Irrelevant to a passive monitor, but exactly right if the TUI grows a built-in benchmark
mode — it gives per-request MTP acceptance (246/305 = 80.7 %) without differencing counters.

---

## 7. Implementation sketch

```rust
struct Dispatcher { name: &'static str, base: Url }   // 11435 ROCm, 11437 Vulkan

struct Sample {                 // one scrape of one loaded model
    at: Instant,
    prompt_tokens: f64, prompt_seconds: f64,
    predicted_tokens: f64, predicted_seconds: f64,
    n_decode: f64,
    draft_tokens: f64, draft_accepted: f64, drafts: f64,
    accepted_per_pos: Vec<f64>,           // index == position label
    requests_processing: f64, requests_deferred: f64,
    busy_slots_per_decode: f64,
}

struct ModelState {
    id: String, status: Status, meta: Option<Meta>,
    prev: Option<Sample>, cur: Option<Sample>,
    tps_history: VecDeque<f64>,           // ring buffer -> sparkline
    slots: Vec<Slot>,
}
```

Tick loop, ~1 Hz:

1. `GET /health` per dispatcher → up/down.
2. `GET /v1/models` per dispatcher → inventory; drop the `DEFAULT` entry.
3. For each id with `status.value == "loaded"`, concurrently:
   `GET /metrics?model=<id>&autoload=false` and `GET /slots?model=<id>&autoload=false`.
4. `GET /props?model=<id>&autoload=false` **once per load transition** only.
5. Diff against `prev`, guarding for counter resets; push into the ring buffer.

Suggested layout: one panel per dispatcher; within it a row per loaded model showing
`decode tok/s` sparkline, prefill tok/s, MTP accept % (with per-position breakdown),
tokens/decode, busy-slot gauge, queue depth, and a context-fill bar from `/slots`.

Crates: `ratatui` + `crossterm`, `tokio` + `reqwest` (concurrent scrapes), `serde_json`.
The `/metrics` payload is ~30 lines — a hand-rolled parser is smaller and faster than
pulling in a Prometheus text-format crate:

```rust
fn parse(body: &str) -> HashMap<String, f64> {
    body.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.rsplit_once(' '))          // name{labels} -> value
        .filter_map(|(k, v)| Some((k.trim().to_owned(), v.trim().parse().ok()?)))
        .collect()
}
```

Key on the full `name{labels}` string so the `position="0"` / `position="1"` series stay
distinct, then pick them out by prefix match.

---

## 8. Footguns checklist

1. **Always send `autoload=false`** on `/metrics`, `/slots`, `/props`. Without it, polling
   loads models and evicts the resident one on 11435. This is the one that breaks things.
2. **Poll only `status.value == "loaded"` ids.** 22 ids on 11437 × 3 endpoints × 1 Hz is
   pointless traffic even with autoload disabled.
3. **Filter the synthetic `DEFAULT` entry** out of both inventories.
4. `predicted_tokens_seconds` / `prompt_tokens_seconds` are never a usable live rate: lifetime
   averages through `b10327`, and from `b10548` a between-scrapes window that the scrape itself
   empties, so a second scraper silently steals half your readings. Use the counter deltas.
5. **Counters reset on model reload.** Guard `cur < prev`; drop the sample.
6. `next_token` in `/slots` is an **array**.
7. `spec_decode_*_per_pos_total` series are **absent until first draft**, not zero. So is
   `prompt_tokens_cached_total` on anything older than `b10548` — parse it as an optional, or a
   build that measured no reuse will render as a build that saw no cache hits.
8. `"model is not loaded"` (HTTP 400) is a normal skip signal, not an error to surface.
9. No aggregated router-level `/metrics` — one scrape per model id, by design
   ([#19197](https://github.com/ggml-org/llama.cpp/discussions/19197)).
10. Don't shell out to `pkill llama-server` for any reason (see `CLAUDE.md`) — the monitor
    should stay strictly read-only over HTTP.
11. The API exposes **no GPU telemetry**. SCLK/VRAM/temp need `rocm-smi` (ROCm) or
    `radeontop` (Vulkan) out of band. Relevant here: the gfx1151 SCLK-pinning bug
    (llama.cpp#21430 / ROCm#5706) is exactly the kind of thing this TUI *cannot* see
    from `/metrics` alone.

---

## Appendix — verified samples

Live scrape after two generations against `qwen3.6-27B-UD-Q8_K_XL` on port 11435:

```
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
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 215
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 189
```

Reading: 13.7 tok/s decode, 45.7 tok/s prefill, 83.3 % MTP acceptance, 2.62 tokens per
target decode call.
