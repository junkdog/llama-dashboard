# Findings

What the dashboard's reading rules rest on: behavior measured live against llama-server and
loom-serve that the reference docs (`llama-server-metrics-api.md`, `vault-docs/loom-serve-api.md`)
don't cover or get wrong. `CLAUDE.md` carries the rules distilled from these; this is the evidence.

## llama-server: findings that contradict the reference doc

Findings 1–5 were verified live against build `b10327-69bf64379` and are pinned by tests.
Finding 6 is what changed underneath them when the dispatchers moved to `b10548-a298422da`; the
code still handles both builds.

**1. `created` is not a load time.** `llama-server-metrics-api.md` §4.1 describes it as "unix
seconds; load time for loaded models". On this build every entry — loaded, unloaded, and the
synthetic `DEFAULT` — carries the *response* wall-clock, changing on every poll. Using it as a
load generation counter silently discards all history once per tick. Reload detection comes from
the metric counters going backwards instead.

**2. Idle slots keep the full key set.** §4.3 says an idle slot carries only
`{id, n_ctx, speculative, is_processing}`. A slot that has *previously served* a request keeps
`id_task`, `n_prompt_tokens`, `n_prompt_tokens_processed`, `n_prompt_tokens_cache`, `params` and
`next_token` while idle; only a never-used slot has the minimal set. The residue is misleading —
one idle slot read `n_prompt_tokens: 0` alongside `n_prompt_tokens_processed: 9147` — so context
fill is derived only while `is_processing`.

**3. The `/metrics` counters commit only at request completion — `/slots` is the live source.**
Not covered by the doc at all. `tokens_predicted_total`, `tokens_predicted_seconds_total`,
`prompt_*` and every `spec_decode_*` counter land in one lump when a request *finishes*, so a
dashboard built on them alone shows a single spike per request and nothing at all while the model
is actually working.

What does move in real time is `/slots`:

- `next_token[0].n_decoded` climbs token by token;
- `n_prompt_tokens_processed` climbs in physical-batch steps during prefill (observed: 2048 at a
  time, 15018 tokens prefilled over 27 s);
- `llamacpp:n_decode_total` also advances live, though it counts decode calls, not tokens.

So the traces are driven by `/slots` deltas over wall-clock, and the `/metrics` counters supply
the exact per-request figure once it lands. Verified: 55.6 tok/s live against a final 56.5.

Two traps in the live counters, both handled:

- A slot entering a request still reports the **previous** request's `n_decoded` until generation
  starts (observed at 1041). A slot only contributes once it has been processing for two
  consecutive scrapes, so residue is never counted as a burst. That baseline is judged per slot:
  with several slots in flight a request starts most ticks, and one newcomer must not blank the
  slots beside it that are measurable. A slot that *finished* during the interval still carries
  the counters its request ended on, so its closing tokens are counted once — its prefill residue
  is not, being last-request noise.
- Ratios that *mix* the two schedules are meaningless per tick. Tokens-per-decode divides a whole
  request's tokens by the few decode calls that landed in the final tick — observed reporting
  **23.08** where the truth was **2.19**, and **0.00** mid-request. It is computed over a session
  baseline, and suppressed until a request has committed. (`n_decode_total` does not advance while
  idle, so the baseline isn't diluted.)

**4. The per-model endpoints stall for the length of a prefill batch.** Not covered by the doc.
`/slots`, `/metrics` and `/props` are answered between physical batches, so while a prompt is
being prefilled they simply do not return. Measured against a 30k-token prompt on
`qwen3.6-35B-A3B-UD-Q8_K_XL`: request latency rose from ~5 ms idle to **1.9 s** on the first
2048-token batch and climbed to **3.6 s** by the last, tracking the growing attention window; the
whole prefill ran ~700 tok/s over 42 s. Repeated while another slot was decoding, every batch
blocked for a flat **8.0 s**.

Four consequences, all handled:

- `timeout_ms` has to be sized against a batch, not against the poll interval. The old 2000 ms
  default timed out on *every* tick of a long prefill, so the prefill trace was a run of gaps
  reading 0.0 tok/s.
- A stalled read holds the previous slot counters instead of clearing them, so the next read that
  lands still has a baseline to diff against.
- `/metrics` and `/slots` are issued concurrently. Back to back, each waits out its own batch:
  measured over one prefill, sequential polling produced **9** samples where concurrent polling
  produced **18**, for the same wall-clock. The tick deadline is likewise measured from the start
  of the tick, not from when the poll returns — otherwise a busy dispatcher's period becomes
  `poll + interval`.
- A scrape tick is therefore **not** a unit of time, and the sparklines are not indexed by tick.
  Every read's token delta is spread across the fixed-width wall-clock buckets its interval
  covers, on an epoch shared by every trace, so one column is the same slice of real time in every
  pane no matter how differently the dispatchers are ticking. A bucket nothing measured — the
  scrape hadn't come back yet — repeats the last known value; a gap is reserved for having no
  measurement at all to repeat.

**5. `n_prompt_tokens` is the context occupancy — don't add `n_decoded` to it.** §5 gives context
fill as `(n_prompt_tokens + next_token[0].n_decoded) / n_ctx`. Live, `n_prompt_tokens` already
climbs one-for-one with each generated token (16-token prompt → 20/133/260 at n_decoded
4/117/244), so that formula double-counts generation. Worse, during prefill it adds the previous
request's stale `n_decoded` on top: a slot 2048 tokens into prefill would report 3089.

**6. The `/metrics` payload changed shape in `b10548-a298422da`** (upstream
[#26920](https://github.com/ggml-org/llama.cpp/pull/26920)), and the reference doc's §4.2 is
written against `b10327`. Verified live on 2026-08-21:

- **New counter `llamacpp:prompt_tokens_cached_total`**, and `prompt_tokens_total` now counts only
  the tokens actually prefilled. The two are disjoint and sum to the whole prompt, which is where
  the `reuse` column comes from. On an older dispatcher the counter is *absent* — parsed as
  `Option`, so the column disappears rather than claiming 0 % reuse.
- **The two `*_tokens_seconds` gauges are no longer lifetime averages** — they now cover the window
  between two scrapes, and the `/metrics` handler empties that window as it renders it. Scrape
  twice in a row and the second read is 0; run a Prometheus alongside the dashboard and each gets
  a fraction of the truth. Observed: `prompt_tokens_seconds 0` against 6317 tokens over 17.1 s of
  prefill in the same payload. They were unusable as a live rate before and are unusable now, for
  the opposite reason.
- **The prompt counters now flush per batch** rather than at request completion, so finding 3's
  "commit only at request completion" holds for the generation and speculation counters but no
  longer for `prompt_*`. The `/slots` source is still what drives the traces.
- Two fixes worth knowing when comparing numbers across the upgrade: prefill time used to be
  counted once per slot for a batch several slots shared, and the first generated token — free,
  from the last prompt batch's logits — used to inflate the decode rate.

Also in this build, untested here: `/metrics` and `/slots` are served during `llama_decode()`
([#27041](https://github.com/ggml-org/llama.cpp/pull/27041)), which should retire finding 4's
stalls. The guards stay — they cost nothing and survive a rollback.

## loom-serve: how it is read, and why

All measured live on 2026-11-30 against hrx-loom 0.3.0 serving Inkling-2-Mini Q8.

**Liveness is `/healthz`, inventory is `/v1/models`, everything else is one `/metrics`.** Loom's
`/health` answers 503 until a deployment is ready, which would paint an up server as down. There
is no per-model URL: one `/metrics` body carries every model, told apart by a `model` label whose
value is exactly the `/v1/models` id. Only `loom.registration == "ready"` models are shown.

**`/metrics` never blocks and its counters move live.** 2891 back-to-back scrapes through a
4.5k-token prefill and 256-token decode: the longest took 8 ms. So unlike llama-server there is no
stalled-read problem, and no `/slots` side-channel — `/metrics` alone is the live source.

**But the counters land one epoch at a time, so the readouts are rated by model time.** Prefill
commits a 512-token chunk per ~0.4 s epoch; over one wall-clock second that reads 1024 or 1536
tok/s depending on whether two or three chunks landed, and busy swings 77 %–121 %, on a model
prefilling at a steady 1264 tok/s. `model_duration` lands with the same epochs, so
Δtokens / Δ`model_duration` is exact: **1264 tok/s** prefill, **30.0 tok/s** decode, every read.
It is the convention llama's held rates use already — decode seconds, not wall clock. The traces
stay on wall-clock so they line up with every other pane, and a read that lands inside one long
epoch holds rather than reading zero, exactly like a llama prefill batch.

**The draft series exist at zero on a card with no drafter**, so "has it ever proposed" is the
speculation test, not presence.

## Verifying the request discipline

Snapshotting `/v1/models` before and after a run and diffing is the obvious check, but it is
*not* conclusive on a box where something else (birb) switches models on demand — a load that
appears mid-run may not be yours.

The conclusive check is to point a logging pass-through proxy at a dispatcher, run the dashboard
against the proxy, and inspect what it actually sent. A clean run looks like:

```
     86 GET     (and nothing else)
     28 GET /slots?model=<ID>&autoload=false
     28 GET /metrics?model=<ID>&autoload=false
     14 GET /v1/models
     14 GET /health
      2 GET /props?model=<ID>&autoload=false
```

Three invariants to assert: the only non-`GET` in a run is `POST /models/unload`, and exactly one
per model picked; every per-model `GET` carries `autoload=false`; and the model ids appearing in
those requests are exactly the ones reporting `status.value == "loaded"` — never the rest of the
inventory. The `/props` count staying at one per loaded model, rather than one per tick, shows the
load-transition cache is working.

A run in which nobody pressed `u` produces exactly the trace above: `86 GET (and nothing else)`.
`POST /models/load` must never appear at all — the dashboard cannot load a model, which is what
keeps it safe to leave running against a `--models-max 1` dispatcher.
