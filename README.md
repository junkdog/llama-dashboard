# llama-dashboard

Live throughput dashboard for one or more `llama-server` dispatchers, and for AMD's `loom-serve`
alongside them. ratatui, in Gruvbox-dark or Tokyo Night.
Polling is **strictly read-only** — every scrape is a `GET` carrying `autoload=false`, so it can
never load a model, and therefore never evicts the resident one on a `--models-max 1` dispatcher.
The one exception is `u`: pick a loaded llama-server model out of the list and it is unloaded.
There is no way to *load* one, by design, and loom models are never written to at all.

```
┌ llama-dashboard ─────────────────────────────────────────────── b10327-69bf64379 ┐
│ ● rocm :11435 1/5   ● vulkan :11437 1/21                                         │
│ gpu 63% · 2131 MHz · 54 W · 37°C · GTT 36.0/124 GiB · VRAM 432/512 MiB           │
│ ──────────────────────────────────────────────────────────────────────────────── │
│ ▏rocm · qwen3.6-35B-A3B-UD-Q8_K_XL  Q8_0                 gpu 41.2 GiB · 256K ctx │
│   decode                             ╌▇▇█▇█▇▆█▇▆▇   20.9 tok/s                   │
│   prefill                            ╌▁▁▁▁▁▁▁▁▁▁▁    0.0 tok/s                   │
│   MTP       69.9%  pos 79 61  tok/dec 2.41                                       │
│   slots ▓░░░ 1/4   queue 0   avg busy/dec 1.04                                   │
│   slot 1 ░░░░░░░░░░░░░░░░░░░░░░░  387 / 262144   cache 0%   gen 41%   20.9 tok/s │
│ ──────────────────────────────────────────────────────────────────────────────── │
│ ▏vulkan · LFM2.5-2.6B-Q8_0                                 gpu 3.4 GiB · 64K ctx │
│   decode                             ╌█▇███████████   45.8 tok/s                 │
│   prefill                            ╌▁▁▁▁▁▁▁▁▁▁▁▁    0.0 tok/s                  │
│   slots ▓░ 1/2   queue 0   avg busy/dec 1.00                                     │
│   slot 1 ███████░░░░░░░░░░░░░░  22080 / 65536   cache 28%   gen 214   45.8 tok/s │
└ quit · jk scroll · pause · refresh · unload · Theme · ? help ────────────────────┘
```

## Install

```zsh
cargo build --release
./target/release/llama-dashboard
```

The first run writes a commented config to `~/.config/llama-dashboard.toml` and, until you edit it,
polls one llama-server on its stock port, `127.0.0.1:8080`. Every setting in that file starts
commented out, so creating it changes nothing.

## Configuration

Read from `$LLAMA_DASHBOARD_CONFIG`, else `$XDG_CONFIG_HOME/llama-dashboard.toml`, else
`~/.config/llama-dashboard.toml`. Every key is optional. If the file at that path is missing, the
first run creates it as above. A malformed file is fatal, and so is a `--config` path that doesn't
exist. Nothing about any particular machine is compiled in: the built-in default is a single
`llama` server on `127.0.0.1:8080`.

`--print-default-config` prints the annotated template uncommented, ready to edit:

```zsh
llama-dashboard --print-default-config > ~/.config/llama-dashboard.toml
```

An example for a box with two llama-server dispatchers (ROCm and Vulkan builds) and loom-serve:

```toml
poll_interval_ms = 1000     # scrape cadence per dispatcher
bucket_ms        = 2000     # wall-clock width of one sparkline cell
history          = 120      # cells per sparkline (4 minutes at the default bucket width)
gpu              = "card1"  # GPU strip card; auto-detected when absent, "off" hides it
theme            = "tokyonight-night"  # or "gruvbox-dark" (the default); `T` picks and saves

[[server]]
name = "rocm"
url  = "http://127.0.0.1:11435"

[[server]]
name       = "vulkan"
url        = "http://127.0.0.1:11437"
timeout_ms = 20000          # optional, per-server; must outlast one prefill batch

[[server]]
name = "loom"
url  = "http://127.0.0.1:11439"
kind = "loom"               # default "llama"
```

Defining any `[[server]]` replaces the built-in list wholesale. `url` also takes `unix:<path>` to
dial a server's unix socket directly, with `%t` for `$XDG_RUNTIME_DIR` as in systemd units — e.g.
`unix:%t/loom/loom.sock`.

The GPU strip reads amdgpu's sysfs files under `/sys/class/drm/<card>/device/`, so it needs no
config on an AMD box: without `gpu` it takes the first card that has a `gpu_busy_percent`, and it
is simply absent when there is none.

## Keys

| | |
|---|---|
| `j` `k`, `↓` `↑` | scroll a line |
| `f` `b`, `PgDn` `PgUp` | scroll a page |
| `g` `G` | top / bottom |
| `p` | pause polling |
| `r` | refresh now |
| `u` | unload a model — pick it from the list |
| `T` | pick a theme |
| `?` | help |
| `q`, `Esc` | quit (`Esc` closes an overlay first) |

The bottom border lists the common ones. A key that is a letter of its label is drawn bright inside
the label (`quit`, `Theme` for `T`) rather than ahead of it.

### Themes

`T` lists the themes, each with a swatch of its colors. Moving the cursor applies the theme under it
to the whole dashboard, `Enter` keeps it, and `Esc` goes back to the one you started with.

Keeping a theme saves it to the config file the dashboard started from. Only the top-level `theme`
line changes: an existing one is rewritten in place (alignment and trailing comment kept), the
first-run file's commented `# theme = …` is uncommented, and otherwise a `theme` line goes in under
the file's opening comments. The edit is parsed before it is written, and swapped in by rename, so a
failed save leaves the file as it was. A symlinked config stays a symlink.

### Unloading

`u` opens a picker listing every loaded model on every dispatcher. Choose one with `jk` + `Enter`
or by its number and it is unloaded — picking a named row is confirmation enough, so there is no
second dialog to click through. Each row carries its busy-slot count in red when the model is
mid-request, which is what the warning would otherwise have said. `Esc`, `q` or `u` closes the
picker without sending anything. The result lands as a transient message in the status row.

The request goes out on its own thread rather than on a scraper's: a poll can block for seconds on
a busy dispatcher, and the router serialises the unload behind whatever the model is doing. While
polling is paused (`p`), the message is the only thing that updates — the model row stays until
the next scrape.

## What it shows

Under the dispatcher chips, when an amdgpu card is readable, one GPU line for the whole box:

- **busy, SCLK, power, temperature** from `gpu_busy_percent` and the card's hwmon.
- **GTT** used/total: on a UMA part (a 512 MiB VRAM carve-out) GTT is where the models live, so
  it is the headroom that decides whether another dispatcher's models still fit. VRAM is shown
  too, but dropped first on a narrow terminal.
- **`GPU busy, nothing serving 12s`**, a red badge when busy stays at 90 % or more for 10 s while
  no dispatcher has a request in flight, a model loading, or a poll overdue. That is the ROCm
  idle-peg (two resident HIP processes hold the GPU at 100 % / 2900 MHz with nothing to do), which
  otherwise only shows up by reading `gpu_busy_percent` by hand. It is a hint, not a verdict:
  a standalone probe or any other GPU client looks exactly the same from here. A real decode
  pegs the GPU at 100 % / 2900 MHz too, which is why the gate matters.

Each chip is a dispatcher: health, address, loaded/total models. The llama-server build is in the
title when every dispatcher reports the same one. When they differ, or one hasn't reported yet
(a build is known once one of its models has loaded), each chip carries its own (`b12858`).

Models that are neither loaded nor plainly unloaded get one line each under their dispatcher's
panes. They are never scraped:

```
│ ▏rocm · qwen3.8-27B-UD-Q8_K_XL  loading 12s                                     256K ctx │
│ ▏vulkan · humanizer-12b-Q8_0  failed (exit 1)                                   256K ctx │
│ ▏vulkan · MiniCPM5-2B-Q8_0  sleeping                                            128K ctx │
```

- **loading** (yellow), timed from when the dashboard first saw it. On a `--models-max 1`
  dispatcher this is every role switch. A loom deployment `preparing` reads the same.
- **failed** (red), with the child's exit code. The router reports a dead load as `unloaded` with
  `failed: true`, and it stays that way until the model next loads, so the line does too.
- **sleeping** (dimmed): parked by `--sleep-idle-seconds`. Not polled, because any request wakes
  it.
- **downloading**, timed like loading. The router's inventory carries no progress for it.

A dispatcher that stops answering keeps its panes: `unreachable · 12s` and the error, with the
panes underneath dimmed as the last thing it reported, traces and held readings included. The
first poll that answers reconciles them, and a restarted child is caught by the counter-reset
guard as usual.

Then per loaded model, on every configured dispatcher:

- **decode / prefill tok/s** — measured live from `/slots` while a request is in flight, and from
  the exact `/metrics` counters once it completes. The `llamacpp:*_tokens_seconds` gauges are
  deliberately never plotted — see finding 6. Prefill is rated over the span since its counter last
  moved rather than since the last scrape: it advances one physical batch at a time, so reads land
  inside a batch and see it standing still. Those reads hold the previous reading instead of
  publishing the 0 tok/s they literally measured, and the batch that ends the wait is credited to
  the whole span it ran over rather than to the second that happened to observe it.
- **reuse** — share of all prompt tokens the prefix cache has served since the model loaded, on
  the prefill row. Blank on a dispatcher older than `b10548`, which does not measure it; that is
  not the same as 0 %. The per-slot `cache` figure below it is one request's hit rate.
- **speculative acceptance**, overall and per draft position in integer percent
  (`pos 79 61`). The row is labeled with the drafter from the slots' `speculative.types`
  (`MTP`, `DSpark`, `ngram`, combined as `MTP+ngram`; `spec` until a slot has served a request)
  and is absent on a model without one. A collapsing last position is the signal that
  `spec-draft-n-max` is set deeper than the drafter earns. On a narrow pane the deepest positions
  are dropped first, marked `…`, so `tok/dec` always stays visible.
- **tok/dec** — tokens per `llama_decode()` call, the end-to-end speculative-decode multiplier
  (1.0 without speculation).
- **slots / queue** — busy slots, deferred requests, mean busy slots per decode.
- **gpu** — what the model holds on the GPU (`gpu 41.2 GiB` in the header): weights, KV cache and
  compute buffers together, read from the llama-server child's `/proc/<pid>/fdinfo` (resident GTT
  plus VRAM over its DRM clients). The child is found by the `--alias` and `--port` the router
  lists in its `status.args`. Only for a dispatcher on loopback or a unix socket, since a remote
  model's child isn't in this machine's `/proc`. Without a reading the header shows the weights'
  size from `meta.size`, unlabeled, as a floor.
- **peak** — the largest context the model has ever held, against its window (`peak 36K/256K ctx`
  in the header). A high-water mark over the child's life, not a live reading.
- **context fill / cache / progress** for the slot that is actually processing. `gen 41%` is
  progress against the request's `max_tokens`; a request without one (most chat clients) shows
  the tokens generated so far instead, `gen 214`.
- **per-slot decode tok/s** at the end of each slot line, once that slot is generating. With
  several slots busy the decode row is their sum, which hides one being starved by a prefill
  beside it. The slot line shows it. The same rules as the aggregate apply: no reading until the
  slot has been processing at two consecutive reads, and a read where a generating slot's counter
  stood still holds. The token that ends the wait is rated over the whole of it, so a starved slot
  reads the 0.5 tok/s it actually got instead of keeping its old figure.

Reading conventions:

- `╌` in a trace is a **break**, not a zero: the first tick of a run, or a counter reset when a
  model reloads. A genuine idle second is a floor bar.
- `(55.1) idle` in parentheses is the **last** reading, not a current one.
- `—` means the data does not exist yet, which is not the same as zero — the per-position
  speculation series don't materialise until the first draft.

## loom-serve

A `[[server]]` with `kind = "loom"` points at AMD HRX Loom's `loom-serve` (verified against
hrx-loom 0.3.0 serving Inkling-2-Mini Q8). It is a different animal from a llama-server router,
and the pane says so:

```
│ ▏loom · thinkingmachines/Inkling-2-Mini                          pool 30.3 GiB · 32K ctx  │
│   decode                                              ▁▁▁▁▁▁▁▆█████████████   30.0 tok/s  │
│   prefill                                             ▁▆█▇█▇▁▁▁▁▁▁▁▁▁▁▁▁▁▁    0.0 tok/s  │
│   busy  99%   ttft p50 280ms p95 1.2s   failed 1                                          │
│   rows ▓░░░ 1/4  decode 1 · prefill 0 · oldest 9s   queue 1 (3s)   kv 21K/32K             │
```

- **busy** — share of wall-clock the model spent executing (`model_duration`) over the last 5 s.
  llama-server has no equivalent.
- **ttft p50 / p95** — server-side time to first output, interpolated from the deltas of the
  `first_output_seconds` histogram buckets over the last 5 minutes. When the window has no first
  outputs it holds the last reading in parentheses. At startup it shows the deployment's whole
  history the same way. The buckets go 1, 2.5, 5 per decade, so the figures are only that sharp.
  **On a non-streaming request, "first output" is the whole request.** Loom records it when the
  carrier accepts output, and a non-streaming response goes out in one piece at the end (live,
  2026-11-30: two 400-token non-streaming requests landed in the 25–50 s bucket and a streaming
  one under 1 s). A mixed workload's p95 is mostly the non-streaming requests' duration.
- **failed / rejected / cancelled** — request outcomes counted from the dashboard's first read
  (and from zero again on a re-registration), shown only once non-zero. Failed and rejected are
  red. Cancelled is yellow, because it is usually a client hanging up.
- **pool** in the header — committed storage of the memory pool the model is deployed in, from
  `/v1/status` (`server.resources.pools[].memory.storage.committed_bytes`), read every tick since
  an `elastic` pool's commitment moves. Loom serves every model from one process, so there is no
  per-model process to read; with other ready models in the same pool it reads `shared pool`.
  Live 2026-12-01: 30.3 GiB committed for inkling-2-mini, against 30.6 GiB the loom-serve
  process holds resident by fdinfo.
- **draining** in the header — `admission_open` is 0: in-flight requests finish, new ones are
  turned away.
- **draft** — speculative acceptance; shown only once the deployment has drafted.
- **rows / queue / kv** — loom's rows are llama's slots under another name; `kv` is the token pool,
  which between requests is mostly prefix cache. `oldest 9s` is the age of the oldest request in
  flight, counting its time in the queue. `queue 1 (3s)` is how long the oldest queued one has
  waited, because a queue of 1 for 0.2 s and one for 40 s are different situations.
- No unload. The picker never lists loom models, and the unloader refuses one if asked: loom has no
  "unload that only frees" — deactivating weights needs elastic pool backing, which the cards
  advise against, and `unregister` deletes the deployment until something re-registers it.

How it is read, and why — all measured live on 2026-11-30:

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

## Findings that contradict the reference doc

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

## Development

```zsh
cargo clippy --all-targets    # warnings are failures
cargo test
```

Tests are pure — no terminal, no network. They cover the Prometheus parser against captured live
payloads, rate derivation including the counter-reset guard, the `/slots` idle-residue shape, and
rendering into a `TestBackend` at sizes down to 1×1.

### Verifying the request discipline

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
