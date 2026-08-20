# llama-dashboard

Live throughput dashboard for one or more `llama-server` dispatchers. Gruvbox-dark, ratatui,
**strictly read-only** — every request is a `GET` carrying `autoload=false`, so polling can never
load a model, and therefore never evicts the resident one on a `--models-max 1` dispatcher.

```
┌ llama-dashboard ─────────────────────────────────────────────── b10327-69bf64379 ┐
│ ● rocm :11435 1/5   ● dead :19999 0/0   ● vulkan :11437 0/21                     │
│ ──────────────────────────────────────────────────────────────────────────────── │
│ ▏rocm · qwen3.6-35B-A3B-UD-Q8_K_XL  Q8_0                     36.4 GiB · 256K ctx │
│   decode                         ╌▁▁▁▁▁▁▁▁▁█▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁       55.1 tok/s  │
│   prefill                        ╌▁▁▁▁█▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁      145.2 tok/s  │
│   MTP  65.0%  pos0 74.8%  pos1 54.7%  tok/dec 2.27                               │
│   slots ▓░░░ 1/4   queue 0   avg busy/dec 1.04   spec                            │
│   slot 0 ████░░░░░░░░░░░░░░░░░░░  36087 / 262144   cache 25%   gen 35%           │
│ ──────────────────────────────────────────────────────────────────────────────── │
│ ▏dead · unreachable                                                              │
│   GET http://127.0.0.1:19999/health — is the disp…Connection refused (os error 1…│
│ ──────────────────────────────────────────────────────────────────────────────── │
│ ▏vulkan · (nothing loaded)                                                       │
└ q quit · jk scroll · p pause · r refresh · ? help ───────────────────────────────┘
```

## Install

```zsh
cargo build --release
./target/release/llama-dashboard
```

With no config file at all it polls `127.0.0.1:11435` and `:11437`.

## Configuration

Read from `$LLAMA_DASHBOARD_CONFIG`, else `$XDG_CONFIG_HOME/llama-dashboard.toml`, else
`~/.config/llama-dashboard.toml`. Every key is optional; a missing file is fine, a malformed one
is fatal.

```zsh
llama-dashboard --print-default-config > ~/.config/llama-dashboard.toml
```

```toml
poll_interval_ms = 1000     # scrape cadence per dispatcher
history          = 120      # samples per sparkline (2 minutes at the default cadence)

[[server]]
name = "rocm"
url  = "http://127.0.0.1:11435"

[[server]]
name       = "vulkan"
url        = "http://127.0.0.1:11437"
timeout_ms = 2000           # optional, per-server
```

Defining any `[[server]]` replaces the built-in list wholesale.

## Keys

| | |
|---|---|
| `j` `k`, `↓` `↑` | scroll a line |
| `f` `b`, `PgDn` `PgUp` | scroll a page |
| `g` `G` | top / bottom |
| `p` | pause polling |
| `r` | refresh now |
| `?` | help |
| `q`, `Esc` | quit |

## What it shows

Per loaded model, on every configured dispatcher:

- **decode / prefill tok/s** — from counter *deltas*, divided by decode/prefill seconds rather
  than wall clock so idle gaps don't dilute the reading. The `llamacpp:*_tokens_seconds` gauges
  are lifetime averages and are deliberately never plotted.
- **MTP acceptance**, overall and per draft position. A collapsing `pos1` is the signal that
  `spec-draft-n-max = 2` has stopped earning its keep.
- **tok/dec** — tokens per `llama_decode()` call, the end-to-end speculative-decode multiplier
  (1.0 without speculation).
- **slots / queue** — busy slots, deferred requests, mean busy slots per decode.
- **context fill / cache / progress** for the slot that is actually processing.

Reading conventions:

- `╌` in a trace is a **break**, not a zero: the first tick of a run, or a counter reset when a
  model reloads. A genuine idle second is a floor bar.
- `(55.1) idle` in parentheses is the **last** reading, not a current one.
- `—` means the data does not exist yet, which is not the same as zero — the per-position
  speculation series don't materialise until the first draft.

## Findings that contradict the reference doc

Both verified live against build `b10327-69bf64379` and pinned by tests.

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

**3. The counters update on two different schedules.** Not covered by the doc at all.
`n_decode_total` advances continuously during generation (~25/s); `tokens_predicted_total`,
`tokens_predicted_seconds_total`, `prompt_*` and every `spec_decode_*` counter are committed in
one lump when a request *completes*. So:

- ratios between two same-schedule counters (tok/s, MTP acceptance) are exact over one tick —
  measured 55.1 tok/s and 65.0 % against the server's own per-request timings of 55.1 and 65.0 %;
- a ratio that *mixes* schedules is not. Tokens-per-decode over a single tick divides a whole
  request's tokens by the few decode calls that landed in the final tick — observed reporting
  **23.08** where the true figure was **2.19**. It is computed over a session baseline instead.
  (`n_decode_total` does not advance while idle, so the baseline isn't diluted by idle time.)

This also means throughput arrives as a spike at request completion rather than a live ramp. The
trace is a spike train by nature of the data source.

## Development

```zsh
cargo clippy --all-targets    # warnings are failures
cargo test
```

Tests are pure — no terminal, no network. They cover the Prometheus parser against captured live
payloads, rate derivation including the counter-reset guard, the `/slots` idle-residue shape, and
rendering into a `TestBackend` at sizes down to 1×1.

The safety property — that polling never loads a model — is checked by snapshotting
`GET /v1/models` on every dispatcher, running the dashboard, and diffing:

```zsh
snap() { for p in 11435 11437; do curl -s http://127.0.0.1:$p/v1/models \
  | python3 -c 'import sys,json;[print(m["id"],m["status"]["value"]) for m in sorted(json.load(sys.stdin)["data"],key=lambda m:m["id"])]'; done }
snap > /tmp/before; ./target/release/llama-dashboard; snap > /tmp/after
diff /tmp/before /tmp/after
```
