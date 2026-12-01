# llama-dashboard

Live throughput TUI for one or more `llama-server` dispatchers, and for AMD's `loom-serve`
alongside them.

Polling is read-only: every per-model request is a `GET` with `autoload=false`, so the dashboard
never loads a model and never evicts the resident one on a `--models-max 1` dispatcher. The one
write is `u`, which unloads a llama-server model you pick. It can't load models, and it never
writes to loom.

![llama-dashboard serving a llama-server model on Vulkan and a loom-serve model](llama-dashboard.png)

## Install

```zsh
cargo build --release
./target/release/llama-dashboard
```

The first run writes a fully commented-out config to `~/.config/llama-dashboard.toml` and polls
one llama-server on `127.0.0.1:8080`.

## Configuration

Read from `$LLAMA_DASHBOARD_CONFIG`, else `$XDG_CONFIG_HOME/llama-dashboard.toml`, else
`~/.config/llama-dashboard.toml`, or from `--config <path>`. Every key is optional;
`--print-default-config` prints the annotated template.

```toml
poll_interval_ms = 1000     # scrape cadence per dispatcher
bucket_ms        = 2000     # wall-clock width of one sparkline cell
history          = 120      # cells per sparkline
gpu              = "card1"  # amdgpu card for the GPU strip; auto-detected, "off" hides it
theme            = "tokyonight-night"  # or "gruvbox-dark" (default)

[[server]]
name = "rocm"
url  = "http://127.0.0.1:11435"

[[server]]
name       = "vulkan"
url        = "http://127.0.0.1:11437"
timeout_ms = 20000          # must outlast one prefill batch

[[server]]
name = "loom"
url  = "unix:%t/loom/loom.sock"  # unix sockets work too; %t is $XDG_RUNTIME_DIR
kind = "loom"               # default "llama"
```

Any `[[server]]` replaces the built-in default.

## Keys

| | |
|---|---|
| `j` `k`, `↓` `↑` | scroll a line |
| `f` `b`, `PgDn` `PgUp` | scroll a page |
| `g` `G` | top / bottom |
| `p` | pause polling |
| `r` | refresh now |
| `u` | unload a model: pick it from the list |
| `T` | pick a theme: previews as you move, `Enter` keeps it and saves it to the config |
| `?` | help |
| `q`, `Esc` | quit (`Esc` closes an overlay first) |

The unload picker has no confirm step: picking the row is the confirmation. A model with a
request in flight shows its busy slots in red on its row.

## Reading it

- **GPU strip**: busy, clock, power, temperature, GTT and VRAM from amdgpu sysfs. A red
  `GPU busy, nothing serving` badge means the GPU has been pegged for 10 s with nothing in flight
  (the ROCm idle-peg).
- **Chips**: one per dispatcher, with health, address and loaded/total models. The llama build
  shows in the title when all dispatchers agree; otherwise each chip shows its own.
- **decode / prefill**: live tok/s from `/slots` while a request runs, from `/metrics` once it
  completes. `reuse` on the prefill row is the prefix-cache share (needs `b10548` or later).
- **MTP / DSpark / ngram**: speculative acceptance, overall and per draft position, plus
  `tok/dec` (tokens per decode call). Only shown for a model with a drafter.
- **gpu** in the header: what the model's process holds on the GPU (weights, KV cache, compute
  buffers), local dispatchers only. **peak**: the largest context it has held.
- **slot lines**: context fill, prompt-cache hit rate, progress (`gen 41%` against `max_tokens`,
  or `gen 214` tokens without one), and that slot's own decode rate.
- **Status lines** under a dispatcher for models that are `loading`, `failed (exit n)`, `sleeping`
  or `downloading`. These are never polled.
- `unreachable · 12s`: the dispatcher stopped answering. Its panes stay, dimmed, until it comes
  back.
- `╌` in a trace is a break (first read, or a reload), not a zero. `(55.1)` in parentheses is the
  last reading, not a current one. `—` means no data yet.

### loom-serve

A `kind = "loom"` pane shows the same decode/prefill traces, plus:

- **busy**: share of the last 5 s the model spent executing.
- **ttft p50 / p95**: server-side time to first output over the last 5 minutes. For a
  non-streaming request this is the whole request.
- **failed / rejected / cancelled**: counted since the dashboard started, shown once non-zero.
- **pool**: committed storage of the model's memory pool (`shared pool` if other models share it).
  **draining**: admission is closed.
- **rows / queue / kv**: rows are loom's slots; `oldest` and `queue (3s)` are the ages of the
  oldest request in flight and the oldest one waiting.

Loom models can't be unloaded from here.

## Development

```zsh
cargo clippy --all-targets    # warnings are failures
cargo test
```

Tests are pure: no terminal, no network. [`findings.md`](findings.md) has the measurements behind
the reading rules (where llama-server and loom-serve differ from their docs) and how to verify the
request discipline with a logging proxy.
