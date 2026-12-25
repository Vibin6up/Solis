# Solis Stdlib-Only Sidecar Client Example

Drop `solis_sidecar_client.py` into any local chat app, agent loop, Ollama
client, or `llama.cpp` wrapper to add CPU-only associative memory with **no
`/dev/shm` tap required** and **zero PyTorch/NumPy dependencies** on the client
side.

## Properties

- **Pure Python standard library** — safe to import inside lightweight web or
  bot processes.
- **Fail-open single deadline** — default `15 ms` shared monotonic budget across
  `connect`, `send`, and `recv`; if `solisd` is offline, busy, or stalled, your
  app proceeds uninterrupted.
- **Peer UID verification** — verifies Linux `SO_PEERCRED` matches
  `os.geteuid()`.
- **Hot-toggleable mode file** — `<state-dir>/mode` supports `off`, `shadow`,
  and `assist` without restarting either process.
- **Prompt-injection-safe formatter** — wraps recalled labels in a data-only
  `[Solis Associative Memory]` block after stripping control characters, code
  fences, angle tags, and role-directive prefixes.
- **Privacy-preserving telemetry** — `<state-dir>/solis_shadow.jsonl` (`0600`)
  records only timing, counts, cosine, and uncertainty metrics—never raw
  prompts, labels, memory IDs, or user IDs.

## Quick Start (Shadow First, Then Assist)

### 1. Start `solis daemon` on CPU

Even without a live `/dev/shm` tap, `solis daemon` answers plain `text` (or
`256-D` `vector`) queries on its Unix domain socket and hot-reloads
`ledger.json` whenever `solis forget` or `solis sleep --once` runs in another
terminal:

```bash
solis daemon \
  --state-dir ~/.solis_sidecar \
  --read-only \
  --retrieval-socket ~/.solis_sidecar/solis.sock
```

### 2. Ingest a few local notes (zero LLM forward pass)

```bash
solis --state-dir ~/.solis_sidecar ingest \
  --text "Project deployment window is Tuesdays at 14:00 UTC." \
  --domain shared
```

### 3. Roll out safely via the mode file

```bash
# Start in shadow mode (queries + telemetry only, nothing injected into prompts)
echo shadow > ~/.solis_sidecar/mode

# Inspect latency and match stats (contains no raw text or IDs)
tail -n 5 ~/.solis_sidecar/solis_shadow.jsonl

# Flip to assist mode when latency and relevance look good
echo assist > ~/.solis_sidecar/mode

# Instant kill switch (zero socket traffic)
echo off > ~/.solis_sidecar/mode
```

### 4. Call from your app

```python
from pathlib import Path
from solis_sidecar_client import SidecarConfig, SolisSidecarClient

client = SolisSidecarClient(
    SidecarConfig(
        socket_path=Path("~/.solis_sidecar/solis.sock").expanduser(),
        state_dir=Path("~/.solis_sidecar").expanduser(),
        timeout_ms=15.0,
        domain="shared",
    )
)

result = client.retrieve(text="When is our deployment window?")
if result.prompt_block:
    messages.insert(0, {"role": "system", "content": result.prompt_block})
```

### 5. Forget from another terminal (takes effect on the very next query)

```bash
solis --state-dir ~/.solis_sidecar forget <memory_id>
```
