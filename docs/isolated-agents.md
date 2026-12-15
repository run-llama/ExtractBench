# Isolated coding agents

The `--isolated_image` option runs one document per Docker container with a
separate model proxy. CodeBuddy Code and pi support this option for streaming
Chat Completions. Other providers reject the flag. Omitting it keeps the
existing local CLI execution path.

## Run a pinned CLI

Use a local Docker engine with Linux containers, support for multiple
user-defined networks and isolated internal bridges, and a local checkout.
The following commands build the CLI image with an empty build context. The
base images and CLI versions are pinned. Archive the built image for exact
replays because package registries can resolve different transitive dependencies.

```bash
uv sync --locked --extra local --extra dev
docker pull python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
docker build --build-arg CLI_PACKAGE=@tencent-ai/codebuddy-code@2.191.1 \
  -t extract-codebuddy:2.191.1 - < scripts/agent.Dockerfile
docker build --build-arg CLI_PACKAGE=@earendil-works/pi-coding-agent@0.84.1 \
  -t extract-pi:0.84.1 - < scripts/agent.Dockerfile
```

Exercise the isolation boundary and HTTP accounting with a synthetic local
adapter and no provider credentials.

```bash
EXTRACT_BENCH_TEST_IMAGE=extract-codebuddy:2.191.1 uv run --locked pytest \
  tests/extract_bench/inference/test_agent_{isolation,proxy}.py
```

The next commands use paid inference. Set `TENCENT_TOKENHUB_API_KEY` in the
controller environment. Choose the supported CLI and supply its exact version.

```bash
uv run --locked extract-bench run codebuddy_extract_hy4_flash_evidence \
  --isolated_image extract-codebuddy:2.191.1 --harness_version 2.191.1 --test --max_concurrent 1
uv run --locked extract-bench run pi_extract_hy4_vision_evidence \
  --isolated_image extract-pi:0.84.1 --harness_version 0.84.1 --test --max_concurrent 1
```

Isolated results go under `<output_dir>/isolated/<pipeline>/`. The controller
records the local image ID, CLI version and proxy image in `_agent.json`.
Reuse that directory to resume the same configuration. Choose a fresh
`--output_dir` to change the image or CLI. Each concurrent document uses two
containers and two temporary Docker networks. Set concurrency to fit the
local Docker address pool. Report isolated runs separately since setup and
teardown contribute to latency.

## Inspect one attempt

The harness receipt under `traces/` associates the example and image ID with
a unique `*.requests.jsonl` journal. Group its rows by `request_id`.

- `ready` records the model and list rates. `start` precedes each upstream request.
- `usage` records uncached input, cached input, output tokens and USD for that
  request. The adapter treats absent cache details as zero cached tokens.
- `end` includes HTTP status, available provider IDs, elapsed time, completion
  and disconnect flags, and counts of text, reasoning and tool deltas.
  Delta counts measure activity. They cannot recover token counts.
- HTTP 429 rejections are counted separately. A 200 stream ending without
  usage remains unresolved even when no output was observed. The proxy
  blocks further calls on that attempt if a request lacks usage outside
  an explicit HTTP 429. Sibling documents have separate proxies.

The controller prices observed requests once and checks the sum against
the agent's terminal accounting. Incomplete or conflicting costs prevent a
clean success. The journal retains observed spend on failure. List cost
can differ from the provider invoice. In-flight calls and missing counters
can exceed an observed spending limit.

## Connect another agent

Use `IsolatedAgent` from `extract_bench.inference.agents.runtime`. The
controller owns input selection, prompt construction, output validation
and scoring. Supply a trusted CLI image with a writable `/app` and
`/home/agent` for UID 10001 and a POSIX shell. Keep credentials, previous
jobs, solutions and benchmark code out of the image. Stage only this
document, schema and CLI configuration. Set the CLI endpoint to
`model-gateway:8080` with a placeholder credential and explicit environment.
The agent gets a read-only staging mount and an internal network. The
controller copies named regular output files from the stopped container.

The trusted proxy joins that network and a separate outbound network.
Reuse `chat_proxy` for compatible endpoints. For a different protocol,
provide a `Proxy` with a standalone Python script and its configuration.
It receives one JSON line on stdin, binds only the internal address and
writes journal events on stdout. Use a fixed upstream, model allowlist and
provider-specific authentication, usage parsing and pricing. Keep document
content, headers and credentials out of the journal. Drain pending calls on
stdin EOF. The shared ledger expects one final USD charge per request and
a terminal status, including failures. Adapt the CLI's native accounting to
the same units before reconciliation. Check that all model calls, including
subagents, can use the local endpoint before enabling a provider.
