# Isolated coding agents

The `--isolated_image` option runs one document per Docker container. Concurrent
attempts of the same harness share a trusted proxy container. CodeBuddy Code
and pi use streaming Chat Completions. OpenAI Codex and Muse Code use Responses. Claude Code
uses Messages. Other providers reject the flag. Omitting it
keeps local CLI execution available.

Each document's listener shares one TLS context across its model calls and
keeps up to two idle HTTP/1.1 connections. Concurrent calls use separate
sockets. The listener closes sockets on incomplete streams and never retries a POST.
The CLI may issue another request, which gets a separate journal entry.

## Cost coverage

The runner keeps the agent report and independent request measurements for
the same attempt. The two reports can share an upstream provider's counters.
An omitted provider usage event can therefore affect both.

| Agent | Native evidence | Independent measurement |
| --- | --- | --- |
| CodeBuddy | Terminal token totals or partial stage updates | Isolated Chat Completions |
| pi | Per-turn cost at configured rates | Isolated Chat Completions |
| OpenAI Codex | Turn counters | Isolated Responses |
| Claude Code | Terminal USD | Isolated Messages |
| Codex with DeepSeek or GLM | Turn counters | Built-in Chat Completions translator |
| Gemini CLI and Antigravity | Terminal statistics, priced when recognizable on a single tier | Built-in Gemini request recorder |
| Muse Code | Per-call session export | Isolated Responses |

The built-in recorders run outside the CLI but share its host. Only the
isolated mode enforces a separate network and filesystem. Direct execution
of CodeBuddy, pi, OpenAI Codex, Muse Code and Claude Code uses CLI accounting
alone. Muse terminal events can exclude background calls, so the native
bill comes from the session export.

With a recorder, `cost_source` is always `proxy`. Only measured requests
contribute to `cost_usd`. A gap leaves `_cost_complete=false` and preserves
the measured subtotal. If no request has a price, the cost is null, even
when the agent reports a total. Usable predictions remain available.

The runner records the proxy bill when the listener closes, before collecting
output files or parsing the CLI report. A failed extraction can have a complete
bill. Retries include the measured cost of every attempt exactly once.

The audit retains `proxy.observed_usd` and `proxy.cli_usd`. It reports
`proxy.agreement` only when both bills are complete. Missing or conflicting
CLI totals do not affect the measured bill. Direct runs without a recorder
use `cost_source=cli`.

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

For Muse Code, install the pinned Linux binary as `muse` in an image
meeting the runtime requirements below. Set `META_API_KEY` on the controller.
The proxy permits one additional route, `GET /muse-code/models`, for the
model catalog. The session export runs in the same container as extraction.
Ember 1.0's long-context rate applies separately to each request.

For Codex and Claude Code build the same image with the pinned
`@openai/codex@X.Y.Z` or `@anthropic-ai/claude-code@X.Y.Z` package.
Supply `CODEX_API_KEY` or `ANTHROPIC_API_KEY` in the controller environment
and select the matching pipeline and CLI version. The sidecar restricts
each session to its configured model, endpoint and standard pricing.
Unsupported helper models, nonstreaming calls and alternate service tiers
can cause CLI failures. Test the pinned CLI before running a dataset.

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
`--output_dir` when changing the image, CLI or proxy topology.

For N concurrent documents, the harness uses N agent containers,
one proxy container, N private internal networks and one outbound network.
The first active listener starts the proxy container
and the last one removes it. Separate runner processes each own their proxy.
Choose concurrency to fit the local Docker address pool. Report isolated
runs separately since setup and teardown contribute to latency.

## Inspect one attempt

The harness receipt under `traces/` associates the example and image ID with
a unique `*.requests.jsonl` journal. Group its rows by `request_id`.

- `ready` records the model and list rates. `start` records whether the proxy
  selected an idle upstream socket (`connection_reused`).
- `usage` records uncached input, cached input, output tokens and USD for that
  request. Absent cache details count as zero cached tokens. Messages
  combines initial and final cumulative counters. Responses attributes a
  Codex session tier adjustment to the request that crosses the threshold.
- `end` includes HTTP status, available provider IDs, elapsed time, completion
  and disconnect flags, and counts of text, reasoning and tool deltas.
  Chat Completions delta counts measure activity. They cannot recover token counts.
- HTTP 429 rejections are counted separately. A 200 stream ending without
  usage remains unresolved even when no output was observed. The proxy
  blocks further calls on that attempt if a request lacks usage outside
  an explicit HTTP 429. Each document has a separate
  listener process, credential, journal, spend limit and stop flag. Losing
  the shared container interrupts all attached documents.

The isolated proxy measures offsets from the upstream call with a monotonic
clock. `headers_ms`, `first_event_ms`, `first_output_ms` and `elapsed_ms`
cover headers, the first SSE data line, the first observable model output
(including reasoning and tool calls), and the end of the call. Unobserved
milestones are null. Streaming can batch tokens, so these timings cannot
identify when the provider generated an individual token.

Keep the separate `*.wire.jsonl.gz` file private. It can contain complete
documents, prompts, model responses and tool results. The controller writes
it with mode 0600. Join on `request_id` for the forwarded JSON request,
parsed model events and Chat Completions termination marker. Each row has
UTC time and elapsed milliseconds. HTTP headers and diagnostic error
bodies are excluded. Omit these files from public submissions.

Codex translators for DeepSeek and GLM store one private file per upstream
call in a `codex-*` attempt directory. These providers return a single
JSON response to the translator. Header and total duration are available,
with no upstream token stream to time.

The journal retains observed spend on failure. List cost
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

The controller attaches the shared proxy to the document's private network
and starts one listener with `docker exec`. The first argument to the adapter
is that interface's IPv4 address with prefix length. Bind to that address
on port 8080 and accept clients only from its subnet. The network selects
the listener independently of any ID or headers supplied by the agent.
Concurrent attempts must use the same trusted adapter script.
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
