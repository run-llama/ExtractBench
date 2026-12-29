# Isolated coding agents

The runner builds the [shared image](../src/extract_bench/inference/agents/agent.Dockerfile)
with Node, Python and PDF tools. It installs the exact CLI version once per run
in a separate Docker volume. Each document gets a fresh container with that
volume mounted read-only, its own input files and access to the model proxy.
Keep API keys on the host.

## Run a pinned CLI

Use Docker with BuildKit, Linux containers and internal bridges. Set the
[controller key](pipelines.md#coding-agent-setup) and choose an exact CLI release.
**This example makes paid requests for six test documents.**

```bash
uv sync --locked --extra local
uv run --no-sync extract-bench run codebuddy_extract_hy4_flash_grounding \
  --harness_version 2.191.1 --test --max_concurrent 1
```

The runner installs npm packages by version. For standalone Linux x86-64
binaries, [the installer](../src/extract_bench/inference/agents/_install.py)
pins the download and checksum. It supports Muse Code 1.4.28 and 1.5.0,
and Antigravity 1.5.12.

All isolated Codex runs use `danger-full-access` inside Docker. The container
enforces file and network isolation. A second Codex sandbox would need Linux
namespace permissions that the container lacks.

For comparable latency, run one document at a time per dedicated VM and
parallelize across VMs. Containers on the same host share CPU.

Resume with the same pipeline and CLI version. The runner compares the
image ID, installed CLI contents, settings and source hashes with
`<output_dir>/isolated/<pipeline>/_agent.json`. Use a fresh `--output_dir`
if any of them change.

## Cost coverage

Concurrent agents share a proxy container. Each document has its own network,
listener and journal. The ledger settles measured requests before output
collection. The CLI bill is a cross-check when available. For DeepSeek and GLM, the CLI receives translated provider
usage, so agreement checks the translation. Retries include every attempt,
even if output collection fails.
After an interruption the runner recovers journaled charges on resume.
When `_cost_complete` is false, `cost_usd` is a known subtotal or null.
The proxy stops further calls on missing usage except for HTTP 429
rejections. Each document has a three-hour deadline. There is no dollar
cutoff. Manage spending outside the pipeline.

Under `traces/`, use the harness receipt to find `*.requests.jsonl` and
group costs, statuses and timings by `request_id`. Gemini and Claude `progress` events
are cumulative. Count the final `usage` once, or the last `progress` if interrupted.
**Keep `*.wire.jsonl.gz` private.** Review raw outputs and error logs before
sharing them. They can also contain documents, prompts and tool output.

The proxy uses standard list prices. It counts cache reads, writes by lifetime
and ordinary input separately. It selects long-context rates per request for
GPT-5.6 and GPT-6 models, Haiku 5.5, Ember 1.0 and Gemini 3.1 Pro.
GPT-5.4 and GPT-5.5 use a session premium when one request exceeds 272,000
input tokens. Codex with DeepSeek on its native endpoint uses peak prices.
See the attempt journal for the applied charges.

## Add a pipeline

Register each model, reasoning level, evidence mode or prompt variant under
a distinct name in [extract.py](../src/extract_bench/inference/pipelines/extract.py).
Use the provider’s declared fields. The runner rejects arbitrary CLI flags,
spending caps and custom images.

For a new CLI, follow the [CodeBuddy provider](../src/extract_bench/inference/providers/extract/codebuddy_extract.py).

1. Register and [load the provider](../src/extract_bench/inference/providers/extract/__init__.py).
   Declare the executable, package and variant fields in
   [cli_harness.py](../src/extract_bench/inference/providers/extract/cli_harness.py).
2. Keep web search and URL fetching disabled. Stage only the current
   document, schema and CLI configuration.
3. Use [`IsolatedAgent`](../src/extract_bench/inference/agents/runtime.py)
   and point the CLI at the proxy’s `BASE_URL` with a placeholder key. Route
   subagent calls through the same proxy. Collect only named regular files.
4. Define prices in [pricing.py](../src/extract_bench/inference/agents/pricing.py).
   Pass the CLI estimate to `agent.ledger.report` for comparison. Use
   `journal_bill(..., reprice=plan)` to apply one replacement plan to all
   calls offline, including helper models.
   Test isolation, missing usage and failed attempts before running a dataset.
