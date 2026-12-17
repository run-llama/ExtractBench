# Isolated coding agents

Use `--isolated_image` with `--harness_version` to run each document in a
fresh Docker container. The agent can run shell commands but has access only
to its image, staged files and the model proxy. Keep API keys on the host.

Keep web search and URL fetching disabled when adding an agent. The proxy
rejects web tools even when the provider would execute them remotely.
Direct mode still allows shell commands to use the host network.

## Run a pinned CLI

From the repository root, build the image and test isolation without provider
credentials. Docker must support Linux containers and isolated internal bridges.

```bash
uv sync --locked --extra local --extra dev
docker pull python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
docker build --build-arg CLI_PACKAGE=@tencent-ai/codebuddy-code@2.191.1 \
  -t extract-codebuddy:2.191.1 - < scripts/agent.Dockerfile
EXTRACT_BENCH_TEST_IMAGE=extract-codebuddy:2.191.1 uv run --no-sync pytest \
  tests/extract_bench/inference/test_agent_{isolation,proxy}.py
```

**The next command makes paid requests for six test documents.** Set
`TENCENT_TOKENHUB_API_KEY` in the host environment first.

```bash
uv run --no-sync extract-bench run codebuddy_extract_hy4_flash_evidence \
  --isolated_image extract-codebuddy:2.191.1 --harness_version 2.191.1 \
  --test --max_concurrent 1
```

For pi, Claude Code, Gemini CLI or Codex, substitute the [CLI package, pipeline
and key](pipelines.md#coding-agent-setup). Pin the same version in the build
and run commands. Muse Code and Antigravity require Linux images with
`muse` and `agy` respectively.

All isolated Codex runs use `danger-full-access` inside Docker. The container
enforces file and network isolation. A second Codex sandbox would need Linux
namespace permissions that the container lacks. Direct runs keep the pipeline's
sandbox setting.

For comparable latency, run one document at a time per dedicated VM and
parallelize across VMs. Containers on the same host share CPU.

Resume with the same pipeline, settings, image, CLI and proxy code. The runner checks
`_agent.json` under `<output_dir>/isolated/<pipeline>/` even if you override the
pipeline name. Use a fresh `--output_dir` for a changed or unpinned run.
Archive the built image for exact replays.

## Cost coverage

The nine supported CLI providers share one proxy in isolated mode.
In direct mode, Gemini CLI, Antigravity and Codex with DeepSeek or GLM
run that proxy on localhost. CodeBuddy, pi, Claude Code, OpenAI Codex and
Muse Code rely on CLI reports alone in direct mode.

When proxied, measured requests determine cost. The CLI bill is a
cross-check. For DeepSeek and GLM, the CLI receives translated provider
usage, so agreement checks the translation. Retries include every attempt,
even if output collection fails.
After an interruption the runner recovers journaled charges on resume.
When `_cost_complete` is false, `cost_usd` is a known subtotal or null.
The proxy stops further calls on missing usage except for HTTP 429
rejections. In-flight requests can exceed a spending limit.

Under `traces/`, use the harness receipt to find `*.requests.jsonl` and
group costs, statuses and timings by `request_id`. Gemini and Claude `progress` events
are cumulative. Count the final `usage` once, or the last `progress` if interrupted.
**Keep `*.wire.jsonl.gz` private.** Review raw outputs and error logs before
sharing them. They can also contain documents, prompts and tool output.

The proxy uses standard list prices. It counts cache reads, writes by lifetime
and ordinary input separately. It selects long-context rates per request for
GPT-5.6 and GPT-6 models, Haiku 5.5, Ember 1.0 and Gemini 3.1 Pro.
GPT-5.4 and GPT-5.5 use a session premium when one request exceeds 272,000
input tokens. For direct DeepSeek API calls the benchmark uses peak prices.
See the attempt journal for the applied charges.

## Add a pipeline

For a new model on an existing agent, copy a [pipeline definition](../src/extract_bench/inference/pipelines/extract.py)
under a unique name and set the model, endpoint, key variable and list prices.

For a new CLI, follow the [CodeBuddy provider](../src/extract_bench/inference/providers/extract/codebuddy_extract.py).

1. Register the provider, [load its module](../src/extract_bench/inference/providers/extract/__init__.py)
   and enable both flags in the [inference CLI](../src/extract_bench/inference/cli.py).
2. Use the [agent Dockerfile](../scripts/agent.Dockerfile) or provide a shell
   and writable `/app` and `/home/agent` for UID 10001. Keep reference answers,
   other documents and credentials out of the image. Stage only the current
   document, schema and CLI configuration.
3. Use [`IsolatedAgent`](../src/extract_bench/inference/agents/runtime.py)
   and point the CLI at the proxy’s `BASE_URL` with a placeholder key. Route
   subagent calls through the same proxy. Collect only named regular files.
4. Pass native usage to `record_agent_cost` for comparison. Test isolation,
   missing usage and failed attempts before running a dataset.
