# Fantasma 👻

**An open-source AI security research framework with configurable agents, workflows, and tools.**

Use Fantasma to investigate an authorized application with one agent, coordinate
a team with shared context, or run a staged assessment. Inspect tool results,
change direction, and choose the models and tools that fit your investigation.

Start with an interactive pentester, then choose team coordination or sequential
stages when the task calls for them. Profiles and Python extensions let you
change how the investigation works.

[Install](#install) · [Try without an API key](#try-the-framework-without-an-api-key) ·
[Documentation](docs/README.md) · [Architecture](docs/architecture.md)

## Choose an investigation workflow

| Workflow | Use it for | Start here |
| --- | --- | --- |
| Interactive pentester | Investigate with an agent you can steer, stop, inspect, and resume | [Interactive guide](docs/interactive.md) · `interactive` profile |
| Coordinated or competing teams | Divide work among investigators with shared memory, claims, and Director oversight | [Configuration](docs/configuration.md) · [single team](fantasma/profiles/bugbounty.toml) · [competing teams](fantasma/profiles/competitive.toml) |
| Sequential assessment | Configure reconnaissance, scanning, analysis, and reporting stages | [Lab workflow](docs/lab.md) · `lab` profile |

Profiles select methodology, model providers, coordination, and incentives.
[Python extensions](docs/reference/extensions.md) add custom behavior;
[MCP servers](docs/mcp.md) connect additional tools. Docker-packaged security tools,
browser interaction, and web search with advisory lookups are available. You can use local
models or hosted providers; a proprietary model service is not required.

Interactive sessions have a [goal mode](docs/interactive.md#goal-mode): `/goal set OBJECTIVE`
drafts checkable criteria and a plan for your approval, then the agent works run after
run until a separate reviewer accepts the evidence, it is blocked, or a time or spend
limit you set is reached.
This does not independently reproduce a vulnerability.

**Experimental software.** Use only on systems you own or are explicitly
authorized to test. Findings and generated reports require human review.

## Try the framework without an API key

Requires Python 3.13+ on macOS or Linux. From a fresh checkout:

Install from PyPI into a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install fantasma
python -m playwright install chromium
fantasma tools build
```

`fantasma tools build` builds the `bugbounty-tools:latest` image that container
tools run in, from the Dockerfile bundled with the package. Settings are read
from environment variables or from a `.env` file in the directory where you run
`fantasma`. Start from [`.env.example`](.env.example).

To work from source instead:

```bash
git clone https://github.com/tsirolnik/fantasma.git
cd fantasma
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m playwright install chromium
test -f .env || cp .env.example .env
fantasma tools build
```

Either install creates the `fantasma` command in your active environment. Run
`fantasma --help`, `fantasma --version`, or simply `fantasma` to start
an interactive session. `fantasma profiles inspect interactive` inspects a
profile without model calls. `python -m fantasma` and, in a checkout,
`python main.py` also work.

Edit `.env` before sending your first request. Choose `LLM_PROVIDER` and configure
that provider's model and credentials. For Claude, set `LLM_PROVIDER=claude`,
`ANTHROPIC_API_KEY`, and `CLAUDE_MODEL`. For an OpenAI-compatible endpoint, set
`LLM_PROVIDER=openai`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `OPENAI_MODEL`.
See the [provider setup guide](docs/getting-started.md#first-interactive-session).

Providers implemented in the code are `claude`, `ollama`, `openai`
(OpenAI-compatible endpoints), `gemini`, and `vertex`. Set per-role providers
through a profile or the `--director-llm`, `--worker-llm` and `--analyzer-llm`
flags. Every shipped profile explicitly uses `[llm] source = "env"` to load models
and providers from `.env`; use `LLM_PROVIDER=openai` for Novita.
Role settings (`DIRECTOR_LLM_PROVIDER`, `WORKER_LLM_PROVIDER`) override that
default. Explicit profile LLM fields override environment defaults, and CLI
role flags take precedence over profile fields. Process environment variables
take precedence over `.env` values.

OpenAI-compatible endpoints also need `OPENAI_INPUT_PRICE` and
`OPENAI_OUTPUT_PRICE` in USD per million tokens, or an explicit
`OPENAI_FREE_ENDPOINT=true` for a genuinely free endpoint. Ollama requires a
running server and a downloaded model matching `OLLAMA_MODEL`.

FalkorDB is optional. Graph support defaults to enabled and attempts to start a
local container; set `FALKORDB_ENABLED=false` in `.env` to disable it.
See [`.env.example`](.env.example) for common settings and [config.py](fantasma/config.py)
for the full settings schema.

## Start interactively

After [installation](#install), run `fantasma` to open the default
[interactive pentester](docs/interactive.md). Set `/scope`, ask a question or give
an investigation task, and use `/stop` to cancel active work. It waits for your
request and retains conversation context; it does not launch an unattended scan.
Sessions autosave locally. Use `fantasma sessions` to list them and
`fantasma full --resume-session ID` to reopen one. In a session, `/stop` cancels
work and `/continue` restarts an interrupted request with saved context.

```bash
fantasma                              # New interactive session
fantasma full --web                   # Add the browser companion
fantasma sessions                    # List saved sessions
fantasma full --resume-session        # Reopen the latest; waits for input
```

| During a session | Action |
| --- | --- |
| `/scope example.test` | Set the hosts you are authorized to test |
| `/steer TEXT` or plain text while busy | Guide the next model step; current tools continue |
| `/interrupt TEXT` | Cancel the current request, then start a replacement |
| `/stop` / `/continue` | Stop work / restart an interrupted request with saved context |
| `Ctrl+O` | Show or hide full reasoning and every tool's input and result inline |
| `Ctrl+G` or `/context` | Inspector tabs: calls, model input, reasoning, prompt, memory, goal |
| `/export` | Write the transcript and a step-by-step trace for debugging |
| `/save`, `/session`, `/quit` | Save, show the session ID, or save and exit |

The interactive terminal uses a full-screen workspace whose conversation narrates
each run: the model's reasoning, what it says, and every tool call with its result.
Input sits directly beneath the latest message; Ctrl+J
(or Alt+Enter) adds a newline; Ctrl+X interrupts and replaces work with your draft. See the
[console controls](docs/interactive.md#full-screen-console) for navigation and shortcuts.

Terminal replies render Markdown. A live status bar shows progress; diagnostics
stay in log files unless you use `fantasma full --diagnostics`. Saved sessions
restore conversation and evidence, not running tools or browser sessions.
See the [interactive guide](docs/interactive.md) for controls, persistence limits,
and provider setup.

Web search uses SearXNG (self-hosted, free), Brave or Tavily, with CVE and
package-advisory lookups from NVD and GitHub. See [web search](docs/search.md).

## What is configurable?

A TOML profile describes a run. Named profiles resolve to files in `profiles/`;
explicit CLI options override the corresponding profile options.

| Component | Configuration | What it changes |
|---|---|---|
| Target provider | `[target]` | Explicit targets, program discovery, or a custom source |
| Methodology | `[methodology]` | Worker system instructions and optional turn template |
| Topology | `[topology]` | Engine, teams, and workers per team |
| Interaction | `[interaction] mode` | Terminal or batch interaction, independent of topology |
| Dashboard | `[dashboard] enabled` or `--web` | Optional web companion alongside interaction |
| Models | `[llm.director]`, `[llm.default_worker]`, `[llm.overrides.*]` | Provider and model by role or agent |
| Scoring | `[scoring]` | Finding rewards, rejection/duplicate penalties, termination threshold |
| Coordination | `[coordination]` | Shared/exclusive claims, review cadence, cross-team sharing |
| Mechanisms | `[mechanisms]` | Optional additional incentives and their parameters |

Target providers and methodologies accept built-in names or custom
`module:ClassName` implementations. Mechanisms also support custom classes and
constructor parameters. Custom classes execute Python code: load profiles you
trust. Tool registries are composed in Python; a methodology changes prompts,
not the underlying set of tools by itself.

<details>
<summary>How profiles compose the swarm engine</summary>

```mermaid
flowchart TB
    PROFILE["TOML profile + explicit CLI overrides"] --> LOAD["Resolve components and parameters"]
    LOAD -. "Select / instantiate" .-> TARGET["Target provider<br/>Built-in or module:ClassName + kwargs"]
    LOAD -. "Select / instantiate" .-> METHOD["Methodology<br/>Built-in or module:ClassName + kwargs"]
    LOAD -. "Compose / tune" .-> MECH["Mechanisms<br/>Names or custom classes + parameters"]
    LOAD -. "Configure" .-> POLICY["Scoring + coordination policies<br/>Rewards, thresholds, claims, review cadence"]
    LOAD -. "Configure" .-> TOPO["Topology + per-role LLMs<br/>Team count, worker count, provider / model"]
    TARGET -->|"Resolve scope"| ENGINE["Swarm orchestration engine"]
    METHOD -->|"System prompt + optional turn template"| ENGINE
    MECH -->|"Event hooks"| ENGINE
    POLICY -->|"Rules for scoring and coordination"| ENGINE
    TOPO -->|"Construct teams and agents"| ENGINE
    ENGINE --> TEAM["AgentTeam × configured team count<br/>One shared Director, separate team memories"]
    classDef extension fill:#eef2ff,stroke:#6366f1,color:#20204a;
    class TARGET,METHOD,MECH extension;
    classDef config fill:#fff4df,stroke:#d18b17,color:#523600;
    class PROFILE,LOAD,POLICY,TOPO config;
```

</details>

Example profiles:

- [`interactive.toml`](fantasma/profiles/interactive.toml): default user-led terminal pentester.
- [`lab.toml`](fantasma/profiles/lab.toml): configurable sequential recon, scan, analysis and reporting.
- [`bugbounty.toml`](fantasma/profiles/bugbounty.toml): one team, four workers, baseline scoring.
- [`competitive.toml`](fantasma/profiles/competitive.toml): three teams of three workers,
  shared claims and additional incentives.
- [`redteam.toml`](fantasma/profiles/redteam.toml): direct targets with an internal
  red-team methodology.

Profiles are loaded at startup, not hot-reloaded. Omitting both `--profile`
and `--mode` loads `fantasma/profiles/interactive.toml`. Lab runs only when selected
with `--profile lab` or `--mode lab`. Use `--profile bugbounty` for the swarm engine.

## How a swarm run works

1. **Resolve scope.** Use explicit targets or discover programs and ask the
   Director to select them. The pipeline enriches scope where available.
2. **Investigate.** Each worker calls its LLM to choose tools, processes the
   results, and rebuilds its next-turn context. Workers coordinate through
   their team's claims, notes and findings.
3. **Respond to progress.** Team monitors ask the shared Director for redirects
   and score adjustments. Workers below the configured score threshold can be
   terminated and replaced, subject to replacement limits.
4. **Re-test findings.** A validator starts after findings appear. Multi-team
   runs use a cross-team auditor reading a merged view of team findings.
5. **Collect and report.** The pipeline collects findings, optionally synthesizes
   attack chains, requests a Director debrief and generates Markdown reports.

Teams have separate SharedMemory instances but share the Director, cost tracker,
message bus and persistent storage. The optional knowledge graph is shared too.
Submission scoring and persistence happen **before validation**; the report
handoff is not a verified-only gate.

The [lab profile](docs/lab.md) configures sequential stages, worker mode, target
selection and role models. Swarm incentive hooks and coordination are separate.

See the [architecture reference](docs/architecture.md) for runtime feedback
loops, extension hooks and current limitations. The same diagrams are available
as an [HTML page](docs/architecture.html); download/open it in a browser with
internet access to render Mermaid.

## Documentation

Start at the [documentation index](docs/README.md) for tutorials, examples, and
CLI, settings, extension API, runtime, data-model and dashboard references.

- [How Fantasma compares to ARTEX](docs/comparison.md): design differences in
  scope, isolation, coordination and completion review.
- [Local access-control walkthrough](docs/local-evaluation.md): exercise the agent loop,
  inspect HTTP evidence, and compare vulnerable and fixed fixtures.
- [Setup and first custom mechanism](docs/getting-started.md): fresh-clone setup,
  a working Python extension, offline checks, conditional configuration and a real run.
- [Configuration reference](docs/configuration.md): settings, defaults and CLI precedence.
- [Custom mechanisms](docs/mechanisms.md): hook API, state, filters and examples.
- [Architecture](docs/architecture.md): components and runtime flow.
- [Local benchmark](benchmark/README.md): managed target and evaluation workflow.

## Start with the local lab

The benchmark runner manages its own pinned Juice Shop container and network.
Keep port 3000 available; do not start a separate target container first.

```bash
# Preview only: no target startup and no model calls.
python benchmark/run_benchmark.py --targets juice-shop --dry-run \
    --director-llm claude --worker-llm claude --analyzer-llm claude \
    --budget 8 --agents 3 --timeout 2400

# Execute against the local target; this makes paid model calls.
python benchmark/run_benchmark.py --targets juice-shop \
    --director-llm claude --worker-llm claude --analyzer-llm claude \
    --budget 8 --agents 3 --timeout 2400
```

The runner waits for target health, launches the swarm, writes results under
`benchmark/results/`, then stops the target. Findings and coverage vary; zero
findings is a possible outcome. Its class-match metric, named `precision` in
output, does not establish that a reported instance is exploitable.
See the [benchmark guide](benchmark/README.md) for details and cleanup.

## Run a profile

For your own authorized target, replace the example domain below:

```bash
fantasma full --profile bugbounty \
    --targets your-authorized-target.example \
    --budget 8 --web
```

This uses the model configuration from your `.env` and selected profile.
Switch to `--profile competitive` for the multi-team example. Override its team
and worker counts with `--num-teams` and `--swarm-agents`. Leave out `--targets`
with the `auto` target provider to use program discovery instead. Review the
program's actual authorization and scope before testing.

With `--web`, open the dashboard address shown in the terminal and enter the
printed access token. The dashboard displays activity and supports run controls
and directives. `WEB_AUTH_TOKEN` supplies a reusable token; otherwise one is
generated at startup. Keep the default localhost binding. API clients must use
Bearer authentication; WebSockets also require a matching Origin.

Other entry points:

```bash
fantasma --help
fantasma full --help
fantasma full --list-checkpoints
fantasma costs
fantasma history
```

Saved swarm checkpoints can be selected with `full --resume` or
`--resume-scan NAME_OR_ID`. Reapply the intended profile and provider settings.
Swarm checkpoints restore saved state; they do not resume live tool processes.

## Boundaries

- **Scope checks are application checks.** They reject recognized out-of-scope
  hosts but cannot enforce egress for arbitrary code, redirects or browser
  subrequests. Use external network controls where strict boundaries are needed.
- **Tools run in different places.** CLI tools and generated code run in
  resource-limited Docker containers without host filesystem mounts. HTTP and
  browser tools run in the host process. Docker bridge networking is not a
  host/LAN firewall.
- **Budgets are estimates.** Pricing, usage reporting and concurrent calls can
  cause overshoot. Use provider-side limits as well.
- **Review findings before reporting.** Check the reproduction steps and
  demonstrated impact. Scores rank submissions within a run; they do not certify
  that a finding is valid. Benchmark matches identify expected vulnerability
  classes and still require evidence review.
- **Logs can contain sensitive material.** Runtime data and reports are ignored
  by Git, but you must review them before sharing.

## Profile-controlled interaction

Add `[interaction] mode = "terminal"` to a swarm or lab profile, or pass
`--interaction terminal`, to start and steer it from the console. Use `batch`
for the existing run workflow. Add `--web` to any profile to open a dashboard
alongside that workflow, including the default conversational pentester. See the
[interaction reference](docs/interaction.md) for supported combinations and controls.

## Extending the framework

Write mechanism behavior in Python and select it from a profile. Custom classes
can live in an installed package or in a `.py` file beside your TOML; no registry
edit is required. See the [custom mechanisms guide](docs/mechanisms.md) for a
working example, hook contracts, state lifecycle, composition rules and testing
without model calls. The [example profile](examples/mechanisms/profile.toml)
loads its adjacent Python extension.

Use [conditional hooks](docs/mechanisms.md#control-when-a-mechanism-applies) to
limit a mechanism to selected events, workers, targets or severities. Inspect a
trusted profile before running it:

```bash
fantasma profiles mechanisms
fantasma profiles inspect examples/mechanisms/conditional.toml
```

The [configuration reference](docs/configuration.md) documents defaults,
CLI precedence and which settings apply to each engine.
The [architecture guide](docs/architecture.md) explains how profiles, workers,
shared memory, the Director and validators connect at runtime.

## Development

```bash
python -m unittest discover -s tests
```

The suite includes regression checks for dashboard authentication, scope
matching, configured pricing, Docker cleanup and pipeline controls. It does
not replace an end-to-end run with your chosen models and environment.

## License

[MIT](LICENSE) © Yehonatan Tsirolnik


## Contributing and reporting vulnerabilities

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and checks, and
[SECURITY.md](SECURITY.md) for private vulnerability reporting.
[Release notes](docs/releases/v0.2.0.md) describe the current release and limitations.

## Reproducible framework integration evaluation

The [local integration harness](benchmark/launch/README.md) exercises the
interactive agent, persistent goals and independent goal reviewer against a
synthetic receipt API and a fixed control. See its setup instructions, grading
rules and commands to run it yourself. Offline runs check wiring without API
costs; live runs use your configured provider and budget.
