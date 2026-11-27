# Interactive pentester (default profile)

Running `fantasma` or `fantasma full` opens the terminal session
configured by [profiles/interactive.toml](../fantasma/profiles/interactive.toml). It waits
for a request; startup does not launch discovery, scanning, a Director, or a lab
pipeline. Lab is opt-in with `--profile lab`.

Complete [installation](getting-started.md#1-install-the-python-environment),
then configure your provider. Like every shipped profile, it explicitly declares `[llm] source = "env"`
and inherits `LLM_PROVIDER` from
your environment or `.env`, with `WORKER_LLM_PROVIDER` taking precedence when
set. For Novita, use `LLM_PROVIDER=openai`, configure `OPENAI_BASE_URL`,
`OPENAI_API_KEY`, `OPENAI_MODEL`, and pricing, and leave role providers empty
or set them to `openai`. Leave `WORKER_LLM_MODEL` empty to use `OPENAI_MODEL`;
an old role-model override (for example, an Ollama model name) otherwise wins.
Likewise, leave `DIRECTOR_LLM_MODEL` empty to use the Director provider's default.
Restart the CLI after changing `.env`.

Invalid-model, authentication, billing, and other non-context API failures stop
the request and return control to the session. OpenAI-compatible context overflow
can trigger compression, with at most two recovery attempts.
You can also override the provider explicitly:

```bash
fantasma full --profile interactive --worker-llm openai --budget 1 --no-browser
```

The profile uses `topology.mode = "pentester"` with `interaction.mode = "terminal"`.
Other topologies can also be interactive; see [profile interaction](interaction.md).
There is one pentester in this conversational implementation. It uses the
`scanner` model role, the profile's methodology, shared memory and mechanisms.
`[interaction] max_iterations = 20` and `max_tool_calls = 50` bound each request;
the cost budget applies across the session. No model or browser is created until
your first plain-text request. Controls such as `/status` do not call a model.

## Inspecting context

Ctrl+G opens the inspector, a read-only panel with a visible tab bar:
**Overview · Calls · Messages · Reasoning · Prompt · Tool schemas · Memory · Plan · Goal**.
Left/Right (or Tab/Shift+Tab) switch tabs, Up/Down and PgUp/PgDn scroll, and
Escape or Ctrl+G closes it. Typing while the inspector is focused goes straight
to the message box, so you never lose keystrokes. Ctrl+G reopens on the last tab.
Each tab is also reachable by command:

| Command | View |
| --- | --- |
| `/context` | Model, profile, scope, spend, message character counts, and tool count |
| `/context messages` | Roles and previews of messages from the last assembled request |
| `/context N` | Message N, numbered from 1 |
| `/context tools` | Tool schemas from the last assembled request |
| `/context prompt` | Current agent system instructions |
| `/context reasoning` | Provider-returned reasoning retained in the last assembled request or saved history |
| `/context plan` | Agent-recorded decision journal: questions, evidence, conclusions, next steps |
| `/context memory` | Shared findings and recent notes; not necessarily all sent to the model |
| `/context off` | Close inspection |

Before a model call, the conversation view shows saved history. After a call is
assembled, it shows a captured preview of those messages and tool schemas before
provider-specific normalization. `/context reasoning` shows only reasoning text
returned by a supported provider; it cannot inspect undisclosed model internals
or a live server-side context window. The inspector does not read configured
provider credentials. Conversation content may still be sensitive. Character counts refer to
message content, not exact tokens. Previews use the same redaction and size bounds
as tool inspection and do not cause model calls. Capture previews are in memory;
a resumed session starts with its saved conversation until the next request.

## Keeping an investigation coherent

For multi-step work, the interactive methodology asks the agent to maintain a
`record_investigation` decision journal: question, observed evidence, conclusion,
next step, and status (`active`, `ruled_out`, `blocked`, or `complete`). Reusing a
question updates its entry. The journal is bounded, included in each step's
progress briefing, saved with the session, and visible through `/context plan`.

The interactive briefing uses the current request and decision journal. The
default interactive profile uses shared claims, so a scoped target does not need
a separate exclusive claim.
It distinguishes an attempted tool call from a completed test and prompts the
agent to summarize or ask for missing inputs when no supported next step remains.
Simple questions need neither a journal nor tools. Journal entries are written
by the agent; review the underlying tool results when checking a conclusion.

## Saved sessions

Interactive CLI sessions are automatically saved under `data/sessions/` in the
working directory. The session ID is printed at startup; `/session` shows it again.
To use another directory, export `FANTASMA_SESSIONS_DIR` before launching Fantasma.

```bash
fantasma                              # Start a new, autosaved session
fantasma sessions                     # List saved sessions; no model calls
fantasma full --resume-session        # Restore the most recently updated session
fantasma full --resume-session ID     # Restore a specific session
```

Inside a session:

- `/save` writes a snapshot immediately.
- `/stop` cancels work and saves the interrupted request.
- `/continue` restarts the interrupted request using saved context and recent tool
  observations. It may make new model/tool calls; it does not replay a suspended
  process at its exact instruction.
- `/quit` saves and closes. On resume, no investigation starts until you send an
  instruction or use `/continue`.

Snapshots retain completed conversation history, scope, shared-memory notes and
findings, the decision journal, recent bounded tool previews, the pending request, budget and recorded
spend. They are saved after scope changes, request/model/tool progress, and clean
shutdown. An abrupt crash can lose changes since the latest snapshot. Browser
cookies/processes, live tool processes, and provider-side requests are not restored.

The saved profile reference is loaded again when resuming. Its current contents
and current `.env` settings apply; credentials are not copied from configuration
into snapshots. Explicit `--profile`, `--targets`, and `--budget` can override the
saved defaults. The restored budget includes previously recorded spend.

Session files may contain sensitive conversation and tool evidence. Files are
created with owner-only permissions and stored outside Git's tracked files.
Only one Fantasma process may open a given session for writing at a time. These
interactive sessions are separate from swarm/lab checkpoint resume.

## Steering and interruption

- `/steer TEXT` queues guidance for the next model step. An active tool continues.
  Plain text while busy behaves the same way, including during agent startup.
- `/interrupt TEXT` cancels the current request, waits for its cleanup, then starts
  the replacement instruction. Previously completed conversation turns remain.
- `/stop` or Ctrl+C cancels work without starting another request. The session
  stays open. An empty `/interrupt` prints usage and leaves work running.
- When idle, `/steer TEXT` starts a new request.

Cancellation does not undo external actions already performed. In-flight remote
requests may still complete at their provider; interrupted-turn history is not
committed to the conversation. Shared findings already recorded remain available.

## Console output

Model replies render Markdown headings, lists, tables, emphasis, and highlighted
code blocks in the terminal. Piped output preserves the Markdown source.

Interactive sessions hide diagnostic console logs by default, while retaining
logs under `data/logs/`. Responses and actionable session errors remain visible.
In a terminal the conversation narrates each run, even with diagnostics
disabled. Every model step shows its reasoning (when the provider returns it),
what the model says before acting, and one block per tool call that updates in
place from running to its result:

```text
∴ Thought for 8s · The form posts to /api/login; check whether it rate limits…
I'll fetch the login page first.
● http_request GET shop.example.test/login  #1
  ⎿ 200 · 14.2 KB · 0.4s
● http_request POST shop.example.test/api/login  #2
  ⎿ ✗ HTTP 429 Too Many Requests · 0.2s
```

Call headers show what the call targets (method, host and path, a search query,
a CVE, a container command) without credentials, query strings or bodies. Result
lines summarize status codes, sizes, result counts and exit codes; failures show
their redacted reason. **Ctrl+O** expands everything in place: full reasoning and
every call's input and result. Press it again to collapse. The status bar shows
the real phase: `Thinking (model) · 42s · step 3 · 4 tools`, or the running tool.

`/export` writes the conversation (fully expanded) as Markdown and a JSONL trace
with one record per model step (reasoning, text, tool calls, usage, timing) and
per tool call, under `data/sessions/exports/`. Exports may contain sensitive tool
output; they stay on your machine.
The input prompt stays editable while activity updates; use `/stop` or Ctrl+C to
cancel active work. Ctrl+D closes the session when the draft is empty. Piped input uses plain text with
no animation. The playful phrases are waiting indicators, not claims about
specific actions or access to the model's internal reasoning.

Inspect activity without enabling debug logs:

- `Ctrl+O`: show or hide every call's input and result inline in the conversation.
- `Ctrl+G` then `→`: the **Calls** tab lists every retained call in full, newest last.
- `/peek 3`: open the Calls tab on call #3 (the number shown after each call header).
- `/peek off` or Escape: close the inspector.

Plain/piped sessions print snapshots instead of the full-screen views.

The inspector retains recent calls in memory (up to 100 completed calls plus
active calls). Each input/result preview is capped at 4,000 characters; oversized previews
retain their beginning and tail with an omitted-middle marker. Common
credential fields, bearer tokens, and URL credentials are redacted; arbitrary
free-form tool output may still contain sensitive material. Inspect locally
before sharing. Calls interrupted by stopping the request are marked accordingly.
The model-wait phase reports the model and request size, not private reasoning.

Enable console diagnostics for a session:

```bash
fantasma full --diagnostics
# Global verbose flag is also supported (before the subcommand):
fantasma --verbose full
```

Or enable them in a custom profile:

```toml
[interaction]
mode = "terminal"
diagnostics = true
```

## Example conversation

```text
/scope localhost
Explain your approach to reviewing the local application at http://localhost:3000.
Check its login flow and show me the evidence for anything you find.
Focus on authentication; don't investigate unrelated endpoints.
/stop
Summarize what we have established so far.
/status
/quit
```

The localhost example assumes you started an authorized local target separately.
The session does not provision one. Scope accepts comma-separated hostnames,
not URLs; include the URL and port in your request. Scope enforcement operates
on hosts, not per-port permissions, and retains the framework's existing
[network-boundary limitations](reference/runtime.md#execution-boundaries).
Recognized network-capable tools are blocked until scope is configured.

## Controls and lifecycle

| Input | Behavior |
| --- | --- |
| Plain text while idle | Starts a request using the pentester's tools when needed |
| Plain text while working | Queues a redirect for a subsequent model call; does not interrupt the current tool |
| `/scope HOST[,HOST]` | Changes scope while idle; `/scope` alone clears it |
| `/status` | Shows scope, estimated spend and finding count |
| `/steer TEXT` | Queues guidance while busy; starts a request if idle |
| `/interrupt TEXT` | Cancels current work, waits for cleanup, then starts the replacement |
| `/context [VIEW]`, Ctrl+G | Open the inspector (overview, calls, messages, reasoning, prompt, tools, memory, plan, goal) |
| `/peek [ID]` | Open the inspector's Calls tab, optionally on one call |
| `Ctrl+O` | Show or hide full reasoning and tool inputs/results inline |
| `/export` | Write the transcript and a step-by-step JSONL trace to `data/sessions/exports/` |
| `/save`, `/session` | Save immediately / show the session ID and resume command |
| `/continue` | Restart an interrupted request with saved context; waits if work is running |
| `/stop` | Cancels active work, clears queued redirects and returns to the session |
| `/quit` or `/exit` | Cancels work and closes the browser/session |
| `/help` | Prints commands |
| EOF | Closes the session and cancels active work |

The agent may answer directly without tools, and can finish its current request
without a Director's permission. Successful turns retain conversation and tool
results for follow-up questions; existing context compression may summarize older
material. A cancelled/failed turn is not committed to conversation history, but
shared-memory changes and completed external actions are not rolled back.

The terminal uses prompt-toolkit on macOS/Linux, with asyncio file-descriptor
input for plain/piped sessions. Token streaming and multi-pentester chat routing
are not implemented. Tools are
announced by name, an inspector shows their details, and replies render Markdown.
Local session snapshots support conversation resume.

Browser tools are available unless `--no-browser` is selected. Shared memory,
conversation and shared findings are saved in session snapshots; logs use
`data/logs/`. Custom mechanism instance state is not serialized.
There is no automatic SQLite finding persistence, graph integration, independent
validator, Director review or report generation in this path. Claim, submit,
turn and run-end mechanism hooks are supported; Director-review hooks have no
caller here. Findings therefore require review.

`--auto`, multiple workers/teams and checkpoint resume are rejected in
interactive mode; select an explicit batch profile for those features.
`--dry-run` permits session controls but rejects model requests. It is useful for
checking startup and exit without provider calls.

## Customize the default

Copy `fantasma/profiles/interactive.toml` and pass `--profile PATH`. Configure methodology,
mechanism instances, worker LLM, and per-request limits there. The terminal uses
`--targets` or `/scope` for scope; it does not invoke profile target discovery.
Lab workflow stages and swarm monitors do not apply. Do not change
`topology.agents_per_team` or `num_teams` from one for this engine.

Implementation: [interactive session](../fantasma/agents/interactive.py),
[tool loop](../fantasma/agents/tool_agent.py), [command dispatch](../fantasma/commands/full.py).

## Web companion

Run `fantasma full --web` to use an authenticated browser view alongside
the terminal. Both operate on the same session: requests, redirects, `/scope`,
`/status`, and `/stop` work from either surface. The browser displays responses,
tool-start messages, spend and findings count. Close the session with `/quit`
or EOF in the terminal; the browser does not keep it alive afterward.
The pentester view does not expose swarm-specific widgets or browser-watch.

## Full-screen console

On an interactive terminal, Fantasma opens a full-screen workspace with a
scrollable conversation and a separate tool/context inspector. The multiline
input sits directly beneath the latest message in the same conversation column,
growing with your draft (up to six visible lines). Short conversations leave unused
space below the input; long conversations scroll above it. Inspectors appear beside the conversation on wide terminals
and below it on narrow terminals. Replies render Markdown. The screen restores
when the session closes. After the screen is restored, the CLI prints the exact
`fantasma full --resume-session ID` command for the saved session. This also
appears after plain-text exits; plain piped input and `TERM=dumb` keep text output.

| Control | Action |
| --- | --- |
| Enter | Send; while busy, steer the current request |
| Alt+Enter or Ctrl+J | Insert a newline |
| Ctrl+X | Send the draft as an interrupt-and-replace request |
| Ctrl+C | Stop work, keeping the draft and session |
| Ctrl+D in composer with empty draft | Close the session |
| Up / Down in composer | Recall previous / next sent message |
| `/` or Tab on a slash command | Show command completions with descriptions |
| Ctrl+O (F2) | Show or hide details: full reasoning and tool inputs/results inline |
| Ctrl+G (F3) | Open or close the inspector |
| Left / Right, Tab / Shift+Tab in inspector | Switch inspector tab |
| Up / Down, PageUp / PageDown in inspector | Scroll the inspector |
| PageUp / PageDown, Shift+Up / Shift+Down | Scroll the conversation; the composer keeps focus |
| Ctrl+L or Ctrl+End | Jump back to the latest output |
| Escape | Close the inspector (or a completion menu) |
| Typing in the inspector | Returns to the composer with your keystrokes |

The footer shows only the keys that apply right now: idle, while the agent
works (Enter steers, Ctrl+X replaces, Ctrl+C stops), or while the inspector is
focused. On macOS, shortcuts avoid function keys and Option-as-Meta:
**Ctrl+O** details, **Ctrl+G** inspector, **Shift+Up/Down** (or Fn+Up/Down)
scrolls, **Ctrl+L** returns to the latest output, and **Ctrl+J** inserts a newline. These alternatives also work on Linux. Ctrl means Control (⌃),
not Command (⌘). Command shortcuts such as copy/paste remain managed by the
terminal application; Fantasma does not change your terminal's key mappings.
Option+Enter depends on the terminal sending an Escape-prefixed Enter; Ctrl+J
is the alternative when it does not. Ctrl+D scrolls the inspector while it is
focused and only exits from an empty composer.

Console text inherits your terminal’s foreground/background palette in both light
and dark themes. Headers and selections use reverse video; Markdown keeps
formatting without forcing a dark color palette.

The console leaves mouse events to your terminal: drag to select text and use
Command+C on macOS (or your terminal’s normal Copy shortcut). No Shift-drag
workaround is required. Use Tab and the scrolling shortcuts above to navigate
inside the app; mouse scrolling is handled by the terminal. The conversation view retains the latest
500 display entries; saved session history is managed separately. Opening or
closing a pane preserves your draft. Use `/help` for session commands.

## Reasoning continuity

Thinking retention is enabled by default for all provider adapters and profiles:

```toml
[llm]
source = "env"
retain_thinking = true
```

Set `retain_thinking = false` to disable optional reasoning replay and allow the
usual history compression and compact swarm briefings. This controls retention,
not whether a model generates reasoning. It applies to every role created from
the profile, including provider fallbacks.

When enabled, Fantasma retains the data the provider actually returns:

| Provider | Retained context |
| --- | --- |
| OpenAI-compatible, including Novita | Native `reasoning_content`, `reasoning`, `reasoning_details`, and original inline `<think>` content when present |
| Ollama | Native `thinking` with its assistant message |
| Claude and Vertex Claude | Thinking and redacted-thinking blocks, including signatures, in their original order |
| Gemini | Original model parts, including returned thought text and thought signatures |

The final assistant response is preserved as well as intermediate tool turns.
Interactive sessions save this data and restore it on resume. Swarm agents keep
turn history alongside their refreshed briefing. Native payloads are replayed
only through the originating provider adapter; switching providers does not
translate signed reasoning. Signatures required by tool protocols are separate
from optional retention and may still be replayed when it is disabled.

Reasoning-bearing history is kept intact instead of being summarized or
truncated, including during emergency compression. This can increase request
cost, latency, and session storage, and eventually exceed the provider's context
window. There is no unlimited-context guarantee: start a new session or disable
retention when needed. Existing discarded reasoning cannot be recovered.

Use `/context reasoning` for redacted, bounded previews of readable returned
reasoning. Opaque signatures are not displayed as thoughts. Provider-returned
reasoning is model-generated context, not verified evidence. Providers may
return summaries, opaque data, or no reasoning at all; Fantasma cannot recover
internal reasoning the provider does not expose.

## Web search

`web_search` queries SearXNG, Brave or Tavily — whichever is configured, in
`SEARCH_PROVIDERS` order — and falls back to headless-browser DuckDuckGo, which
is usually blocked. `security_advisories` looks up CVEs and package advisories
in NVD and GitHub. Setup, filters and page reading are covered in
[web search](search.md).

Example tool arguments:

```json
{"query": "JWT alg none bypass", "site": "portswigger.net", "read_pages": 2}
```

Search sends the query to a public service: do not include credentials or
private information. Results and page text are untrusted references, not proof
of a vulnerability. Search and advisory lookups do not require target scope;
following URLs with other tools still uses those tools' scope checks.

## Investigation objective

The built-in interactive, pentest (full and compact), and red-team methodologies
prioritize the highest-impact plausible vulnerability within the user's requested
work and authorized scope, in the shortest practical time with the fewest
necessary tool calls. Impact, likelihood, and expected useful evidence guide the
next action. Scanning, fuzzing and enumeration are optional techniques rather
than a mandatory sequence. Efficiency never replaces verification: findings need
reproducible evidence and demonstrated impact, and severity follows that evidence.

Budgets are ceilings, not spending targets. Pentesters may conclude when the
objective is met, useful leads are exhausted, or missing prerequisites block
progress. They report uncertainty rather than claiming exhaustive coverage or
that the most severe possible vulnerability has been found. Swarm turn context
includes the selected methodology on each rebuilt turn. Custom methodologies and
profile extra instructions remain user-controlled.

Interactive mode still answers ordinary questions without starting an
investigation. The objective governs investigations the user actually requests.
The same objective applies to full and compact pentester prompts. Custom profiles
can extend the methodology with their own instructions.

## Agent-requested scope

In interactive mode, the agent can call `request_scope` with `hosts` (an array
of hostnames or IPs) and a `reason`. The console displays the proposed additions
and waits for your decision:

- `/scope approve` adds the requested hosts to the existing scope and resumes the tool call.
- `/scope deny` leaves scope unchanged and returns the denial to the agent.
- `/stop` cancels the request and active work.

The agent cannot grant itself authorization. Requests do not test the proposed
hosts. Existing scope restrictions remain in effect until you approve. Ordinary
chat messages do not approve a request. Only one request can be pending; it uses
the standard five-minute tool timeout. Pending approvals are not restored when
resuming a session; the agent must request authorization again.

To replace the whole scope yourself, use `/scope HOST[,HOST]` while idle.

## Goal mode

Goal mode lets the agent work on its own toward an objective, run after run,
until it is done. A goal survives conversation turns and session resume.

```text
/scope app.example.test
/goal set --time 2h Assess the login flow and report evidence-backed access-control findings
/goal approve
```

1. **Plan.** `/goal set OBJECTIVE` asks the model, with no tools, for 2–6
   completion criteria that can be checked from recorded evidence, plus a short
   plan. Nothing runs yet. Review the proposal, then `/goal approve`, or
   `/goal revise WHAT TO CHANGE` ("drop criterion 3, also cover password reset")
   to have it re-planned. `--skip-plan` starts immediately with the objective as
   the only criterion.
2. **Work.** After approval the session starts one run (up to `max_iterations`
   model steps and `max_tool_calls` tools), then another, each continuing from
   the recorded progress and plan. The agent reports progress with
   `update_goal`, including which criteria it believes are met. A run that
   rambles — `goal_max_idle_turns` *consecutive* final answers with no tool
   call or goal update (a real step resets that counter) — ends early and is
   restarted with a fresh context, so one stuck run does not kill the goal.
3. **Finish.** It stops when the independent reviewer accepts completion, the
   agent marks the goal blocked (a missing prerequisite such as scope or
   credentials), a run fails, a limit is reached, `GOAL_MAX_STALLED_RUNS` runs
   in a row stall, or you pause it.

| Option | Default | Effect |
| --- | --- | --- |
| `--time 2h` | none | Stop after this much active run time (`90m`, `1h30m`, or minutes) |
| `--spend 5` | none | Stop after this many dollars of model spend on the goal |
| `--checkin 5` | `5` | Every N runs, post progress and continue after a minute unless you steer or pause; `0` never pauses |
| `--skip-plan` | off | Start without proposing criteria and a plan |
| `--no-limit` | | Clear `--time`/`--spend` given earlier on the same line |

Without limits a goal runs until it finishes, stalls or you stop it; the session
budget still applies (local Ollama models cost nothing). Time and spend limits are
checked before every model call, so a run stops mid-way when one is reached.

While it works, the status bar shows `◎ Goal run 4 · 1/3 verified (1 claimed) · 12m/2h`,
and each run starts with a `◎ Goal run N` line. `/goal`, or the inspector's Goal
tab (Ctrl+G), shows the criteria checklist (☑ verified by the reviewer,
◐ claimed by the agent, ☐ open), the plan, active time, spend, latest progress,
evidence and reviewer feedback. Type at any time to steer the next step; text sent
during a check-in also continues the goal immediately. Ctrl+C or `/goal pause`
pauses it, and `/goal resume` continues where it stopped.

Goals never authorize new hosts: use `/scope` or approve a `request_scope`
request separately.

The agent has three tools:

| Tool | Parameters | Behavior |
| --- | --- | --- |
| `create_goal` | `objective`, `criteria` (array of strings) | Create only when the user explicitly requests a goal or autonomous pursuit; refuses to replace an unfinished goal |
| `get_goal` | None | Return the objective, criteria, status, current progress, evidence, and latest 20 updates |
| `update_goal` | `status`, `progress`, optional `evidence`, optional `criteria_met` (indexes) | Record progress and claimed criteria, mark blocked, or submit completion evidence for independent review |

While a goal is active, a final prose response does not automatically end the
investigation. The runtime asks the agent to continue with an evidence-supported
action or explicitly resolve the goal. Completion is accepted only after a separate reviewer
checks every criterion against recorded observations. This is a model review of
evidence, not independent execution or a guarantee of correctness; findings still
require human review.

`/goal pause` and `/stop` cancel current work and pause an active goal.
`/goal resume` resumes a paused or blocked goal; `/continue` resumes an interrupted
request or unfinished goal. `/goal clear` stops work and removes the current goal.
`/interrupt` pauses the goal before starting the replacement request. Ordinary
questions never create a goal automatically.

The objective, criteria, progress and evidence are autosaved with the session.
An active goal becomes paused when the session is restored. Reopening a session
does **not** start model calls; explicitly resume when ready.

Each run stays within the per-run iteration and tool-call limits; in goal mode,
reaching them starts the next run instead of pausing. The runtime checks the
cumulative session budget before each model call; one call can exceed the
remaining estimated budget. Errors pause an unfinished goal, and so do repeated
unresolved final answers:

```toml
[interaction]
max_iterations = 20
max_tool_calls = 50
goal_max_idle_turns = 3
goal_max_reviews = 3
```

`goal_max_idle_turns` counts final answers while the goal remains active within
a run. It must be a positive integer. It does not replace the tool-loop guards
or grant unlimited retries. A blocked goal requires user input and explicit
resume; the model cannot resume it on its own.

### Independent goal review

`update_goal(status="complete", ...)` submits a completion claim. A separate
reviewer gets a fresh conversation containing the goal, criteria, proposed
evidence, and a bounded packet of recorded tool results, prior user input/tool
results, and submitted findings. Saved tool previews from interrupted work are
also included across resumes, bounded to the most recent 20 previews. Previews
may be truncated and are not fresh executions. Claims and findings are labeled as such.
The reviewer must return one result per criterion and cite recorded observation
IDs for every satisfied criterion. Missing, malformed, or contradictory verdicts
cannot complete the goal.

- **Approved:** all criteria are satisfied; the runtime marks the goal complete.
- **More work needed:** the goal remains active and reviewer feedback reaches the
  investigator through the tool result and its next goal briefing.
- **Review unavailable, error, or timeout:** the goal pauses without completing.
- **Review limit reached:** the goal pauses for user inspection.

`interaction.goal_max_reviews` defaults to 3 attempts per goal between explicit
resumes. Review calls count toward the session's model spend and have a 90-second
timeout. `/stop` cancels an in-flight review; a late verdict cannot override a
paused goal. The latest review and its exact bounded observation packet are
saved in the session; `/goal` and `/context goal` display the criterion results
and feedback without repeating that entire packet.

The reviewer uses a **separate provider instance** resolved through the `validator`
role. It may use the same underlying model as the investigator, or a profile
override:

```toml
[llm.overrides.validator]
provider = "openai"
model = "YOUR_REVIEW_MODEL"
```

Credentials and endpoint configuration still come from `.env`/environment.
The reviewer has no tools and does not independently re-test a vulnerability;
that remains the separate swarm finding validator's responsibility. Evidence
packets are bounded (recent results, at most 16,000 characters per observation),
with truncation labeled. If the supplied evidence cannot establish a criterion,
the reviewer must ask for more work rather than assume it is satisfied.
