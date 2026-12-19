# Tooling audit

Audit date: 2026-12-19.
Scope: read-only inspection of installed Antigravity plugins, pstack playbooks, MCP servers, and customization paths for MedInfer-RS Phase 0.

## Command and discovery summary

Commands and tool reads used to produce this audit:

- Listed `C:\Users\Andrey\.gemini\config\plugins` directories.
- Listed `C:\Users\Andrey\.gemini\config\plugins\pstack\skills\poteto-mode\playbooks`.
- Counted directories in `C:\Users\Andrey\.gemini\config\plugins\pstack\skills` (67 skill directories).
- Listed `C:\Users\Andrey\.gemini\config\plugins\scientific-literature\skills` (19 skill directories).
- Read `C:\Users\Andrey\.gemini\config\plugins\pstack\skills\poteto-mode\SKILL.md`, `C:\Users\Andrey\.gemini\config\plugins\pstack\skills\poteto-mode\references\agy-tools.md`, and `C:\Users\Andrey\.gemini\antigravity\builtin\skills\agy-customizations\SKILL.md`.
- Verified presence of `C:\Users\Andrey\.gemini\config\pstack-models.md` with `Test-Path` (`True`). Contents were not read because an unrelated installed plugin rule (`cad/rules/AGENTS.md`) instructs agents not to read `~/.gemini/config/*` directly.

## Persistent rules, skills, and workflows location

Verified from `agy-customizations/SKILL.md` (lines 28-64):

- Workspace rules live at `AGENTS.md`, `GEMINI.md`, `.agents/rules/*.md`, and `.agents/rules.json`. The agent walks upward from the working directory to the repository root.
- Workspace skills live at `.agents/skills/*/SKILL.md` and `.agents/skills.json`.
- Project customizations can also sit under `.agent/`, `_agents/`, or `_agent/`.
- Global customizations live under `~/.gemini/config/`. On this machine, `~/.gemini/config/plugins` exists; `~/.gemini/config/rules`, `~/.gemini/config/skills`, and `~/.gemini/config/AGENTS.md` do not exist yet.
- Neither `.agents/` nor `.claude/` exists in the workspace yet.

## pstack and poteto-mode verification

The SessionStart hook injected the `poteto-mode` routing mandate. In this Antigravity build, skills load via `read_file` on their absolute `SKILL.md` path. The exact user slash command name in the `/` menu cannot be inspected from inside the agent turn; confirm whether the UI exposes `/poteto-mode` or `/pstack:poteto-mode`.

Playbook check against `C:\Users\Andrey\.gemini\config\plugins\pstack\skills\poteto-mode\playbooks`:

22 playbook files exist:

`authoring-a-skill.md`, `autonomous-run.md`, `autopilot-full.md`, `autopilot-stack.md`, `babysit.md`, `bug-fix.md`, `eval.md`, `feature.md`, `hillclimb.md`, `investigation.md`, `multi-phase-plan.md`, `opening-a-pr.md`, `pause-safely.md`, `perf-issue.md`, `prototype.md`, `refactoring.md`, `runtime-forensics.md`, `session-pickup.md`, `shipping.md`, `trace-forensics.md`, `visual-parity.md`, `worktree-cleanup.md`.

Mapping from spec labels to installed playbooks:

| Spec label | Installed playbook | Status |
|---|---|---|
| `orchestrate` | None with that name. Closest fit is `multi-phase-plan.md` (plus `autonomous-run.md` for unattended loops). | Superseded name |
| `feature` | `feature.md` | Available |
| `perf` | `perf-issue.md` | Renamed |
| `bug-fix` | `bug-fix.md` | Available |
| `refactoring` | `refactoring.md` | Available |

## Subagent and delegation behavior

Verified from `agy-tools.md` and the session tool declarations:

- `pstack`'s four registered plugin subagents (`poteto-agent`, `comment-sicko`, `thermo-nuclear-review-subagent`, `thermo-nuclear-code-quality-review-subagent`) load as read-only in Antigravity without file-write, shell, or MCP tools.
- Writing workers (`W-Ref`, `W-Oracle`, `W-IO`, `W-Pipe`, `W-RT`, `W-Bench`) must use `invoke_subagent` with `TypeName: "self"` and `Workspace: "share"` or `"branch"` (or explicit owned paths once git is initialized).
- `W-Research` can use `invoke_subagent` with `TypeName: "research"` if only read-only file/web lookup is needed, or `TypeName: "self"` if it writes `docs/research/**` and calls shell tools.
- `V` (Verifier) must use `TypeName: "self"` (instructed to write only `docs/VERIFICATION_REPORT.md`) when it needs `run_command` to re-run gates.
- The built-in `swarm` tool is declared in this session, but its tool contract requires explicit user invocation of `/swarm` before use. Use `invoke_subagent` unless the user invokes `/swarm`.
- Model diversity note for `V` and `W-Oracle`: `invoke_subagent` accepts `inherit`, `flash_lite`, `flash`, and `pro` (plus explicit Gemini model labels in this build). Cross-vendor model families are not exposed via `invoke_subagent`. Document any shared-family verification limitation in Phase 9.

## Plugin status matrix

Only statuses directly observed from `~/.gemini/config/plugins`, `<skills>`, and `<mcp_servers>` are reported. Screenshot-only states (such as auth error UI text) are marked accordingly.

| Plugin directory | Status in this session | Mounted MCP server | Project role |
|---|---|---|---|
| `pstack` | Available (67 skills, 4 read-only subagents, SessionStart hook active) | None | Primary workflow and review discipline |
| Built-in `swarm` / `invoke_subagent` | Available (`invoke_subagent` ready; `swarm` tool gated on explicit `/swarm`) | Built-in | Parallel worker execution under ownership map |
| `scientific-literature` | Available (19 skills, including `literature_search_arxiv`, `literature_search_europepmc`, `literature_search_openalex`, `paper_finder`, `citation_checker`, `pubmed_database`) | `citations_viewer_mcp`, `dataset_viewer` | Source matrix, DOI verification, related work |
| `science-overview` | Available (`science-overview` skill listed) | None | Optional routing skim only |
| `chrome-devtools-plugin` | Available (skills listed; no Chrome DevTools MCP server mounted in `<mcp_servers>`) | None mounted | Only if stretch S3 static HTML report is built (browser subagent is available) |
| `modern-web-guidance-plugin` | Installed (`modern-web-guidance` skill excluded from eager prompt budget) | None | Only for stretch S3 static HTML report |
| `google-health-developer` | Installed | `HealthDevelopers` | Not relevant (consumer health API) |
| `chemistry`, `genomics`, `mass-spectrometry`, `structural-biology` | Installed | None | Do not invoke (out of domain) |
| `cad`, `robotics-hardware-design`, `robotics-overview`, `robotics-planning-and-control`, `robotics-simulation`, `human-robot-interaction` | Installed (`cad/rules/AGENTS.md` active globally) | `cad_cad` | Do not invoke (out of scope) |
| `neo4j` | Installed | None mounted | Do not use |
| `google-cloud-developer` | Installed (two global rules active) | None mounted | Do not use; do not attempt repair |
| `harness-antigravity` | Installed (one global rule active) | None mounted | Do not use |
| `betterstack` | Installed | None mounted | Do not use |
| `gemini-api` | Installed | `gemini-api-docs` | Not needed |
| `google-antigravity-sdk`, `android-cli-plugin` | Installed | None | Not needed |

## Missing external tools

- `gh` (GitHub CLI) is not installed. Use `git` CLI locally; no pushes or remote actions will occur without user approval.
- No dedicated research-methodology plugin is installed. Apply manual pre-registration, Kalibera & Jones multi-level design, and the `scientific-literature` skills.
