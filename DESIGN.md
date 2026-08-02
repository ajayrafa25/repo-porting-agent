# Design: lightning-mmengine Porting Agent

> **Status:** design only — not built yet.
> **Goal:** an agent that ports arbitrary open-source GitHub deep-learning projects to the
> `lightning-mmengine` pattern (PyTorch Lightning as orchestrator + MMEngine as config/registry layer).
> **Framework:** LangGraph.

---

## 1. What the agent does

"Port repo X to lightning-mmengine" is a fixed pipeline of phases. The structure of the
pipeline drives every other design decision.

| Phase | What it does | Output |
|---|---|---|
| **Ingest** | Clone repo, confirm it *is* a DL training project, locate entry point, model def, dataset, optimizer, training loop, config/args | raw repo + "is this portable?" verdict |
| **Analyze (Map)** | Identify components that fit the registry slots: model → `MODELS`, dataset → `DATASETS`, collate → `FUNCTIONS`; extract hyperparams, optimizer, scheduler, per-step logic | a **PortPlan** (structured spec) |
| **Generate (Transform)** | Wrap model as `LightningModule`, add `@register_module()` decorators, write the MMEngine config, write `train.py` from the scaffold | new project tree |
| **Verify** | `fast_dev_run` smoke test, then one-step numerical parity vs. the source | pass/fail + diffs |
| **Report** | Branch/PR with summary, mapping table, and explicit caveats | reviewable artifact |

### Key insight: decouple analysis from generation with an IR

The Analyze phase emits a **PortPlan** (JSON intermediate representation). The Generate
phase consumes *only* the PortPlan, never the raw repo. Benefits:

- **Inspectable** — a human can approve the plan before any code is written.
- **Testable** — you can unit-test "PortPlan → scaffold" in isolation.
- **Anti-hallucination** — the analyzer must cite source `file:line` for every claim.

Example PortPlan:

```json
{
  "model":     {"class": "ResNet", "source": "models/resnet.py:40", "init_args": {...}},
  "dataset":   {"class": "ImageNetDataset", "source": "data/loader.py:12", "batch_shape": "tuple"},
  "optimizer": {"type": "SGD", "lr": 0.1, "source": "train.py:88"},
  "loss":      "...",
  "step_logic": "...",
  "unmappable": ["custom EMA hook at train.py:140"]
}
```

---

## 2. Why LangGraph

Porting is a fixed pipeline with a **bounded verify→repair loop** and **two human gates**.
That is exactly what a state machine expresses well.

| | Claude Agent SDK | LangGraph |
|---|---|---|
| Control flow (phases, cycles, branching) | implicit, prompt-driven | **explicit graph — the core feature** |
| Resumability / checkpointing | partial | **built-in (checkpointer)** |
| Human-in-the-loop gates | manual | **first-class (`interrupt`)** |
| Coding tools (file/bash/grep) | **built-in** | you build them |
| Skill loading (progressive disclosure) | **native** | you build it |
| Sandbox / permission model | **built-in** | **you build it (the real cost)** |

**Trade-off in one line:** the Agent SDK ships the *harness* for free but a fixed control
flow; LangGraph ships the *orchestration* for free but makes you build tools, sandbox, and
skill-loading yourself. We chose LangGraph for explicit control over the pipeline + repair loop.

**When the other choice would win:** if the harness/sandbox cost dominated and we didn't need
explicit cyclic control flow, the Agent SDK would be the faster path.

---

## 3. Architecture

### State (the shared "clipboard" every node reads/writes)

- `repo_url`, `repo_path`
- `portability` — `{portable: bool, reasons: [...]}`
- `port_plan` — the IR (model / dataset / collate / optimizer / scheduler / step-logic, each
  with a `file:line` citation, plus `unmappable[]`)
- `generated_files`
- `verify_result` — `{smoke: bool, parity: float, errors: [...]}`
- `repair_attempts` — bounded-loop guard
- `report`

### Graph topology

```
START → ingest ─┬─(portable)──→ analyze → validate_plan ─┬─(ok)────→ generate → verify ─┬─(pass)────→ report_ok → END
                │                                         │                              │
                └─(reject)─────────────────────→ report_reject ←─(give_up)──────────────┤
                                                  ↑       └─(retry)→ analyze              │
                                                  │                                       │
                                                  └──────────── repair ←─(repair)─────────┘
                                                                  └→ generate (cycle)
```

### Nodes

| Node | Type | Role |
|---|---|---|
| `ingest` | deterministic + classifier | clone, confirm DL training project, locate entry/model/dataset/optimizer |
| `analyze` | **ReAct agent (read-only)** | explore repo, emit PortPlan with `file:line` citations |
| `validate_plan` | deterministic | check cited symbols actually exist (anti-hallucination); bad → re-analyze |
| `generate` | **ReAct agent + skill loaded** | copy/adapt `assets/scaffold/`, wrap LightningModule, register components, write config + train.py |
| `verify` | sandboxed | `fast_dev_run` smoke test + one-step parity vs. source |
| `repair` | deterministic | feed errors + matching `gotchas.md` entry back, bump counter |
| `report_ok` / `report_reject` | terminal | PR with mapping table + caveats, or refusal with reasons |

### Routers (plain Python — no LLM, unit-testable)

- `triage_router`: portable → analyze; else → report_reject. **Refusal is a real edge.**
- `plan_valid_router`: uncited/invalid symbols loop back to analyze.
- `verify_router`: `pass` / `repair` (if `attempts < 3`) / `give_up`.

### ReAct agents inside nodes

`analyze` and `generate` are not plain functions — each runs a full tool-calling ReAct agent
(think → act → observe loop), because their steps can't be scripted in advance (which files
hold the model? what names to adapt?). Everything else is deterministic Python.

> **Design principle:** give autonomy only where the task requires it; keep deterministic
> Python everywhere else. The deterministic nodes (`validate_plan`, `verify`) are the leash
> on the agentic ones.

---

## 4. Guardrails (mapped to the graph)

- **Scoping** — `ingest` / `triage_router` refuse: already-OpenMMLab repo, not a training
  project, or an unportable loop (GAN / RL / multi-optimizer / manual optimization / custom
  backward). `unmappable[]` is a first-class output, not an error.
- **Anti-hallucination** — `validate_plan` enforces real `file:line` citations.
- **Correctness** — `verify` never reports success without running: `fast_dev_run` smoke test
  + one-step numerical parity. **`references/gotchas.md` becomes the verifier's checklist:**
  dict-vs-tuple batch consistency across all steps, no config mutation via `.pop("type")`,
  `import components` present, no `val/acc` monitor without a val loader, `default_scope="mmengine"`,
  no leftover `optim_wrapper`, no hardcoded `/content/` paths.
- **Bounded loop** — `repair_attempts < 3` + LangGraph `recursion_limit`.
- **Safety** — sandbox all cloned-repo execution; human gates (`interrupt_before`) before
  running untrusted code and before opening a PR.
- **Reversibility** — work in a branch/worktree, output a PR, never destructive.

---

## 5. Harness (what we build on top of LangGraph)

The model is the engine; the harness is the rest of the car. Six layers:

1. **Tools (the hands)** — `read_file`, `grep`, `list_dir` (analyze, read-only); file-write +
   `run_bash` (generate); `run_smoke_test`, `run_parity_check` (verify). Prefer *structured*
   tools that return `{smoke: true, parity: 0.0004}` over free-form bash parsing.
2. **Sandbox (the brakes)** — the most important layer, because we execute arbitrary cloned
   repos. Container/VM, no host FS access, controlled network egress (block all except a
   pinned package index). This is the harness piece the Agent SDK gives free and LangGraph
   does not.
3. **Skill loading (the manual)** — inject `SKILL.md` + `assets/scaffold/` into the `generate`
   node; load `references/gotchas.md` only when `repair` needs it; load nothing into `analyze`.
   Progressive disclosure: hand each worker only the pages it needs.
4. **Context management (clear windshield)** — read-only explorer returns summaries not whole
   files; state carries the compact PortPlan not raw source; drop stale node outputs.
5. **Orchestration (transmission)** — provided by LangGraph: checkpointer (resume after
   crash), `interrupt` (human gates), the engine that walks nodes and carries state.
6. **Observability (dashboard)** — persist each node's inputs/outputs (PortPlan, diffs, test
   results). Every checkpoint is persisted, so a failed port is fully replayable.

---

## 6. Evaluation

Build a benchmark of ~15–20 small OSS training repos with hand-verified ports. Metrics:

- **Smoke-pass rate** — does `fast_dev_run` succeed.
- **Parity rate** — does loss match within tolerance.
- **Human edit distance** — how much a human had to fix the output (the real product metric).
- **Correct-refusal rate** — did it correctly bail on the unportable repos (GAN/RL/etc.).

---

## 7. Honest limits

- **Good at:** standard single-optimizer supervised projects — classification, segmentation,
  detection, plain regression. Exactly the scaffold's shape.
- **Refuses / bad at:** GANs, multi-optimizer setups, RL, manual optimization / custom
  backward, deep framework lock-in, repos where the training loop *is* the research
  contribution.

**Recognizing the boundary is the feature, not a gap.**

---

## 8. One-line pitch

> A LangGraph state machine with five phase-nodes and a bounded verify→repair cycle; ReAct
> agents do the analysis and codegen inside nodes; an inspectable PortPlan IR decouples the two
> and carries source citations; the skill's own gotchas list is the verifier's checklist; and
> the headline guardrail is a real refusal edge for repos that shouldn't be ported.
