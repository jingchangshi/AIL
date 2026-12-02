# AIL repository guide (v0.4)

AIL owns request scheduling, logical model state, model integration, PyPTO programs/backend, tests, and experiments (`ail/` has zero AgentGates dependency). PyPTO and Simpler own computation compilation and device execution. External AgentGates (`ail-npu` / `run-pool`) owns machine environment setup, dependency builds, device leases, health monitoring, and engineering gates. Ascend950 PR is primary (currently Card 2 only); DT is an optional, non-blocking validation extension. TLA is a future backend, not a P0 dependency. Modal is a research lab.

Read `.agents/rules/*.md` before editing. The rules apply to all agents and worktrees, even if the client does not load modular rules automatically. The current task document limits implementation scope; the architecture describes the eventual system, not a list of files to create.

| Task | Read in `docs/architecture.md` |
|---|---|
| Architecture and dependencies | Sections 1–3.4 |
| Model and cache | Sections 4–5 |
| PyPTO / Megakernel | Sections 6–6.1 |
| TLA boundary | Section 6.2 |
| Collaboration | Section 7 |
| Milestones, benchmarks, resources | Sections 8–10 |
| Human review and source notes | Sections 11–12 |

Read only the sections needed for routine tasks; inspect changed code and callers. The coordinator reads the complete design for cross-module changes. P0 scope: `P0_TEAMWORK.md`. Review format: `docs/review_receipt_template.md`.

Use linked Git worktrees for isolated tasks, explicit ownership and human acceptance. Do not merge to main, push, or advance milestones without approval. Do not implement future features or duplicate infrastructure to enforce these rules.

Human-facing communication follows .agents/rules/40-communication.md.

