# Milestone review receipt / 四联审阅回执

Copy this template to `docs/P0_review.md` for P0. Do not prefill PASS. Keep the summary short; use local artifact paths for detailed evidence. Do not include secrets or restricted logs in the tracked report.

## 1. Scope and diff / 范围与变更

- Milestone, base commit, final commit, branch and worktree identifier (relative or sanitized).
- Agent roles and file ownership; list commits and changed interfaces.
- Scope deviations, upstream patches, licence and reason. List uncommitted files if any.

## 2. Design and invariants / 设计与不变量

- Actual execution path from caller to compiled Program to physical NPU.
- Dependency direction, data ownership and contract changes. Explain why each new module has a current consumer.
- State lifecycle, synchronization and error behavior. Distinguish compile-time Task Scope from Runtime Task DAG.
- Independent review findings, severity and resolution. State remaining defects.

## 3. Reproduction and evidence / 复现与证据

| Case ID | Class (required/probe) | Target | Revision | Command / raw evidence | Outcome | Numeric result / reason |
|---|---|---|---|---|---|---|
| | | | | | NOT_RUN | |

Record software versions, device, input shape, precision, seed, tolerance, error, exit status and repeat counts. Record actual compiled path. For timings, separate compile, initialization, transfer and steady state. Reference artifact paths relative to the repository or an approved local evidence root. For restricted evidence, record its approved local locator without content.

## 4. Conclusion and human decision / 结论与人工决策

- Foundation status: READY_FOR_REVIEW, PARTIAL or BLOCKED.
- Research probe status for DT, GDN, HBG and MK1 resident execution. List failures and exact blockers independently.
- Independent reviewer identity/role, reviewed revision and rerun results; if unavailable, state why.
- Recommended next scope, tradeoffs and questions for the owner. No automatic transition.
- Human acceptance: PENDING (agent leaves unchanged). Human records ACCEPTED or requests rework, with the accepted scope and commit.
