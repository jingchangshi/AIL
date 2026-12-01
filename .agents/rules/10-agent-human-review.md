---
trigger: always_on
---
# Agent work and human review

- The coordinator records the goal, acceptance criteria, layer, allowed paths and shared interface contract before splitting work. Agree on shared signatures before workers start; one writer per file. Workers can read all authorized source needed for their tasks.
- Use separate linked Git worktrees or equivalent isolated team branches. Preserve user changes. Give each worker the same base commit and a unique branch. Only the coordinator integrates changes into the milestone branch. Do not merge main, push, force-push, reset user work or delete worktrees with unreviewed changes.
- If a task requires both structural refactoring and semantic changes, separate them. Use `refactor:`, `feat:`, `fix:`, `test:` and `docs:` commits that reviewers can inspect independently. Do not create a refactoring commit without a real change.
- Resolve ordinary bugs within scope without asking the human. Escalate public contract changes, test tolerance changes, dependency substitutions, authorization, new spending, security or scope changes. Do not change rules or tests merely to pass.
- An independent reviewer inspects the integrated diff against the base commit and reruns required tests at the final revision. A worker cannot approve its own work. Reviewer evidence is not human acceptance. If independent review is unavailable, record the gap.
- Use the four-block receipt in `docs/review_receipt_template.md`. Bind evidence to actual commit, environment and commands. Subtasks use PASS, FAIL, NOT_RUN or BLOCKED. Distinguish mandatory foundation tests from research probes as defined in the active task.
- Stop at READY_FOR_REVIEW, PARTIAL or BLOCKED. Only the human can mark ACCEPTED, accept a reduced scope, merge main or authorize the next milestone. Do not build a governance service, gate daemon or approval framework for these rules.
