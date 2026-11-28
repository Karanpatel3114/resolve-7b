---
name: next-task
description: Pick up the next unchecked task in docs/PLAN.md and take it all the way from plan to a verified, approved, pushed commit, sending GPU work to Kaggle when needed. Use this whenever the owner says "next task", "continue", "keep going", "what's next", starts a new work session, or names a task ID like M4.2, even if they don't mention the plan.
---

# Next task

Resolve-7B is built one task at a time. Each task in docs/PLAN.md becomes exactly one commit.

## Steps

1. **Find the task.** Read docs/PLAN.md. Take the first unchecked task, or the task ID the owner named. If it is the first task of a milestone, create the milestone branch from an up-to-date `main`.
2. **Explain it plainly.** In 2 or 3 sentences, say what this task does and why it matters, as if to a smart non-expert.
3. **Plan.** List the files you will change, the tests you will add, **where the work runs (Mac or Kaggle) and the estimated GPU hours**, any risks, and the commit message from PLAN.md. If the task touches splits, rewards, the user simulator, training configs, prompts or the test set, wait for the owner's OK.
4. **Implement the smallest complete change.** Write tests first where practical. Follow `.claude/rules/`.
5. **GPU work goes to the cloud.** Training, rollouts, vLLM serving, evaluation and GGUF conversion run through `kaggle-run` (default) or `colab-run` (fallback). Never run them on the Mac.
6. **Verify.** Run the `verify` skill and fix problems until everything passes.
7. **Audit experiments.** Before the first run of each training stage, before final runs and after every evaluation, run the `experiment-auditor` subagent. After evaluations, also run the `failure-analysis` skill.
8. **Update docs in the same commit.** Tick the task in docs/PLAN.md, and add a docs/decisions.md entry for any choice with alternatives.
9. **Commit** with `commit-step`, which asks for approval and pushes.
10. **Report** in plain language: what now works, how to see it, and the next task.

## Stop and ask when
- The task is ambiguous or conflicts with docs/SPEC.md or a rule.
- The change is growing past about 300 lines. Propose a split instead.
- A key or account is needed that isn't set up yet (Kaggle, Hugging Face, Weights & Biases).
- A Kaggle job would exceed about 4 GPU hours or a third of the remaining weekly quota (record every job in docs/gpu-ledger.md).
