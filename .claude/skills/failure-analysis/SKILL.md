---
name: failure-analysis
description: Read Resolve-7B's failed τ²-bench conversations from an evaluation run and classify why each one failed (wrong tool, wrong arguments, a policy violation, a missed confirmation, not asking for needed information, giving up, looping, a user-simulator error), with counts and example IDs, to decide what to fix next. Use this after every evaluation, whenever the owner asks why the agent fails, and before choosing the next training change.
---

# Failure analysis

## Steps
1. Load the failed trajectories from the newest results folder. Never load test-split trajectories into training code or prompts. This analysis is for understanding only.
2. Ask the `trajectory-analyst` subagent to label each failure with one primary category:
   - wrong tool
   - wrong arguments (for example a wrong item or payment ID)
   - policy violation (acted when the policy said no, or refused when it allowed)
   - missing confirmation before a write action
   - didn't ask for required information
   - gave up or transferred too early
   - looped or ran out of turns
   - invalid tool-call format
   - user-simulator error (the simulated customer behaved unrealistically, so the failure isn't the agent's fault)
3. Write `failures.md` in the results folder: counts and percentages per category, 2 to 3 example task IDs per category with a one-line summary each, and how the counts changed since the previous run.
4. Propose at most 3 concrete next steps tied to the biggest categories, for example a new taskforge template, a reward penalty, or more rejection-sampling data. Wait for the owner to choose before changing anything.
5. If user-simulator errors exceed the threshold in config, flag that results may be unreliable.
