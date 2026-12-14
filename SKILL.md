---
name: big-decisions
description: Copy expert choices or fit a constrained confirmation policy from a saved OpenRouter Decisions matrix. Use for offline evaluation, weight tuning and prediction.
---

# Big Decisions

Use the CLI from this checkout. Read the [feature guide, input contracts and commands](GUIDE.md). Install with `python -m pip install -e .` in an isolated environment. Run `python -m big_decisions demo runs/demo` to see complete synthetic inputs and outputs.

1. Establish the task, action set, skip meaning, time of decision and split unit. Keep cases, expert actions and optional payoffs in separate version 1 files. Require unique IDs and an explicit action or null for each case.
2. Prefer a saved matrix. Otherwise preview `big-decisions collect PLAN CASES`. Review redaction, historical availability and model suitability. Never run live collection or retry a failed call without spending authorization and approved limits. Only use OpenRouter Decisions. Keep the same cache to resume.
3. For fidelity run `big-decisions fit exact MATRIX EXPERT --settings SETTINGS --profile PROFILE --report REPORT`. Also run compact with separate outputs. Do not use outcomes to select a copy. Inspect skipped cases, mismatches and holdout performance.
4. For optimization require complete counterfactual payoffs and predefined constraints. Use `fit filter` with `--rewards REWARDS`. Report all three policies, coverage, holdout gap and warnings. Explain infeasibility rather than silently relaxing constraints.
5. Freeze the selected profile. Run `big-decisions apply PROFILE NEW_MATRIX --out PICKS`. Add `--expert NEW_ACTIONS` only for filter confirmation. A null action is a skip. Stop on nonzero exit. Keep files under a private run directory and never commit data, cache, keys or run artifacts.
