# Feature management and CLI guide

[Big Decisions](README.md) learns from an existing expert’s choices. To copy the expert, fit to decisions, including mistakes and skips. To test whether a filter improves results, define payoffs for every alternative. Keep these two objectives separate.

## Choose the features

Each model answers the same set of questions. Each model–question pair becomes a feature. In the synthetic library example, a book might belong on one shelf while readers expect to find it on another. Separate questions for subject and reader expectations let you measure how much the librarian relies on each signal.

1. Define the available evidence and candidate options in [cases](examples/cases.json). Keep the expert's action and eventual outcome separate.
2. Give every model an alias and every question a stable key in the [plan](examples/plan.json). A new question changes the matrix. Save a new revision when you change what you collect.
3. Fit a baseline, then use [settings](examples/settings.json) to switch off a model or question, add an interaction, or change regularization. For example, disabling `b.clear` removes model B's clarity signal while keeping model A's. Refit on the saved matrix without new inference charges.
4. Compare variants on the same development split. Inspect which picks became skips and which options changed. For a final estimate, reserve fresh cases that you never used for feature selection.
5. Save the profile and its plan together. Removing a model from an offline fit leaves collection costs unchanged. To reduce future spend, revise the collection plan and fit a compatible profile.

## Try it offline

From the checkout with Python 3.11+ in a virtual environment, run

```sh
python -m pip install .
python -m big_decisions demo runs/demo
```

The demo writes a fictional library exercise to the specified directory, replacing its generated filenames. It uses simulated model responses, needs no key and makes no network requests. The installed `big-decisions` command is equivalent to `python -m big_decisions`.

| Synthetic example | Refit on all 120 books | Last 30 books, weights frozen after 90 |
| --- | ---: | ---: |
| Exact copy, matching actions | 120/120 | 29/30 |
| Compact copy, matching actions | 111/120 | 29/30 |
| Expert payoff | 105 | 26 |
| Independent policy payoff | 206 | 50 |
| Confirmed expert payoff | 118 | 32 |

The confirmation policy kept 16 of 18 expert actions on the last 30 books. Here the independent policy scored higher than the combination. The toy payoffs are deliberately simple. These numbers say nothing about live model quality.

### Refit, adjust, predict

Run these from the same checkout after the demo. All inputs and outputs are versioned JSON. The CLI emits a summary on stdout and exits nonzero on failure.

```sh
big-decisions fit exact runs/demo/matrix.json runs/demo/expert.json --settings runs/demo/exact.settings.json --profile runs/copy.json --report runs/copy-report.json
big-decisions fit compact runs/demo/matrix.json runs/demo/expert.json --settings examples/settings.json --profile runs/small.json --report runs/small-report.json
big-decisions tune runs/small.json examples/overrides.json --out runs/edited.json
big-decisions apply runs/edited.json runs/demo/new.json --out runs/picks.json
big-decisions fit filter runs/demo/matrix.json runs/demo/expert.json --rewards runs/demo/rewards.json --settings examples/settings.json --profile runs/gate.json --report runs/gate-report.json
big-decisions apply runs/gate.json runs/demo/matrix.json --expert runs/demo/expert.json --out runs/replay.json
big-decisions apply runs/gate.json runs/demo/new.json --out runs/standalone.json
```

On a **new** matrix, supply a matching new expert file with `--expert` to confirm or reject proposals. Without it the filter emits only independent actions. A copy needs no expert at inference. Each prediction includes an option ID or JSON `null` for skip, and raw utility scores. These scores are not probabilities.

## Bring your own history

1. Start with [cases](examples/cases.json). Each case needs a unique string ID, integer decision time, group ID, plain text state and two or more distinct option descriptions keyed by local IDs. Use the same clock for all times. Use a group such as customer or document family to test generalization across related examples.
2. Import expert decisions separately. Include **every** case. A missing key is an error. Explicit `null` means the expert skipped. For the example cases this could be

```json
{"version":1,"actions":{"b1":"n","b2":null}}
```

3. Only for filtering, define a payoff for **each** option on **every** case, even when the expert skipped. Subtract costs first. Skip earns zero. Record when the payoffs became known.

```json
{"version":1,"rewards":{
  "b1":{"available_at":1,"values":{"n":2,"f":-3,"t":-1}},
  "b2":{"available_at":3,"values":{"n":-2,"t":1}}
}}
```

If only the chosen option’s outcome is observed, standalone performance is generally unknown. Use copy mode. Never fill missing alternatives with invented losses or zeros.

4. Select Decisions model slugs, short local aliases, and questions in a [plan](examples/plan.json). Verify availability, price, input limits and provider data policies first. This preview counts calls assuming an empty cache and never contacts a provider.

```sh
big-decisions collect examples/plan.json examples/cases.json
```

5. After explicit spending approval, provide `OPENROUTER_API_KEY` via the environment and use the live command below with your approved limits. The numbers illustrate the syntax only. For prediction, collect new cases with the same plan and use a separate matrix output.

```sh
big-decisions collect examples/plan.json examples/cases.json --live --cache runs/cache.sqlite --budget 0.08 --reserve 0.01 --max-calls 8 --out runs/matrix.json
```

6. Replace the demo paths in the offline commands. Keep the original matrix and plan. The plan and source must match the profile, so a synthetic profile cannot accidentally run on live data.

### Collection contract

The only inference route is OpenRouter [Decisions](https://openrouter.ai/docs/guides/features/decisions), `POST /api/alpha/decisions`. See the [schema](https://openrouter.ai/docs/guides/features/decisions-schema). Each case × model × repeat sends one request containing all named questions. This toolkit uses two question types.

* `choice` requires a full distribution over the anonymous options and a consistent winning key. Some providers omit distributions. Those answers fail validation.
* `noul` supplies a shared probability such as clarity. It can affect skipping directly or change an option’s score through an interaction.

The collector orders options by a seeded hash, rotates each repeat, sends temporary keys, maps probabilities back to local option IDs and averages repeats. After as many rotations as options the order cycles. Any refusal, unexpected model, missing answer or malformed distribution stops assembly. A partial run never produces a new matrix. Use fresh output names and check the exit status before consuming files.

**Privacy and leakage.** Only model, state and questions with option descriptions leave the machine. IDs, groups, timestamps, expert and payoff files stay local. Masking option keys does not redact prose. Remove names, sensitive content, target hints and post-decision facts from all text before collecting. Use as-of snapshots and models without web retrieval for historical evaluation. A model may already know public outcomes. Strict schemas cannot detect semantic leakage or model memorization.

**Cost and resume.** `--max-calls` bounds new attempts per invocation. `--budget` is cumulative in credits for one SQLite cache. Before a call the collector reserves `--reserve`, then accounts for reported usage cost. Missing cost, interruption or transport failure leaves the reservation charged. A higher reported cost stops collection after that call. **The local budget can overshoot by one call.** Set a conservative reservation and enforce a separate provider-side key limit. Use one process per cache. A fresh cache starts a fresh ledger.

Rerun the command with the same cache to reuse successful answers. Use `--max-calls 0` to require cache hits. After reviewing failed or pending charges, `--retry-failed` explicitly permits a new billable attempt. The old debit stays. Cache keys cover endpoint, revision, case ID, repeat and request content. Bump `revision` when refreshing a model. Reproducibility comes from saving the matrix, since live providers may change.

## How to read a fit

The [settings](examples/settings.json) select time or group splitting, a holdout fraction, feature selection, regularization and filter constraints. All fields except `version` have defaults in [schema.py](big_decisions/schema.py).

* Each option shares a linear score with a bias and signed weights on `alias.question` factors. `interactions` accepts `"none"`, `"all"` (all degree-two products including squares), or explicit products. Quadratic expansion can be expensive. Use `disable_models` and `disable_factors` to exclude evidence offline. Also remove unwanted models or questions from the collection plan **before** gathering if you want to avoid their cost.
* **Exact** minimizes the L1 norm subject to unit margins over every alternative, including skip at zero. If infeasible, a soft-margin fit minimizes penalized violations. Check actual `matches` and `mismatches`. Exact reproduction is conditional on separability in the chosen features. Soft margin does not guarantee the largest possible count. No ID, time or group enters the score.
* **Compact** uses conditional softmax with an L2 penalty. Increase `l2` for more shrinkage. Both copies skip on a tied best score or when no score exceeds zero.
* **Filter** uses ridge regression on all option payoffs, then sweeps thresholds over unique best scores. Standalone picks a unique winner at or above the threshold. Combined keeps only exact agreement with a non-skipping expert. Maximize combined `total` or `mean` payoff per retained action. Break equal objectives by retention, standalone total and then threshold. Require at least one confirmation, `min_coverage` of expert actions, `min_standalone_coverage` of all cases and `min_standalone_mean` per standalone action. Infeasible training or full refit fails explicitly. Held-out violations are reported.
* **Tune** replaces absolute weights, including `bias` and interaction coefficients, or the filter `threshold`. Setting a main weight to zero leaves its interactions active. Refit with a disabled factor to drop all its effects and remove any explicit products using it. A manually changed profile has no validated performance. Match the profile hash in the report before quoting metrics.

Time validation holds out the last fraction of distinct times, keeping ties together. Training excludes payoffs known at or after the first holdout time. Group validation withholds entire groups using a seeded hash and does not enforce chronology. The split fraction rounds up with at least one training unit left. Choose a split before examining results. Keep a fresh final sample if you use holdout results to select features or limits.

Reports separate `training` and `holdout` under one frozen profile from `full_history` under the final deployment profile. For total payoff, `train_minus_holdout` compares payoff per case across different sample sizes. Otherwise it compares accuracy or mean payoff. A positive gap warns about possible overfitting. Inspect the three policy results, retention and warnings even after a perfect replay. The full refit uses all cases, including held-out ones.

Keep private data and generated files outside version control. The [MIT license](LICENSE) applies.
