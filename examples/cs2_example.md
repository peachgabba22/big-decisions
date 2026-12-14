# CS2 pilot results

The pilot compared an expert, Gemini 4 Neon using the fourth version of our forecasting instructions, with a suite of six OpenRouter Decisions models. The archive spans November 25 through December 12, 2026. The pilot used its own feature pipeline and fitting routines. The public CLI demonstrates the workflow on synthetic data.

## Two questions, two tests

**Can we reproduce past decisions?** We fit one copy to the historical decisions. Among 257 series, 254 had prices. The copy selected the same side on all 111 picks and skipped the same 143 series. Six of those skips were cases where the expert supplied no probability. Matching a decision does not require predicting the same probability.

**What happens on later days?** We tested a separate regularized copy on December 7–12. For each day we chose the feature set and regularization strength using earlier days only. In 78 cases, both systems chose the same side 35 times and both skipped 34 times. The copy made six additional picks, missed three and never chose the opposite side.

| Evaluation | Picks | Skips | Amount staked | Net profit | ROI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical, Neon | 111 | 143 | $333.42 | $131.58 | +39.46% |
| Historical, exact copy | 111 | 143 | $333.42 | $131.58 | +39.46% |
| Walk-forward, Neon | 38 | 40 | $106.32 | $33.68 | +31.67% |
| Walk-forward, regularized copy | 41 | 37 | $110.80 | $19.20 | +17.33% |

These are simulated results at archived prices. ROI divides net profit by total stakes including transaction fees, before model charges. Agreement counts both the chosen side and explicit skips. A correct imitation can still lose money. The small walk-forward sample gives no guarantee of future performance.

## What the comparison costs

| Inference scope | Neon | Six models together |
| --- | ---: | ---: |
| All 257 series | $8.11 | 49.17¢ |
| 254 series with prices | $8.02 | 48.58¢ |
| 78 walk-forward cases | $2.63 | 18.68¢ |

The rows overlap. Each total sums recorded inference charges for the same cases on both sides, including reused responses at their original cost. The 78-case row covers scoring those cases only. It excludes earlier training examples. The comparison assumes you already have the expert’s history. Collecting new labels, preparing features, fitting and hosting are separate costs.

## What you control

The main design decision is which information the models see and which questions they answer. Define each feature using only evidence available at decision time. Evaluate one feature change at a time against the same held-out days. Check picks, skips and costs separately. A cheaper combination may keep nearly all the decisions while changing the payoff materially.

The [aggregate data](cs2_example.json) contains the totals behind the tables. We keep the match cards, feature definitions, model inputs and fitted coefficients private. Use the [synthetic walkthrough](../GUIDE.md) to try your own feature choices.
