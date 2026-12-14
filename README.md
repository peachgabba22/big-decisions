<h1 align="center">Big Decisions</h1>

<p align="center"><strong>Imitate an expert at a fraction of the cost with a team of Decisions models.</strong></p>

<img src="assets/pilot.png" alt="One large processor and six small processors produce the same signal, with a stack of coins on one side and a single coin on the other." width="100%">

Give Big Decisions a history of expert choices. It learns how to combine answers from smaller models to pick the same option or skip. You choose the features, then fit and adjust their weights offline.

## CS2 pilot

For 257 best-of-three matches, **Gemini 4 Neon cost $8.11** in inference. **Six OpenRouter Decisions models cost 49.17¢** together, a 93.9% saving.

For six days, we fit a copy using only data from previous days and tested it on that day’s matches.

| Walk-forward test | Inference cost | Agreement with Neon | Simulated ROI |
| --- | ---: | ---: | ---: |
| Neon | $2.63 | Reference | +31.67% |
| Six Decisions models | 18.68¢ | **88.5%** (69 of 78) | +17.33% |

The regularized copy matched 35 picks and 34 skips. It made six extra picks and skipped three of Neon’s. Those nine differences cut ROI by 14.34 percentage points.

In a separate historical fit, an exact copy matched **254 of 254** decisions with available prices. Both returned **+39.46%** on that same history. This measures how closely the copy fits past decisions.

[CS2 pilot results](examples/cs2_example.md) · [Feature management and CLI guide](GUIDE.md) · [Agent instructions](SKILL.md)

## Try now

From the checkout with Python 3.11+, run a synthetic example offline. No API key required.

```sh
python -m pip install .
python -m big_decisions demo runs/demo
```

Open `runs/demo/exact.report.json` to compare historical matches with held-out decisions. The saved profiles and predictions are in the same directory.
