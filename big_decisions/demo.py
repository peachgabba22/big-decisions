"""An offline library sorting example. All probabilities and rewards are invented."""

import random
from pathlib import Path

from .collect import assemble, validate
from .schema import Cases, Expert, Plan, Rewards, Settings, digest, write
from .workflow import apply, train


def simulate(plan, cases):
    def mock(payload, case, repeat):
        answers = {}
        for key, spec in payload["questions"].items():
            rng = random.Random(digest([case.state, payload["model"], key]))
            if spec["type"] == "noul":
                answers[key] = {"type": "noul", "noul": rng.random()}
            else:
                evidence = {
                    desc: rng.expovariate(1) for desc in sorted(case.options.values())
                }
                p = {
                    k: evidence[v] / sum(evidence.values())
                    for k, v in spec["criteria"].items()
                }
                answers[key] = {
                    "type": "choice",
                    "choice": max(p, key=p.get),
                    "probabilities": p,
                }
        return validate(payload, {"model": payload["model"], "answers": answers})

    return assemble(plan, cases, "synthetic", mock)


def demo(directory):
    out = Path(directory)
    plan = Plan(
        version=1,
        revision="toy",
        models={"a": "mock/one", "b": "mock/two"},
        repeats=2,
        questions=[
            {
                "type": "choice",
                "key": "fit",
                "instructions": "Which shelf best fits the book?",
            },
            {
                "type": "choice",
                "key": "appeal",
                "instructions": "Where will readers look first?",
            },
            {
                "type": "noul",
                "key": "clear",
                "instructions": "Is the synopsis specific?",
            },
        ],
    )

    def cases(start, end):
        return Cases(
            version=1,
            cases=[
                {
                    "id": f"book-{i}",
                    "group": f"batch-{i // 8}",
                    "time": i,
                    "state": f"A fictional story of a lighthouse on island {i}.",
                    "options": {"t": "Travel", "n": "Nature", "f": "Fantasy"},
                }
                for i in range(start, end)
            ],
        )

    history = cases(0, 120)
    future = cases(120, 125)
    matrix = simulate(plan, history)
    new = simulate(plan, future)
    actions, rewards = {}, {}
    for row in matrix.rows:
        f = row.factors
        scores = [
            a + 0.55 * b - 0.32 * c + 0.5 * a * d - 0.82
            for a, b, c, d in zip(f["a.fit"], f["b.appeal"], f["b.fit"], f["a.clear"])
        ]
        actions[row.id] = (
            row.options[scores.index(max(scores))] if max(scores) > 0 else None
        )
        rewards[row.id] = {
            "available_at": row.time,
            "values": {
                k: (2 if p > 0.43 else -3) for k, p in zip(row.options, f["a.fit"])
            },
        }
    expert = Expert(version=1, actions=actions)
    payoffs = Rewards(version=1, rewards=rewards)
    for name, data in [
        ("plan", plan),
        ("cases", history),
        ("future", future),
        ("matrix", matrix),
        ("new", new),
        ("expert", expert),
        ("rewards", payoffs),
    ]:
        write(out / f"{name}.json", data)
    summary = {}
    for mode in ["exact", "compact", "filter"]:
        settings = Settings(
            version=1, interactions=["a.fit*a.clear"] if mode == "exact" else "none"
        )
        profile, report = train(
            matrix, expert, settings, mode, payoffs if mode == "filter" else None
        )
        write(out / f"{mode}.settings.json", settings)
        write(out / f"{mode}.profile.json", profile)
        write(out / f"{mode}.report.json", report)
        write(out / f"{mode}.predictions.json", apply(new, profile))
        summary[mode] = {
            key: report[key] for key in ["full_history", "holdout", "warnings"]
        }
    return summary
