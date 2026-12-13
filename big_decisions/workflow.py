"""Train once on a split, evaluate frozen weights, then refit for deployment."""

import math

import numpy as np

from . import __version__
from .model import design, fit_filter, replica, terms, winner
from .schema import Profile, check, digest


def align(matrix, expert, rewards=None):
    ids = {r.id for r in matrix.rows}
    check(
        ids == expert.actions.keys(),
        "expert must explicitly cover every case, including skips",
    )
    if rewards:
        check(ids == rewards.rewards.keys(), "rewards must cover every case")
    for row in matrix.rows:
        choice = expert.actions[row.id]
        check(choice is None or choice in row.options, "unknown expert option")
        if rewards:
            reward = rewards.rewards[row.id]
            check(
                set(row.options) == reward.values.keys(),
                "need payoffs for every option",
            )
            check(reward.available_at >= row.time, "payoff predates decision")


def split(rows, settings, rewards):
    if settings.split == "time":
        units = sorted({r.time for r in rows})
    else:
        units = sorted(
            {r.group for r in rows}, key=lambda g: digest([settings.seed, g])
        )
    check(len(units) >= 2, "need at least two distinct split units")
    count = min(len(units) - 1, math.ceil(settings.holdout * len(units)))
    withheld = set(units[-count:])
    train, test, purged = [], [], []
    for row in rows:
        if getattr(row, settings.split) in withheld:
            test.append(row)
        elif (
            rewards
            and settings.split == "time"
            and rewards.rewards[row.id].available_at >= min(withheld)
        ):
            purged.append(row.id)
        else:
            train.append(row)
    check(train, "no training cases with available payoffs before cutoff")
    return train, test, purged


def fit(matrix, rows, settings, mode, expert, rewards):
    names = terms(matrix.plan, settings)
    xs = [design(row, names) for row in rows]
    threshold = None
    evidence = [[r.model_dump(), expert.actions[r.id]] for r in rows]
    if mode == "filter":
        w, threshold = fit_filter(rows, xs, expert.actions, rewards.rewards, settings)
        evidence.append([rewards.rewards[r.id].model_dump() for r in rows])
        solver = "ridge_threshold"
    else:
        targets = [[None, *row.options].index(expert.actions[row.id]) for row in rows]
        w, solver = replica(xs, targets, mode, settings.l2)
    profile = Profile(
        version=1,
        toolkit=__version__,
        training_hash=digest(evidence),
        signature=matrix.signature(),
        mode=mode,
        settings=settings,
        weights=dict(zip(names, w.tolist())),
        threshold=threshold,
    )
    return profile, solver


def tune(profile, overrides):
    check(
        overrides.weights.keys() <= profile.weights.keys(), "unknown term in overrides"
    )
    data = profile.model_dump()
    data["weights"].update(overrides.weights)
    if overrides.threshold is not None:
        data["threshold"] = overrides.threshold
    return Profile.model_validate(data)


def predict(rows, profile, expert=None):
    result = []
    names = sorted(profile.weights)
    w = np.array([profile.weights[k] for k in names])
    for row in rows:
        scores = design(row, names) @ w
        check(np.isfinite(scores).all(), "nonfinite score")
        choice = winner(row, scores, profile.threshold)
        item = {
            "id": row.id,
            "action": choice,
            "scores": dict(zip(row.options, scores.tolist())),
        }
        if expert is not None and profile.mode == "filter":
            action = expert.actions[row.id]
            item.update(expert=action, combined=action if action == choice else None)
        result.append(item)
    return result


def apply(matrix, profile, expert=None):
    check(matrix.signature() == profile.signature, "different matrix source or plan")
    check(
        profile.weights.keys() == set(terms(matrix.plan, profile.settings)),
        "profile terms differ from settings",
    )
    if expert:
        check(
            profile.mode == "filter",
            "only filters accept expert actions during inference",
        )
        align(matrix, expert)
    return {
        "version": 1,
        "profile_hash": digest(profile.model_dump()),
        "predictions": predict(matrix.rows, profile, expert),
    }


def evaluate(rows, profile, expert, rewards):
    predictions = predict(rows, profile, expert)
    if not rewards:
        errors = [
            {"id": p["id"], "expert": expert.actions[p["id"]], "predicted": p["action"]}
            for p in predictions
            if p["action"] != expert.actions[p["id"]]
        ]
        count = len(rows) - len(errors)
        return {
            "cases": len(rows),
            "matches": count,
            "accuracy": count / len(rows),
            "mismatches": errors,
        }

    def metrics(field):
        values = [
            rewards.rewards[p["id"]].values[p[field]]
            for p in predictions
            if p[field] is not None
        ]
        total = math.fsum(values)
        return {
            "actions": len(values),
            "coverage": len(values) / len(rows),
            "total": total,
            "mean": total / len(values) if values else None,
        }

    baseline, alone, combined = map(metrics, ["expert", "action", "combined"])
    retention = (
        combined["actions"] / baseline["actions"] if baseline["actions"] else None
    )
    s = profile.settings
    passed = (
        retention is not None
        and combined["actions"] > 0
        and retention >= s.min_coverage
        and alone["coverage"] >= s.min_standalone_coverage
        and alone["mean"] is not None
        and alone["mean"] >= s.min_standalone_mean
    )
    return {
        "cases": len(rows),
        "expert": baseline,
        "standalone": alone,
        "combined": combined,
        "retention": retention,
        "constraints_met": passed,
    }


def train(matrix, expert, settings, mode, rewards=None):
    check(
        (mode == "filter") == (rewards is not None),
        "only filter requires and accepts rewards",
    )
    align(matrix, expert, rewards)
    train_rows, test_rows, purged = split(matrix.rows, settings, rewards)
    frozen, solver = fit(matrix, train_rows, settings, mode, expert, rewards)
    train_metrics = evaluate(train_rows, frozen, expert, rewards)
    holdout = evaluate(test_rows, frozen, expert, rewards)
    final, final_solver = fit(matrix, matrix.rows, settings, mode, expert, rewards)
    history = evaluate(matrix.rows, final, expert, rewards)

    def quality(metrics):
        if not rewards:
            return metrics["accuracy"]
        score = metrics["combined"][settings.objective]
        return score / metrics["cases"] if settings.objective == "total" else score

    a, b = quality(train_metrics), quality(holdout)
    gap = a - b if a is not None and b is not None else None
    warnings = []
    if gap is None or gap > 0:
        warnings.append("holdout quality lower or undefined")
    if rewards:
        check(
            history["constraints_met"] and train_metrics["constraints_met"],
            "constraints failed on replay",
        )
        if not holdout["constraints_met"]:
            warnings.append("holdout violates constraints")
        base = holdout["expert"][settings.objective]
        if b is None or (
            base is not None and holdout["combined"][settings.objective] <= base
        ):
            warnings.append("no demonstrated holdout gain over expert")
    return final, {
        "version": 1,
        "mode": mode,
        "split_solver": solver,
        "full_solver": final_solver,
        "frozen_profile": frozen.model_dump(),
        "full_profile_hash": digest(final.model_dump()),
        "holdout_ids": [r.id for r in test_rows],
        "purged_ids": purged,
        "training": train_metrics,
        "holdout": holdout,
        "full_history": history,
        "train_minus_holdout": gap,
        "warnings": warnings,
    }
