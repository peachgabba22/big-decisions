"""Shared per-option scores. Skipping always has utility zero in the replicas."""

from itertools import combinations_with_replacement

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp, softmax

from .schema import check, unique


def terms(plan, settings):
    known = plan.factors()
    check(set(settings.disable_models) <= plan.models.keys(), "unknown disabled model")
    check(set(settings.disable_factors) <= known.keys(), "unknown disabled factor")
    base = [
        k
        for k in known
        if k.split(".")[0] not in settings.disable_models
        and k not in settings.disable_factors
    ]
    check(any(known[k] == "choice" for k in base), "keep a choice factor enabled")
    extra = settings.interactions
    if extra == "all":
        extra = [f"{a}*{b}" for a, b in combinations_with_replacement(base, 2)]
    elif extra == "none":
        extra = []
    unique(extra, "interaction")
    for term in extra:
        parts = term.split("*")
        check(
            len(parts) == 2 and set(parts) <= set(base),
            "unknown or disabled interaction operand",
        )
    return sorted(["bias", *base, *extra])


def design(row, names):
    columns = []
    for term in names:
        if term == "bias":
            columns.append(np.ones(len(row.options)))
        else:
            columns.append(np.prod([row.factors[k] for k in term.split("*")], axis=0))
    return np.column_stack(columns)


def winner(row, scores, threshold):
    # Ties carry no evidence for picking a specific option. Abstain.
    index = int(np.argmax(scores))
    best = float(scores[index])
    if np.count_nonzero(scores == best) > 1 or (
        best <= 0 if threshold is None else best < threshold
    ):
        return None
    return row.options[index]


def replica(xs, targets, mode, l2):
    designs = [np.vstack([np.zeros(x.shape[1]), x]) for x in xs]
    size = designs[0].shape[1]
    if mode == "compact":

        def loss(w):
            value = l2 * (w @ w) / 2
            gradient = l2 * w
            for x, y in zip(designs, targets):
                scores = x @ w
                value += logsumexp(scores) - scores[y]
                gradient += softmax(scores) @ x - x[y]
            return value, gradient

        result = minimize(
            loss, np.zeros(size), method="L-BFGS-B", jac=True, options={"maxiter": 1000}
        )
        check(result.success, "regularized fit did not converge")
        return result.x, "regularized"

    # Require every chosen action (including skip) to beat every rival by one.
    margins = np.vstack(
        [np.delete(x - x[y], y, axis=0) for x, y in zip(designs, targets)]
    )
    constraints = sparse.csr_matrix(np.hstack([margins, -margins]))
    rhs = -np.ones(len(margins))
    result = linprog(np.ones(2 * size), A_ub=constraints, b_ub=rhs, method="highs")
    status = "separable"
    if result.status == 2:
        # Contradictory histories may have identical evidence. Minimize hinge loss.
        status = "soft_margin"
        costs = np.r_[np.full(2 * size, 1e-5), np.ones(len(rhs))]
        result = linprog(
            costs,
            A_ub=sparse.hstack([constraints, -sparse.eye(len(rhs))]),
            b_ub=rhs,
            method="highs",
        )
    check(result.success, "margin solver failed")
    return result.x[:size] - result.x[size : 2 * size], status


def fit_filter(rows, xs, actions, rewards, settings):
    # Regress every option's payoff, independent of which actions the expert took.
    x = np.vstack(xs)
    y = np.array([rewards[r.id].values[k] for r in rows for k in r.options])
    w = np.linalg.solve(x.T @ x + settings.l2 * np.eye(x.shape[1]), x.T @ y)
    candidates = []
    expert_count = sum(actions[r.id] is not None for r in rows)
    for row, features in zip(rows, xs):
        scores = features @ w
        pick = winner(row, scores, -np.inf)
        if pick is not None:
            candidates.append(
                (
                    float(max(scores)),
                    rewards[row.id].values[pick],
                    pick == actions[row.id],
                )
            )
    candidates.sort(reverse=True)
    best = None
    kept = 0
    total = combined = 0.0
    for n, (threshold, payoff, match) in enumerate(candidates, 1):
        total += payoff
        if match:
            kept += 1
            combined += payoff
        if n < len(candidates) and candidates[n][0] == threshold:
            continue
        if (
            not kept
            or kept / expert_count < settings.min_coverage
            or n / len(rows) < settings.min_standalone_coverage
            or total / n < settings.min_standalone_mean
        ):
            continue
        objective = combined if settings.objective == "total" else combined / kept
        rank = (objective, kept, total, threshold)
        if best is None or rank > best:
            best = rank
    check(best is not None, "no feasible filter threshold on training data")
    return w, best[-1]
