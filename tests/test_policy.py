"""Small histories whose expected decisions and payoffs can be checked by hand."""

import numpy as np
import pytest

from big_decisions.model import replica, winner, terms
from big_decisions.schema import Expert, Matrix, Overrides, Plan, Rewards, Row, Settings
from big_decisions.workflow import align, apply, evaluate, fit, split, train, tune


@pytest.fixture
def policy():
    plan = Plan(
        version=1,
        revision="v1",
        models={"m": "mock/one"},
        questions=[{"type": "choice", "key": "fit", "instructions": "Which fits?"}],
    )
    rows, actions, rewards = [], {}, {}
    # The last two cases have identical evidence and must cross the cutoff together.
    for t, (p, pick, net) in enumerate(
        [
            (1.0, "a", 6),
            (0.875, "a", 2),
            (0.75, "b", -2),
            (0.625, "a", -2),
            (0.625, None, 1),
        ]
    ):
        key = str(t)
        rows.append(
            Row(
                id=key,
                time=t,
                group=str(t // 3),
                options=["a", "b"],
                factors={"m.fit": [p, 1 - p]},
            )
        )
        actions[key] = pick
        rewards[key] = {"available_at": t, "values": {"a": net, "b": -3}}
    return (
        Matrix(version=1, plan=plan, source="synthetic", input_hash="toy", rows=rows),
        Expert(version=1, actions=actions),
        Rewards(version=1, rewards=rewards),
    )


def test_objective_and_inclusive_limits(policy):
    m, e, r = policy
    s = Settings(
        version=1,
        min_coverage=0.5,
        min_standalone_coverage=0.4,
        min_standalone_mean=4.0,
    )
    profile, _ = fit(m, m.rows, s, "filter", e, r)
    assert evaluate(m.rows, profile, e, r) == {
        "cases": 5,
        "retention": 0.5,
        "constraints_met": True,
        "expert": {"actions": 4, "coverage": 0.8, "total": 3, "mean": 0.75},
        "standalone": {"actions": 2, "coverage": 0.4, "total": 8, "mean": 4.0},
        "combined": {"actions": 2, "coverage": 0.4, "total": 8, "mean": 4.0},
    }
    for objective, kept in [("mean", 1), ("total", 2)]:
        relaxed = Settings(version=1, objective=objective, min_coverage=0.25)
        fitted, _ = fit(m, m.rows, relaxed, "filter", e, r)
        assert evaluate(m.rows, fitted, e, r)["combined"]["actions"] == kept

    for limit, value in [
        ("min_coverage", 0.51),
        ("min_standalone_coverage", 0.41),
        ("min_standalone_mean", 4.01),
    ]:
        stricter = s.model_copy(update={limit: value})
        with pytest.raises(ValueError, match="no feasible"):
            fit(m, m.rows, stricter, "filter", e, r)


def test_tied_scores_and_independent_actions(policy):
    m, e, r = policy
    s = Settings(version=1, min_standalone_coverage=0.8)
    profile, _ = fit(m, m.rows, s, "filter", e, r)
    metrics = evaluate(m.rows, profile, e, r)
    assert metrics["standalone"] == {
        "actions": 5,
        "coverage": 1.0,
        "mean": 1.0,
        "total": 5,
    }
    assert metrics["combined"]["actions"] == 3
    assert metrics["combined"]["total"] == 6
    assert [p["combined"] for p in apply(m, profile, e)["predictions"]] == [
        "a",
        "a",
        None,
        "a",
        None,
    ]
    closed = tune(profile, Overrides(version=1, threshold=100.0))
    metrics = evaluate(m.rows, closed, e, r)
    assert metrics["standalone"]["mean"] is None
    assert metrics["retention"] == 0 and not metrics["constraints_met"]


def test_frozen_report_gap_and_no_gain(policy):
    m, e, r = policy
    # Hold out one accepted action with the same score as the first training case.
    m.rows[-1].factors = m.rows[0].factors
    e.actions["4"] = "a"
    for objective, expected in [("total", 1.0), ("mean", 3.0)]:
        s = Settings(version=1, holdout=0.2, objective=objective, min_coverage=0.5)
        _, report = train(m, e, s, "filter", r)
        assert report["holdout_ids"] == ["4"]
        assert report["train_minus_holdout"] == pytest.approx(expected)
        assert report["warnings"] == [
            "holdout quality lower or undefined",
            "no demonstrated holdout gain over expert",
        ]


def test_no_holdout_proposals(policy):
    m, e, r = policy
    _, report = train(
        m, e, Settings(version=1, holdout=0.2, objective="mean"), "filter", r
    )
    assert report["train_minus_holdout"] is None
    assert report["holdout"]["retention"] is None
    assert report["warnings"] == [
        "holdout quality lower or undefined",
        "holdout violates constraints",
        "no demonstrated holdout gain over expert",
    ]


def test_replica_accuracy_counts_skips_and_specific_option(policy):
    m, e, _ = policy
    p, _ = fit(m, m.rows, Settings(version=1), "compact", e, None)
    p = tune(p, Overrides(version=1, weights={"bias": -0.7, "m.fit": 1.0}))
    assert evaluate(m.rows, p, e, None) == {
        "cases": 5,
        "matches": 3,
        "accuracy": 0.6,
        "mismatches": [
            {"id": "2", "expert": "b", "predicted": "a"},
            {"id": "3", "expert": "a", "predicted": None},
        ],
    }


def test_regularized_optimum():
    # One feature, options scored +w and -w, plus skip at zero.
    # At w = log(2) the probabilities are (2,4,1)/7. The penalty cancels the gradient.
    w, solver = replica(
        [np.array([[1.0], [-1.0]])], [1], "compact", 4 / (7 * np.log(2))
    )
    assert solver == "regularized"
    assert w[0] == pytest.approx(np.log(2), abs=1e-5)


@pytest.mark.parametrize(
    "scores,cut,expected",
    [
        ([0.0, -1.0], None, None),
        ([1.0, 1.0], None, None),
        ([1.0, 1.0], 1.0, None),
        ([-1.0, 0.0], 0.0, "b"),
        ([-2.0, -1.0], -0.5, None),
    ],
)
def test_abstention_boundary(policy, scores, cut, expected):
    assert winner(policy[0].rows[0], np.array(scores), cut) == expected


def test_split_rounding_and_label_cutoff(policy):
    m, e, r = policy
    left, right, excluded = split(m.rows, Settings(version=1, holdout=0.99), r)
    assert len(left) == 1 and len(right) == 4 and not excluded
    left, right, _ = split(m.rows, Settings(version=1, split="group"), r)
    assert {frozenset(x.group for x in part) for part in (left, right)} == {
        frozenset("0"),
        frozenset("1"),
    }
    with pytest.raises(ValueError, match="distinct split units"):
        split(m.rows[:1], Settings(version=1), None)
    r.rewards["2"].available_at = 1
    with pytest.raises(ValueError, match="predates"):
        align(m, e, r)
    e.actions["1"] = "missing"
    with pytest.raises(ValueError, match="unknown expert"):
        align(m, e)


def test_explicit_interactions(policy):
    plan = policy[0].plan
    assert terms(plan, Settings(version=1, interactions=["m.fit*m.fit"])) == [
        "bias",
        "m.fit",
        "m.fit*m.fit",
    ]
    for product in ["m.fit", "m.fit*missing"]:
        with pytest.raises(ValueError, match="operand"):
            terms(plan, Settings(version=1, interactions=[product]))


def test_replace_every_coefficient(policy):
    matrix, expert, _ = policy
    profile, _ = fit(matrix, matrix.rows, Settings(version=1), "compact", expert, None)
    weights = {"bias": 0.0, "m.fit": -1.0}
    edited = tune(profile, Overrides(version=1, weights=weights))
    assert edited.weights == weights and profile.weights != weights


def test_equal_validation_quality_is_not_a_drop(policy):
    m, e, r = policy
    for row in m.rows:
        row.factors = m.rows[0].factors
        e.actions[row.id] = "a"
        r.rewards[row.id].values["a"] = 1.0
    _, report = train(m, e, Settings(version=1), "filter", r)
    assert report["train_minus_holdout"] == 0
    assert report["warnings"] == ["no demonstrated holdout gain over expert"]


def test_zero_retained_actions_fail_even_at_zero_minimum(policy):
    m, e, r = policy
    profile, _ = fit(m, m.rows, Settings(version=1, min_coverage=0.0), "filter", e, r)
    e.actions = {key: "b" for key in e.actions}
    metrics = evaluate(m.rows, profile, e, r)
    assert metrics["standalone"]["mean"] > 0
    assert metrics["retention"] == 0 and not metrics["constraints_met"]


def test_ridge_penalty_and_cutoff(policy):
    m, e, r = policy
    # One case gives the normal equations 3*b + w = 3 and b + 2*w = 6.
    p, _ = fit(m, m.rows[:1], Settings(version=1), "filter", e, r)
    assert p.weights == pytest.approx({"bias": 0.0, "m.fit": 3.0})
    assert p.threshold == pytest.approx(3.0)


def test_threshold_cannot_take_only_profitable_part_of_tie(policy):
    m, e, r = policy
    # Keeping just the better of the last two cases would score 11.
    # Their scores are equal, so the feasible totals at that boundary are 8 and 5.
    e.actions["4"] = "a"
    r.rewards["3"].values["a"] = 3.0
    r.rewards["4"].values["a"] = -6.0
    profile, _ = fit(m, m.rows, Settings(version=1, min_coverage=0.4), "filter", e, r)
    assert evaluate(m.rows, profile, e, r)["combined"]["total"] == 8


@pytest.mark.parametrize(
    "disabled", [{"disable_models": ["m"]}, {"disable_factors": ["m.fit"]}]
)
def test_disabling_last_source_needs_a_replacement_choice(policy, disabled):
    with pytest.raises(ValueError, match="keep a choice factor"):
        terms(policy[0].plan, Settings(version=1, **disabled))


def test_infeasible_refit_cannot_publish_profile(policy, monkeypatch):
    m, e, r = policy
    # Simulate a bad deployment cutoff despite a feasible split fit.
    from big_decisions import workflow

    original = workflow.fit_filter

    def bad_refit(rows, *args):
        weights, cutoff = original(rows, *args)
        return weights, 100.0 if len(rows) == len(m.rows) else cutoff

    monkeypatch.setattr(workflow, "fit_filter", bad_refit)
    with pytest.raises(ValueError, match="constraints failed on replay"):
        train(m, e, Settings(version=1), "filter", r)
