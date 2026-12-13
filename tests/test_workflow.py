import json

import pytest

from big_decisions.cli import main
from big_decisions.demo import demo
from big_decisions.schema import (
    Expert,
    Matrix,
    Overrides,
    Profile,
    Rewards,
    Settings,
    read,
)
from big_decisions.workflow import apply, split, train, tune


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    directory = tmp_path_factory.mktemp("demo")
    demo(directory)
    return directory


def history(path):
    return (
        read(path / "matrix.json", Matrix),
        read(path / "expert.json", Expert),
        read(path / "rewards.json", Rewards),
    )


def test_exact_includes_errors_skips_and_no_id_lookup(sample):
    matrix, expert, rewards = history(sample)
    profile = read(sample / "exact.profile.json", Profile)
    assert any(v < 0 for v in profile.weights.values())
    assert None in expert.actions.values()
    assert any(
        v and rewards.rewards[k].values[v] < 0 for k, v in expert.actions.items()
    )
    for row in matrix.rows:
        row.id = "new-" + row.id
    assert [v["action"] for v in apply(matrix, profile)["predictions"]] == list(
        expert.actions.values()
    )
    assert "book-" not in profile.model_dump_json()
    with pytest.raises(ValueError, match="only filter"):
        train(matrix, expert, profile.settings, "compact", rewards)


def test_contradiction_reports_misses(sample):
    m, e, _ = history(sample)
    left, right = m.rows[:2]
    right.factors = left.factors
    e.actions[left.id], e.actions[right.id] = None, "f"
    _, report = train(m, e, Settings(version=1), "exact")
    assert report["full_solver"] == "soft_margin"
    assert report["full_history"]["mismatches"]
    assert len(report["holdout_ids"]) == 30


def test_holdout_cannot_affect_fit(sample):
    m, e, r = history(sample)
    s = Settings(version=1)
    r.rewards["book-1"].available_at = 90
    _, before = train(m, e, s, "filter", r)
    assert before["purged_ids"] == ["book-1"]
    for key in before["holdout_ids"]:
        r.rewards[key].values = {k: -1.0 for k in r.rewards[key].values}
    _, after = train(m, e, s, "filter", r)
    assert before["frozen_profile"] == after["frozen_profile"]
    assert not after["holdout"]["constraints_met"] and after["warnings"]


def test_groups_and_equal_times(sample):
    m, _, _ = history(sample)
    m.rows[89].time = 90
    for field in ["group", "time"]:
        left, right, _ = split(m.rows, Settings(version=1, split=field), None)
        assert {getattr(r, field) for r in left}.isdisjoint(
            getattr(r, field) for r in right
        )


def test_constraints_standalone_and_confirmation(sample):
    m, e, r = history(sample)
    profile, report = train(m, e, Settings(version=1, objective="mean"), "filter", r)
    outputs = apply(m, profile, e)["predictions"]
    assert all(
        p["combined"] is None or p["action"] == p["expert"] == p["combined"]
        for p in outputs
    )
    assert any(p["action"] and not p["expert"] for p in outputs)
    assert report["full_history"]["constraints_met"]
    with pytest.raises(ValueError, match="no feasible"):
        train(m, e, Settings(version=1, min_standalone_mean=3.0), "filter", r)
    r.rewards["book-0"].values.pop("n")
    with pytest.raises(ValueError, match="every option"):
        train(m, e, profile.settings, "filter", r)


def test_disable_tune_and_reject_drift(sample):
    m, e, _ = history(sample)
    s = Settings(
        version=1, disable_models=["b"], disable_factors=["a.clear"], interactions="all"
    )
    profile, _ = train(m, e, s, "compact")
    assert set(profile.weights) == {
        "bias",
        "a.fit",
        "a.appeal",
        "a.fit*a.fit",
        "a.fit*a.appeal",
        "a.appeal*a.appeal",
    }
    edited = tune(profile, Overrides(version=1, weights={"bias": -100.0}))
    assert not any(x["action"] for x in apply(m, edited)["predictions"])
    with pytest.raises(ValueError):
        tune(profile, Overrides(version=1, weights={"x": 0.0}))
    m.plan.seed += 1
    with pytest.raises(ValueError, match="plan"):
        apply(m, profile)


def test_cli_roundtrip(sample, tmp_path):
    p, r, out, edited = [
        str(tmp_path / name) for name in ["profile", "report", "out", "edited"]
    ]
    assert (
        main(
            [
                "fit",
                "compact",
                str(sample / "matrix.json"),
                str(sample / "expert.json"),
                "--profile",
                p,
                "--report",
                r,
            ]
        )
        == 0
    )
    assert main(["tune", p, "examples/overrides.json", "--out", edited]) == 0
    assert main(["apply", edited, str(sample / "new.json"), "--out", out]) == 0
    assert len(json.loads((tmp_path / "out").read_text())["predictions"]) == 5
