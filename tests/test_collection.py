import json
from decimal import Decimal

import pytest

from big_decisions import collect as api
from big_decisions.cli import main
from big_decisions.schema import Cases, Plan, loads, read


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")

    def block(*args, **kwargs):
        pytest.fail("unexpected network call")

    monkeypatch.setattr(api.httpx, "post", block)
    return (
        read("examples/plan.json", Plan),
        read("examples/cases.json", Cases),
        tmp_path / "cache.sqlite",
    )


def response(payload):
    answers = {}
    for key, q in payload["questions"].items():
        if q["type"] == "noul":
            answers[key] = {"type": "noul", "noul": 0.2}
        else:
            p = {
                slot: float(value == "Nature") for slot, value in q["criteria"].items()
            }
            answers[key] = {
                "type": "choice",
                "choice": max(p, key=p.get),
                "probabilities": p,
            }
    return {"model": payload["model"], "answers": answers, "usage": {"cost": 0.01}}


def test_preview_no_network(inputs, capsys):
    assert main(["collect", "examples/plan.json", "examples/cases.json"]) == 0
    assert json.loads(capsys.readouterr().out)["uncached_calls"] == 8


def test_endpoint_mask_permute_resume(inputs, monkeypatch):
    plan, cases, cache = inputs
    sent = []

    def post(url, **kw):
        assert url == "https://openrouter.ai/api/alpha/decisions"
        assert not kw["follow_redirects"]
        payload = kw["json"]
        assert set(payload) == {"model", "state", "questions"}
        sent.append(payload)
        return api.httpx.Response(200, json=response(payload))

    monkeypatch.setattr(api.httpx, "post", post)
    budget = Decimal("0.08")
    with pytest.raises(ValueError, match="limit"):
        api.collect(plan, cases, cache, budget, Decimal(".01"), 3)
    matrix, stats = api.collect(plan, cases, cache, budget, Decimal(".01"), 5)
    assert stats == {"new_calls": 5, "cache_debit": "0.08"}
    first, second = [x["questions"]["fit"]["criteria"] for x in sent[:2]]
    assert set(first) == {"o0", "o1", "o2"} and first != second
    for row in matrix.rows:
        assert row.factors["b.appeal"][row.options.index("n")] == 1
        assert row.factors["a.clear"] == [0.2] * len(row.options)
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert api.collect(plan, cases, cache, budget, Decimal(".01"), 0)[0] == matrix
    assert len(sent) == 8
    plan.revision = "next"
    with pytest.raises(ValueError, match="budget"):
        api.collect(plan, cases, cache, budget, Decimal(".01"), 1)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"type": "refusal"},
        {"type": "choice", "choice": "o0"},
        {
            "type": "choice",
            "choice": "o1",
            "probabilities": {"o0": 1, "o1": 0, "o2": 0},
        },
        {
            "type": "choice",
            "choice": "o0",
            "probabilities": {"o0": 0.8, "o1": 0, "o2": 0},
        },
    ],
)
def test_refusals_incomplete_and_wrong_winners(inputs, bad):
    plan, cases, _ = inputs
    payload, _ = api.request(plan, cases.cases[0], plan.models["a"], 0)
    reply = response(payload)
    if bad:
        reply["answers"]["fit"] = bad
    else:
        del reply["answers"]["fit"]
    with pytest.raises(ValueError):
        api.validate(payload, reply)


def test_uncertain_cost_is_reserved(inputs, monkeypatch):
    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(api, "send", interrupt)
    limits = (Decimal("0.09"), Decimal(".01"), 8)
    with pytest.raises(KeyboardInterrupt):
        api.collect(*inputs, *limits)
    with pytest.raises(ValueError, match="retry-failed"):
        api.collect(*inputs, *limits)
    monkeypatch.setattr(api, "send", response)
    _, stats = api.collect(*inputs, *limits, retry_failed=True)
    assert stats["cache_debit"] == "0.09"


def test_over_reservation_stops_after_one(inputs, monkeypatch):
    monkeypatch.setattr(api, "send", response)
    with pytest.raises(ValueError, match="exceeded"):
        api.collect(*inputs, Decimal("1"), Decimal(".005"), 8)
    assert api.collect(*inputs, Decimal(".08"), Decimal(".01"), 7)[1]["new_calls"] == 7


def test_reject_metadata_and_duplicate_fields(inputs):
    _, cases, _ = inputs
    raw = cases.model_dump()
    raw["cases"][0]["outcome"] = "leak"
    with pytest.raises(ValueError):
        Cases.model_validate(raw)
    with pytest.raises(ValueError, match="duplicate"):
        loads('{"a":1,"a":0}')
