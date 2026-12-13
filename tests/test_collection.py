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
    assert json.loads(capsys.readouterr().out) == {
        "preview": True,
        "uncached_calls": 8,
        "questions_per_call": 3,
    }


def test_endpoint_mask_permute_resume(inputs, monkeypatch):
    plan, cases, cache = inputs
    sent = []

    def post(url, **kw):
        assert url == "https://openrouter.ai/api/alpha/decisions"
        assert not kw["follow_redirects"]
        assert not kw["trust_env"]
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
    monkeypatch.setattr(
        api, "send", lambda _: pytest.fail("retried without explicit approval")
    )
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


@pytest.mark.parametrize("value", [-0.01, 1.01, True, float("nan"), float("inf"), None])
def test_invalid_noul(inputs, value):
    plan, cases, _ = inputs
    payload, _ = api.request(plan, cases.cases[0], plan.models["a"], 0)
    reply = response(payload)
    reply["answers"]["clear"]["noul"] = value
    with pytest.raises(ValueError, match="invalid probability"):
        api.validate(payload, reply)


def test_reject_wrong_model_answer_set_and_slots(inputs):
    plan, cases, _ = inputs
    payload, _ = api.request(plan, cases.cases[0], plan.models["a"], 0)
    reply = response(payload)
    with pytest.raises(ValueError, match="unexpected model"):
        api.validate(payload, {**reply, "model": "mock/unrequested"})
    reply["answers"]["extra"] = {}
    with pytest.raises(ValueError, match="extra answer"):
        api.validate(payload, reply)
    del reply["answers"]["extra"]
    reply["answers"]["fit"].update(choice="fake", probabilities={"fake": 1.0})
    with pytest.raises(ValueError, match="incomplete distribution"):
        api.validate(payload, reply)
    reply = response(payload)
    reply["answers"]["fit"]["choice"] = "fake"
    with pytest.raises(ValueError, match="invalid winner"):
        api.validate(payload, reply)


def test_rotation_wraps(inputs):
    plan, cases, _ = inputs
    case = cases.cases[0]
    orders = [
        list(api.request(plan, case, plan.models["a"], i)[1].values()) for i in range(4)
    ]
    assert orders[0] == orders[3]
    assert orders[1] == orders[0][1:] + orders[0][:1]
    assert orders[2] == orders[0][2:] + orders[0][:2]


@pytest.mark.parametrize(
    "budget,reserve,calls",
    [("0", "1", 1), ("1", "0", 1), ("1", "1", -1), ("Infinity", ".1", 1)],
)
def test_invalid_limits_do_not_touch_cache(inputs, budget, reserve, calls):
    with pytest.raises(ValueError, match="positive budget"):
        api.collect(*inputs, Decimal(budget), Decimal(reserve), calls)
    assert not inputs[-1].exists()


@pytest.mark.parametrize("cost", [None, -1, 0])
def test_unreported_or_invalid_cost_and_free_calls(inputs, monkeypatch, cost):
    def charged(payload):
        reply = response(payload)
        reply["usage"]["cost"] = cost
        return reply

    monkeypatch.setattr(api, "send", charged)
    _, stats = api.collect(*inputs, Decimal(".08"), Decimal(".01"), 8)
    assert Decimal(stats["cache_debit"]) == (0 if cost == 0 else Decimal(".08"))


def test_cli_budget_and_cache_paths(inputs, monkeypatch, capsys):
    cache = inputs[-1].parent / "new" / "run" / "cache.sqlite"
    out = cache.with_suffix(".json")
    live = ["collect", "examples/plan.json", "examples/cases.json", "--live"]
    assert main(live) == 2
    assert "--live needs" in capsys.readouterr().err
    args = live + [
        "--cache",
        str(cache),
        "--budget",
        ".08",
        "--reserve",
        ".01",
        "--max-calls",
        "8",
    ]
    assert main(args[:-2] + ["--out", str(out)]) == 2
    assert "--live needs" in capsys.readouterr().err
    assert main(args + ["--out", str(cache)]) == 2
    assert "cache cannot be output" in capsys.readouterr().err
    assert not cache.exists()
    monkeypatch.setattr(api, "send", response)
    assert main(args + ["--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "new_calls": 8,
        "cache_debit": "0.08",
    }
    assert len(json.loads(out.read_text())["rows"]) == 2
    # Resume into the same directory using only the persisted answers.
    monkeypatch.delenv("OPENROUTER_API_KEY")
    replay = cache.with_name("replayed.json")
    assert main(args[:-1] + ["0", "--out", str(replay)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "new_calls": 0,
        "cache_debit": "0.08",
    }
    assert replay.read_bytes() == out.read_bytes()


def test_zero_attempts_still_allow_replay_but_no_new_calls(inputs):
    with pytest.raises(ValueError, match="call limit"):
        api.collect(*inputs, Decimal("1"), Decimal("1"), 0)


def test_malformed_answer_type(inputs):
    plan, cases, _ = inputs
    payload, _ = api.request(plan, cases.cases[0], plan.models["a"], 0)
    reply = response(payload)
    reply["answers"]["clear"] = {"type": "refusal", "noul": 0}
    with pytest.raises(ValueError, match="refusal"):
        api.validate(payload, reply)


def test_choice_accepts_only_rounding_sized_disagreement(inputs):
    plan, cases, _ = inputs
    payload, _ = api.request(plan, cases.cases[1], plan.models["a"], 0)
    reply = response(payload)
    answer = reply["answers"]["fit"]
    top = 0.5000005
    answer.update(choice="o1", probabilities={"o0": top, "o1": top - 1e-6})
    assert api.validate(payload, reply)["fit"] == answer["probabilities"]
    answer["probabilities"]["o1"] -= 1e-7
    with pytest.raises(ValueError, match="invalid winner"):
        api.validate(payload, reply)
