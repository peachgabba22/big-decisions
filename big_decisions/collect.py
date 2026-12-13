"""Only this module can send a paid request. Cache validated values, never raw replies."""

import json
import math
import os
import sqlite3
from contextlib import closing
from decimal import Decimal

import httpx

from .schema import Matrix, Row, check, digest, loads

ENDPOINT = "https://openrouter.ai/api/alpha/decisions"


def request(plan, case, model, repeat):
    # Rotate a seeded order to vary slot positions even on binary choices.
    order = sorted(case.options, key=lambda key: digest([plan.seed, case.id, key]))
    pos = repeat % len(order)
    mapping = {f"o{i}": key for i, key in enumerate(order[pos:] + order[:pos])}
    questions = {}
    for q in plan.questions:
        spec = {"type": q.type, "instructions": q.instructions}
        if q.type == "choice":
            spec["criteria"] = {
                slot: case.options[key] for slot, key in mapping.items()
            }
        questions[q.key] = spec
    return {"model": model, "state": case.state, "questions": questions}, mapping


def numeric(x):
    return type(x) in (float, int) and math.isfinite(x)


def probability(x):
    check(numeric(x) and 0 <= x <= 1, "invalid probability")
    return x


def validate(payload, reply):
    check(
        isinstance(reply, dict) and reply.get("model") == payload["model"],
        "unexpected model",
    )
    answers = reply.get("answers")
    check(
        isinstance(answers, dict) and answers.keys() == payload["questions"].keys(),
        "missing or extra answer",
    )
    clean = {}
    for key, q in payload["questions"].items():
        a = answers[key]
        check(
            isinstance(a, dict) and a.get("type") == q["type"],
            f"{key}: refusal or wrong type",
        )
        if q["type"] == "noul":
            clean[key] = probability(a.get("noul"))
            continue
        probs = a.get("probabilities")
        check(
            isinstance(probs, dict) and probs.keys() == q["criteria"].keys(),
            f"{key}: incomplete distribution",
        )
        check(
            abs(sum(probability(p) for p in probs.values()) - 1) <= 0.001,
            "invalid distribution",
        )
        pick = a.get("choice")
        check(
            isinstance(pick, str)
            and pick in probs
            and probs[pick] >= max(probs.values()) - 1e-6,
            "invalid winner",
        )
        clean[key] = probs
    return clean


def assemble(plan, cases, source, fetch):
    rows = []
    for case in cases.cases:
        options = sorted(case.options)
        factors = {}
        for alias, model in plan.models.items():
            for repeat in range(plan.repeats):
                payload, mapping = request(plan, case, model, repeat)
                clean = fetch(payload, case, repeat)
                for key, value in clean.items():
                    if isinstance(value, dict):
                        by_option = {mapping[k]: v for k, v in value.items()}
                        values = [by_option[o] for o in options]
                    else:
                        values = [value] * len(options)
                    factors.setdefault(f"{alias}.{key}", []).append(values)
        averaged = {
            key: [math.fsum(col) / plan.repeats for col in zip(*runs)]
            for key, runs in factors.items()
        }
        rows.append(
            Row(
                id=case.id,
                time=case.time,
                group=case.group,
                options=options,
                factors=averaged,
            )
        )
    return Matrix(
        version=1,
        plan=plan,
        source=source,
        input_hash=digest(cases.model_dump()),
        rows=rows,
    )


def send(payload):
    try:
        response = httpx.post(
            ENDPOINT,
            json=payload,
            headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]},
            timeout=60,
            follow_redirects=False,
            trust_env=False,
        )
        check(response.status_code == 200, f"Decisions HTTP {response.status_code}")
        return loads(response.content)
    except httpx.HTTPError:
        raise ValueError("Decisions transport error, charge unknown") from None


def spent(db):
    return sum(
        (Decimal(row[0]) for row in db.execute("SELECT charge FROM attempts")),
        Decimal(0),
    )


def collect(plan, cases, cache, budget, reserve, max_calls, retry_failed=False):
    check(
        budget.is_finite()
        and reserve.is_finite()
        and budget > 0
        and reserve > 0
        and max_calls >= 0,
        "supply positive budget and reservation and a nonnegative call limit",
    )
    calls = 0
    with closing(sqlite3.connect(cache, timeout=5)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS attempts (
            key TEXT, charge TEXT NOT NULL, answer TEXT, status TEXT NOT NULL)""")
        db.execute("CREATE INDEX IF NOT EXISTS lookup ON attempts(key)")

        def fetch(payload, case, repeat):
            nonlocal calls
            key = digest([1, ENDPOINT, plan.revision, case.id, repeat, payload])
            with db:
                db.execute("BEGIN IMMEDIATE")
                last = db.execute(
                    "SELECT status,answer FROM attempts WHERE key=? ORDER BY rowid DESC LIMIT 1",
                    (key,),
                ).fetchone()
                if last and last[0] == "ok":
                    return loads(last[1])
                check(
                    not last or retry_failed,
                    "previous failure or interrupted call, inspect charges before --retry-failed",
                )
                check(
                    calls < max_calls and spent(db) + reserve <= budget,
                    "call limit or cache budget exhausted",
                )
                check(os.getenv("OPENROUTER_API_KEY"), "missing OPENROUTER_API_KEY")
                attempt = db.execute(
                    "INSERT INTO attempts VALUES (?,?,NULL,'pending')",
                    (key, str(reserve)),
                ).lastrowid
            calls += 1
            charge = reserve
            answer = None
            try:
                reply = send(payload)
                usage = reply.get("usage") if isinstance(reply, dict) else None
                cost = usage.get("cost") if isinstance(usage, dict) else None
                if numeric(cost) and cost >= 0:
                    charge = Decimal(str(cost))
                answer = json.dumps(validate(payload, reply), allow_nan=False)
            finally:
                with db:
                    db.execute(
                        "UPDATE attempts SET charge=?,answer=?,status=? WHERE rowid=?",
                        (str(charge), answer, "ok" if answer else "failed", attempt),
                    )
            check(
                charge <= reserve,
                "actual charge exceeded reservation, stopped after this call",
            )
            return loads(answer)

        matrix = assemble(plan, cases, "openrouter", fetch)
        return matrix, {"new_calls": calls, "cache_debit": str(spent(db))}
