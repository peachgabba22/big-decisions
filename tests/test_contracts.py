import json

import pytest

from big_decisions.cli import main, parser
from big_decisions.schema import Plan, Settings, digest, read, write


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["fit", "compact", "m", "e", "--profile", "p"],
        ["fit", "exact", "m", "e", "--report", "r"],
        ["tune", "p", "w"],
        ["apply", "p", "m"],
    ],
)
def test_required_outputs(args):
    with pytest.raises(SystemExit) as exc:
        parser().parse_args(args)
    assert exc.value.code == 2


def test_validation_error_omits_private_input(tmp_path, capsys):
    path = tmp_path / "private.json"
    write(path, {"version": 1, "cases": []})
    assert main(["collect", "examples/plan.json", str(path)]) == 2
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["loc"] == ["cases"]
    assert not {"input", "url", "ctx"}.intersection(error)


def test_cli_rejects_nonfinite_summary(monkeypatch, capsys):
    monkeypatch.setattr("big_decisions.cli.demo", lambda _: {"accuracy": float("nan")})
    assert main(["demo", "unused"]) == 2
    streams = capsys.readouterr()
    assert not streams.out and "error" in json.loads(streams.err)


def test_digest_and_portable_json(tmp_path):
    assert digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1})
    with pytest.raises(ValueError):
        digest({"score": float("nan")})
    path = tmp_path / "new" / "nested" / "data.json"
    write(path, {"name": "Книга"})
    assert "Книга" in path.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        write(path, {"score": float("inf")})


def test_plan_needs_option_evidence():
    data = read("examples/plan.json", Plan).model_dump()
    data["questions"] = [q for q in data["questions"] if q["type"] == "noul"]
    with pytest.raises(ValueError, match="choice question"):
        Plan.model_validate(data)


@pytest.mark.parametrize("value", ["1.0", float("inf")])
def test_strict_settings(value):
    with pytest.raises(ValueError):
        Settings(version=1, l2=value)
