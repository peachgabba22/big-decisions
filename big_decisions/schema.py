"""Strict boundaries between public prompts, expert actions, and private payoffs."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Name = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
Text = Annotated[str, StringConstraints(pattern=r"\S")]
Probability = Annotated[float, Field(ge=0, le=1)]
Action = Text | None


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(values, what):
    check(len(set(values)) == len(values), f"duplicate {what}")


def distinct_pairs(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "duplicate JSON key")
    return result


def loads(raw):
    return json.loads(raw, object_pairs_hook=distinct_pairs)


def read(path, cls):
    return cls.model_validate(loads(Path(path).read_text(encoding="utf-8-sig")))


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, BaseModel):
        data = data.model_dump()
    raw = json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf8"
    ) as f:
        f.write(raw + "\n")
    os.replace(f.name, path)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Document(Strict):
    version: Literal[1]


class Question(Strict):
    key: Name
    type: Literal["choice", "noul"]
    instructions: Text


class Plan(Document):
    revision: Name
    seed: int = 42
    repeats: int = Field(default=1, ge=1, le=32)
    models: dict[
        Name, Annotated[str, StringConstraints(pattern=r"^[\w.-]+/[\w.:-]+$")]
    ] = Field(min_length=1)
    questions: list[Question] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_plan(self) -> Self:
        unique(list(self.models.values()), "model")
        unique([q.key for q in self.questions], "question")
        check(
            any(q.type == "choice" for q in self.questions),
            "a choice question is required",
        )
        return self

    def factors(self):
        return {
            f"{alias}.{q.key}": q.type
            for alias in sorted(self.models)
            for q in self.questions
        }


class Index(Strict):
    id: Text
    time: int  # UTC epoch, or an integer sequence known before each decision
    group: Text


class Case(Index):
    state: Text
    options: dict[Text, Text] = Field(min_length=2)

    @model_validator(mode="after")
    def distinct_options(self) -> Self:
        unique(list(self.options.values()), "option description")
        return self


class Cases(Document):
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def distinct_cases(self) -> Self:
        unique([c.id for c in self.cases], "case")
        return self


class Expert(Document):
    actions: dict[Text, Action]


class Reward(Strict):
    available_at: int
    values: dict[Text, float]


class Rewards(Document):
    rewards: dict[Text, Reward]


class Row(Index):
    options: list[Text] = Field(min_length=2)
    factors: dict[str, list[Probability]]


class Matrix(Document):
    plan: Plan
    source: Literal["synthetic", "openrouter"]
    input_hash: str
    rows: list[Row] = Field(min_length=1)

    def signature(self):
        return digest([self.source, self.plan.model_dump()])

    @model_validator(mode="after")
    def complete(self) -> Self:
        unique([r.id for r in self.rows], "case")
        factors = self.plan.factors()
        for row in self.rows:
            unique(row.options, "option")
            check(
                row.factors.keys() == factors.keys(), "matrix factors differ from plan"
            )
            for key, values in row.factors.items():
                check(
                    len(values) == len(row.options),
                    "factor length differs from options",
                )
                if factors[key] == "choice":
                    check(
                        abs(sum(values) - 1) <= 0.001,
                        "choice probabilities must sum to one",
                    )
                else:
                    check(len(set(values)) == 1, "noul must be constant across options")
        return self


class Settings(Document):
    split: Literal["time", "group"] = "time"
    holdout: float = Field(default=0.25, gt=0, lt=1)
    seed: int = 42
    disable_models: list[Name] = []
    disable_factors: list[str] = []
    interactions: Literal["none", "all"] | list[str] = "none"
    l2: float = Field(default=1.0, gt=0)
    objective: Literal["total", "mean"] = "total"
    min_coverage: Probability = 0.5
    min_standalone_coverage: Probability = 0.1
    min_standalone_mean: float = 0.0


class Overrides(Document):
    weights: dict[str, float] = {}
    threshold: float | None = None


class Profile(Document):
    toolkit: str
    signature: str
    training_hash: str
    mode: Literal["exact", "compact", "filter"]
    settings: Settings
    weights: dict[str, float] = Field(min_length=1)
    threshold: float | None = None

    @model_validator(mode="after")
    def valid_mode(self) -> Self:
        check(
            (self.mode == "filter") == (self.threshold is not None),
            "invalid threshold for profile",
        )
        return self
