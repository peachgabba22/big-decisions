"""Machine-readable commands. Only collect --live may use the network."""

import argparse
import json
import sqlite3
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pydantic import ValidationError

from . import __version__
from .collect import collect
from .demo import demo
from .schema import (
    Cases,
    Expert,
    Matrix,
    Overrides,
    Plan,
    Profile,
    Rewards,
    Settings,
    check,
    read,
    write,
)
from .workflow import apply, train, tune


def parser():
    root = argparse.ArgumentParser(prog="big-decisions")
    root.add_argument("--version", action="version", version=__version__)
    subs = root.add_subparsers(dest="command", required=True)
    example = subs.add_parser(
        "demo", help="generate and run an offline synthetic exercise"
    )
    example.add_argument("directory")
    gather = subs.add_parser(
        "collect", help="preview request count, or explicitly enable paid collection"
    )
    gather.add_argument("plan")
    gather.add_argument("cases")
    gather.add_argument("--live", action="store_true")
    gather.add_argument("--cache")
    gather.add_argument("--budget", help="cumulative credits per cache")
    gather.add_argument("--reserve", help="conservative credit estimate per call")
    gather.add_argument("--max-calls", type=int)
    gather.add_argument("--retry-failed", action="store_true")
    gather.add_argument("--out")
    fit = subs.add_parser("fit", help="evaluate and fit a deployment profile")
    fit.add_argument("mode", choices=["exact", "compact", "filter"])
    fit.add_argument("matrix")
    fit.add_argument("expert")
    fit.add_argument("--settings")
    fit.add_argument("--rewards")
    fit.add_argument("--profile", required=True)
    fit.add_argument("--report", required=True)
    edit = subs.add_parser(
        "tune", help="replace individual coefficients or filter threshold"
    )
    edit.add_argument("profile")
    edit.add_argument("overrides")
    edit.add_argument("--out", required=True)
    predict = subs.add_parser("apply", help="score an offline matrix")
    predict.add_argument("profile")
    predict.add_argument("matrix")
    predict.add_argument(
        "--expert", help="also compute the combined action for a filter"
    )
    predict.add_argument("--out", required=True)
    return root


def execute(args):
    if args.command == "demo":
        return demo(args.directory)
    inputs = {"plan", "cases", "expert", "settings", "matrix", "rewards", "overrides"}
    if args.command != "fit":
        inputs.add("profile")
    sources = {Path(v).resolve() for k, v in vars(args).items() if k in inputs and v}
    for k in ("out", "cache", "report", "profile"):
        target = getattr(args, k, None)
        if target and k not in inputs:
            check(
                Path(target).resolve() not in sources,
                "use separate input and output paths",
            )
    if args.command == "collect":
        plan, cases = read(args.plan, Plan), read(args.cases, Cases)
        calls = len(cases.cases) * len(plan.models) * plan.repeats
        if not args.live:
            return {
                "preview": True,
                "uncached_calls": calls,
                "questions_per_call": len(plan.questions),
            }
        check(
            args.cache
            and args.out
            and args.budget
            and args.reserve
            and args.max_calls is not None,
            "--live needs --cache --out --budget --reserve --max-calls",
        )
        check(
            Path(args.out).resolve() != Path(args.cache).resolve(),
            "cache cannot be output",
        )
        Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
        matrix, stats = collect(
            plan,
            cases,
            args.cache,
            Decimal(args.budget),
            Decimal(args.reserve),
            args.max_calls,
            args.retry_failed,
        )
        write(args.out, matrix)
        return stats
    if args.command == "fit":
        check(
            Path(args.profile).resolve() != Path(args.report).resolve(),
            "profile and report must differ",
        )
        check(
            (args.mode == "filter") == bool(args.rewards),
            "supply --rewards only for filter",
        )
        settings = (
            read(args.settings, Settings) if args.settings else Settings(version=1)
        )
        profile, report = train(
            read(args.matrix, Matrix),
            read(args.expert, Expert),
            settings,
            args.mode,
            read(args.rewards, Rewards) if args.rewards else None,
        )
        write(args.profile, profile)
        write(args.report, report)
        return {
            "profile_hash": report["full_profile_hash"],
            "warnings": report["warnings"],
        }
    profile = read(args.profile, Profile)
    if args.command == "tune":
        write(args.out, tune(profile, read(args.overrides, Overrides)))
        return {"modified": True, "evaluated": False}
    result = apply(
        read(args.matrix, Matrix),
        profile,
        read(args.expert, Expert) if args.expert else None,
    )
    write(args.out, result)
    return {"cases": len(result["predictions"])}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(execute(args), allow_nan=False))
        return 0
    except ValidationError as e:
        message = e.errors(
            include_input=False, include_context=False, include_url=False
        )[0]
    except (ValueError, OSError, sqlite3.Error, InvalidOperation, ArithmeticError) as e:
        message = str(e)
    print(json.dumps({"error": message}), file=sys.stderr)
    return 2
