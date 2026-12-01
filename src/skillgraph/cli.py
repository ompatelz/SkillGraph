"""Command-line entry point for synthetic and local CSV experiments."""

import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

from skillgraph.assistments import read_assistments
from skillgraph.events import read_events
from skillgraph.experiment import evaluate
from skillgraph.synthetic import generate_events


def _git_metadata() -> dict:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, timeout=5
            ).strip()
        )
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": sha, "dirty": dirty}


def _write_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run deterministic simulated algebra practice.")
    local = commands.add_parser("evaluate", help="Evaluate a local canonical event CSV.")
    for command in (demo, local):
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--output", type=Path, required=True, help="JSON report path")
        command.add_argument(
            "--recurrent", action="store_true", help="Include the optional CPU LSTM"
        )
        command.add_argument(
            "--calibrate",
            action="store_true",
            help="Fit sigmoid maps using reserved validation learners",
        )
    local.add_argument("csv", type=Path)
    local.add_argument("--cohort", choices=("validation", "test"), default="validation")
    local.add_argument(
        "--format",
        choices=("canonical", "assistments"),
        default="canonical",
        help="Select the CSV schema. ASSISTments requires authorized access to the corrected file.",
    )

    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")

    synthetic = args.command == "demo"
    if not synthetic and args.calibrate and args.cohort != "test":
        parser.error("--calibrate requires --cohort test")
    if args.recurrent:
        try:
            version("torch")
        except ModuleNotFoundError:
            parser.error("--recurrent requires installation with the 'recurrent' extra")
    source_audit = None
    try:
        if synthetic:
            events, cohort, source_hash = generate_events(args.seed), "test", None
        else:
            if args.csv.resolve() == args.output.resolve():
                parser.error("the input CSV and output report must be different files")
            with args.csv.open("rb") as source:
                source_hash = hashlib.file_digest(source, "sha256").hexdigest()
            cohort = args.cohort
            if args.format == "assistments":
                events, source_audit = read_assistments(args.csv)
            else:
                events = read_events(args.csv)
        report = evaluate(
            events,
            seed=args.seed,
            synthetic=synthetic,
            cohort=cohort,
            recurrent=args.recurrent,
            calibrate=args.calibrate,
        )
        report["provenance"] = {
            **_git_metadata(),
            "source_sha256": source_hash,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": "cpu",
            "libraries": {
                name: version(name)
                for name in ["numpy", "scikit-learn", "scipy"]
                + (["torch"] if args.recurrent else [])
            },
        }
        if source_audit is not None:
            report["provenance"]["format"] = args.format
            report["source_audit"] = source_audit
        _write_json(args.output, report)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"skillgraph: {error}\n")
    print(f"Wrote {args.output} ({len(report['models'])} models on {cohort})")


if __name__ == "__main__":
    main()
