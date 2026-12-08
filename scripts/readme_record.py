"""Write the record of the scored runs mixdyn's claim was read on, M4, M5 and M3, from their own
records: the README's scoreboard and the benchmark page's tables.

The benchmark page, `docs/benchmark.md`, states M4's claim, M5's on what M4 left open, and M3's
verdicts on the geo families, which neither later run ran and which stand; the README counts its
words by rival. Their tables of the scoreboard, the claim, the worlds per cell, the losses, the
tuned rivals, the versions and the compute sit between `<!-- record:NAME -->` and
`<!-- /record:NAME -->` markers. This script writes each block, and `tests/test_readme.py` fails
where a block is not what it writes: no number in them is typed. The blocks `claim`, `cells`,
`words` and `losses` hold M4's and M5's verdicts and M3's geo rows, each row naming its run;
`exploratory` is M4's; the blocks named `m4-*` and `m5-*` are that run's; `tuned`, `versions` and
`compute` are M3's.

The records are not in this repository (M3's 25 GB, M4's 7.8 GB, M5's 0.7 GB, not published yet),
so it runs in two steps, the first once for each run:

    uv run --no-project python -I scripts/readme_record.py extract --run m5 STAGE READING
    uv run python scripts/readme_record.py

`extract` reads one run where it lies. STAGE is the scored stage's directory: each root's
`run.json`, `scores.jsonl`, `logs/costs.jsonl` and `records/`, and the stage's `COMMITS`,
`plan.json`, `reuse.json` and `launches.log`. READING is the output of
`python -m scorecard.claim read --recorded` over the run's claim roots, the reading the run's
pre-registration declares. It writes what the
pages print, with the SHA-256 of every file the numbers come from and no path, to
`evidence/results/m5_record.json` (`--run m4`: `m4_record.json`, `--run m3`: `m3_record.json`): a
reader with the records runs it again and compares the file. The second command writes the pages'
blocks from those three files alone.

What each block reads:

- **scoreboard**, in the README: Hall's reader's word on each family-rung of the claim and on
  family 4 at k = 0, the one national family-rung no run claimed, counted by rival;
- **claim**, **cells**, **words**: each verdict that holds, its comparisons in the reading, their
  complete cases, failures and words, and Holm's losses: M4's and M5's by family, then M3's on the
  geo families;
- **losses**, **exploratory**: each comparison of those verdicts, and of M4's rungs not claimed,
  that loses, is not within the margin, is one of Holm's losses or is not within 0.01;
- **tuned**: each comparison in M3's reading of the claim's arm with Meridian and Robyn, at their
  recommended settings and tuned;
- **m4-versions**, **m5-versions**, **versions**: each record's `versions`, `python` and
  `provenance` commits, and the `settings` of the arms the claim reads;
- **m4-compute**, **m5-compute**, **compute**: each process's line of `logs/costs.jsonl` (its CPU
  time, its peak memory and its wall), the CPU quota of its class in `plan.json`, and the
  `cpu_model` and `threads` its records' `cost` holds;
- **flags**, **fit-regret**: M4's and M5's flags readings, post hoc, which
  `scripts/flags_record.py` writes beside their records (`evidence/results/m4_flags.json` and
  `m5_flags.json`): each claim arm's flags against a regret above the status quo's, with the
  rule's word on each, and every in-sample R² against regret, family by rung;
- **gain**, **gain-verdict**, **gain-reliability**: M4's and M5's claim arms' stated gain against
  the gain their plans realised, read late by plan 28's honest-uplift criterion, which
  `scripts/gain_record.py` writes world by world (`evidence/results/m4_gain.json` and
  `m5_gain.json`): by family and rung, then each arm's verdict, then the stated chance of beating
  the status quo against the share of plans that did, in terciles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import textwrap
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
BENCHMARK = ROOT / "docs" / "benchmark.md"
PAGES = (README, BENCHMARK)
GIB = 2.0**30
MINUS = chr(0x2212)  # the README's minus sign
DASH = chr(0x2013)
BUILT_IN = ("status quo", "equal split")
RIVALS = ("status quo", "equal split", "meridian", "pymc-marketing", "orbit")
# The rivals as the scoreboard and the charts order them: the maintained MMMs first.
SCORED = ("meridian", "pymc-marketing", "orbit", "status quo", "equal split")
TUNED = ("meridian", "meridian tuned", "robyn", "robyn tuned")
TOOLS = ("meridian", "meridian tuned", "pymc-marketing", "orbit", "robyn", "robyn tuned")
WORDS = ("beats", "ties", "loses to", "not compared")
NAMES = {
    "status quo": "Status quo",
    "equal split": "Equal split",
    "meridian": "Meridian",
    "meridian tuned": "Meridian tuned",
    "pymc-marketing": "PyMC-Marketing",
    "orbit": "Orbit",
    "robyn": "Robyn",
    "robyn tuned": "Robyn tuned",
}
PACKAGES = {
    "meridian": "google-meridian",
    "meridian tuned": "google-meridian",
    "pymc-marketing": "pymc-marketing",
    "orbit": "orbit-ml",
}
# The settings each row of the versions table prints, by the record's arm: a label, the path of
# keys into the record's `settings` and, where the setting is read at one rung only, that rung.
Setting = tuple[str, tuple[str, ...]] | tuple[str, tuple[str, ...], int]
SETTINGS: dict[str, tuple[Setting, ...]] = {
    "margin held": (
        ("planner", ("planner",)),
        ("retentions", ("retentions",)),
        ("kernel weeks", ("kernel_length",)),
        ("AR(1) grid", ("ar",)),
        ("time guard", ("time_held",)),
    ),
    "anchored held": (
        ("planner", ("planner",)),
        ("curves", ("curve families",)),
        ("lift rows read", ("lift_rows_read",)),
        ("routes a flagged world to", ("routes_to",)),
        ("time guard", ("time_held",)),
    ),
    # Its records carry `anchored held`'s `routes_to`, but the variant plays no route (ADR 0099).
    "anchored floored": (
        ("planner", ("planner",)),
        ("curves", ("curve families",)),
        ("lift rows read", ("lift_rows_read",)),
        ("floor, a share of the least weekly spend", ("spend_floor",)),
        ("time guard", ("time_held",)),
    ),
    "stacked": (
        ("sampler", ("sampler",)),
        ("curves", ("families",)),
        ("planner", ("planner",)),
    ),
    "geo eb": (
        ("planner", ("planner",)),
        ("retentions", ("retentions",)),
        ("curvatures", ("curvatures",)),
        ("sweeps", ("sweeps",)),
    ),
    "meridian": (
        ("sampling", ("sampling",)),
        ("automatic knot selection", ("enable_aks",)),
        ("ROI prior at k = 0: loc", ("roi_prior", "loc"), 0),
        ("scale", ("roi_prior", "scale"), 0),
        ("max lag", ("max_lag",)),
        ("dtype", ("float_dtype",)),
    ),
    "meridian tuned": (
        ("sampling", ("sampling",)),
        ("automatic knot selection", ("enable_aks",)),
        ("media prior", ("configuration", "media_prior_type")),
        ("knots, weeks apart at most", ("configuration", "knot_weeks")),
        ("max lag", ("max_lag",)),
        ("dtype", ("float_dtype",)),
    ),
    "pymc-marketing": (
        ("model", ("setting",)),
        ("chains", ("chains",)),
        ("draws", ("draws",)),
        ("adstock weeks", ("l_max",)),
        ("yearly harmonics", ("yearly_seasonality",)),
    ),
    "orbit": (
        ("model", ("model",)),
        ("samples", ("num_sample",)),
        ("steps", ("num_steps",)),
        ("holdout weeks", ("holdout_weeks",)),
        ("seasonality", ("seasonality",)),
    ),
    "robyn": (
        ("ranges", ("ranges",)),
        ("iterations", ("iterations",)),
        ("trials", ("trials",)),
        ("cores", ("cores",)),
        ("date range", ("date_range",)),
        ("calibration", ("calibration_scope",)),
    ),
    "robyn tuned": (
        ("ranges", ("ranges",)),
        ("iterations", ("iterations",)),
        ("trials", ("trials",)),
        ("cores", ("cores",)),
        ("date range", ("date_range",)),
        ("calibration", ("calibration_scope",)),
        ("ts_validation", ("ts_validation",)),
    ),
}


@dataclass(frozen=True, slots=True)
class Run:
    """A scored run: its record file, its pre-registration, the run whose records it could reuse,
    the arms its claim reads with their roles, the processes that plan them, and the files of its
    flags reading and its stated-against-realised gain reading where they were written
    (`scripts/flags_record.py`, `scripts/gain_record.py`)."""

    name: str
    record: Path
    preregistration: Path
    reused_from: str
    roles: dict[str, str]
    claim_processes: frozenset[str]
    flags: Path | None = None
    gain: Path | None = None


RUNS = {
    "m3": Run(
        "M3",
        ROOT / "evidence" / "results" / "m3_record.json",
        ROOT / "scorecard" / "preregistration" / "m3.md",
        "M2",
        {
            "margin held": "the claim's arm at k = 0",
            "anchored held": "the claim's arm at the tested rung, `gs held`: its router",
            "stacked": "`gs held`'s routed plan, the Bayesian engine's",
            "geo eb": "the claim's arm on the geo families",
        },
        frozenset({"margin", "anchored", "bayes", "geo-eb"}),
    ),
    "m4": Run(
        "M4",
        ROOT / "evidence" / "results" / "m4_record.json",
        ROOT / "scorecard" / "preregistration" / "m4.md",
        "M3",
        {
            "margin held": "the claim's arm at k = 0",
            "anchored floored": "the claim's arm at the tested rung, not routed",
        },
        frozenset({"margin", "anchored"}),
        ROOT / "evidence" / "results" / "m4_flags.json",
        ROOT / "evidence" / "results" / "m4_gain.json",
    ),
    "m5": Run(
        "M5",
        ROOT / "evidence" / "results" / "m5_record.json",
        ROOT / "scorecard" / "preregistration" / "m5.md",
        "M4",
        {
            "margin held": "the claim's arm at k = 0",
            "anchored floored": "the claim's arm at the tested rung, not routed",
        },
        frozenset({"margin", "anchored"}),
        ROOT / "evidence" / "results" / "m5_flags.json",
        ROOT / "evidence" / "results" / "m5_gain.json",
    ),
}
# The runs whose verdicts the claim's tables print, in the order a family's rows are taken.
CLAIM_RUNS = ("m4", "m5", "m3")
PLANNERS = {
    "margin held": "plan_margins",
    "anchored floored": "plan_anchored_margins",
    "geo eb": "plan_pooled_geos",
}
"""Each claim arm's public planner in `mixdyn.decisions`, which plans what the arm planned
(ADR 0102); the records keep the arm's name."""
LINE = re.compile(
    r"^  family (?P<family>\d+), k = (?P<k>\d+), (?P<arm>.+?) less (?P<rival>.+?)\s{2,}"
    r"(?P<rest>.+)$"
)
NUMBER = r"[-+]\d+\.\d+"
READ = re.compile(
    rf"^(?P<mean>{NUMBER}) \[(?P<low>{NUMBER}), (?P<high>{NUMBER})\]; "
    r"(?P<within>within|not within) [\d.]+; (?P<word>beats|ties|loses to), unadjusted"
    r"(?: \(level (?P<level>[^)]+)\))?"
)
CASES = re.compile(
    r"(?P<n>\d+) complete cases, the rival failed (?P<rival_failed>\d+), "
    r"the default (?P<default_failed>\d+)"
)
CAP = re.compile(r"on its cap, (?P<cap>\d+) worlds an environment")
VERDICT = re.compile(
    r"^  family (?P<family>\d+), k = (?P<k>\d+): (?P<word>holds|not claimed)"
    r"(?: \(level (?P<level>[^;)]+))?"
)
HOLM = re.compile(
    r"^losses by Holm's step-down at familywise (?P<familywise>[\d.]+) over (?:the )?"
    r"(?P<over>\d+) (?:claimed )?comparisons(?:, the \d+ not claimed left out)?: (?P<losses>.*)$"
)
SECONDARY = re.compile(
    r"^  (?P<name>every stage of every fit past the bounds at the status quo"
    r"|at the margin [\d.]+): (?P<within>\d+) of (?P<of>\d+) claimed comparisons within; "
    r"not within: (?P<off>.*)$"
)
NAMED = re.compile(r"^family (?P<family>\d+) k (?P<k>\d+) (?P<rival>.+)$")
BLOCK = re.compile(
    r"<!-- record:(?P<name>[a-z0-9-]+) -->\n(?P<body>.*?)<!-- /record:(?P=name) -->", re.DOTALL
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- extract: reads the run where it lies ---------------------------------------------------------


def _role(name: str, declared: dict[str, dict[str, Any]]) -> str:
    """A root's role: a claim root declares the margin; a root beside one (its joined `-ts` root,
    its Robyn root) is named after it; any other root records arms beside the claim."""
    if declared[name].get("margin") is not None:
        return "claim"
    claims = [c for c, d in declared.items() if d.get("margin") is not None]
    return "beside" if any(name.startswith(f"{c}-") for c in claims) else "side"


def _named(text: str) -> list[dict[str, Any]]:
    """The comparisons a reading's list names, `family F k K RIVAL, ...`, or none."""
    if text == "none":
        return []
    found = []
    for item in text.split(", "):
        m = NAMED.match(item)
        if m is None:
            msg = f"a comparison the reader does not name: {item[:80]}"
            raise ValueError(msg)
        found.append({"family": int(m["family"]), "k": int(m["k"]), "rival": m["rival"]})
    return found


def _reading(text: str) -> dict[str, Any]:
    """The claim's comparisons and verdicts, the headline, Holm's losses and the secondary
    readings of the claimed comparisons, as the reading prints them."""
    comparisons = []
    lines = text.splitlines()
    end = next(i for i, line in enumerate(lines) if line.startswith("the claim by family"))
    for line in lines[:end]:
        m = LINE.match(line)
        if m is None:
            msg = f"a claim line the reader does not print: {line[:80]}"
            raise ValueError(msg)
        rest = m["rest"]
        read, cases, cap = READ.match(rest), CASES.search(rest), CAP.search(rest)
        if cases is None:
            msg = f"a claim line without its complete cases: {line[:80]}"
            raise ValueError(msg)
        comparisons.append(
            {
                "family": int(m["family"]),
                "k": int(m["k"]),
                "arm": m["arm"],
                "rival": m["rival"],
                "mean": read["mean"] if read else None,
                "low": read["low"] if read else None,
                "high": read["high"] if read else None,
                "within": None if read is None else read["within"] == "within",
                "word": read["word"] if read else "not compared",
                "complete": int(cases["n"]),
                "rival_failed": int(cases["rival_failed"]),
                "default_failed": int(cases["default_failed"]),
                "cap": int(cap["cap"]) if cap else None,
                "exploratory": rest.endswith("; exploratory") or "; exploratory;" in rest,
                "claimed": "not claimed" not in rest,
                "tested": "the tested rung: " in rest,
                "loss level": read["level"] if read else None,
            }
        )
    verdicts = [
        {"family": int(v["family"]), "k": int(v["k"]), "word": v["word"], "level": v["level"]}
        for v in map(VERDICT.match, lines[end:])
        if v is not None
    ]
    headline = [
        line for line in lines[end:] if re.match(r"^(no headline|the headline holds)", line)
    ]
    holm = [m for m in map(HOLM.match, lines[end:]) if m is not None]
    secondary = [m for m in map(SECONDARY.match, lines[end:]) if m is not None]
    if len(headline) != 1 or len(holm) != 1:
        msg = "a reading without one headline line and one line of Holm's losses"
        raise ValueError(msg)
    return {
        "comparisons": comparisons,
        "verdicts": verdicts,
        "headline": headline[0],
        "holm": {
            "familywise": holm[0]["familywise"],
            "over": int(holm[0]["over"]),
            "losses": _named(holm[0]["losses"]),
        },
        "secondary": {
            s["name"]: {
                "within": int(s["within"]),
                "of": int(s["of"]),
                "not within": _named(s["off"]),
            }
            for s in secondary
        },
    }


def _versions(directory: Path) -> dict[str, Any]:
    """The distinct `python`, `versions` and provenance commits over a record directory's files."""
    seen: dict[str, int] = defaultdict(int)
    for path in sorted(directory.rglob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        provenance = record.get("provenance") or {}
        key = {
            "python": record.get("python"),
            "versions": record.get("versions"),
            "commits": {
                name: {"commit": held.get("commit"), "dirty": held.get("dirty")}
                for name, held in sorted(provenance.items())
                if isinstance(held, dict) and "commit" in held
            },
            "failed": record.get("error") is not None,
        }
        seen[json.dumps(key, sort_keys=True)] += 1
    return {"directory": directory.name, "seen": dict(seen)}


def _at(settings: dict[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = settings
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _quota(classes: dict[str, Any], arm: str, root: str, role: str) -> float:
    """The CPUs a process of `arm` in `root` was given: its cost class's in the stage's plan, a
    class named for its root, or for a root beside the claim, before the arm's own."""
    name = arm.replace(" ", "-")
    held = (f"{name}@{root}", *((f"side-{name}",) if role == "side" else ()), name)
    found = next((c for c in held if c in classes), None)
    if found is None:
        msg = f"the stage's plan holds no cost class for {arm} in {root}"
        raise KeyError(msg)
    return float(classes[found]["cpus"])


def _summary(values: list[float]) -> dict[str, float]:
    return {"median": statistics.median(values), "most": max(values)}


def extract(run: Path, reading: Path, scored: Run, workers: int = 4) -> dict[str, Any]:
    roots = sorted(p.parent for p in run.glob("*/run.json"))
    declared = {r.name: json.loads((r / "run.json").read_text(encoding="utf-8")) for r in roots}
    roles = {name: _role(name, declared) for name in declared}
    reuse = json.loads((run / "reuse.json").read_text(encoding="utf-8"))
    classes = json.loads((run / "plan.json").read_text(encoding="utf-8"))["classes"]
    commits = {}
    for line in (run / "COMMITS").read_text(encoding="utf-8").splitlines():
        name, *values = line.split()
        commits[name] = values[-1]
    earlier = scored.reused_from

    processes: dict[tuple[int, str], list[dict[str, float]]] = defaultdict(list)
    side: dict[int, float] = defaultdict(float)
    cost_fields: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    reused_fields: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    settings: dict[str, dict[str, dict[str, set[int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(set))
    )
    rival_of: dict[str, set[str]] = defaultdict(set)
    sources: dict[str, dict[str, Any]] = {}
    for root in roots:
        name, run_json = root.name, declared[root.name]
        family = int(run_json["family"])
        reused = set(reuse.get(name, {}).get("tools", ()))
        sources[name] = {
            "family": family,
            "role": roles[name],
            "scores.jsonl": sha256(root / "scores.jsonl")
            if (root / "scores.jsonl").exists()
            else None,
            "logs/costs.jsonl": sha256(root / "logs" / "costs.jsonl"),
            f"reused from {earlier}": sorted(reused),
        }
        rival_of[name] = set(run_json.get("external", ()))
        for line in (root / "logs" / "costs.jsonl").read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            arm = entry["tag"]["arm"]
            processes[family, arm].append(
                {
                    "cpu_seconds": entry["cpu_usec"] / 1e6,
                    "peak_gib": entry["peak_bytes"] / GIB,
                    "wall_seconds": entry["ended"] - entry["began"],
                    "rival": arm in rival_of[name],
                    "cpus": _quota(classes, arm, name, roles[name]),
                    "rungs": len(entry["tag"]["rungs"]),
                }
            )
            if roles[name] == "side":
                side[family] += entry["cpu_usec"] / 1e6
        scores = root / "scores.jsonl"
        if not scores.exists():
            continue
        with scores.open(encoding="utf-8") as handle:
            for line in handle:
                world = json.loads(line)
                for arm, score in world["arms"].items():
                    record = score.get("record") or {}
                    cost = record.get("cost") or {}
                    held = reused_fields if arm in reused else cost_fields
                    for key in ("cpu_model", "threads"):
                        if cost.get(key) is not None:
                            held[family][key].add(str(cost[key]))
                    if arm in reused:
                        continue
                    for label, path, *rung in SETTINGS.get(arm, ()):
                        if rung and world["k"] != rung[0]:
                            continue
                        value = _at(record.get("settings") or {}, path)
                        if value is not None:
                            settings[arm][label][json.dumps(value, sort_keys=True)].add(family)

    directories = sorted(d for root in roots for d in (root / "records").iterdir() if d.is_dir())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scanned = list(pool.map(_versions, directories, chunksize=4))
    versions: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    tools = {t.replace(" ", "-"): t for t in TOOLS}
    for directory, found in zip(directories, scanned, strict=True):
        root = directory.parent.parent.name
        group = tools.get(found["directory"], "mixdyn")
        reused = group in set(reuse.get(root, {}).get("tools", ()))
        for key, count in found["seen"].items():
            held = versions[group].setdefault(
                key, {"records": 0, "families": set(), earlier: set()}
            )
            held["records"] += count
            held[earlier if reused else "families"].add(int(declared[root]["family"]))

    families: dict[str, dict[str, Any]] = {}
    for family in sorted({f for f, _ in processes}):
        rows = [p for (f, _), held in processes.items() if f == family for p in held]
        families[str(family)] = {
            "processes": len(rows),
            "core_hours": {
                "engine": sum(p["cpu_seconds"] for p in rows if not p["rival"]) / 3600.0,
                "rivals": sum(p["cpu_seconds"] for p in rows if p["rival"]) / 3600.0,
                "side": side[family] / 3600.0,
            },
            "peak_gib": _summary([p["peak_gib"] for p in rows]),
            "wall_seconds": _summary([p["wall_seconds"] for p in rows]),
            "cpu_model": sorted(cost_fields[family]["cpu_model"]),
            "threads": sorted(cost_fields[family]["threads"]),
            "reused": {
                "cpu_model": sorted(reused_fields[family]["cpu_model"]),
                "threads": sorted(reused_fields[family]["threads"]),
            },
        }
    arms: dict[str, dict[str, Any]] = {}
    for arm in sorted({a for _, a in processes}):
        rows = [p for (_, a), held in processes.items() if a == arm for p in held]
        arms[arm] = {
            "rival": any(p["rival"] for p in rows),
            "cpus": sorted({p["cpus"] for p in rows}),
            "rungs": sorted({p["rungs"] for p in rows}),
            "processes": len(rows),
            "families": sorted(f for f, a in processes if a == arm),
            "core_hours": sum(p["cpu_seconds"] for p in rows) / 3600.0,
            "peak_gib": _summary([p["peak_gib"] for p in rows]),
            "wall_seconds": _summary([p["wall_seconds"] for p in rows]),
        }
    launches = (run / "launches.log").read_text(encoding="utf-8")
    machine = re.search(r": (\d+) CPUs, (\d+) GiB;", launches)
    admitted = {int(w) for w in re.findall(r"box launch: scored, workers (\d+),", launches)}
    if machine is None or len(admitted) != 1:
        msg = "launches.log names no box, or several admissions"
        raise ValueError(msg)
    box = {
        "cpus": int(machine[1]),
        "memory_gib": int(machine[2]),
        "launches": launches.count("box launch: scored"),
        "admitted_cpus": admitted.pop(),
        "launched": re.findall(r"^(\S+) box launch: scored", launches, flags=re.MULTILINE),
    }
    text = reading.read_text(encoding="utf-8")
    return {
        "about": (
            f"{scored.name}'s record as the README prints it, written by "
            "`scripts/readme_record.py extract` from the run's records; every file it read is "
            "named by the run's root and its SHA-256."
        ),
        "commits": commits,
        "reading": {
            "command": "python -m scorecard.claim read --recorded",
            "roots": sorted(n for n, r in roles.items() if r != "side"),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            **_reading(text),
        },
        "sources": {
            "COMMITS": sha256(run / "COMMITS"),
            "plan.json": sha256(run / "plan.json"),
            "reuse.json": sha256(run / "reuse.json"),
            "launches.log": sha256(run / "launches.log"),
            "roots": sources,
        },
        "versions": {
            group: [
                {
                    **json.loads(key),
                    "records": held["records"],
                    "families": sorted(held["families"]),
                    earlier: sorted(held[earlier]),
                }
                for key, held in sorted(seen.items())
            ]
            for group, seen in sorted(versions.items())
        },
        "settings": {
            arm: {
                label: [
                    {"value": json.loads(value), "families": sorted(found)}
                    for value, found in sorted(held.items(), key=lambda v: min(v[1]))
                ]
                for label, held in labels.items()
            }
            for arm, labels in sorted(settings.items())
        },
        "compute": {"box": box, "families": families, "arms": arms},
    }


# --- render: the README's blocks from the records -------------------------------------------------

Records = dict[str, dict[str, Any]]


def _prose(text: str) -> str:
    """A generated sentence wrapped as the README's own prose is, at 100 columns."""
    return textwrap.fill(text, width=100, break_on_hyphens=False, break_long_words=False)


def _signed(value: str) -> str:
    return value.replace("-", MINUS)


def _interval(c: dict[str, Any]) -> str:
    return f"{_signed(c['mean'])} [{_signed(c['low'])}, {_signed(c['high'])}]"


def family_names(scored: Run) -> dict[int, str]:
    """Each family's name, as the run's pre-registration's table of families states it."""
    text = scored.preregistration.read_text(encoding="utf-8")
    table = text.split("## Families and environments", 1)[1].split("\n\n- ", 1)[0]
    names = {}
    for line in table.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells[0].isdigit():
            names[int(cells[0])] = cells[1]
    return names


def _rung(c: dict[str, Any]) -> str:
    return f"1{DASH}2" if c["tested"] else str(c["k"])


def _verdict_cells(record: dict[str, Any]) -> list[tuple[int, int]]:
    """The verdicts that hold, national families first and the geo families' after them."""
    comparisons = record["reading"]["comparisons"]
    arm = {(c["family"], c["k"]): c["arm"] for c in comparisons}
    held = [(v["family"], v["k"]) for v in record["reading"]["verdicts"] if v["word"] == "holds"]
    return sorted(held, key=lambda fk: (arm[fk] == "geo eb", fk))


@dataclass(frozen=True, slots=True)
class Row:
    """One family and rung of the claim: the run it was read in (a key of `RUNS`), its comparisons
    by rival and its verdict's level."""

    run: str
    family: int
    k: int
    found: dict[str, dict[str, Any]]
    level: str | None

    @property
    def first(self) -> dict[str, Any]:
        return next(iter(self.found.values()))


def _rows(records: Records, *, claimed: bool = True) -> list[Row]:
    """The claim's family-rungs: M4's and M5's verdicts that hold by family and rung, then M3's
    verdicts on the geo families, which neither later run ran. With `claimed` false, M4's and M5's
    family-rungs not claimed instead."""
    rows = []
    for run in CLAIM_RUNS:
        record = records[run]
        reading = record["reading"]
        found: dict[tuple[int, int], dict[str, dict[str, Any]]] = defaultdict(dict)
        for c in reading["comparisons"]:
            found[c["family"], c["k"]][c["rival"]] = c
        for v in sorted(reading["verdicts"], key=lambda v: (v["family"], v["k"])):
            fk = (v["family"], v["k"])
            geo = found[fk][RIVALS[0]]["arm"] == "geo eb"
            if run == "m3" and (not geo or not claimed):
                continue
            if (v["word"] == "holds") == claimed:
                held = {r: found[fk][r] for r in RIVALS}
                rows.append(Row(run, *fk, held, v["level"]))
    return sorted(rows, key=lambda r: (r.first["arm"] == "geo eb", r.family, r.k))


def family_rungs(records: Records) -> list[Row]:
    """The record's family-rungs: the claim's, and each of M4's that no run claimed, which is family
    4 at k = 0 alone (M5 claimed the other k = 0 rungs M4 did not)."""
    held = _rows(records)
    claimed = {(r.family, r.k) for r in held}
    left = [r for r in _rows(records, claimed=False) if (r.family, r.k) not in claimed]
    return sorted(held + left, key=lambda r: (r.first["arm"] == "geo eb", r.family, r.k))


def _joined(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def planner_record(records: Records, arm: str) -> str:
    """The record of `arm` that its public planner's docstring states: the family-rungs it planned
    whose verdict holds, by run, and each that does not hold, with the rivals not within δ."""
    rows = [r for r in family_rungs(records) if r.first["arm"] == arm]
    held = [r for r in _rows(records) if r.first["arm"] == arm]
    runs = [run for run in CLAIM_RUNS if any(r.run == run for r in held)]
    counts = ", ".join(f"{RUNS[run].name} {sum(r.run == run for r in held)}" for run in runs)
    said = f"within δ = 0.05 of every rival on {len(held)} of {len(rows)} family-rungs ({counts})"
    for row in (r for r in rows if r not in held):
        rivals = [NAMES[rival] for rival in RIVALS if row.found[rival]["within"] is False]
        said += f"; not within δ on family {row.family} at k = {row.k}, against {_joined(rivals)}"
    return said + "."


def _holm(records: Records, row: Row) -> set[str]:
    """The rivals Holm's step-down finds a loss to on `row`'s family and rung."""
    found = records[row.run]["reading"]["holm"]["losses"]
    return {h["rival"] for h in found if (h["family"], h["k"]) == (row.family, row.k)}


def _family(row: Row) -> str:
    return f"{row.family} {family_names(RUNS[row.run])[row.family]}"


def _compared(c: dict[str, Any], holm: set[str], *, word: bool = False) -> str:
    if c["mean"] is None:
        return f"not compared: the rival failed {c['rival_failed']}"
    notes = [c["word"]] if word else []
    if c["within"] is False:
        notes.append("not within δ")
    if c["exploratory"]:
        notes.append("exploratory")
    if c["rival"] in holm:
        notes.append("Holm's loss")
    return _interval(c) + "".join(f", {n}" for n in notes)


SAID: dict[str, Callable[[dict[str, Any]], bool]] = {
    "beats the rival": lambda c: c["word"] == "beats",
    "ties": lambda c: c["word"] == "ties",
    "loses to it, within δ": lambda c: c["word"] == "loses to" and c["within"] is True,
    "loses to it, past δ": lambda c: c["word"] == "loses to" and c["within"] is False,
    "is not compared: the rival failed": lambda c: c["mean"] is None,
}


def scoreboard(records: Records) -> str:
    """Hall's reader's word on each of the record's family-rungs, counted by rival, a loss split by
    whether it lies within δ."""
    rungs = family_rungs(records)
    head = [f"Of {len(rungs)} family-rungs, mixdyn", *(NAMES[r] for r in SCORED)]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "--:|" * len(SCORED)]
    for said, holds in SAID.items():
        counts = (sum(holds(r.found[rival]) for r in rungs) for rival in SCORED)
        lines.append(f"| {said} | " + " | ".join(map(str, counts)) + " |")
    return "\n".join(lines) + "\n"


def claim(records: Records) -> str:
    head = ["Family", "Rung", "Arm (planner)", "Run", "Worlds", "Level"]
    head += [NAMES[r] for r in RIVALS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in _rows(records):
        quo = row.found["status quo"]
        holm = _holm(records, row)
        lines.append(
            f"| {_family(row)} | {_rung(row.first)} | `{row.first['arm']}` "
            f"(`{PLANNERS[row.first['arm']]}`) | {RUNS[row.run].name} "
            f"| {quo['complete'] + quo['default_failed']} | {row.level} | "
            + " | ".join(_compared(row.found[r], holm) for r in RIVALS)
            + " |"
        )
    return "\n".join(lines) + "\n"


def _cases(c: dict[str, Any]) -> str:
    notes = []
    if c["rival_failed"]:
        notes.append(f"the rival failed {c['rival_failed']}")
    if c["default_failed"]:
        notes.append(f"the arm failed {c['default_failed']}")
    if c["exploratory"]:
        notes.append("exploratory")
    return f"{c['complete']}" + (f" ({', '.join(notes)})" if notes else "")


def cells(records: Records) -> str:
    head = ["Family", "Rung", "Arm", "Run", *(NAMES[r] for r in RIVALS)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += [
        f"| {_family(row)} | {_rung(row.first)} | `{row.first['arm']}` | {RUNS[row.run].name} "
        "| " + " | ".join(_cases(row.found[r]) for r in RIVALS) + " |"
        for row in _rows(records)
    ]
    return "\n".join(lines) + "\n"


def words(records: Records) -> str:
    """Hall's reader's words over the claim's verdicts, by run, arm and rung, for each rival."""
    groups: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for row in sorted(_rows(records), key=lambda r: CLAIM_RUNS.index(r.run)):
        groups[RUNS[row.run].name, row.first["arm"], "0" if row.k == 0 else "tested"].append(row)
    head = ["Run", "Arm", "Rung", "Verdicts", *(NAMES[r] for r in RIVALS)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (run, arm, rung), rows in groups.items():
        counts = []
        for rival in RIVALS:
            said = [r.found[rival]["word"] for r in rows]
            counts.append(", ".join(f"{w} {said.count(w)}" for w in WORDS if said.count(w)))
        lines.append(
            f"| {run} | `{arm}` | {'the tested rung' if rung == 'tested' else rung} "
            f"| {len(rows)} | " + " | ".join(counts) + " |"
        )
    return "\n".join(lines) + "\n"


def _yes(value: bool) -> str:
    return "yes" if value else "no"


def losses(records: Records) -> str:
    """Each comparison of the claim's verdicts, and of M4's rungs not claimed, that Hall's reader
    reads as a loss, that is not within δ, that is one of Holm's losses, or that is not within
    0.01 in the secondary reading."""
    head = ["Family", "Rung", "Arm", "Run", "Rival", "Mean [95 % interval]", "Hall's word"]
    head += ["Within δ = 0.05", "Holm's loss", "Within δ = 0.01"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    every = _rows(records) + _rows(records, claimed=False)
    for row in sorted(every, key=lambda r: (r.first["arm"] == "geo eb", r.family, r.k)):
        tight = records[row.run]["reading"]["secondary"]["at the margin 0.01"]["not within"]
        holm = _holm(records, row)
        for rival in RIVALS:
            c = row.found[rival]
            off = {"family": row.family, "k": row.k, "rival": rival} in tight
            if c["mean"] is None or not (
                c["word"] == "loses to" or not c["within"] or rival in holm or off
            ):
                continue
            close = _yes(not off) if c["claimed"] else "not read"
            lines.append(
                f"| {_family(row)} | {_rung(c)} | `{c['arm']}` | {RUNS[row.run].name} "
                f"| {NAMES[rival]} "
                f"| {_interval(c)} | {c['word']} | {_yes(c['within'])} | {_yes(rival in holm)} "
                f"| {close} |"
            )
    return "\n".join(lines) + "\n"


def exploratory(records: Records) -> str:
    head = ["Family", "Rung", "Arm", "Worlds", *(NAMES[r] for r in RIVALS)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in _rows(records, claimed=False):
        quo = row.found["status quo"]
        holm = _holm(records, row)
        lines.append(
            f"| {_family(row)} | {_rung(row.first)} | `{row.first['arm']}` "
            f"| {quo['complete'] + quo['default_failed']} | "
            + " | ".join(_compared(row.found[r], holm, word=True) for r in RIVALS)
            + " |"
        )
    return "\n".join(lines) + "\n"


def tuned(record: dict[str, Any]) -> str:
    names = family_names(RUNS["m3"])
    found = {(c["family"], c["k"], c["rival"]): c for c in record["reading"]["comparisons"]}
    rows = sorted(
        {(f, k) for f, k, r in found if r in ("meridian tuned", "robyn tuned")},
    )
    head = ["Family", "Rung", "Arm", *(NAMES[r] for r in TUNED)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for family, k in rows:
        first = next(found[family, k, r] for r in TUNED if (family, k, r) in found)
        text = []
        for rival in TUNED:
            c = found.get((family, k, rival))
            if c is None:
                text.append("not run")
            elif c["mean"] is None:
                text.append(f"not compared: the rival failed {c['rival_failed']}")
            else:
                note = f", {c['complete']} worlds" if rival.startswith("robyn") else ""
                text.append(f"{_interval(c)}, {c['word']}{note}")
        lines.append(
            f"| {family} {names[family]} | {_rung(first)} | `{first['arm']}` | "
            + " | ".join(text)
            + " |"
        )
    counts = []
    for rival in TUNED:
        read = [found[f, k, rival] for f, k in rows if (f, k, rival) in found]
        said = {w: sum(c["word"] == w for c in read) for w in ("beats", "ties", "loses to")}
        said["is not compared"] = sum(c["mean"] is None for c in read)
        listed = ", ".join(f"{w} on {n}" for w, n in said.items() if n)
        counts.append(f"against {NAMES[rival]} it {listed}, of {len(read)}")
    lines += ["", _prose("Over these rows the claim's arm reads: " + "; ".join(counts) + ".")]
    return "\n".join(lines) + "\n"


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, list) and value and all(v == value[0] for v in value):
        return _value(value[0])
    if isinstance(value, list):
        return ", ".join(_value(v) for v in value)
    if isinstance(value, dict):
        return ", ".join(f"{k} {_value(v)}" for k, v in value.items())
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _settings(record: dict[str, Any], arm: str) -> str:
    parts = []
    for label, found in record["settings"].get(arm, {}).items():
        values = list(dict.fromkeys(_value(f["value"]) for f in found))
        listed = values[0] if len(values) == 1 else f"{', '.join(values[:-1])} or {values[-1]}"
        parts.append(f"{label} {listed}" + (" (by family)" if len(values) > 1 else ""))
    return "; ".join(parts)


def _families(numbers: list[int]) -> str:
    return ", ".join(map(str, numbers))


def _listed(numbers: list[int]) -> str:
    return f"{'family' if len(numbers) == 1 else 'families'} {_families(numbers)}"


def _ran(e: dict[str, Any], earlier: str) -> str:
    """The families whose records hold `e`'s versions: run in this run, and reused from the
    earlier one."""
    parts = []
    if e["families"]:
        parts.append(_listed(e["families"]))
    if e[earlier]:
        parts.append(f"{earlier}'s records reused on {_families(e[earlier])}")
    return "; ".join(parts)


def _tool_role(record: dict[str, Any], tool: str) -> str:
    """A tool's role: a rival the claim reads, or one read beside it on every comparison."""
    read = [c for c in record["reading"]["comparisons"] if c["rival"] == tool]
    beside = all(c["exploratory"] for c in read)
    kind = "tuned rival" if tool.endswith("tuned") else "rival"
    return f"{kind}, read beside the claim" if beside else kind


def _failures(entries: list[dict[str, Any]], earlier: str) -> str:
    failed = [e for e in entries if e["failed"]]
    if not failed:
        return ""
    families = sorted({f for e in failed for f in (*e["families"], *e[earlier])})
    count = sum(e["records"] for e in failed)
    return f"; {count} failure records, {_listed(families)}"


def versions(record: dict[str, Any], scored: Run) -> str:
    lines = [
        "| Arm | Role | Version, as each record states it | Run with | How it was configured |",
        "|---|---|---|---|---|",
    ]
    held = record["versions"]
    arms = record["compute"]["arms"]
    earlier = scored.reused_from
    for e in (e for e in held["mixdyn"] if not e["failed"]):
        built = ", ".join(
            f"{name} at `{c['commit'][:7]}`" + (", dirty" if c["dirty"] else "")
            for name, c in e["commits"].items()
        )
        named = ", ".join(f"{k} {v}" for k, v in e["versions"].items() if k != "mixdyn")
        for arm, role in scored.roles.items():
            families = sorted(
                {
                    f
                    for found in record["settings"][arm].values()
                    for v in found
                    for f in v["families"]
                }
            )
            lines.append(
                f"| `{arm}` | {role}; {_listed(families)} | {built} "
                f"| Python {e['python']}; {named} | {_settings(record, arm)} |"
            )
        others = sorted(
            a for a, row in arms.items() if not row["rival"] and a not in scored.claim_processes
        )
        if not others:
            continue
        families = sorted({f for a in others for f in arms[a]["families"]})
        lines.append(
            f"| {', '.join(f'`{a}`' for a in others)} | the engine's other arms, recorded beside "
            f"the claim; {_listed(families)} | {built} | Python {e['python']}; {named} "
            "| each record's own settings |"
        )
    for tool in TOOLS:
        entries = held.get(tool, [])
        for e in (e for e in entries if not e["failed"]):
            found = e["versions"]
            if tool.startswith("robyn"):
                packages = found["packages"]
                version = f"Robyn {packages['Robyn']}"
                rest = (
                    f"{found['r'].split(' (')[0]}; "
                    + ", ".join(f"{k} {v}" for k, v in packages.items() if k != "Robyn")
                    + f"; Python {found['python'].split()[0]}, nevergrad {found['nevergrad']}, "
                    f"numpy {found['numpy']}"
                )
            else:
                package = PACKAGES[tool]
                version = f"{NAMES[tool].removesuffix(' tuned')} {found[package]}"
                rest = f"Python {e['python']}; " + ", ".join(
                    f"{k} {v}" for k, v in found.items() if k != package
                )
            lines.append(
                f"| {NAMES[tool]} | {_tool_role(record, tool)}; {_ran(e, earlier)}"
                f"{_failures(entries, earlier)} | {version} | {rest} | {_settings(record, tool)} |"
            )
    return "\n".join(lines) + "\n"


def _hours(value: float) -> str:
    return f"{value:,.1f}".replace(",", " ")


def _count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _wall(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 600 else f"{seconds / 60:.0f} min"


def compute(record: dict[str, Any], scored: Run) -> str:
    names = family_names(scored)
    families, arms, box = (record["compute"][k] for k in ("families", "arms", "box"))
    launched = (
        "It was launched once, and no spot interruption stopped it."
        if box["launches"] == 1
        else f"It was launched {box['launches']} times: the stage resumed after each of "
        f"{box['launches'] - 1} spot interruptions."
    )
    lines = [
        _prose(
            f"One box of {box['cpus']} CPUs and {box['memory_gib']} GiB ran every process, "
            f"admitting up to {box['admitted_cpus']} CPUs of quota at a time. {launched}"
        ),
        "",
        "| Family | CPU model | Threads | Processes | Peak memory a process, median / most "
        "| Wall a process, median / most | Core-hours: engine | rivals | all |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    total = {"engine": 0.0, "rivals": 0.0, "processes": 0}
    for family, row in families.items():
        hours = row["core_hours"]
        total["engine"] += hours["engine"]
        total["rivals"] += hours["rivals"]
        total["processes"] += row["processes"]
        peak, wall = row["peak_gib"], row["wall_seconds"]
        lines.append(
            f"| {family} {names[int(family)]} | {', '.join(row['cpu_model'])} "
            f"| {', '.join(row['threads'])} | {_count(row['processes'])} "
            f"| {peak['median']:.2f} / {peak['most']:.2f} GiB "
            f"| {_wall(wall['median'])} / {_wall(wall['most'])} "
            f"| {_hours(hours['engine'])} | {_hours(hours['rivals'])} "
            f"| {_hours(hours['engine'] + hours['rivals'])} |"
        )
    lines.append(
        f"| all | | | {_count(total['processes'])} | | | {_hours(total['engine'])} "
        f"| {_hours(total['rivals'])} | {_hours(total['engine'] + total['rivals'])} |"
    )
    lines += [
        "",
        "| Arm | Role | CPU quota | Rungs a process | Families | Processes "
        "| Peak memory a process, median / most | Wall a process, median / most | Core-hours |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, row in sorted(arms.items(), key=lambda a: -a[1]["core_hours"]):
        peak, wall = row["peak_gib"], row["wall_seconds"]
        lines.append(
            f"| `{arm}` | {'rival' if row['rival'] else 'engine'} "
            f"| {', '.join(f'{c:g}' for c in row['cpus'])} "
            f"| {' or '.join(map(str, row['rungs']))} "
            f"| {_families(row['families'])} | {_count(row['processes'])} "
            f"| {peak['median']:.2f} / {peak['most']:.2f} GiB "
            f"| {_wall(wall['median'])} / {_wall(wall['most'])} | {_hours(row['core_hours'])} |"
        )
    reused = {
        f: row["reused"]["cpu_model"] for f, row in families.items() if row["reused"]["cpu_model"]
    }
    side = {
        f: row["core_hours"]["side"] for f, row in families.items() if row["core_hours"]["side"]
    }
    notes = []
    if reused:
        models = sorted({m for held in reused.values() for m in held})
        notes.append(
            f"Families {_families([int(f) for f in reused])} read the rivals' records of "
            f"{scored.reused_from}, whose compute is not counted here; those records name "
            f"{', '.join(models)}."
        )
    if side:
        notes.append(
            "The engine's core-hours include the arms recorded beside the claim, read by no "
            "comparison: " + ", ".join(f"{_hours(h)} on family {f}" for f, h in side.items()) + "."
        )
    return "\n".join(lines) + "\n" + ("\n" + _prose(" ".join(notes)) + "\n" if notes else "")


# --- the flags reading, post hoc: written by scripts/flags_record.py ------------------------------

CHANNEL = "<channel>"  # `scorecard.flags.CHANNEL`: where a channel's flag names its channel
RESIDUE = 1e-9
"""The share of a plan's spend out of range below which a flag above 0 is rounding, not a plan
outside the logged range: `out_of_range` reads with no tolerance."""


def _flag_reads(records: Records) -> list[tuple[str, dict[str, Any]]]:
    """Each run's flags reading by family and rung: every run's reads at k = 0, then at the tested
    rung, the runs in the order the claim's tables take them."""
    found = [
        (run, read)
        for run in CLAIM_RUNS
        if RUNS[run].flags is not None
        for read in records[run]["flags"]["reads"]
    ]
    return sorted(
        found, key=lambda f: (f[1]["k"] > 0, CLAIM_RUNS.index(f[0]), f[1]["family"], f[1]["k"])
    )


def _flag_word(row: dict[str, Any]) -> str:
    """The rule's word on a flag: dropped below 0.5, staying where its interval lies above 0.5,
    not shown to tell the outcomes apart where the interval holds 0.5, and not read without an
    AUROC."""
    if "unread" in row:
        return "not read"
    if row["auroc"] < 0.5:
        return "dropped"
    return "stays" if row["low"] > 0.5 else "not shown"


def _flag_cell(row: dict[str, Any] | None) -> str:
    if row is None:
        return "not recorded"
    above = f"above 0 on {row['above_zero']}"
    if row["flag"].endswith("out of range") and 0.0 < row["largest"] < RESIDUE:
        above += f", by at most {row['largest']:.1e} (a)"
    if "unread" in row:
        reasons = [
            f"one value, {row['largest']:g} on every world" if r == "one value" else r
            for r in row["unread"]
        ]
        shown = f"not read: {'; '.join(reasons)}"
        return shown if "one value" in row["unread"] else f"{shown}; {above}"
    return f"{row['auroc']:.3f} [{row['low']:.3f}, {row['high']:.3f}], {_flag_word(row)}; {above}"


def flag_table(records: Records) -> str:
    """Each claim arm's flags read as classifiers of a regret above the status quo's, by run,
    family and rung, with the rule's word on each and, below, the words counted by arm and flag."""
    reads = _flag_reads(records)
    names = sorted(
        {row["flag"] for _, read in reads for row in read["flags"]},
        key=lambda n: (n.replace(f"{CHANNEL} ", ""), n.startswith(CHANNEL)),
    )
    head = ["Run", "Family", "Rung", "Arm", "Worlds", "Regret above the status quo's"]
    head += [f"`{n}`" for n in names]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    residue = False
    for run, read in reads:
        rows = {row["flag"]: row for row in read["flags"]}
        counted = {(row["units"], row["with_outcome"]) for row in rows.values()}
        if len(counted) != 1:
            msg = f"{run} family {read['family']} k {read['k']}: its flags count apart {counted}"
            raise ValueError(msg)
        units, bad = counted.pop()
        unclaimed = {
            (v["family"], v["k"])
            for v in records[run]["reading"]["verdicts"]
            if v["word"] == "not claimed"
        }
        rung = str(read["k"]) + (
            ", not claimed" if (read["family"], read["k"]) in unclaimed else ""
        )
        cells = [_flag_cell(rows.get(n)) for n in names]
        residue = residue or any(c.endswith("(a)") for c in cells)
        lines.append(
            f"| {RUNS[run].name} | {read['family']} {family_names(RUNS[run])[read['family']]} "
            f"| {rung} | `{read['arm']}` | {read['worlds']} "
            f"| {bad} of {units} ({100.0 * bad / units:.0f} %) | " + " | ".join(cells) + " |"
        )
    said = []
    for arm in dict.fromkeys(read["arm"] for _, read in reads):
        counted: dict[tuple[int, ...], list[str]] = defaultdict(list)
        for name in names:
            rows = [
                row
                for _, read in reads
                if read["arm"] == arm
                for row in read["flags"]
                if row["flag"] == name
            ]
            words = [_flag_word(row) for row in rows]
            below = sum(1 for row in rows if "high" in row and row["high"] < 0.5)
            counts = (len(rows), len(rows) - words.count("not read"))
            counts += (
                words.count("stays"),
                words.count("dropped"),
                words.count("not shown"),
                below,
            )
            counted[counts].append(f"`{name}`")
        for (rows, read, stays, dropped, shown, below), flagged in counted.items():
            alike = " and ".join(flagged) + (" alike" if len(flagged) > 1 else "")
            each = "each" if len(flagged) > 1 else "it"
            said.append(
                f"`{arm}`, {alike}: read on {read} of {rows} family-rungs; {each} stays on "
                f"{stays}, is dropped on {dropped} ({below} with the whole interval below 0.5) "
                f"and is not shown to tell the outcomes apart on {shown}."
            )
    lines += ["", _prose(" ".join(said))]
    if residue:
        lines += [
            "",
            _prose(
                "(a) Above 0 by no more than the share of the plan's spend shown: rounding, not a "
                "plan outside the logged range. `out_of_range` reads with no tolerance."
            ),
        ]
    return "\n".join(lines) + "\n"


def _rho(value: float) -> str:
    return _signed(f"{value:+.3f}")


def _place(run: str, read: dict[str, Any]) -> str:
    return f"{RUNS[run].name} family {read['family']}, k = {read['k']}"


def fit_table(records: Records) -> str:
    """Every in-sample R² the runs' records hold, its rank correlation with the plan's regret per
    euro by run, family and rung, and below, each R²'s intervals counted by where they lie."""
    reads = _flag_reads(records)
    fits = sorted(
        {(f["arm"], f["key"]) for _, read in reads for f in read["fits"]},
        key=lambda f: (f[0] not in NAMES, f),
    )
    named = [f"{NAMES.get(arm, f'`{arm}`')} `{key}`" for arm, key in fits]
    head = ["Run", "Family", "Rung", "Worlds", *named]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    held: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for run, read in reads:
        found = {(f["arm"], f["key"]): f for f in read["fits"]}
        cells = []
        for arm, key in fits:
            f = found.get((arm, key))
            if f is not None:
                held[arm, key].append((_place(run, read), f))
                worlds = f", {f['worlds']} worlds" if f["worlds"] != read["worlds"] else ""
                cells.append(f"{_rho(f['rho'])} [{_rho(f['low'])}, {_rho(f['high'])}]{worlds}")
            elif arm not in read["failed"]:
                cells.append("not run")
            elif read["failed"][arm] == read["worlds"]:
                cells.append("failed on every world")
            else:
                cells.append("no R²")
        lines.append(
            f"| {RUNS[run].name} | {read['family']} {family_names(RUNS[run])[read['family']]} "
            f"| {read['k']} | {read['worlds']} | " + " | ".join(cells) + " |"
        )
    said = []
    for (arm, key), name in zip(fits, named, strict=True):
        found = held[arm, key]
        below = sum(1 for _, f in found if f["high"] < 0.0)
        above = sum(1 for _, f in found if f["low"] > 0.0)
        low = min(found, key=lambda pf: pf[1]["rho"])
        high = max(found, key=lambda pf: pf[1]["rho"])
        said.append(
            f"{name} is read on {len(found)} family-rungs: its interval lies below 0 on {below}, "
            f"above 0 on {above} and holds 0 on {len(found) - below - above}; its correlation runs "
            f"from {_rho(low[1]['rho'])} ({low[0]}) to {_rho(high[1]['rho'])} ({high[0]})."
        )
    lines += ["", _prose(" ".join(said))]
    return "\n".join(lines) + "\n"


# --- the stated gain against the realised gain, read late: written by scripts/gain_record.py ---

GAIN_RUNS = ("m4", "m5")
COVERAGE = (0.88, 0.95)
"""Plan 28's honest-uplift band, fixed on 2026-10-03: the share of worlds whose realised gain the
claim's 90 % gain interval must hold."""
GAIN_LEVEL = 0.95
"""The level of the mean uplift's interval and of every share's."""
UPLIFT, COVERED, Z, BEATS, ABOVE = range(5)
"""The columns of a world's row in `scripts/gain_record.py`'s reading."""


def hall_interval(x: list[float], level: float = GAIN_LEVEL) -> tuple[float, float]:
    """The central `level` interval of the mean of `x` by Hall's (1992) transform, the inverse of
    the bench's one-look reader (`causaldyn_bench.scorecard.gate.hall`): the means whose
    studentised statistic `T`, read through `g(T) = T + c T^2 + c^2 T^3 / 3 + c / 2`,
    `c = skew / (3 sqrt(n))`, lies within the normal's central `level`, the standard deviation and
    the skewness on divisor `n`. Where `x` does not spread, its mean at both ends."""
    n = len(x)
    mean = math.fsum(x) / n
    sigma = math.sqrt(math.fsum((v - mean) ** 2 for v in x) / n)
    if sigma == 0.0:
        return mean, mean
    c = math.fsum((v - mean) ** 3 for v in x) / n / sigma**3 / (3.0 * math.sqrt(n))
    z = NormalDist().inv_cdf((1.0 + level) / 2.0)

    def inverse(y: float) -> float:
        return y if c == 0.0 else (math.cbrt(1.0 + 3.0 * c * (y - c / 2.0)) - 1.0) / c

    se = sigma / math.sqrt(n)
    return mean - se * inverse(z), mean - se * inverse(-z)


def clopper_pearson(k: int, n: int, level: float = GAIN_LEVEL) -> tuple[float, float]:
    """The central `level` Clopper-Pearson interval of a share of `k` in `n`."""
    # Imported here so that `extract`, which reads the records, runs on the standard library alone.
    from scipy import stats

    tail = (1.0 - level) / 2.0
    low = float(stats.beta.ppf(tail, k, n - k + 1)) if k > 0 else 0.0
    high = float(stats.beta.ppf(1.0 - tail, k + 1, n - k)) if k < n else 1.0
    return low, high


@dataclass(frozen=True, slots=True)
class Honesty:
    """The honest-uplift reading of some worlds of one arm: the worlds and those whose plan was the
    status quo; the mean uplift a euro with Hall's interval; the worlds whose realised gain the
    stated interval held, over all worlds and over those whose plan moved; and plan 28's word."""

    worlds: int
    quo: int
    mean: float
    low: float
    high: float
    covered: int
    covered_moved: int

    @classmethod
    def of(cls, rows: list[list[Any]]) -> Honesty:
        uplift = [float(r[UPLIFT]) for r in rows]
        moved = [r for r in rows if r[Z] is not None]
        low, high = hall_interval(uplift)
        return cls(
            len(rows),
            len(rows) - len(moved),
            math.fsum(uplift) / len(uplift),
            low,
            high,
            sum(1 for r in rows if r[COVERED]),
            sum(1 for r in moved if r[COVERED]),
        )

    @property
    def share(self) -> float:
        return self.covered / self.worlds

    @property
    def unbiased(self) -> bool:
        return self.low <= 0.0 <= self.high

    @property
    def calibrated(self) -> bool:
        return COVERAGE[0] <= self.share <= COVERAGE[1]

    @property
    def word(self) -> str:
        if self.unbiased and self.calibrated:
            return "passes"
        failed = [] if self.unbiased else ["the bias"]
        failed += [] if self.calibrated else ["the coverage"]
        return "fails on " + " and ".join(failed)


def _gain_reads(records: Records) -> list[tuple[str, dict[str, Any]]]:
    """Each run's gain reading by family and rung, in the order of the flags table."""
    found = [(run, read) for run in GAIN_RUNS for read in records[run]["gain"]["reads"]]
    return sorted(
        found, key=lambda f: (f[1]["k"] > 0, CLAIM_RUNS.index(f[0]), f[1]["family"], f[1]["k"])
    )


def gain_arms(records: Records) -> list[str]:
    """The claim arms the gain readings read, in the order they first appear."""
    return list(dict.fromkeys(read["arm"] for _, read in _gain_reads(records)))


def _uplift(h: Honesty) -> str:
    return _signed(f"{h.mean:+.4f} [{h.low:+.4f}, {h.high:+.4f}]")


def _share(k: int, n: int) -> str:
    if n == 0:
        return "no world"
    low, high = clopper_pearson(k, n)
    return f"{k} of {n}, {k / n:.3f} [{low:.3f}, {high:.3f}]"


def _probability(rows: list[list[Any]]) -> list[float]:
    """Each moved plan's stated chance of beating the status quo, Phi of its stated gain over its
    spread."""
    return [NormalDist().cdf(r[Z]) for r in rows if r[Z] is not None]


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def gain_table(records: Records) -> str:
    """Each claim arm's stated gain against its realised gain, by run, family and rung: the mean
    uplift with Hall's interval, the worlds the stated interval covered with Clopper and Pearson's,
    the plans that were the status quo, the stated and the realised chance of beating the status
    quo, the stated gain's AUROC against a regret above the status quo's, and plan 28's word."""
    head = [
        "Run",
        "Family",
        "Rung",
        "Arm",
        "Worlds",
        "Status quo plans",
        "Mean uplift a euro [95 % interval]",
        "Covered [95 % interval]",
        "Stated chance of beating the status quo, mean",
        "Plans that beat it [95 % interval]",
        "AUROC against regret above the status quo's",
        "Plan 28's word",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for run, read in _gain_reads(records):
        rows = read["rows"]
        h = Honesty.of(rows)
        moved = [r for r in rows if r[Z] is not None]
        stated = f"{_mean(_probability(rows)):.3f}" if moved else "no plan moved"
        a = read["stated_auroc"]
        auroc = (
            f"not read: {'; '.join(a['unread'])}"
            if "unread" in a
            else f"{a['auroc']:.3f} [{a['low']:.3f}, {a['high']:.3f}]"
        )
        lines.append(
            f"| {RUNS[run].name} | {read['family']} {family_names(RUNS[run])[read['family']]} "
            f"| {read['k']} | `{read['arm']}` | {read['worlds']} | {h.quo} | {_uplift(h)} "
            f"| {_share(h.covered, h.worlds)} | {stated} "
            f"| {_share(sum(1 for r in moved if r[BEATS]), len(moved))} | {auroc} | {h.word} |"
        )
    said = []
    for arm in gain_arms(records):
        reads = [read for _, read in _gain_reads(records) if read["arm"] == arm]
        words = [Honesty.of(read["rows"]).word for read in reads]
        aurocs = [read["stated_auroc"] for read in reads if "auroc" in read["stated_auroc"]]
        said.append(
            f"`{arm}`: plan 28's rule passes on {words.count('passes')} of {len(reads)} "
            f"family-rungs; the stated gain's AUROC is read on {len(aurocs)}, its interval above "
            f"0.5 on {sum(1 for a in aurocs if a['low'] > 0.5)}."
        )
    return "\n".join([*lines, "", _prose(" ".join(said))]) + "\n"


def gain_verdict(records: Records, arm: str, runs: tuple[str, ...] = GAIN_RUNS) -> Honesty:
    """Plan 28's honest-uplift reading of `arm` over every world it planned in `runs`."""
    reads = [read for run, read in _gain_reads(records) if run in runs and read["arm"] == arm]
    return Honesty.of([row for read in reads for row in read["rows"]])


def gain_verdicts(records: Records) -> str:
    """Plan 28's honest-uplift verdict on each claim arm, over each run's worlds and both runs'."""
    head = [
        "Arm",
        "Run",
        "Family-rungs",
        "Worlds",
        "Status quo plans",
        "Mean uplift a euro [95 % interval]",
        "Covered [95 % interval]",
        "Covered where the plan moved [95 % interval]",
        "Verdict",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    said = []
    for arm in gain_arms(records):
        for runs in [*((run,) for run in GAIN_RUNS), GAIN_RUNS]:
            reads = [r for run, r in _gain_reads(records) if run in runs and r["arm"] == arm]
            h = gain_verdict(records, arm, runs)
            named = " and ".join(RUNS[run].name for run in runs)
            lines.append(
                f"| `{arm}` | {named} | {len(reads)} | {h.worlds} | {h.quo} | {_uplift(h)} "
                f"| {_share(h.covered, h.worlds)} | {_share(h.covered_moved, h.worlds - h.quo)} "
                f"| {h.word} |"
            )
        each = [f"{RUNS[run].name} {gain_verdict(records, arm, (run,)).word}" for run in GAIN_RUNS]
        reads = [read for _, read in _gain_reads(records) if read["arm"] == arm]
        passing = sum(1 for read in reads if Honesty.of(read["rows"]).word == "passes")
        said.append(
            f"`{arm}` {gain_verdict(records, arm).word} over both runs' worlds; run by run, "
            f"{_joined(each)}; family-rung by family-rung, it passes on {passing} of {len(reads)}."
        )
    return "\n".join([*lines, "", _prose(" ".join(said))]) + "\n"


def terciles(rows: list[list[Any]]) -> list[list[list[Any]]]:
    """`rows` in three parts by their stated gain over its spread, as equal as their count allows,
    the larger parts first; rows of one value keep their order."""
    ordered = sorted(rows, key=lambda r: r[Z])
    size, extra = divmod(len(ordered), 3)
    ends = [0]
    for t in range(3):
        ends.append(ends[-1] + size + (t < extra))
    return [ordered[ends[t] : ends[t + 1]] for t in range(3)]


def gain_reliability(records: Records) -> str:
    """Each claim arm's stated chance of beating the status quo against the share of its plans that
    did, in terciles of the stated chance over every world of both runs where its plan moved."""
    head = ["Arm", "Tercile", "Worlds", "Stated chance, range", "Stated chance, mean"]
    head += ["Plans that beat the status quo [95 % interval]"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for arm in gain_arms(records):
        moved = [
            row
            for _, read in _gain_reads(records)
            if read["arm"] == arm
            for row in read["rows"]
            if row[Z] is not None
        ]
        for t, rows in enumerate(terciles(moved), start=1):
            p = _probability(rows)
            lines.append(
                f"| `{arm}` | {t} | {len(rows)} | {min(p):.3f}{DASH}{max(p):.3f} "
                f"| {_mean(p):.3f} | {_share(sum(1 for r in rows if r[BEATS]), len(rows))} |"
            )
    return "\n".join(lines) + "\n"


def interval_coverage(records: Records) -> str:
    """The coverage of the claim's gain interval that `MarginPlan`'s docstring states."""
    said = [
        f"{h.covered} of {h.worlds} worlds ({h.share:.3f}) as `{arm}`"
        for arm in gain_arms(records)
        for h in [gain_verdict(records, arm)]
    ]
    return (
        "Read late on M4's and M5's records, the interval held the realised gain on "
        f"{_joined(said)}, against the {COVERAGE[0]} to {COVERAGE[1]} plan 28 asks "
        "(`docs/benchmark.md`); it is not recalibrated to them."
    )


RENDERERS: dict[str, Callable[[Records], str]] = {
    "scoreboard": scoreboard,
    "claim": claim,
    "cells": cells,
    "words": words,
    "losses": losses,
    "exploratory": exploratory,
    "m4-versions": lambda records: versions(records["m4"], RUNS["m4"]),
    "m5-versions": lambda records: versions(records["m5"], RUNS["m5"]),
    "m4-compute": lambda records: compute(records["m4"], RUNS["m4"]),
    "m5-compute": lambda records: compute(records["m5"], RUNS["m5"]),
    "tuned": lambda records: tuned(records["m3"]),
    "versions": lambda records: versions(records["m3"], RUNS["m3"]),
    "compute": lambda records: compute(records["m3"], RUNS["m3"]),
    "flags": flag_table,
    "fit-regret": fit_table,
    "gain": gain_table,
    "gain-verdict": gain_verdicts,
    "gain-reliability": gain_reliability,
}


def records() -> Records:
    """Each run's record, as `extract` wrote it, with its flags reading under `flags` and its
    stated-against-realised gain reading under `gain` where `scripts/flags_record.py` and
    `scripts/gain_record.py` wrote them."""
    held = {}
    for run, s in RUNS.items():
        held[run] = json.loads(s.record.read_text(encoding="utf-8"))
        if s.flags is not None:
            held[run]["flags"] = json.loads(s.flags.read_text(encoding="utf-8"))
        if s.gain is not None:
            held[run]["gain"] = json.loads(s.gain.read_text(encoding="utf-8"))
    return held


def render(held: Records) -> dict[str, str]:
    """Each block the README holds, as this script writes it from the runs' records."""
    return {name: write(held) for name, write in RENDERERS.items()}


def blocks(text: str) -> dict[str, str]:
    """Each generated block of `text`, by its name."""
    return {m["name"]: m["body"] for m in BLOCK.finditer(text)}


def rewrite(text: str, written: dict[str, str]) -> str:
    def replace(m: re.Match[str]) -> str:
        name = m["name"]
        return f"<!-- record:{name} -->\n{written[name]}<!-- /record:{name} -->"

    return BLOCK.sub(replace, text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command")
    take = commands.add_parser("extract", help="read one run's records into its record file")
    take.add_argument("--run", choices=sorted(RUNS), required=True)
    take.add_argument("run_directory", type=Path, metavar="run")
    take.add_argument("reading", type=Path)
    take.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.command == "extract":
        scored = RUNS[args.run]
        record = extract(args.run_directory, args.reading, scored, args.workers)
        text = json.dumps(record, indent=1, ensure_ascii=False) + "\n"
        scored.record.write_text(text, encoding="utf-8")
        return 0
    held = {page: page.read_text(encoding="utf-8") for page in PAGES}
    missing = sorted(set(RENDERERS) - {name for text in held.values() for name in blocks(text)})
    if missing:
        print(f"no page holds a block for {', '.join(missing)}", file=sys.stderr)
        return 1
    written = render(records())
    for page, text in held.items():
        page.write_text(rewrite(text, written), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
