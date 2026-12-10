"""Write a scored run's reading of the claim planners' stated gain against the gain their plans
realised: world by world, each claim arm's `uplift` and `covered` as the bench scored them, the
gain it stated in units of its spread, and whether its plan beat the status quo; and, family by
rung, the stated gain's AUROC against a plan's regret above the status quo's (`scorecard.flags`),
for the benchmark page.

The criterion is plan 28's honest-uplift axis, fixed on 2026-10-03, before M2 ran: the mean of the
claimed gain less the realised one, per euro, has an interval that holds 0, and the claim's 90 %
gain interval holds the realised gain on 0.88 to 0.95 of worlds. It was read late, after M4's and
M5's verdicts, and no threshold was tuned to the records. It changes no verdict of the claim.

The records are not in this repository, so it runs in two steps, the first once for each run:

    PYTHONPATH=<causaldyn-bench>/src:. uv run python scripts/gain_record.py --run m5 STAGE
    uv run python scripts/readme_record.py

STAGE is the scored stage's directory, as `flags_record.py` reads it: each root that declares the
claim's margin, its joined root's arms joined (`scorecard.claim.read_run`), a family's roots
together, each rung over the look every environment holds whole. At each rung it reads the claim's
arm there, the run's default at k = 0 and its default above 0 at the rung above. A world's row is
`[uplift, covered, z, beats, above]`:

* `uplift`, the stated gain less the realised one per euro of the budget, and `covered`, whether
  the stated interval holds the realised gain, both the bench's
  (`causaldyn_bench.scorecard.scoring`);
* `z`, the stated gain over the standard deviation its central normal interval implies, so the
  stated probability that the plan improves on the status quo is Phi(z); None where the plan is
  the status quo, its gain and interval 0;
* `beats`, whether the plan's realised gain is above 0: its regret below the status quo's on the
  path the bench reads the gain on;
* `above`, whether the plan's regret is above the status quo's on the expected path, the outcome
  `scorecard.flags` reads.

A world whose plan failed has no row and is counted. It writes `evidence/results/m5_gain.json`
(`--run m4`: `m4_gain.json`), with the SHA-256 of each root's `scores.jsonl` and of
`scorecard/flags.py`, and no path; the second command writes the page's blocks from it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import TYPE_CHECKING, Any

import numpy as np
from causaldyn_bench.scorecard.scoring import BUILT_IN, look

from scorecard import claim, flags
from scorecard.layout import Layout
from scorecard.report import whole

if TYPE_CHECKING:
    from causaldyn_bench.scorecard.scoring import ArmScore, WorldRecord

    from scorecard.layout import Declaration

ROOT = Path(__file__).resolve().parent.parent
RUNS = {"m4": "M4", "m5": "M5"}
CRITERION = "2026-10-03"
"""The day plan 28 fixed the honest-uplift criterion, before M2 ran."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def written(run: str) -> Path:
    return ROOT / "evidence" / "results" / f"{run}_gain.json"


def _arm(declarations: list[Declaration], k: int) -> str:
    """The claim's arm at rung `k`, one for every root of the family that holds the rung."""
    arms = {d.default if k == 0 else d.default_above_0 for d in declarations if k in d.rungs}
    if len(arms) != 1 or None in arms:
        msg = f"the family's roots declare {sorted(map(str, arms))} as the claim's arm at k = {k}"
        raise ValueError(msg)
    return str(arms.pop())


def stated(score: ArmScore) -> float | None:
    """The stated gain over the standard deviation of its central normal interval at the record's
    level; None where the plan is the status quo, its gain and interval 0.

    Raises:
        ValueError: on an interval not centred on the gain, or of width 0 about a gain not 0.
    """
    gain = float(score.record["gain"])
    low, high = map(float, score.record["gain_interval"])
    if gain == 0.0 and low == high == 0.0:
        return None
    if not low < high or not np.isclose(gain - low, high - gain, rtol=1e-9, atol=0.0):
        msg = f"a stated gain {gain} with the interval [{low}, {high}] is not a normal interval's"
        raise ValueError(msg)
    z = NormalDist().inv_cdf((1.0 + float(score.record["settings"]["gain_level"])) / 2.0)
    return gain / ((high - low) / (2.0 * z))


def _row(record: WorldRecord, score: ArmScore) -> list[Any]:
    quo = record.arms[BUILT_IN[0]]
    if score.realised is None:
        realised = quo.regret - score.regret
    else:
        if quo.realised is None:
            raise ValueError("the plan's regret is read on a realised path the status quo's is not")
        realised = quo.realised - score.realised
    return [score.uplift, score.covered, stated(score), realised > 0.0, score.regret > quo.regret]


def _reading(
    family: int, k: int, held: list[tuple[Path, Declaration]], records: list[WorldRecord]
) -> dict[str, Any]:
    at = [r for r in records if r.k == k]
    worlds = look(at, whole(at))
    arm = _arm([d for _, d in held], k)
    levels = {r.arms[arm].record["settings"]["gain_level"] for r in worlds}
    if len(levels) != 1:
        raise ValueError(f"family {family} k {k}: `{arm}` states its gain at levels {levels}")
    rows, place = [], []
    for w, r in enumerate(worlds):
        score = r.arms[arm]
        if score.failure is None:
            rows.append(_row(r, score))
            place.append(w)
    moved = [(w, row) for w, row in zip(place, rows, strict=True) if row[2] is not None]
    units = flags.Units(
        np.array([w for w, _ in moved], dtype=np.int64),
        np.array([-row[2] for _, row in moved], dtype=float),
        np.array([row[4] for _, row in moved], dtype=bool),
    )
    found = None
    if moved and units.outcome.any() and not units.outcome.all():
        found = flags.scored(units, flags.resamples(len(worlds)))
        if found is None:
            msg = f"family {family} k {k}: `{arm}` states one gain over its spread on every world"
            raise ValueError(msg)
    auroc: dict[str, Any]
    if found is not None:
        auroc = {"auroc": found.value, "low": found.low, "high": found.high}
    elif not moved:
        auroc = {"unread": ["no plan moved"]}
    else:
        auroc = {"unread": ["one outcome"]}
    roots = [root.name for root, d in held if k in d.rungs]
    roots += [root.name + d.joined for root, d in held if k in d.rungs and k > 0 and d.joined]
    return {
        "family": family,
        "k": k,
        "arm": arm,
        "roots": sorted(roots),
        "worlds": len(worlds),
        "failed": len(worlds) - len(rows),
        "level": levels.pop(),
        "stated_auroc": auroc,
        "rows": rows,
    }


def extract(stage: Path, run: str) -> dict[str, Any]:
    """The stated-against-realised gain reading of the scored run under `stage` (see the
    module)."""
    families: dict[int, list[tuple[Path, Declaration]]] = defaultdict(list)
    for root in sorted(p.parent for p in stage.glob("*/run.json")):
        d = Layout(root).read()
        if d.margin is not None:
            families[d.family].append((root, d))
    sources: dict[str, dict[str, str]] = {}
    reads = []
    for family, held in sorted(families.items()):
        records: list[WorldRecord] = []
        for root, d in held:
            records += claim.read_run(root)[1]
            sources[root.name] = {"scores.jsonl": sha256(root / "scores.jsonl")}
            if d.joined is not None:
                joined = root.with_name(root.name + d.joined)
                sources[joined.name] = {"scores.jsonl": sha256(joined / "scores.jsonl")}
        reads += [_reading(family, k, held, records) for k in sorted({r.k for r in records})]
    return {
        "about": (
            f"{RUNS[run]}'s claim arms' stated gain read against the gain their plans realised, "
            "world by world, as rows of [uplift, covered, z, beats, above], and the stated gain's "
            "AUROC against a plan's regret above the status quo's, family by rung, written by "
            "`scripts/gain_record.py` from the run's scores; each file it read is named by the "
            f"run's root and its SHA-256. The criterion was fixed on {CRITERION}, read late, and "
            "no threshold was tuned."
        ),
        "criterion": CRITERION,
        "columns": ["uplift", "covered", "z", "beats", "above"],
        "resamples": flags.RESAMPLES,
        "seed": flags.SEED,
        "auroc_level": flags.LEVEL,
        "code": {"scorecard/flags.py": sha256(ROOT / "scorecard" / "flags.py")},
        "sources": {"roots": dict(sorted(sources.items()))},
        "reads": reads,
    }


def dumps(record: dict[str, Any]) -> str:
    """`record` as JSON, indented, with each world's row on one line."""
    text = json.dumps(record, indent=1, ensure_ascii=False, allow_nan=False)
    # an item starts past the indent, so each space is the indent's or the item's, never either:
    # CodeQL's py/redos found the backtracking the other form allowed
    return (
        re.sub(
            r"\[\n\s+([^\[\]{}\s][^\[\]{}\n]*(?:,\n\s+[^\[\]{}\s][^\[\]{}\n]*)*)\n\s+\]",
            _line,
            text,
        )
        + "\n"
    )


def _line(m: re.Match[str]) -> str:
    return "[" + ", ".join(part.strip() for part in m[1].split(",\n")) + "]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", choices=sorted(RUNS), required=True)
    parser.add_argument("stage", type=Path)
    args = parser.parse_args(argv)
    written(args.run).write_text(dumps(extract(args.stage, args.run)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
