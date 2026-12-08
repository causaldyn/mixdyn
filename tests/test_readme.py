"""The README says what the engine is, how it measures up and how to start: its example runs, and
its charts are the ones `scripts/record_charts.py` draws, pinned to the release that ships them;
the scope page states what the engine does not model.

The benchmark page, `docs/benchmark.md`, holds the record of the runs the claim was read on, M4, M5
and M3's geo verdicts: it states the conflict of interest, the error bars and the losses. Its tables
of the claim, the worlds per cell, the words, the losses, the tuned rivals, the versions and the
compute, and the README's scoreboard, are the ones `scripts/readme_record.py` writes from the runs'
records (`evidence/results/m4_record.json`, `m5_record.json` and `m3_record.json`): a table typed
into one of those blocks fails here. Each cell of the claim's table and of the scoreboard is checked
against its run's reading apart from the script that writes it, and so is each count, interval and
level the prose beside the tables states. The page's post hoc reading of the diagnostics is
written the same way from `m4_flags.json` and `m5_flags.json`, which read the same `scores.jsonl`
as the runs' records; each flag's word is checked against its interval apart from the script. The
reading of the claim planners' stated gain against the realised gain is written from `m4_gain.json`
and `m5_gain.json`, world by world; each of its cells is recomputed from the worlds apart from the
script, and two of its Clopper-Pearson ends in Maxima."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import shutil
import subprocess
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

import readme_record
import record_charts
from mixdyn import decisions

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
BENCHMARK = (ROOT / "docs" / "benchmark.md").read_text(encoding="utf-8")
INDEX = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
ASSETS = ROOT / "docs" / "assets"
# A page's text with every run of whitespace one space: a phrase reads the same wherever the prose
# wraps it.
FLAT = " ".join(BENCHMARK.split())
README_FLAT = " ".join(README.split())
RECORDS = readme_record.records()
MINUS = "\u2212"


def sections(text: str) -> list[str]:
    return re.findall(r"^## (.+)$", text, flags=re.MULTILINE)


def test_the_benchmark_says_there_is_no_real_data_validation_and_names_the_protocol() -> None:
    assert "Real-data validation: none, and why" in sections(BENCHMARK)
    assert "`scripts/real_data_protocol.py`" in BENCHMARK
    assert (ROOT / "scripts" / "real_data_protocol.py").is_file()
    assert "no real data has scored it yet" in README_FLAT


def test_every_page_the_readme_points_to_exists() -> None:
    pages = ("SKILL.md", "docs/benchmark.md", "docs/adr/", "evidence/", "scorecard/arms/margin.py")
    assert [p for p in pages if f"`{p}`" not in README] == []
    assert [p for p in pages if not (ROOT / p).exists()] == []


def test_the_readme_is_short_and_the_record_is_the_benchmark_s() -> None:
    assert len(README.splitlines()) <= 150
    assert set(readme_record.blocks(README)) == {"scoreboard"}
    assert "https://causaldyn.github.io/mixdyn/benchmark/" in README
    assert "Benchmark: benchmark.md" in (ROOT / "mkdocs.yml").read_text(encoding="utf-8")


def test_reach_and_frequency_are_stated_out_of_scope() -> None:
    scope = (ROOT / "docs" / "scope.md").read_text(encoding="utf-8")
    assert "Reach and frequency" in sections(scope)
    assert "Meridian" in scope


def test_its_example_runs_and_plans_inside_its_box_at_the_budget() -> None:
    code = re.findall(r"^```python\n(.*?)^```$", README, flags=re.DOTALL | re.MULTILINE)
    assert len(code) == 1
    namespace: dict[str, object] = {"__name__": "readme"}
    exec(compile(code[0], "README.md", "exec"), namespace)
    planned: Any = namespace["plan"]
    limits: Any = namespace["limits"]
    plan = planned.spend
    low, high = (np.array([getattr(r, end) for r in limits.values()]) for end in ("least", "most"))
    budget = float(np.asarray(namespace["status_quo"]).sum())
    assert planned.record == "margin held"
    assert np.array_equal(planned.current, np.asarray(namespace["status_quo"]))
    assert np.all(low <= plan)
    assert np.all(plan <= high)
    assert abs(float(plan.sum()) - budget) <= 1e-9 * budget


def section(text: str, heading: str) -> str:
    """The text under `## heading`, up to the next heading of its level."""
    return text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]


def test_the_record_s_tables_are_the_ones_its_script_writes() -> None:
    """Run `python scripts/readme_record.py` when a record or the script changes."""
    readme, benchmark = readme_record.blocks(README), readme_record.blocks(BENCHMARK)
    assert set(readme) & set(benchmark) == set()
    assert readme | benchmark == readme_record.render(RECORDS)


def test_each_record_table_sits_in_the_section_that_names_it() -> None:
    placed = {
        "claim": "What has been measured",
        "cells": "What has been measured",
        "words": "What has been measured",
        "losses": "Where it loses",
        "exploratory": "Where it loses",
        "tuned": "The tuned rivals",
        "m4-versions": "Versions of every arm",
        "m5-versions": "Versions of every arm",
        "versions": "Versions of every arm",
        "m4-compute": "Compute",
        "m5-compute": "Compute",
        "compute": "Compute",
        "flags": "What the diagnostics tell (post hoc)",
        "fit-regret": "What the diagnostics tell (post hoc)",
        "gain": GAIN,
        "gain-verdict": GAIN,
        "gain-reliability": GAIN,
    }
    assert sorted([*placed, "scoreboard"]) == sorted(readme_record.RENDERERS)
    assert [
        b for b, h in placed.items() if f"<!-- record:{b} -->" not in section(BENCHMARK, h)
    ] == []
    assert "<!-- record:scoreboard -->" in section(README, "How it measures up")


def test_where_it_loses_sits_beside_the_claim_and_folds_nothing() -> None:
    assert (
        sections(BENCHMARK).index("Where it loses")
        == sections(BENCHMARK).index("What has been measured") + 1
    )
    assert "<details" not in README + BENCHMARK


def test_the_pages_state_the_conflict_of_interest_the_error_bars_and_the_place() -> None:
    assert "the bench that scores it" in section(BENCHMARK, "Conflict of interest")
    assert "One maintainer built both the engine and the bench that scores it." in README_FLAT
    measured = section(BENCHMARK, "What has been measured")
    assert "**The error bars.**" in measured
    assert "The variability" in measured
    assert "Where it sits" in sections(INDEX)
    assert "multi-touch attribution (MTA)" in README_FLAT
    assert "multi-touch attribution (MTA)" in " ".join(INDEX.split())


def test_best_is_said_only_where_a_claim_does_not_say_it() -> None:
    def said(text: str) -> list[str]:
        found = re.findall(r"[^.]*\bbest\b[^.]*", " ".join(text.split()), flags=re.IGNORECASE)
        return [s.strip() for s in found]

    assert said(README) == [
        "This is a non-inferiority result on simulated worlds: it does not say that mixdyn is the "
        "best MMM, and no real data has scored it yet"
    ]
    assert said(BENCHMARK) == [
        "It does not say that mixdyn is the best MMM, and it does not say that mixdyn is within δ "
        'of every maintained MMM (see "No headline" below)'
    ]


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, held in value.items():
            yield key
            yield from _strings(held)
    elif isinstance(value, list):
        for held in value:
            yield from _strings(held)


def test_the_records_name_no_local_path() -> None:
    local = re.compile(r"^[/~]|/home/|\.cache|\.internal")
    assert [s for s in _strings(RECORDS) if local.search(s)] == []


def test_the_core_hours_the_text_states_are_the_records() -> None:
    for run, record in RECORDS.items():
        hours = sum(
            f["core_hours"]["engine"] + f["core_hours"]["rivals"]
            for f in record["compute"]["families"].values()
        )
        stated = f"{round(hours):,}".replace(",", " ")
        assert f"{readme_record.RUNS[run].name} took {stated} CPU-hours" in BENCHMARK


def test_the_reader_s_lines_are_read_field_by_field() -> None:
    reading = "\n".join(
        (
            "  family 9, k = 4, geo eb less pymc-marketing         +0.0052 [+0.0016, +0.0089]; "
            "within 0.05; loses to, unadjusted (level 0.0012); 234 complete cases, the rival "
            "failed 6, the default 0; the status quo for a failed plan: +0.0031 [-0.0010, "
            "+0.0072], within; by Hall's reader, the interval Student's",
            "  family 19, k = 0, margin held less meridian tuned         not compared: the rival "
            "failed on most worlds; 0 complete cases, the rival failed 180, the default 0, not "
            "compared in flat-meta; on its cap, 60 worlds an environment; by Hall's reader, the "
            "interval Student's",
            "the claim by family and rung, each an intersection-union test:",
            "  family 9, k = 4: holds (level 1e-12; 5 rivals, each within unadjusted)",
            "  family 4, k = 0: not claimed; not claimed, predicted to fail: status quo, orbit",
            "no headline: some family or rung is not claimed whole or does not hold",
            "losses by Holm's step-down at familywise 0.025 over 7 comparisons: family 9 k 4 "
            "pymc-marketing, family 4 k 0 equal split",
            "",
            "secondary readings, reported beside the claim and never read by it:",
            "  every stage of every fit past the bounds at the status quo: 5 of 5 claimed "
            "comparisons within; not within: none",
            "  at the margin 0.01: 4 of 5 claimed comparisons within; not within: family 9 k 4 "
            "pymc-marketing",
        )
    )
    read = readme_record._reading(reading)
    first, second = read["comparisons"]
    assert (first["family"], first["k"], first["arm"], first["rival"]) == (
        9,
        4,
        "geo eb",
        "pymc-marketing",
    )
    assert (first["mean"], first["low"], first["high"], first["word"]) == (
        "+0.0052",
        "+0.0016",
        "+0.0089",
        "loses to",
    )
    assert (first["complete"], first["rival_failed"], first["cap"]) == (234, 6, None)
    assert first["loss level"] == "0.0012"
    assert (second["mean"], second["word"], second["rival_failed"], second["cap"]) == (
        None,
        "not compared",
        180,
        60,
    )
    assert second["loss level"] is None
    assert read["verdicts"] == [
        {"family": 9, "k": 4, "word": "holds", "level": "1e-12"},
        {"family": 4, "k": 0, "word": "not claimed", "level": None},
    ]
    assert read["headline"].startswith("no headline")
    assert read["holm"] == {
        "familywise": "0.025",
        "over": 7,
        "losses": [
            {"family": 9, "k": 4, "rival": "pymc-marketing"},
            {"family": 4, "k": 0, "rival": "equal split"},
        ],
    }
    # since ADR 0104 Holm's list leaves out the comparisons predicted to fail and counts them
    left_out = reading.replace(
        "over 7 comparisons:", "over the 5 claimed comparisons, the 2 not claimed left out:"
    )
    assert readme_record._reading(left_out)["holm"]["over"] == 5
    assert read["secondary"] == {
        "every stage of every fit past the bounds at the status quo": {
            "within": 5,
            "of": 5,
            "not within": [],
        },
        "at the margin 0.01": {
            "within": 4,
            "of": 5,
            "not within": [{"family": 9, "k": 4, "rival": "pymc-marketing"}],
        },
    }


def _found(run: str) -> dict[tuple[int, int, str], dict[str, Any]]:
    return {(c["family"], c["k"], c["rival"]): c for c in RECORDS[run]["reading"]["comparisons"]}


def _verdicts(run: str) -> dict[tuple[int, int], dict[str, Any]]:
    return {(v["family"], v["k"]): v for v in RECORDS[run]["reading"]["verdicts"]}


def _holds(run: str, *, geo: bool | None = None) -> list[tuple[int, int]]:
    found = _found(run)
    return [
        fk
        for fk, v in _verdicts(run).items()
        if v["word"] == "holds" and geo in (None, found[*fk, "status quo"]["arm"] == "geo eb")
    ]


def _number(text: str) -> float:
    return float(text.replace(MINUS, "-"))


def test_the_claim_s_table_reads_as_the_runs_readings() -> None:
    """Each row is a verdict that holds in the run it names, M4's, M5's or M3's on the geo
    families; its worlds are the status quo's complete cases and the arm's failures, its level the
    verdict's, and each cell the reading's comparison as printed, its Holm's loss Holm's: read
    apart from the script that writes the table."""
    runs = {s.name: run for run, s in readme_record.RUNS.items()}
    rows = readme_record.blocks(BENCHMARK)["claim"].splitlines()[2:]
    seen, off = [], []
    for line in rows:
        cells = [c.strip() for c in line.strip("|").split("|")]
        run, family = runs[cells[3]], int(cells[0].split()[0])
        rung = {"0": 0, "4": 4, "1\u20132": 1}[cells[1]]
        found, verdict = _found(run), _verdicts(run)[family, rung]
        holm = {
            (h["family"], h["k"], h["rival"]) for h in RECORDS[run]["reading"]["holm"]["losses"]
        }
        seen.append((run, family, rung))
        named = re.fullmatch(r"`(.+)` \(`(\w+)`\)", cells[2])
        assert named is not None, cells[2]
        arm, planner = named.groups()
        if not callable(getattr(decisions, planner, None)):
            off.append((family, rung, "planner"))
        quo = found[family, rung, "status quo"]
        if int(cells[4]) != quo["complete"] + quo["default_failed"]:
            off.append((family, rung, "worlds"))
        if (verdict["word"], verdict["level"]) != ("holds", cells[5]):
            off.append((family, rung, "level"))
        for rival, cell in zip(readme_record.RIVALS, cells[6:], strict=True):
            c = found[family, rung, rival]
            if c["mean"] is None:
                if not cell.startswith("not compared"):
                    off.append((family, rung, rival))
                continue
            typed = re.findall(r"[+\u2212]\d+\.\d+", cell)
            read = [float(c[k]) for k in ("mean", "low", "high")]
            if [_number(t) for t in typed] != read or c["arm"] != arm:
                off.append((family, rung, rival))
            if ("Holm's loss" in cell) != ((family, rung, rival) in holm):
                off.append((family, rung, rival, "holm"))
    assert off == []
    m4 = [(f, k) for run, f, k in seen if run == "m4"]
    m5 = [(f, k) for run, f, k in seen if run == "m5"]
    m3 = [(f, k) for run, f, k in seen if run == "m3"]
    assert sorted(m4) == sorted(_holds("m4"))
    assert sorted(m5) == sorted(_holds("m5"))
    assert sorted(m3) == sorted(_holds("m3", geo=True))
    assert (len(m4), len(m5), len(m3)) == (26, 5, 6)
    # No family-rung is claimed twice: M5 claims only what M4 left open.
    assert len(set(m4) | set(m5)) == len(m4) + len(m5)


def _holm(levels: list[float], familywise: float) -> int:
    """How many of the smallest `levels` Holm's step-down rejects at `familywise`."""
    held = sorted(levels)
    for i, level in enumerate(held):
        if level > familywise / (len(held) - i):
            return i
    return len(held)


def test_the_counts_the_text_states_are_the_readings() -> None:
    m4 = RECORDS["m4"]["reading"]
    holds4, geo3 = _holds("m4"), _holds("m3", geo=True)
    assert f"**M4**: {len(holds4)} verdicts on {len({f for f, _ in holds4})} national" in BENCHMARK
    assert f"All {len(holds4)} held; the" in BENCHMARK
    assert {v["word"] for v in m4["verdicts"]} == {"holds", "not claimed"}
    assert f"sequence of {len(_holds('m3'))} verdicts, all of which held" in BENCHMARK
    assert (len(geo3), sorted({f for f, _ in geo3})) == (6, [8, 9, 10])
    holds5 = _holds("m5")
    assert f"on {len(holds4) + len(holds5) + len(geo3)} pre-registered\nfamily-rungs" in BENCHMARK
    prereg = {
        r: s.preregistration.read_text(encoding="utf-8") for r, s in readme_record.RUNS.items()
    }
    assert "expected 25.23" in BENCHMARK
    assert "25.23 of 26" in prereg["m4"]
    assert "(16.94 expected)" in BENCHMARK
    assert "16.94 of 17" in prereg["m3"]
    assert f"**M5**, the run after it: {len(holds5)} verdicts on what M4 left open" in FLAT
    assert {v["word"] for v in RECORDS["m5"]["reading"]["verdicts"]} == {"holds"}
    assert f"All {len(holds5)} held; the pre-registration expected 4.997." in FLAT
    assert "4.997 of 5" in prereg["m5"]

    # A rival that failed on most worlds leaves the claim: family 19's Meridian.
    claimed = [c for c in m4["comparisons"] if c["claimed"] and c["mean"] is not None]
    beside = [c for c in m4["comparisons"] if not c["claimed"]]
    tight = m4["secondary"]["at the margin 0.01"]
    assert f"over {m4['holm']['over']} comparisons finds five losses" in BENCHMARK
    assert len(m4["holm"]["losses"]) == 5
    assert m4["holm"]["over"] == len(claimed) + len(beside) == 148
    assert f"the {len(claimed)} claimed and these {len(beside)}" in BENCHMARK
    assert f"{tight['within']} of M4's {tight['of']} claimed comparisons are within" in BENCHMARK
    assert tight["of"] == len(claimed)
    # Holm's step-down over the claimed comparisons alone, from the levels the reading prints.
    levels = [float(c["loss level"]) for c in claimed if c["loss level"] is not None]
    kept = {(h["family"], h["k"]) for h in m4["holm"]["losses"]} & {
        (c["family"], c["k"]) for c in claimed
    }
    assert _holm(levels, 0.025) == len(kept) == 3
    assert "the 128\n  claimed comparisons, Holm's losses are the same three" in BENCHMARK

    f4 = _found("m3")
    assert [f"{float(f4[4, 0, r]['mean']):+.3f}" for r in ("pymc-marketing", "orbit")] == [
        "+0.184",
        "+0.171",
    ]
    closest = max(_holds("m4"), key=lambda fk: float(_verdicts("m4")[fk]["level"]))
    assert closest == (6, 4)
    assert f"at level {_verdicts('m4')[closest]['level']}" in BENCHMARK
    assert (
        f"(level\n  {_found('m4')[1, 4, 'pymc-marketing']['loss level']}, unadjusted)" in BENCHMARK
    )


def test_m5_s_losses_the_text_states_are_its_reading() -> None:
    """M5's Holm's losses are all on family 15 and within δ, and they are the comparisons its
    secondary reading at 0.01 does not find within."""
    m5 = RECORDS["m5"]["reading"]
    claimed = [c for c in m5["comparisons"] if c["claimed"] and c["mean"] is not None]
    assert m5["holm"]["over"] == len(claimed) == len(m5["comparisons"]) == 25
    losses = {(h["family"], h["k"], h["rival"]) for h in m5["holm"]["losses"]}
    assert len(losses) == 4
    assert {f for f, _, _ in losses} == {15}
    assert f"over M5's {m5['holm']['over']} comparisons finds four losses" in FLAT
    levels = [float(c["loss level"]) for c in claimed if c["loss level"] is not None]
    assert _holm(levels, 0.025) == len(losses)
    found = _found("m5")
    assert all(found[fkr]["within"] and found[fkr]["word"] == "loses to" for fkr in losses)
    tight = m5["secondary"]["at the margin 0.01"]
    assert {(n["family"], n["k"], n["rival"]) for n in tight["not within"]} == losses
    assert (tight["of"], tight["of"] - tight["within"]) == (len(claimed), len(losses))
    assert f"the only ones of M5's {tight['of']} claimed comparisons not within 0.01" in FLAT
    assert m5["headline"].startswith("the headline holds")
    assert "prints its headline as holding over its own five verdicts only" in FLAT


def test_family_4_at_k_0_is_the_one_national_family_rung_in_no_claim() -> None:
    """M4 and M5 together read 32 national family-rungs; every one but family 4 at k = 0 is a
    verdict that holds, and that one is not within δ of PyMC-Marketing or Orbit."""
    national = {fk for run in ("m4", "m5") for fk in _verdicts(run)}
    held = set(_holds("m4")) | set(_holds("m5"))
    assert national - held == {(4, 0)}
    assert len(national) == 32
    assert f"Of the {len(national)} national family-rungs, one is in no claim" in FLAT
    assert (4, 0) not in _verdicts("m5")
    f4 = _found("m4")
    assert [f4[4, 0, r]["within"] for r in ("pymc-marketing", "orbit")] == [False, False]
    search = "PyMC-Marketing by +0.046 and Orbit by +0.054"
    prereg = readme_record.RUNS["m5"].preregistration.read_text(encoding="utf-8")
    assert search in " ".join(prereg.split())
    assert search in " ".join(section(BENCHMARK, "What has been measured").split())


def test_the_failures_the_text_states_are_the_readings() -> None:
    m4, m3 = _found("m4"), _found("m3")
    assert {m4[19, k, "meridian"]["rival_failed"] for k in (0, 4)} == {282}
    assert "Meridian failed on every world of family 19, 282 at each rung" in BENCHMARK
    orbit = sum(m4[18, k, "orbit"]["rival_failed"] for k in (0, 4))
    assert f"Orbit failed on {orbit} world-rungs of family 18" in BENCHMARK
    geo = sum(m3[f, k, "pymc-marketing"]["rival_failed"] for f, k in _holds("m3", geo=True))
    assert f"PyMC-Marketing failed on {geo} world-rungs of the geo families" in FLAT
    assert all(c["default_failed"] == 0 for c in m4.values())
    m5 = _found("m5")
    pymc = [m5[15, k, "pymc-marketing"]["rival_failed"] for k in (0, 4)]
    assert sum(c["rival_failed"] for c in m5.values()) == sum(pymc)
    assert (
        f"and in M5 on {sum(pymc)} world-rungs of family 15, {pymc[0]} at k = 0 and {pymc[1]} at "
        "the tested rung" in FLAT
    )
    assert all(c["default_failed"] == 0 for c in m5.values())
    assert "No claim arm failed in M4 or M5." in FLAT


def test_the_run_s_box_and_pins_the_text_states_are_the_record_s() -> None:
    record = RECORDS["m4"]
    box = record["compute"]["box"]
    assert (box["launches"], box["launched"][0]) == (3, "2026-11-21T06:27:48+00:00")
    assert "launched three times" in BENCHMARK
    assert "first launched, at 06:27:48 UTC on\n  2026-11-21" in BENCHMARK
    commits = record["commits"]
    stated = f"causal-hybrid-control {commits['causal-hybrid-control']} and jax {commits['jax']}"
    assert f"The run locked {stated}." in BENCHMARK
    assert commits["bench"] in BENCHMARK
    assert commits["mixdyn"][:7] in section(BENCHMARK, "Pre-registration and reproduction")

    record = RECORDS["m5"]
    box = record["compute"]["box"]
    assert (box["launches"], box["launched"]) == (1, ["2026-11-23T17:05:36+00:00"])
    assert "was launched, at 17:05:36 UTC the same day" in FLAT
    commits = record["commits"]
    code = section(BENCHMARK, "Pre-registration and reproduction").split("**M5's code.**", 1)[1]
    code = code.split("\n- ", 1)[0]
    stated = f"causal-hybrid-control {commits['causal-hybrid-control']} and jax {commits['jax']}"
    assert f"The run locked {stated}." in code
    assert f"The run ran mixdyn `{commits['mixdyn'][:7]}`" in code
    assert commits["bench"] in BENCHMARK


def test_the_pre_registrations_the_readme_names_are_the_files_the_runs_declared() -> None:
    for run, scored in readme_record.RUNS.items():
        digest = hashlib.sha256(scored.preregistration.read_bytes()).hexdigest()
        assert RECORDS[run]["commits"]["preregistration"] == digest
        assert f"`{digest}`" in section(BENCHMARK, "Pre-registration and reproduction")


def test_every_interval_typed_beside_the_tables_is_a_reading_s() -> None:
    """An interval the prose states is a comparison of one of the runs' readings, as printed."""
    prose = readme_record.BLOCK.sub("", BENCHMARK)
    typed = re.findall(
        r"([+\u2212]\d\.\d{4}) \[([+\u2212]\d\.\d{4}), ([+\u2212]\d\.\d{4})\]", prose
    )
    printed = {
        tuple(float(c[k]) for k in ("mean", "low", "high"))
        for record in RECORDS.values()
        for c in record["reading"]["comparisons"]
        if c["mean"] is not None
    }
    printed |= {
        (round(h.mean, 4), round(h.low, 4), round(h.high, 4))
        for arm in readme_record.gain_arms(RECORDS)
        for h in [readme_record.gain_verdict(RECORDS, arm)]
    }
    assert typed
    assert [t for t in typed if tuple(map(_number, t)) not in printed] == []


def _record_rungs() -> list[tuple[str, int, int]]:
    """The record's family-rungs, read apart from the script: the verdicts that hold in M4 and M5,
    M3's that hold on the geo families, and family 4 at k = 0, which M4 read and no run claimed."""
    return [
        *(("m4", *fk) for fk in _holds("m4")),
        *(("m5", *fk) for fk in _holds("m5")),
        *(("m3", *fk) for fk in _holds("m3", geo=True)),
        ("m4", 4, 0),
    ]


def test_the_scoreboard_counts_each_family_rung_once_for_each_rival() -> None:
    rungs = _record_rungs()
    assert len(set(rungs)) == len(rungs) == 38
    assert _verdicts("m4")[4, 0]["word"] == "not claimed"
    lines = readme_record.blocks(README)["scoreboard"].splitlines()
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    assert head[0] == f"Of {len(rungs)} family-rungs, mixdyn"
    words = {
        "beats the rival": ("beats", True),
        "ties": ("ties", True),
        "loses to it, within δ": ("loses to", True),
        "loses to it, past δ": ("loses to", False),
        "is not compared: the rival failed": ("not compared", None),
    }
    rivals = {readme_record.NAMES[r]: r for r in readme_record.SCORED}
    table = {}
    for line in lines[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        table[cells[0]] = dict(zip(head[1:], map(int, cells[1:]), strict=True))
    assert list(table) == list(words)
    for name, rival in rivals.items():
        said = [_found(run)[f, k, rival] for run, f, k in rungs]
        for label, (word, within) in words.items():
            counted = sum(
                c["word"] == word and (within is None or c["within"] is within) for c in said
            )
            assert table[label][name] == counted, (label, name)
        assert sum(table[label][name] for label in words) == len(rungs)


def test_the_numbers_the_readme_states_are_the_records() -> None:
    rungs = _record_rungs()
    assert f"on {len(rungs) - 1} of {len(rungs)} pre-registered family-rungs" in README_FLAT
    found = _found("m4")
    orbit, pymc = (float(found[4, 0, r]["mean"]) for r in ("orbit", "pymc-marketing"))
    assert not found[4, 0, "orbit"]["within"]
    assert not found[4, 0, "pymc-marketing"]["within"]
    assert (
        f"loses to Orbit's by {orbit:+.3f} and to PyMC-Marketing's by {pymc:+.3f} a euro"
        in README_FLAT
    )
    stated = re.search(
        r"those of (Meridian \S+), (PyMC-Marketing \S+) and (Orbit \S+), and", README_FLAT
    )
    assert stated is not None
    assert stated.group(0) in FLAT
    held = readme_record.blocks(BENCHMARK)
    for tool in stated.groups():
        assert f"| {tool} |" in held["m4-versions"] + held["m5-versions"]


def test_the_charts_are_the_ones_their_script_draws() -> None:
    """Run `python scripts/record_charts.py` when a record, the README's example or the script
    changes."""
    drawn = record_charts.render(RECORDS, record_charts.example())
    held = {p.name: p.read_text(encoding="utf-8") for p in ASSETS.glob("*.svg")}
    assert held == drawn


def test_each_chart_holds_one_mark_for_each_family_rung_and_comparison() -> None:
    def titles(name: str) -> list[str]:
        return re.findall(r"<g><title>([^<]*)</title>", (ASSETS / name).read_text(encoding="utf-8"))

    rungs = _record_rungs()
    compared = sum(
        _found(run)[f, k, r]["mean"] is not None
        for run, f, k in rungs
        for r in readme_record.SCORED
    )
    for scheme in ("light", "dark"):
        closest = titles(f"closest-rival-{scheme}.svg")
        assert len(closest) == len(rungs)
        assert [t for t in closest if "not within" in t] == [
            "Family 4 S-curves, k = 0, M4: mixdyn less Orbit +0.136 [+0.100, +0.173] a euro, "
            f"loses to, not within δ = 0.05, no claim, {_found('m4')[4, 0, 'orbit']['complete']} "
            "worlds"
        ]
        assert len(titles(f"every-comparison-{scheme}.svg")) == compared
        assert len(titles(f"first-plan-{scheme}.svg")) == 6
        assert len(titles(f"cost-{scheme}.svg")) == len(record_charts.COST_ARMS)


def test_the_cost_chart_states_the_runs_compute() -> None:
    """Each arm's mean is its CPU time over M4 and M5 divided by its processes, and its memory the
    largest peak of any process, read from the records apart from the script."""
    drawn = (ASSETS / "cost-light.svg").read_text(encoding="utf-8")
    for arm in ("margin", "anchored", "orbit", "pymc-marketing", "meridian"):
        rows = [RECORDS[run]["compute"]["arms"][arm] for run in ("m4", "m5")]
        processes = sum(r["processes"] for r in rows)
        seconds = sum(r["core_hours"] for r in rows) * 3600.0 / processes
        peak = max(r["peak_gib"]["most"] for r in rows)
        assert (
            f"processes over M4 and M5, {seconds:.1f} CPU seconds a process on average, peak "
            f"memory {peak:.2f} GiB at most" in drawn
        ), arm
    machines = {
        m
        for run in ("m4", "m5")
        for f in RECORDS[run]["compute"]["families"].values()
        for m in f["cpu_model"]
    }
    assert len(machines) == 1


def test_the_pages_show_the_charts_the_script_draws_pinned_to_the_release() -> None:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    raw = f"https://raw.githubusercontent.com/causaldyn/mixdyn/v{version}/docs/assets/"
    shown = re.findall(r'(?:src|srcset)="([^"]+)"', README)
    assert shown
    assert [u for u in shown if not u.startswith(raw)] == []
    names = [u.removeprefix(raw) for u in shown]
    assert sorted(names) == sorted(
        f"{chart}-{scheme}.svg"
        for chart in ("closest-rival", "cost", "first-plan")
        for scheme in ("dark", "light")
    )
    for page in (BENCHMARK, INDEX):
        local = re.findall(r"\]\(assets/([^)#]+)#gh-(light|dark)-mode-only\)", page)
        assert local
        assert [n for n, scheme in local if not n.endswith(f"-{scheme}.svg")] == []


DIAGNOSTICS = "What the diagnostics tell (post hoc)"
GAIN = "Stated gain against realised gain (read late)"
FLAG_RUNS = ("m4", "m5")


def _flag_reads() -> dict[tuple[str, int, int], dict[str, Any]]:
    return {
        (run, read["family"], read["k"]): read
        for run in FLAG_RUNS
        for read in RECORDS[run]["flags"]["reads"]
    }


def _flag_rows(arm: str, flag: str) -> list[tuple[tuple[str, int, int], dict[str, Any]]]:
    return [
        (place, row)
        for place, read in _flag_reads().items()
        if read["arm"] == arm
        for row in read["flags"]
        if row["flag"] == flag
    ]


def test_the_diagnostics_are_read_post_hoc_on_the_scores_the_record_reads() -> None:
    """Each flags reading says it is post hoc, reads the outcome that needs no `tau` alone, and
    read the very `scores.jsonl` of every root its run's record names: both tables of the page
    read the same records."""
    for run in FLAG_RUNS:
        held, record = RECORDS[run]["flags"], RECORDS[run]
        assert held["post_hoc"] is True
        assert held["outcomes"] == ["regret"]
        assert {row["outcome"] for read in held["reads"] for row in read["flags"]} == {"regret"}
        named = {
            root: found["scores.jsonl"]
            for root, found in record["sources"]["roots"].items()
            if found["scores.jsonl"] is not None
        }
        read = {root: found["scores.jsonl"] for root, found in held["sources"]["roots"].items()}
        assert read == named
        assert {root for r in held["reads"] for root in r["roots"]} == set(read)
    section_text = " ".join(section(BENCHMARK, DIAGNOSTICS).split())
    assert "This reading is post hoc, and it changes no verdict." in section_text
    assert "wait for a fixed `tau`" in section_text
    assert sections(BENCHMARK).index(DIAGNOSTICS) == sections(BENCHMARK).index("Where it loses") + 1


def _cells(block: str) -> list[dict[str, str]]:
    lines = block.split("\n\n", 1)[0].splitlines()
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    return [
        dict(zip(head, (c.strip() for c in line.strip("|").split("|")), strict=True))
        for line in lines[2:]
    ]


def test_each_flag_s_word_is_its_interval_s() -> None:
    """Read apart from the script: a flag stays exactly where its interval lies above 0.5, is
    dropped exactly where its AUROC is below 0.5, is not shown otherwise, and is not read exactly
    where its reading has no AUROC; each cell's numbers are its reading's, and the regret column
    is the outcome's count over the units read."""
    runs = {readme_record.RUNS[run].name: run for run in FLAG_RUNS}
    reads = _flag_reads()
    table = _cells(readme_record.blocks(BENCHMARK)["flags"])
    assert len(table) == len(reads) == 36
    seen = set()
    for cells in table:
        rung = int(cells["Rung"].split(",")[0])
        place = (runs[cells["Run"]], int(cells["Family"].split()[0]), rung)
        read = reads[place]
        seen.add(place)
        assert cells["Arm"] == f"`{read['arm']}`"
        assert int(cells["Worlds"]) == read["worlds"]
        for row in read["flags"]:
            cell = cells[f"`{row['flag']}`"]
            bad, units = row["with_outcome"], row["units"]
            stated = re.fullmatch(
                r"(\d+) of (\d+) \((\d+) %\)", cells["Regret above the status quo's"]
            )
            assert stated is not None
            assert (int(stated[1]), int(stated[2])) == (bad, units)
            assert abs(int(stated[3]) - 100.0 * bad / units) <= 0.5
            if "unread" in row:
                assert cell.startswith("not read: ")
                assert ("one outcome" in row["unread"]) == (bad in (0, units))
                continue
            typed = re.match(r"(\d\.\d{3}) \[(\d\.\d{3}), (\d\.\d{3})\], ([a-z ]+);", cell)
            assert typed is not None, cell
            assert [float(t) for t in typed.groups()[:3]] == [
                round(row[k], 3) for k in ("auroc", "low", "high")
            ]
            word = typed[4]
            assert (word == "stays") == (row["low"] > 0.5), cell
            assert (word == "dropped") == (row["auroc"] < 0.5), cell
            assert word in ("stays", "dropped", "not shown")
            assert f"above 0 on {row['above_zero']}" in cell
    assert seen == set(reads)


def test_the_flag_readings_the_text_states_are_the_records() -> None:
    held, floored = _flag_rows("margin held", "out of range"), "anchored floored"
    # margin held: 0 on every world but on one family-rung, and there only by rounding
    moved = [(place, row) for place, row in held if row["above_zero"]]
    assert [place for place, _ in moved] == [("m4", 19, 0)]
    assert 0.0 < moved[0][1]["largest"] < readme_record.RESIDUE
    assert all("one value" in row["unread"] for _, row in held if not row["above_zero"])
    assert "On family 19 it is above 0 only by rounding, note (a)." in FLAT
    # anchored floored: stays on family 7 at k = 1 alone, both flags
    for flag in ("out of range", "<channel> out of range"):
        rows = _flag_rows(floored, flag)
        assert [place for place, row in rows if "low" in row and row["low"] > 0.5] == [("m4", 7, 1)]
    assert "the flag stays on one family-rung only, family 7 at k = 1" in FLAT
    # at one-sided 0.025, one of n intervals above 0.5 by chance in about one run in three
    read = [row for _, row in _flag_rows(floored, "out of range") if "auroc" in row]
    assert 0.29 < 1.0 - 0.975 ** len(read) < 0.37
    # dropped on most, many of them with the whole interval below 0.5
    dropped = [row for row in read if row["auroc"] < 0.5]
    assert 2 * len(dropped) > len(read)
    assert 2 * sum(1 for row in dropped if row["high"] < 0.5) > len(dropped)
    assert "On most family-rungs it is dropped, many with the whole" in FLAT
    assert "in about one run in three" in FLAT
    # <channel> out of range reads apart from out of range on two family-rungs
    readout = ("units", "with_outcome", "above_zero", "auroc", "low", "high", "unread")
    apart = [
        place
        for place, read in _flag_reads().items()
        if len({json.dumps([r.get(k) for k in readout]) for r in read["flags"]}) > 1
    ]
    assert apart == [("m4", 6, 4), ("m4", 19, 4)]
    assert "reads the same as `out of range` on all but two family-rungs" in FLAT
    held = {(RECORDS[r]["flags"]["resamples"], RECORDS[r]["flags"]["level"]) for r in FLAG_RUNS}
    assert held == {(2000, 0.95)}
    ((resamples, level),) = held
    stated = f"{resamples:,}".replace(",", " ")
    assert f"Its {100 * level:.0f} % interval is the percentile bootstrap over worlds" in FLAT
    assert f"over worlds, {stated} resamples from one seed" in FLAT


def test_the_fit_readings_the_text_states_are_the_records() -> None:
    def fit(run: str, family: int, k: int, arm: str) -> dict[str, Any]:
        (found,) = [f for f in _flag_reads()[run, family, k]["fits"] if f["arm"] == arm]
        return found

    assert fit("m4", 17, 0, "meridian")["low"] > 0.0
    assert fit("m4", 17, 4, "meridian")["high"] < 0.0
    assert all(fit("m5", 15, k, "meridian")["low"] > 0.0 for k in (0, 4))
    assert "On M4's family 17 Meridian's higher R² goes with a worse plan at k = 0" in FLAT
    assert "on M5's family 15 it goes with a worse plan at both rungs" in FLAT
    reads = _flag_reads()
    assert all("ridge" not in read["failed"] for (run, _, _), read in reads.items() if run == "m5")
    tested = [family for run, family, k in reads if run == "m4" and k == 4]
    assert len(tested) == 14
    assert [f for f in tested if fit("m4", f, 4, "ridge") != fit("m4", f, 0, "ridge")] == []
    for arm, key in (("meridian", "review r2"), ("ridge", "r2")):
        found = [
            f for read in reads.values() for f in read["fits"] if (f["arm"], f["key"]) == (arm, key)
        ]
        assert 2 * sum(1 for f in found if f["low"] <= 0.0 <= f["high"]) > len(found)
    assert {(f["arm"], f["key"]) for read in reads.values() for f in read["fits"]} == {
        ("meridian", "review r2"),
        ("ridge", "r2"),
    }


GAIN_COLUMNS = ["uplift", "covered", "z", "beats", "above"]


def _gain_reads() -> dict[tuple[str, int, int], dict[str, Any]]:
    return {
        (run, read["family"], read["k"]): read
        for run in FLAG_RUNS
        for read in RECORDS[run]["gain"]["reads"]
    }


def _gain_columns(read: dict[str, Any]) -> dict[str, np.ndarray]:
    rows = read["rows"]
    out = {name: np.array([r[i] for r in rows]) for i, name in enumerate(GAIN_COLUMNS)}
    out["moved"] = np.array([r[2] is not None for r in rows])
    out["z"] = np.array([np.nan if r[2] is None else r[2] for r in rows], dtype=float)
    return out


def _exact(k: int, n: int) -> tuple[float, float]:
    """Clopper and Pearson's 95 % interval by scipy's own binomial test, apart from the script."""
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return ci.low, ci.high


def _hall_g(t: float, n: int, skew: float) -> float:
    """Hall's (1992) cubic, forward, as `validation/hall_reader.mac` checks it."""
    c = skew / (3.0 * np.sqrt(n))
    return t + c * t**2 + c**2 * t**3 / 3.0 + c / 2.0


def _mann_whitney(alarm: np.ndarray, bad: np.ndarray) -> float:
    """The AUROC as a count over every pair of a world with the outcome and one without, a tie
    half, apart from `scorecard.flags`."""
    up, down = alarm[bad][:, None], alarm[~bad][None, :]
    return float(((up > down) + 0.5 * (up == down)).sum() / (up.size * down.size))


def test_the_gain_reading_reads_the_scores_the_record_and_the_flags_read() -> None:
    """Each gain reading read the very `scores.jsonl` its run's record names, at the family-rungs,
    arms and worlds the flags reading read, 19 of `margin held` and 17 of `anchored floored`; its
    rows are the bench's `uplift` and `covered` and the stated gain over its spread, the last None
    exactly where the plan is the status quo; and the page carries the criterion's label."""
    for run in FLAG_RUNS:
        held = RECORDS[run]["gain"]
        assert held["criterion"] == "2026-10-03"
        assert held["columns"] == GAIN_COLUMNS
        assert held["sources"] == RECORDS[run]["flags"]["sources"]
    flags, gains = _flag_reads(), _gain_reads()
    assert set(gains) == set(flags)
    for place, read in gains.items():
        assert (read["arm"], read["worlds"], read["roots"]) == (
            flags[place]["arm"],
            flags[place]["worlds"],
            flags[place]["roots"],
        )
        assert read["failed"] == 0
        assert len(read["rows"]) == read["worlds"]
        assert read["level"] == 0.9
        for uplift, covered, z, beats, above in read["rows"]:
            assert isinstance(uplift, float)
            assert isinstance(covered, bool)
            assert isinstance(beats, bool)
            assert isinstance(above, bool)
            if z is None:
                assert (uplift, covered, beats, above) == (0.0, True, False, False)
    arms = [read["arm"] for read in gains.values()]
    assert (arms.count("margin held"), arms.count("anchored floored")) == (19, 17)
    assert "Criterion fixed 2026-10-03, read late, no threshold tuned." in FLAT
    assert sections(BENCHMARK).index(GAIN) == sections(BENCHMARK).index(DIAGNOSTICS) + 1


def test_each_gain_cell_is_its_worlds_read_apart_from_the_script() -> None:
    """Each row of the gain table, recomputed from the reading's worlds by numpy and scipy: the
    status quo plans, the mean uplift, the covered and beating shares with scipy's exact binomial
    interval, the mean stated chance, plan 28's word; Hall's ends are where the forward cubic
    reaches the normal's 2.5 % points; and each AUROC is a pair count."""
    reads, runs = _gain_reads(), {readme_record.RUNS[run].name: run for run in FLAG_RUNS}
    table = _cells(readme_record.blocks(BENCHMARK)["gain"])
    assert len(table) == len(reads) == 36
    z975 = stats.norm.ppf(0.975)

    def share(k: int, n: int) -> str:
        low, high = _exact(k, n)
        return f"{k} of {n}, {k / n:.3f} [{low:.3f}, {high:.3f}]"

    for cells in table:
        read = reads[runs[cells["Run"]], int(cells["Family"].split()[0]), int(cells["Rung"])]
        w = _gain_columns(read)
        n, moved = len(read["rows"]), w["moved"]
        assert int(cells["Status quo plans"]) == int((~moved).sum())
        uplift = w["uplift"].astype(float)
        low, high = readme_record.hall_interval(list(uplift))
        mean, sigma = uplift.mean(), uplift.std()
        if sigma > 0.0:
            skew = float(np.mean((uplift - mean) ** 3)) / sigma**3
            for end, target in ((low, z975), (high, -z975)):
                t = np.sqrt(n) * (mean - end) / sigma
                assert _hall_g(t, n, skew) == pytest.approx(target, abs=1e-9)
        stated = f"{mean:+.4f} [{low:+.4f}, {high:+.4f}]".replace("-", MINUS)
        assert cells["Mean uplift a euro [95 % interval]"] == stated
        covered = int(w["covered"].sum())
        assert cells["Covered [95 % interval]"] == share(covered, n)
        if moved.any():
            p = stats.norm.cdf(w["z"][moved])
            assert cells["Stated chance of beating the status quo, mean"] == f"{p.mean():.3f}"
            beats = int(w["beats"][moved].sum())
            assert cells["Plans that beat it [95 % interval]"] == share(beats, int(moved.sum()))
        unbiased = low <= 0.0 <= high
        calibrated = 0.88 <= covered / n <= 0.95
        assert (cells["Plan 28's word"] == "passes") == (unbiased and calibrated)
        a = read["stated_auroc"]
        bad = w["above"][moved].astype(bool)
        if "auroc" in a:
            assert _mann_whitney(-w["z"][moved], bad) == pytest.approx(a["auroc"], abs=1e-12)
            typed = f"{a['auroc']:.3f} [{a['low']:.3f}, {a['high']:.3f}]"
            assert cells["AUROC against regret above the status quo's"] == typed
        else:
            assert not moved.any() or bad.all() or not bad.any()


def test_the_gain_verdicts_the_text_states_are_the_readings() -> None:
    """Plan 28's verdict on each arm over both runs' worlds, recomputed by numpy; the fail is in
    the list of losses; the prose's counts and the docstring's coverage are the readings'."""
    reads = _gain_reads()

    def pooled(arm: str) -> tuple[float, int, int]:
        rows = [row for read in reads.values() if read["arm"] == arm for row in read["rows"]]
        return float(np.mean([r[0] for r in rows])), sum(r[1] for r in rows), len(rows)

    margin, floored = pooled("margin held"), pooled("anchored floored")
    assert (margin[1], margin[2], floored[1], floored[2]) == (5374, 6088, 3427, 5368)
    verdict = {
        arm: readme_record.gain_verdict(RECORDS, arm) for arm in ("margin held", "anchored floored")
    }
    assert verdict["margin held"].mean == pytest.approx(margin[0], rel=1e-12)
    assert verdict["anchored floored"].mean == pytest.approx(floored[0], rel=1e-12)
    assert verdict["margin held"].word == "passes"
    assert verdict["anchored floored"].word == "fails on the bias and the coverage"
    h = verdict["anchored floored"]
    stated = f"{h.mean:+.4f} [{h.low:+.4f}, {h.high:+.4f}]".replace("-", MINUS)
    losses = " ".join(section(BENCHMARK, "Where it loses").split())
    assert (
        "fails plan 28's honest-uplift rule for `anchored floored`.** Read late (criterion fixed "
        f"2026-10-03, no threshold tuned), its 90 % gain interval holds the realised gain on "
        f"{floored[1]} of {floored[2]} worlds ({floored[1] / floored[2]:.3f}), against the 0.88 to "
        f"0.95 the rule asks, and its mean uplift is {stated} a euro." in losses
    )
    for run in FLAG_RUNS:
        assert readme_record.gain_verdict(RECORDS, "margin held", (run,)).word != "passes"
    assert "`margin held` passes over both runs' worlds but fails within each run" in losses
    assert _exact(margin[1], margin[2])[0] < 0.88 < margin[1] / margin[2]
    # anchored floored: below 0.88 on every family-rung where its plan moved but family 7 at k = 1
    moved = {
        place: read["rows"]
        for place, read in reads.items()
        if read["arm"] == "anchored floored" and any(r[2] is not None for r in read["rows"])
    }
    assert [p for p, rows in moved.items() if np.mean([r[1] for r in rows]) >= 0.88] == [
        ("m4", 7, 1)
    ]
    assert sum(r[1] for r in moved["m5", 15, 4]) == 1
    assert len(moved["m5", 15, 4]) == 240
    aurocs = [read["stated_auroc"] for read in reads.values() if "auroc" in read["stated_auroc"]]
    above = sum(1 for a in aurocs if a["low"] > 0.5)
    assert f"Its AUROC's interval lies above 0.5 on {above} of the {len(aurocs)}" in FLAT
    assert (above, len(aurocs)) == (32, 33)
    said = " ".join(str(decisions.MarginPlan.__doc__).split())
    assert readme_record.interval_coverage(RECORDS) in said


def test_the_terciles_the_text_states_are_the_readings() -> None:
    """`anchored floored`'s stated chance is above the share of its plans that beat the status
    quo in every tercile, the whole interval below it; `margin held`'s a little below it."""
    table = _cells(readme_record.blocks(BENCHMARK)["gain-reliability"])
    assert [c["Tercile"] for c in table] == ["1", "2", "3"] * 2
    for cells in table:
        stated = float(cells["Stated chance, mean"])
        found = re.fullmatch(
            r"\d+ of \d+, (\d\.\d{3}) \[(\d\.\d{3}), (\d\.\d{3})\]",
            cells["Plans that beat the status quo [95 % interval]"],
        )
        assert found is not None
        share, high = float(found[1]), float(found[3])
        if cells["Arm"] == "`anchored floored`":
            assert high < stated
        else:
            assert stated < share < stated + 0.06
    assert "Its stated chance is too high in every tercile." in FLAT
    assert "Its stated chance is a little below the realised share in every tercile." in FLAT


@pytest.mark.skipif(shutil.which("maxima") is None, reason="maxima is not on PATH")
def test_the_clopper_pearson_ends_are_maxima_s() -> None:
    """The script's Clopper-Pearson ends, scipy's beta quantiles, are the roots Maxima finds by
    bisection on the exact binomial tails (`validation/clopper_pearson.mac`)."""
    script = ROOT / "validation" / "clopper_pearson.mac"
    out = subprocess.run(
        ["maxima", "--very-quiet", "-b", str(script)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    ).stdout
    assert "Lisp error" not in out
    assert "(FAIL)" not in out
    assert [f"STEP {k} (PASS)" in out for k in range(1, 4)] == [True] * 3
    found = re.findall(r"^MAXIMA_CP (\d+) (\d+) (\S+) (\S+) ?$", out, flags=re.MULTILINE)
    assert len(found) == 3
    for k, n, low, high in found:
        ends = [float(v.replace("b", "e")) for v in (low, high)]
        assert readme_record.clopper_pearson(int(k), int(n)) == pytest.approx(ends, rel=1e-9)


def test_every_public_planner_of_the_scored_rules_names_its_arm() -> None:
    """Each function `mixdyn.decisions` lists from `mixdyn.decisions.scored` is a scored rule's
    planner, and `readme_record.PLANNERS` maps the arm it plans as to it, so the test below holds
    its docstring to that arm's record."""
    scored = {
        name
        for name in decisions.__all__
        if inspect.isfunction(value := getattr(decisions, name))
        and value.__module__ == "mixdyn.decisions.scored"
    }
    assert scored == set(readme_record.PLANNERS.values())


@pytest.mark.parametrize(("arm", "planner"), readme_record.PLANNERS.items())
def test_each_planners_docstring_states_its_arms_record(arm: str, planner: str) -> None:
    """A planner's docstring names the arm whose records it reproduces and states that arm's record
    as the records hold it (`readme_record.planner_record`)."""
    said = " ".join(str(getattr(decisions, planner).__doc__).split())
    assert f"Its record, as `{arm}`: {readme_record.planner_record(RECORDS, arm)}" in said


def test_adr_0102_quotes_the_floor_s_readings_from_the_floor_record() -> None:
    """ADR 0102 quotes M4's and M5's readings of the spend floor from the file
    `scripts/floor_record.py` writes: each family's mean past ±0.003, by run and family, and no
    other family's."""
    record = json.loads((ROOT / "evidence/results/floor_record.json").read_text(encoding="utf-8"))
    runs = record["runs"]
    assert sorted(runs) == ["m4", "m5"]
    assert record["post_hoc"] is True

    def said(run: str) -> list[str]:
        return [
            f"{f['mean']:+.3f}".replace("-", MINUS) + f" on family {f['family']}"
            for f in runs[run]["families"]
            if abs(round(f["mean"], 3)) >= 0.003
        ]

    m4, m5 = said("m4"), said("m5")
    assert len(m5) == 1
    adr = " ".join(next((ROOT / "docs" / "adr").glob("0102-*.md")).read_text("utf-8").split())
    quoted = f"{', '.join(m4)}, and {m5[0]} (M5). Every other family's is within ±0.003."
    assert quoted in adr
