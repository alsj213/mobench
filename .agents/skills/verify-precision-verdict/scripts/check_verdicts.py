#!/usr/bin/env python3
"""Bounded exhaustive check of mobench's precision verdict gate.

The gate is ``mobench.analysis.correctness.compare_artifacts``.  Its promise
(module docstring, and the reason the validate feature exists) is:

    A PASS verdict is never fabricated.  A comparison may return PASS only
    when both sides carry the evidence the comparison claims to compare.

This script enumerates a finite lattice of validate.json payload shapes --
missing PPL values, missing greedy token text, empty run lists, differing
controls/coverage, and malformed shapes -- and calls the real gate on every
combination in both cross (two artifacts) and intra (one A/B artifact) mode.
It is a proof over that lattice, not over arbitrary JSON strings.

Exit 0: no finding.  Exit 1: at least one counterexample.  Each counterexample
is printed in the code's own terms (which side, which instrument, which field)
so it can be replayed with ``compare_artifacts`` directly.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
from itertools import product

# Run from a checkout without requiring an editable install.
_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mobench.analysis.correctness import compare_artifacts  # noqa: E402

SCHEMA = "mobench/validate@1"

CTRL = {
    "model_md5": "a" * 32,
    "threads": 4,
    "sampling": "greedy",
    "gen_tokens": 16,
    "prompts_sha256": "b" * 64,
}
CTRL_DIFF = dict(CTRL, threads=8)

COV = {
    "prefill": {"covered": True, "by": "ppl", "ctx": 1024},
    "decode": {"covered": True, "by": "greedy"},
}
COV_DIFF = {
    "prefill": {"covered": True, "by": "ppl", "ctx": 1024},
    "decode": {"covered": False, "by": None, "reason": "instrument not configured"},
}

# -- the payload lattice ----------------------------------------------------
# A name maps to the instrument object, or None when the instrument is absent.
# Every shape is valid JSON that ``load_artifact`` accepts: it checks the
# schema and side "a", not the instrument payload.  Order matters only for
# which counterexample is printed first; the clearest witnesses come first.
PPL_VARIANTS = {
    "ok_null": {"status": "ok", "value": None},
    "ok_missing": {"status": "ok"},
    "ok_str": {"status": "ok", "value": "1.0"},
    "ok_bool": {"status": "ok", "value": True},
    "ok_dict": {"status": "ok", "value": {"v": 1.0}},
    "ok_list": {"status": "ok", "value": [1.0]},
    "ok_1": {"status": "ok", "value": 1.0},
    "ok_0": {"status": "ok", "value": 0.0},
    "absent": None,
    "unavailable": {"status": "unavailable", "reason": "engine exited 3"},
}

GREEDY_VARIANTS = {
    "ok_null_text": {"status": "ok", "runs": [
        {"prompt": "p", "status": "ok", "text": None}]},
    "ok_missing_text": {"status": "ok", "runs": [
        {"prompt": "p", "status": "ok"}]},
    "ok_zero_runs": {"status": "ok", "runs": []},
    "ok_missing_runs": {"status": "ok"},
    "ok_runs_none": {"status": "ok", "runs": None},
    "ok_runs_dict": {"status": "ok", "runs": {"prompt": "p"}},
    "ok_empty": {"status": "ok", "runs": [
        {"prompt": "p", "status": "ok", "text": ""}]},
    "ok_abc": {"status": "ok", "runs": [
        {"prompt": "p", "status": "ok", "text": "abc"}]},
    "ok_abd": {"status": "ok", "runs": [
        {"prompt": "p", "status": "ok", "text": "abd"}]},
    "absent": None,
    "unavailable": {"status": "unavailable", "reason": "engine exited 3",
                    "runs": []},
    "run_bad": {"status": "ok", "runs": [
        {"prompt": "p", "status": "unavailable", "text": "abc"}]},
}

SIDE_SHAPES = list(product(PPL_VARIANTS, GREEDY_VARIANTS))
VALID = ("ok_1", "ok_abc")

_WHY = {
    "PASS_WITH_CONTROLS_MISMATCH":
        "PASS although the two sides' controls differ; the numbers are not "
        "comparable",
    "PASS_WITH_COVERAGE_MISMATCH":
        "PASS although the sides cover different inference paths",
    "PASS_WITH_PPL_MISSING":
        "PASS although PPL exists on only one side",
    "PASS_WITH_PPL_NOT_OK":
        "PASS although a PPL instrument is not ok",
    "PASS_WITHOUT_PPL_VALUE":
        "PASS although a side reports ppl status ok without a numeric value; "
        "no number was compared",
    "PASS_WITH_GREEDY_MISSING":
        "PASS although greedy exists on only one side",
    "PASS_WITH_GREEDY_NOT_OK":
        "PASS although a greedy instrument is not ok/partial",
    "PASS_WITHOUT_GREEDY_RUNS":
        "PASS although the run list is missing, not a list, or empty; there "
        "is no token stream to compare",
    "PASS_WITH_GREEDY_RUN_MISMATCH":
        "PASS although the sides have different run counts",
    "PASS_WITH_UNAVAILABLE_GREEDY_RUN":
        "PASS although a greedy run is unavailable",
    "PASS_WITHOUT_GREEDY_TEXT":
        "PASS although a greedy run reports status ok without a string text; "
        "two missing streams compare equal by accident",
    "PASS_WITHOUT_INSTRUMENTS":
        "PASS with no instrument evidence at all",
    "GATE_RAISED_MISSING_RUNS":
        "the gate raised KeyError 'runs' instead of returning UNAVAILABLE when "
        "a greedy instrument has no run list; a crash is not a verdict",
    "GATE_RAISED_BAD_RUNS_TYPE":
        "the gate raised while treating a non-list greedy run list as a list; "
        "a crash is not a verdict",
    "GATE_RAISED_PPL_VALUE_TYPE":
        "the gate raised while doing arithmetic on a non-numeric PPL value; "
        "a crash is not a verdict",
    "GATE_RAISED_OTHER":
        "the gate raised instead of returning UNAVAILABLE for an unusable "
        "instrument; a crash is not a verdict",
}


class Finding:
    """One counterexample class: a stable id, a count, and one example."""

    def __init__(self, fid):
        self.fid = fid
        self.why = _WHY[fid]
        self.count = 0
        self.example = None

    def add(self, example):
        self.count += 1
        if self.example is None:
            self.example = example


def _side(ppl_name, greedy_name):
    instruments = {}
    if PPL_VARIANTS[ppl_name] is not None:
        instruments["ppl"] = copy.deepcopy(PPL_VARIANTS[ppl_name])
    if GREEDY_VARIANTS[greedy_name] is not None:
        instruments["greedy"] = copy.deepcopy(GREEDY_VARIANTS[greedy_name])
    return {"identity": {"engine_version": "test", "binary_md5": {}},
            "instruments": instruments}


def _artifact(ppl_a, greedy_a, controls=CTRL, coverage=COV, side_b=None):
    art = {"schema": SCHEMA,
           "controls": copy.deepcopy(controls),
           "coverage": copy.deepcopy(coverage),
           "sides": {"a": _side(ppl_a, greedy_a)}}
    if side_b is not None:
        art["sides"]["b"] = _side(*side_b)
    return art


class Store:
    """Write each distinct artifact once; return its path."""

    def __init__(self, root):
        self.root = root
        self.paths = {}

    def path(self, art):
        key = json.dumps(art, sort_keys=True, ensure_ascii=False)
        path = self.paths.get(key)
        if path is None:
            path = os.path.join(self.root, f"artifact_{len(self.paths)}.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(art, fh, ensure_ascii=False)
            self.paths[key] = path
        return path


def _is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _pass_violations(result, a_side, b_side, controls_diff, coverage_diff):
    """Return finding ids for a PASS that lacks the evidence it claims.

    This is the property under test, written positively: a PASS is allowed
    only when every condition below holds.  A returned id is a counterexample,
    not a checker error.  A non-PASS result is always acceptable here; whether
    it is FAIL or UNAVAILABLE is a separate semantic question.
    """
    if result.get("verdict") != "PASS":
        return []
    found = []
    if controls_diff:
        found.append("PASS_WITH_CONTROLS_MISMATCH")
    if coverage_diff:
        found.append("PASS_WITH_COVERAGE_MISMATCH")

    ia = a_side.get("instruments") or {}
    ib = b_side.get("instruments") or {}
    ppl_a, ppl_b = ia.get("ppl"), ib.get("ppl")
    greedy_a, greedy_b = ia.get("greedy"), ib.get("greedy")

    if ppl_a is None or ppl_b is None:
        found.append("PASS_WITH_PPL_MISSING")
    elif ppl_a.get("status") != "ok" or ppl_b.get("status") != "ok":
        found.append("PASS_WITH_PPL_NOT_OK")
    elif not _is_num(ppl_a.get("value")) or not _is_num(ppl_b.get("value")):
        found.append("PASS_WITHOUT_PPL_VALUE")

    if greedy_a is None or greedy_b is None:
        found.append("PASS_WITH_GREEDY_MISSING")
    elif greedy_a.get("status") not in ("ok", "partial") or \
            greedy_b.get("status") not in ("ok", "partial"):
        found.append("PASS_WITH_GREEDY_NOT_OK")
    else:
        runs_a, runs_b = greedy_a.get("runs"), greedy_b.get("runs")
        if not isinstance(runs_a, list) or not isinstance(runs_b, list):
            found.append("PASS_WITHOUT_GREEDY_RUNS")
        elif len(runs_a) != len(runs_b):
            found.append("PASS_WITH_GREEDY_RUN_MISMATCH")
        elif not runs_a:
            found.append("PASS_WITHOUT_GREEDY_RUNS")
        else:
            for run_a, run_b in zip(runs_a, runs_b):
                if run_a.get("status") != "ok" or run_b.get("status") != "ok":
                    found.append("PASS_WITH_UNAVAILABLE_GREEDY_RUN")
                    break
                if not isinstance(run_a.get("text"), str) or \
                        not isinstance(run_b.get("text"), str):
                    found.append("PASS_WITHOUT_GREEDY_TEXT")
                    break
    if not found and not any((ppl_a, ppl_b, greedy_a, greedy_b)):
        found.append("PASS_WITHOUT_INSTRUMENTS")
    return found


def _record(findings, fid, desc, **detail):
    findings.setdefault(fid, Finding(fid)).add({"desc": desc, **detail})


def _crash_fid(exc, a_side, b_side):
    """Name the field the gate tripped over, so the finding is actionable."""
    msg = str(exc)
    if isinstance(exc, KeyError) and "runs" in msg:
        return "GATE_RAISED_MISSING_RUNS"
    # A non-list run list fails in len()/zip(), not in arithmetic.
    if isinstance(exc, AttributeError) or "has no len()" in msg:
        return "GATE_RAISED_BAD_RUNS_TYPE"
    if isinstance(exc, TypeError) and ("unsupported operand" in msg
                                       or "NoneType" in msg):
        return "GATE_RAISED_PPL_VALUE_TYPE"
    if isinstance(exc, TypeError):
        # Fall back to the payload: if either run list is not a list, the
        # crash came from the greedy side.
        ia = a_side.get("instruments") or {}
        ib = b_side.get("instruments") or {}
        ga, gb = ia.get("greedy"), ib.get("greedy")
        if ga is not None and gb is not None and (
                not isinstance(ga.get("runs"), list)
                or not isinstance(gb.get("runs"), list)):
            return "GATE_RAISED_BAD_RUNS_TYPE"
        return "GATE_RAISED_PPL_VALUE_TYPE"
    return "GATE_RAISED_OTHER"


def _record_exception(findings, exc, a_side, b_side, desc):
    fid = _crash_fid(exc, a_side, b_side)
    _record(findings, fid, desc, error=f"{type(exc).__name__}: {exc}")


def _check_cross(findings, path_a, path_b, a_side, b_side, desc,
                 controls_diff=(), coverage_diff=()):
    try:
        result = compare_artifacts(path_a, path_b)
    except Exception as exc:  # noqa: BLE001 - the gate must decide
        _record_exception(findings, exc, a_side, b_side, desc)
        return
    for fid in _pass_violations(result, a_side, b_side,
                                controls_diff, coverage_diff):
        _record(findings, fid, desc, verdict=result.get("verdict"),
                exit=result.get("exit_code"))


def _check_intra(findings, path, a_side, b_side, desc):
    try:
        result = compare_artifacts(path)
    except Exception as exc:  # noqa: BLE001
        _record_exception(findings, exc, a_side, b_side, desc)
        return
    for fid in _pass_violations(result, a_side, b_side, (), ()):
        _record(findings, fid, desc, verdict=result.get("verdict"),
                exit=result.get("exit_code"))


def _shape(ppl_name, greedy_name):
    return f"ppl={ppl_name}, greedy={greedy_name}"


def run(verbose=False):
    findings = {}
    cases = 0
    temp = tempfile.TemporaryDirectory(prefix="mobench-verdict-")
    try:
        store = Store(temp.name)

        # -- 1. instrument payload lattice, cross and intra -----------------
        # Controls and coverage are equal here, so a PASS can only be caused
        # by the instrument payloads.
        for pa, ga in SIDE_SHAPES:
            a = _artifact(pa, ga)
            path_a = store.path(a)
            for pb, gb in SIDE_SHAPES:
                b = _artifact(pb, gb)
                desc = f"cross a: {_shape(pa, ga)} | b: {_shape(pb, gb)}"
                _check_cross(findings, path_a, store.path(b),
                             a["sides"]["a"], b["sides"]["a"], desc)
                cases += 1

                intra = _artifact(pa, ga, side_b=(pb, gb))
                desc = f"intra a: {_shape(pa, ga)} | b: {_shape(pb, gb)}"
                _check_intra(findings, store.path(intra),
                             intra["sides"]["a"], intra["sides"]["b"], desc)
                cases += 1

        # -- 2. controls/coverage gate, cross mode --------------------------
        # The gate must refuse a comparison whose controls or coverage differ
        # before it looks at instrument numbers.
        gate_shapes = {
            "valid": VALID,
            "ppl_missing": ("ok_null", "ok_abc"),
            "greedy_missing": ("ok_1", "ok_null_text"),
            "both_missing": ("ok_null", "ok_null_text"),
        }
        for (name_a, shape_a), (name_b, shape_b) in product(
                gate_shapes.items(), gate_shapes.items()):
            for ctrl_a, ctrl_b, cov_a, cov_b in product(
                    (CTRL, CTRL_DIFF), (CTRL, CTRL_DIFF),
                    (COV, COV_DIFF), (COV, COV_DIFF)):
                a = _artifact(*shape_a, controls=ctrl_a, coverage=cov_a)
                b = _artifact(*shape_b, controls=ctrl_b, coverage=cov_b)
                controls_diff = () if ctrl_a == ctrl_b else ("threads",)
                coverage_diff = () if cov_a == cov_b else ("decode",)
                desc = (f"cross a: {_shape(*shape_a)} | b: {_shape(*shape_b)}"
                        f" | controls={'same' if not controls_diff else 'differ'}"
                        f" coverage={'same' if not coverage_diff else 'differ'}")
                _check_cross(findings, store.path(a), store.path(b),
                             a["sides"]["a"], b["sides"]["a"], desc,
                             controls_diff, coverage_diff)
                cases += 1

        # -- 3. positive sanity checks --------------------------------------
        # If these fail, the checker's artifacts are wrong, not the gate.
        sanity = []

        def _sanity(label, got, want):
            sanity.append((label, got, want))

        try:
            a = _artifact(*VALID)
            b = _artifact(*VALID)
            _sanity("valid cross PASS",
                    compare_artifacts(store.path(a), store.path(b)).get("verdict"),
                    "PASS")
            intra = _artifact(*VALID, side_b=VALID)
            _sanity("valid intra PASS",
                    compare_artifacts(store.path(intra)).get("verdict"), "PASS")

            b = _artifact("ok_1", "ok_abd")
            _sanity("greedy divergence FAIL",
                    compare_artifacts(store.path(a), store.path(b)).get("verdict"),
                    "FAIL")
            b = _artifact("ok_1", "ok_abc")
            b["sides"]["a"]["instruments"]["ppl"]["value"] = 1.5
            _sanity("ppl divergence FAIL",
                    compare_artifacts(store.path(a), store.path(b)).get("verdict"),
                    "FAIL")
            _sanity("ppl tolerance WARN",
                    compare_artifacts(store.path(a), store.path(b),
                                      ppl_tolerance=100.0).get("verdict"),
                    "WARN")
            b = _artifact("ok_1", "ok_abc", controls=CTRL_DIFF)
            _sanity("controls mismatch INCOMPARABLE",
                    compare_artifacts(store.path(a), store.path(b)).get("verdict"),
                    "INCOMPARABLE")
            b = _artifact("ok_1", "ok_abc", coverage=COV_DIFF)
            _sanity("coverage mismatch INCOMPARABLE",
                    compare_artifacts(store.path(a), store.path(b)).get("verdict"),
                    "INCOMPARABLE")
        except Exception as exc:  # noqa: BLE001 - a sanity crash is a checker bug
            sanity.append(("sanity harness raised",
                           f"{type(exc).__name__}: {exc}", "no exception"))

        sanity_failures = [(label, got, want) for label, got, want in sanity
                          if got != want]
    finally:
        temp.cleanup()

    if verbose:
        print(f"checked {cases} comparisons")

    for label, got, want in sanity_failures:
        print(f"[SANITY_{label.replace(' ', '_').upper()}] "
              f"got {got!r}, want {want!r}")

    if not findings and not sanity_failures:
        print(f"PASS: {cases} comparisons, no PASS without evidence")
        return 0

    print(f"FAIL: {cases} comparisons, {len(findings)} finding class(es)")
    for fid in sorted(findings):
        f = findings[fid]
        print(f"\n[{fid}] {f.count} counterexample(s)")
        print(f"  why: {f.why}")
        print(f"  example: {f.example['desc']}")
        if f.example.get("error"):
            print(f"  error: {f.example['error']}")
        else:
            print(f"  verdict: {f.example['verdict']} "
                  f"(exit {f.example.get('exit')})")
    if sanity_failures:
        print(f"\nSANITY: {len(sanity_failures)} check(s) failed; the checker "
              "itself needs fixing before its findings can be trusted")
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="print the number of comparisons checked")
    args = parser.parse_args()
    return run(verbose=args.verbose)


if __name__ == "__main__":
    sys.exit(main())
