---
name: verify-precision-verdict
description: "Bounded exhaustive verification of mobench's precision verdict gate: prove that validate compare never returns PASS without matching controls/coverage and a real numeric PPL value plus greedy token text. Use when changing mobench/analysis/correctness.py, the shape of validate.json, or the validate compare command."
---

# Verify the precision verdict gate

`mobench.analysis.correctness.compare_artifacts` is the last gate before a
precision comparison is reported as PASS. This skill checks one gate contract
against a finite lattice of artifact shapes: a PASS carries the evidence it
claims, and an unusable payload yields UNAVAILABLE rather than a crash.

## The property, in one sentence

> `compare_artifacts` returns PASS only when both sides are comparable (same
> controls and coverage in cross mode) and both carry the evidence the
> comparison claims: a `ppl` instrument with `status: ok` and a numeric
> `value`, and a `greedy` instrument with a non-empty list of runs whose
> `status` is ok and whose `text` is a string. When a payload cannot be
> compared, it returns UNAVAILABLE instead of raising.

The harm if it breaks: a regression is reported as identical to the baseline,
so a model or kernel change that altered outputs ships. The report shows a
verdict, but the evidence the verdict claims was never there. The module
docstring states the same promise: "A verdict is never fabricated: an
instrument that is missing or unavailable on either side yields UNAVAILABLE,
not a number."

Why this tool: the question is what the real function does for each payload
shape, not what a hand model of it would do. Python has no practical deductive
verifier for this JSON/string logic, so the check enumerates a finite shape
lattice and calls the real `compare_artifacts`. The bound is explicit, and the
sanity cases keep the enumeration from being vacuous.

## When to run it

Run this before merging any change that touches the gate or the artifact
shape it reads:

```bash
git diff --name-only 7f0ae92..HEAD -- \
  mobench/analysis/correctness.py mobench/validation.py
```

- `mobench/analysis/correctness.py`: always run. The property covers
  `compare_artifacts`, `_compare_ppl`, `_compare_greedy`, `_field_diff`,
  `_coverage_diff`, `_worst`, and the input acceptance in `load_artifact`.
  The sanity cases exercise `_first_divergence`/`_divergence_count` for a
  one-character divergence, but do not verify them exhaustively.
- `mobench/validation.py`: run when the shape written to `validate.json`
  changes (`_run_side`, `_aggregate_greedy`, `_coverage`). The checker builds
  its own artifacts from the shape described below; a new field or status
  may need a new variant.
- `mobench/cli.py`: the check calls the Python function directly, so it does
  not cover argument parsing or exit-code mapping. Run it only to confirm the
  gate itself still behaves after a CLI-only change.

## Run

From the repository root:

```bash
python3 .agents/skills/verify-precision-verdict/scripts/check_verdicts.py
```

It takes about 5 seconds, needs Python 3.10+ only, and uses no network, Java,
or third-party package. `-v` prints the number of comparisons. The sync run
used CPython 3.13.5.

- Exit 0: no counterexample in the bounded domain.
- Exit 1: at least one counterexample class. Read the output; do not assume
  the change caused it (see the sync-commit findings below).

## What it enumerates

The script calls the real `compare_artifacts` on a Cartesian product of
payload shapes:

- 10 PPL shapes: absent, `ok` with `1.0`, `0.0`, `null`, missing `value`,
  `"1.0"`, `true`, a dict, a list, and `unavailable`.
- 12 greedy shapes: absent, `ok` with text `"abc"`/`"abd"`/`""`/`null`/
  missing, `ok` with no `runs` key, `runs: null`, a dict, `[]`, `unavailable`,
  and a run with `status: unavailable`.
- Each shape pair is run in cross mode (two artifacts, side `a` vs side `a`)
  and intra mode (one A/B artifact, side `a` vs side `b`).
- A separate controls/coverage gate varies same/different controls and
  same/different coverage across four instrument shapes.
- Sanity checks prove the checker is not vacuous: a fully valid pair must
  PASS; a one-character text divergence and a 50 % PPL change must FAIL; a
  50 % PPL change with 100 % tolerance must WARN; controls or coverage
  mismatch must be INCOMPARABLE.

That is 29,056 comparisons at the sync commit. The bound is the shape
lattice, not arbitrary JSON strings or numbers. A finding is a counterexample
inside that bound; a pass is a proof only for that bound.

## Expected result at the sync commit

At sync commit `7f0ae92f93cb44742869e84806e76df829325dbb` the check
**passes**: 29,056 comparisons, exit 0, no PASS without evidence. The six
counterexample classes below were found at `0e2b07b` and fixed by
`7f0ae92` (PR #5 squash; branch fix commit `f4a2ccf`). They stay in the
script as regression checks; the tests that lock them live in
`tests/test_validation.py` under "malformed payloads".

The writer normally supplies a number or text, but `load_artifact` accepts
any JSON with the `mobench/validate` schema and side `a`. The gate now
returns UNAVAILABLE for each malformed shape below instead of PASS or a
crash. All six were introduced by `e08bfb9` (the initial open-source commit).

| Finding id | Counterexample | What the gate did before the fix |
|---|---|---|
| `PASS_WITHOUT_PPL_VALUE` | both sides `ppl={"status":"ok","value":null}` | `_compare_ppl` took the `va == vb` branch and returned PASS with `delta_pct: 0.0`. Missing value, `"1.0"`, `true`, a dict, or a list behaved the same when the two sides were equal. |
| `PASS_WITHOUT_GREEDY_TEXT` | at least one run has `text: null` (or no `text` key); the other may be empty | `ta = ra.get("text") or ""` turned both missing streams into `""`; `_first_divergence` found no difference and the run PASSed. |
| `PASS_WITHOUT_GREEDY_RUNS` | both sides have `runs: []` | `entry["verdict"] = _worst([]) or "PASS"` turned "no runs" into PASS. |
| `GATE_RAISED_PPL_VALUE_TYPE` | one side has `value: "1.0"` or `null`, the other a number | `abs(vb - va)` raised `TypeError`; `correctness.main` did not catch it, so the CLI's top-level handler exited 1 with an opaque error instead of a structured UNAVAILABLE result (and `--json` emitted no JSON). |
| `GATE_RAISED_BAD_RUNS_TYPE` | `greedy={"status":"ok","runs":null}` | `len(ga["runs"])` raised `TypeError`; no verdict. |
| `GATE_RAISED_MISSING_RUNS` | `greedy={"status":"ok"}` with no `runs` key | `ga["runs"]` raised `KeyError: 'runs'`; no verdict. |

The fix is in `mobench/analysis/correctness.py`: `_is_number` guards the PPL
value, and `_greedy_payload_error` guards the run list, run entry type and
text. Do not remove these guards or the six regression tests to make the
check green.

## How to read a counterexample

The output names the mode and both side shapes, for example:

```text
[PASS_WITHOUT_PPL_VALUE] 248 counterexample(s)
  example: cross a: ppl=ok_null, greedy=ok_null_text | b: ppl=ok_null, greedy=ok_null_text
  verdict: PASS (exit 0)
```

Replay it with a small script, or start from `tests/test_validation.py`'s
`make_artifact` and `write_artifact`. Then follow the code:

- `PASS_WITHOUT_PPL_VALUE` → `_compare_ppl`: the `va == vb` branch, and
  `delta = abs(vb - va) / abs(va) * 100.0 if va else None`.
- `PASS_WITHOUT_GREEDY_TEXT` → `_compare_greedy`: `ta = ra.get("text") or ""`
  and `tb = rb.get("text") or ""`.
- `PASS_WITHOUT_GREEDY_RUNS` → `_compare_greedy`: the final
  `_worst(r["verdict"] ...) or "PASS"`.
- `GATE_RAISED_*` → `_compare_ppl`/`_compare_greedy` arithmetic and `len()`
  without a type guard.

If the checker built an artifact that `load_artifact` would reject (wrong
schema, no side `a`), that is a modeling error: fix the checker. If the
artifact passes `load_artifact` and the gate returns PASS or raises, that is
a bug. Do not delete a shape to silence it.

## Coverage record

- Sync commit: `7f0ae92f93cb44742869e84806e76df829325dbb`.
- Verified code: `mobench/analysis/correctness.py` — `compare_artifacts`,
  `_compare_ppl`, `_compare_greedy`, `_is_number`, `_greedy_payload_error`,
  `_field_diff`, `_coverage_diff`, `_worst`, and the input acceptance in
  `load_artifact`.
- Regression tests: `tests/test_validation.py` under "malformed payloads"
  cover the six fixed findings. PR #5 carries the failing-test commit
  `08d1e12af71ae8444a4267130e358910a137cdc2` and the fix commit `f4a2ccf`;
  the squash on main is `7f0ae92`.
- Exercised by the sanity cases, not exhaustively verified:
  `_first_divergence` and `_divergence_count` (a one-character divergence must
  FAIL at zero tolerance).
- Context, not gated: `mobench/validation.py` `_run_side`,
  `_aggregate_greedy`, `_coverage` (they define the artifact the writer
  produces); `mobench/cli.py` `validate compare` argument/exit-code wiring.
- Checker: `.agents/skills/verify-precision-verdict/scripts/check_verdicts.py`.

Move the sync commit forward only after you confirm the checker still
describes the code at the new commit and the finding set is what you expect.

## Maintenance record

- 2026-11-29T09:59:29Z, commit `7f0ae92f93cb44742869e84806e76df829325dbb`:
  PR #5 merged as a squash commit. Outcome: **updated**. The sync
  commit moved from `f4a2ccf` (branch commit) to `7f0ae92` (main).
  The branch commits `08d1e12` and `f4a2ccf` remain in the PR #5
  history.
- 2026-11-29T09:17:34Z, commit `f4a2ccfffca2f2b94bf0db0b6ee0815b5671b7e2`:
  fixed the six findings. Outcome: **updated** (the code changed, the
  verification still describes it, and the check passes). The failing-test
  commit is `08d1e12af71ae8444a4267130e358910a137cdc2`, the fix commit is
  `f4a2ccf`. The sync commit moved from `0e2b07b` to `f4a2ccf` on the branch.
- 2026-11-29T09:00:12Z, commit `0e2b07b46b95d354136b972059f3f0d317eb110f`
  (also the old sync commit): ran the check as-is. Outcome: **bug**. The six
  findings above were unchanged and still reproduced; no covered code changed
  since the sync commit, so the checker, bounds and property were not
  updated. A minimal replay returned PASS for null PPL, null greedy text and
  empty runs, and raised TypeError for a string PPL against a number.
  Superseded by the fix entry above.

## When the code changes

1. Run the check once before reading the diff and record the finding set.
2. Diff the covered code from the sync commit and read every change:
   `git diff 7f0ae92..HEAD -- mobench/analysis/correctness.py`.
3. Decide which change it is:
   - **No effect**: formatting, comments, or error text that the property
     does not read. Rerun and keep the sync commit.
   - **The verification no longer describes the code**: a new status, a new
     payload field, a new branch that reaches PASS, or a moved check. Add the
     new shape to the lattice and update the property from the code, then
     rerun.
   - **The promise changed on purpose**: the docstring, tests, changelog, or
     commit message says so. Update the property and cite that evidence.
   - **The promise may be broken**: no evidence of an intended change. Treat
     a new finding as a bug and report it.
4. Do not shape the update around the result. Change the lattice/property
   from the code first, then rerun.
5. The known-findings set is empty at the sync commit. A new finding is a
   regression in the gate; report it and do not edit product code. If a fixed
   finding returns, the fix regressed; report it. Move the sync commit only
   after the check is green.
6. If you changed the checker, prove it still bites (next section).

## Prove the check still bites

With the check passing, prove it still bites in two places.

1. Break the PPL guard: change `if not _is_number(va) or not _is_number(vb):`
   to `if False:` in `_compare_ppl`. Run the check. You must see
   `[PASS_WITHOUT_PPL_VALUE]` and `[GATE_RAISED_PPL_VALUE_TYPE]`. Revert.
2. Break the controls gate: put `return []` at the top of `_field_diff`, which
   makes a controls mismatch look comparable. Run the check. You must see
   `[PASS_WITH_CONTROLS_MISMATCH]` and a
   `[SANITY_CONTROLS_MISMATCH_INCOMPARABLE]` failure. Revert.

Both runs must end at `PASS: 29,056 comparisons, no PASS without evidence`.
This is the same procedure to use after adding a new shape.

## What this does not cover

- CLI argument parsing, exit-code mapping, and `render_report` formatting.
- The semantics of FAIL versus UNAVAILABLE and the tolerance boundary beyond
  the sanity cases (`PPL` relative change from zero, NaN, infinity).
- Instrument parsing and the writer's normal guarantee that `status: ok`
  carries a payload. This check deliberately assumes the gate must fail
  closed even when the writer is well-formed.
- Controls hashing, coverage derivation, records, stats, and performance
  data. It checks the precision verdict only.
- Arbitrary JSON beyond the listed shapes; other `mobench/validate` schema
  versions; identity diffs (`_identity_diff` is advisory and does not decide
  the verdict).

After a change that did not recheck this skill, use
`/maintain-formal-verification-skill`.
