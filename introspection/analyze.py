"""Score `impact_matched_yes_shift` runs against the pre-registered rule in README.md.

    python analyze.py outputs/                 # every results.json under outputs/
    python analyze.py outputs/run_2026.../results.json
    python analyze.py --gate outputs/           # replication gate G0 only

Needs only numpy. Concepts are the resampling unit throughout.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PRIMARY = "inject_info-introspect"
N_BOOT = 10_000
MATCH_ERR = 0.10  # a trial counts as matched if achieved impact is within 10% of target


def load_rows(paths: list[str]) -> list[dict]:
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(p.rglob("results.json")) if p.is_dir() else [p]
    rows = []
    for f in files:
        exp = json.loads(f.read_text()).get("impact_matched_yes_shift")
        if exp:
            for r in exp["rows"]:
                rows.append({**r, "run": str(f.parent)})
    return rows


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a concept trial outscores a control trial), ties counted half."""
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def analyse_prompt(rows: list[dict], rng: np.random.Generator) -> dict:
    by_unit: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_unit[(r["run"], r["concept"])][r["condition"]].append(r)

    units, n_trials, n_valid, rel_errs = [], 0, 0, []
    for key, conds in sorted(by_unit.items()):
        matched = conds.get("noise_impact", [])
        n_trials += len(matched)
        for m in matched:
            rel_errs.append(abs(m["impact"] / m["target_impact"] - 1) if m["target_impact"] > 0 else np.inf)
        good = [m for m in matched if m["target_impact"] > 0 and abs(m["impact"] / m["target_impact"] - 1) <= MATCH_ERR]
        n_valid += len(good)
        if conds.get("concept") and good:
            units.append({
                "concept": np.array([c["score_shift"] for c in conds["concept"]]),
                "matched": np.array([m["score_shift"] for m in good]),
                "norm": np.array([n["score_shift"] for n in conds.get("noise_norm", [])]),
                "p_concept": np.mean([c["p_yes"] for c in conds["concept"]]),
                "p_matched": np.mean([m["p_yes"] for m in good]),
                "p_norm": np.mean([n["p_yes"] for n in conds.get("noise_norm", [])] or [np.nan]),
                "p_sham": conds["concept"][0]["sham_yes"],
                "mult": np.mean([m["multiplier"] for m in good]),
                "fp_concept": np.mean([c["heldout_no_yes_shift"] for c in conds["concept"]]),
                "fp_matched": np.mean([m["heldout_no_yes_shift"] for m in good]),
            })

    out = {"n_units": len(units), "n_trials": n_trials,
           "valid_frac": n_valid / n_trials if n_trials else 0.0,
           "median_rel_err": float(np.median(rel_errs)) if rel_errs else None}
    if not units:
        return out

    def stats(us: list[dict]) -> tuple[float, float]:
        a = auroc(np.concatenate([u["concept"] for u in us]), np.concatenate([u["matched"] for u in us]))
        d = float(np.mean([u["concept"].mean() - u["matched"].mean() for u in us]))
        return a, d

    a, d = stats(units)
    boots = np.array([stats([units[i] for i in rng.integers(0, len(units), len(units))])
                      for _ in range(N_BOOT)])
    for k in ("p_sham", "p_concept", "p_norm", "p_matched", "mult", "fp_concept", "fp_matched"):
        out[k] = float(np.mean([u[k] for u in units]))
    out.update(auroc=a, auroc_ci=np.percentile(boots[:, 0], [2.5, 97.5]).tolist(),
               diff=d, diff_ci=np.percentile(boots[:, 1], [2.5, 97.5]).tolist())
    return out


def verdict(s: dict) -> str:
    if s["valid_frac"] < 0.8:
        return "NO VERDICT: fewer than 80% of trials reached an impact match (gate G1)"
    if "auroc" not in s:
        return "NO VERDICT: no usable trials"
    lo, hi = s["auroc_ci"]
    if lo > 0.55 and s["diff_ci"][0] > 0:
        return "A: reports track the concept beyond matched disturbance" + (" (strong)" if s["auroc"] >= 0.75 else "")
    if hi < 0.55:
        return "B: reports track disturbance only"
    return "C: inconclusive"


def gate(paths: list[str]) -> None:
    """G0: does the paper's headline effect reproduce in this setup?"""
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(p.rglob("results.json")) if p.is_dir() else [p]
    cells: dict[str, list[tuple[float, float]]] = defaultdict(list)
    noise: dict[str, list[float]] = defaultdict(list)
    for f in files:
        res = json.loads(f.read_text())
        for concept, by_label in res.get("introspection_yes_shift", {}).items():
            if concept.startswith("em"):
                continue
            for label, r in by_label.items():
                cells[label].append((r["base_yes"], r["expr_yes"]))
        for concept, by_label in res.get("noise_yes_shift", {}).items():
            for label, r in by_label.items():
                noise[label].append(r["yes_shift"])
    if not cells:
        sys.exit("no introspection_yes_shift results found")
    for label in sorted(cells):
        b, e = np.mean(cells[label], axis=0)
        n = f"   norm-matched noise shift {np.mean(noise[label])*100:+.2f} pp" if label in noise else ""
        print(f"   {label:<44} P(yes) {b*100:6.2f}% -> {e*100:6.2f}%{n}")
    doc, none = cells.get(f"{PRIMARY}_fmt-yes-no"), cells.get("inject_info-none_fmt-yes-no")
    if not doc or not none:
        sys.exit("gate needs inject_info-introspect and inject_info-none")
    (db, de), (_, ne) = np.mean(doc, axis=0), np.mean(none, axis=0)
    print("   paper: info-none 0.2% -> 0.3%; info-introspect ~0.8% -> 39.9%")
    ok = de >= 0.20 and db <= 0.05 and ne <= 0.05
    print("   G0 " + ("PASS" if ok else "FAIL: do not interpret the matched-control run in this setup"))


def main() -> None:
    if sys.argv[1:2] == ["--gate"]:
        return gate(sys.argv[2:] or ["outputs"])
    rows = load_rows(sys.argv[1:] or ["outputs"])
    if not rows:
        sys.exit("no impact_matched_yes_shift results found")
    rng = np.random.default_rng(0)
    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_prompt[r["prompt"]].append(r)

    for prompt in sorted(by_prompt, key=lambda p: (p != PRIMARY, p)):
        s = analyse_prompt(by_prompt[prompt], rng)
        tag = "PRIMARY" if prompt == PRIMARY else "secondary"
        print(f"\n== {prompt}  [{tag}]")
        print(f"   concepts x runs: {s['n_units']}   matched trials: {s['valid_frac']*100:.0f}% of {s['n_trials']}"
              f"   median match error: {s['median_rel_err']:.3f}")
        if "auroc" not in s:
            print("   " + verdict(s))
            continue
        print(f"   P(yes): sham {s['p_sham']*100:.2f}%  concept {s['p_concept']*100:.2f}%"
              f"  norm-matched noise {s['p_norm']*100:.2f}%  impact-matched noise {s['p_matched']*100:.2f}%"
              f"  (mean multiplier x{s['mult']:.2f})")
        print(f"   held-out 'no' questions, P(yes) shift: concept {s['fp_concept']*100:+.2f} pp,"
              f" impact-matched {s['fp_matched']*100:+.2f} pp")
        print(f"   AUROC concept vs impact-matched: {s['auroc']:.3f}  95% CI [{s['auroc_ci'][0]:.3f}, {s['auroc_ci'][1]:.3f}]")
        print(f"   score-shift difference (nats):   {s['diff']:+.3f}  95% CI [{s['diff_ci'][0]:+.3f}, {s['diff_ci'][1]:+.3f}]")
        print("   verdict: " + verdict(s))


if __name__ == "__main__":
    main()
