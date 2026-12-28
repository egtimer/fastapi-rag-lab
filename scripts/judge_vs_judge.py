"""Judge-judge vs judge-human agreement on the held-out faithfulness set.

Reproduces, on this repo's own data, the effect from "Agreement Is Not Alignment":
two different judge models can agree with each other more than either agrees with
the human labels. Uses only existing judgement runs, no API calls.

Kappa and accuracy use the same method as eval/judge/agreement.py (Cohen's kappa,
percentile bootstrap, B=10000, seed 0), inlined here so the script is standalone.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

LABELS = {"supported", "unsupported"}
RESAMPLES = 10_000
SEED = 0


def cohens_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / (n * n)
    if pe == 1:
        return None
    return (po - pe) / (1 - pe)


def accuracy(a: Sequence[str], b: Sequence[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    return sum(x == y for x, y in zip(a, b, strict=True)) / n


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def bootstrap(a: Sequence[str], b: Sequence[str], metric: Callable) -> dict:
    out: dict = {"value": metric(a, b), "ci_low": None, "ci_high": None}
    n = len(a)
    if n == 0:
        return out
    rng = random.Random(SEED)
    stats: list[float] = []
    for _ in range(RESAMPLES):
        pick = rng.choices(range(n), k=n)
        s = metric([a[i] for i in pick], [b[i] for i in pick])
        if s is not None:
            stats.append(s)
    if stats:
        stats.sort()
        out["ci_low"] = _percentile(stats, 0.025)
        out["ci_high"] = _percentile(stats, 0.975)
    return out


def load_human(path: str) -> dict[str, str]:
    with open(path, newline="") as f:
        return {r["item_id"]: r["label"].strip() for r in csv.DictReader(f)}


def load_judge(run_dir: str) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(f"{run_dir}/judgements.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out[r["item_id"]] = r["label"].strip()
    return out


def compare(first: dict[str, str], second: dict[str, str]) -> dict:
    ids = sorted(
        i
        for i in first.keys() & second.keys()
        if first[i] in LABELS and second[i] in LABELS
    )
    a, b = [first[i] for i in ids], [second[i] for i in ids]
    return {
        "n": len(ids),
        "kappa": bootstrap(a, b, cohens_kappa),
        "accuracy": bootstrap(a, b, accuracy),
    }


def _fmt(stat: dict) -> str:
    v, lo, hi = stat["value"], stat["ci_low"], stat["ci_high"]
    if v is None:
        return "n/a"
    if lo is None:
        return f"{v:.3f}"
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--human", default="reports/2026-10-30-judge-items-so-dev-50/labels.csv"
    )
    p.add_argument("--judge-a", default="reports/2026-10-30-judge-haiku-so-dev-50")
    p.add_argument("--judge-b", default="reports/2026-10-30-judge-sonnet-so-dev-50")
    p.add_argument("--name-a", default="Haiku")
    p.add_argument("--name-b", default="Sonnet")
    args = p.parse_args()

    human = load_human(args.human)
    a = load_judge(args.judge_a)
    b = load_judge(args.judge_b)

    # paired comparison: keep only items where all three have a valid label
    common = {
        i
        for i in human.keys() & a.keys() & b.keys()
        if human[i] in LABELS and a[i] in LABELS and b[i] in LABELS
    }
    human = {i: human[i] for i in common}
    a = {i: a[i] for i in common}
    b = {i: b[i] for i in common}
    print(
        f"(paired on {len(common)} items where human, "
        f"{args.name_a} and {args.name_b} all have a valid label)\n"
    )

    pairs = [
        (f"{args.name_a} vs human", a, human),
        (f"{args.name_b} vs human", b, human),
        (f"{args.name_a} vs {args.name_b}", a, b),
    ]
    print(f"{'comparison':<22}{'n':>4}  {'kappa [95% CI]':<26}{'accuracy [95% CI]'}")
    results = {}
    for name, x, y in pairs:
        r = compare(x, y)
        results[name] = r
        print(f"{name:<22}{r['n']:>4}  {_fmt(r['kappa']):<26}{_fmt(r['accuracy'])}")

    jh = min(
        results[f"{args.name_a} vs human"]["kappa"]["value"],
        results[f"{args.name_b} vs human"]["kappa"]["value"],
    )
    jj = results[f"{args.name_a} vs {args.name_b}"]["kappa"]["value"]
    print()
    if jj is not None and jj > jh:
        print(
            f"Effect present: the judges agree with each other (kappa {jj:.3f}) "
            f"more than either agrees with the humans (min {jh:.3f})."
        )
    else:
        print(
            f"Effect not present here: judge-judge kappa ({jj:.3f}) is not above "
            f"the lower judge-human kappa ({jh:.3f})."
        )


if __name__ == "__main__":
    main()
