#!/usr/bin/env python3
"""Cross-validated best-of-N evaluation (Phase 5): more data than one 42-problem test split.

K-fold over PROBLEMS (never over samples): for each fold the verifier is trained on the other
folds and used to pick a plan among N samples for the held-out problems. Pooling the folds gives
a verdict for all 300 problems, with paired bootstrap confidence intervals for
(verifier - self-consistency). A second mode trains on some block counts and tests on a larger,
unseen one (size generalization).

    python verifier/crossval.py --runs RUN.jsonl --scorer feature --out results/cv_feature.json
    python verifier/crossval.py --runs RUN.jsonl --scorer neural  --out results/cv_neural.json
    python verifier/crossval.py --runs RUN.jsonl --scorer neural --train-sizes 3 4 --test-sizes 5 --out results/gen_neural.json
"""
import argparse
import hashlib
import json
import pickle
import re
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

from common import read_jsonl
from rerank_eval import AGGS, load_scorer, plan_scores
from baseline_features import FeatureScorer  # noqa: F401

METHODS = ["random", "sc", "oracle"] + list(AGGS)


def fold_of(pid, k, salt="cv-v1"):
    return int(hashlib.sha256((salt + pid).encode()).hexdigest()[:8], 16) % k


def problem_key(problems_dir, pid):
    """Identity of a problem = its initial state + goal (object names included)."""
    text = (Path(problems_dir) / f"{pid}.pddl").read_text()
    init = text.split(":init")[1].split(":goal")[0]
    goal = text.split(":goal")[1]
    facts = lambda t: sorted(re.findall(r"\(\s*(?:on-table \w+|on \w+ \w+|clear \w+|arm-empty)\s*\)", t))
    objs = re.search(r":objects([^)]*)\)", text).group(1).split()
    return hashlib.sha256(repr((sorted(objs), facts(init), facts(goal))).encode()).hexdigest()[:16]


def make_folds(ids_by_size, k, train_sizes, test_sizes, key=lambda i: i):
    """Folds are assigned by key(problem), so problems with an identical (init, goal) share a fold."""
    fold_of_ = lambda i, kk, salt="cv-v1": fold_of(key(i), kk, salt)
    all_ids = sorted(i for v in ids_by_size.values() for i in v)
    if test_sizes:
        tr = [i for s in train_sizes for i in ids_by_size[s]]
        te = [i for s in test_sizes for i in ids_by_size[s]]
        val = {i for i in tr if fold_of_(i, 7, "val-v1") == 0}
        return [("gen", [i for i in tr if i not in val], sorted(val), te)]
    out = []
    for f in range(k):
        te = [i for i in all_ids if fold_of_(i, k) == f]
        va = [i for i in all_ids if fold_of_(i, k) == (f + 1) % k]
        tr = [i for i in all_ids if fold_of_(i, k) not in (f, (f + 1) % k)]
        out.append((f"fold{f}", tr, va, te))
    return out


def write_split(rows, ids, path):
    ids = set(ids)
    with open(path, "w") as fh:
        for r in rows:
            if r["id"] in ids:
                fh.write(json.dumps(r) + "\n")


def eval_problems(scorer, recs, ns):
    """Per-problem 0/1 outcome for every method and N."""
    res = {}
    for r in recs:
        per_all = plan_scores(scorer, r, r["samples"])
        res[r["id"]] = {"n_blocks": r["n_blocks"]}
        for n in ns:
            s, per = r["samples"][:n], per_all[:n]
            row = {"random": sum(x["valid"] for x in s) / len(s), "oracle": float(any(x["valid"] for x in s))}
            votes = Counter(" ".join(x["plan"]) for x in s if x["plan"])
            row["sc"] = 0.0
            if votes:
                top = votes.most_common(1)[0][1]
                first = next(x for x in s if x["plan"] and votes[" ".join(x["plan"])] == top)
                row["sc"] = float(first["valid"])
            for a, f in AGGS.items():
                best = max(range(len(s)), key=lambda j: f(*per[j]) if s[j]["plan"] else -1e9)
                row[a] = float(s[best]["valid"])
            row["tokens"] = sum(x["tokens"] for x in s)
            res[r["id"]][str(n)] = row
    return res


def summarize(res, ns, boots=2000, seed=0):
    ids = sorted(res)
    rng = random.Random(seed)
    out = {"n_problems": len(ids), "by_n": {}}
    for n in ns:
        m = {k: sum(res[i][str(n)][k] for i in ids) / len(ids) for k in METHODS}
        m["tokens_per_problem"] = sum(res[i][str(n)]["tokens"] for i in ids) / len(ids)
        for a in AGGS:
            d = [res[i][str(n)][a] - res[i][str(n)]["sc"] for i in ids]
            bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(boots))
            m[f"{a}_minus_sc"] = {"mean": sum(d) / len(d), "ci95": [bs[int(.025 * boots)], bs[int(.975 * boots) - 1]],
                                  "wins": sum(x > 0 for x in d), "losses": sum(x < 0 for x in d)}
        out["by_n"][str(n)] = m
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--scorer", choices=["feature", "neural"], required=True)
    ap.add_argument("--problems", type=Path, default=Path("data/blocksworld/problems"))
    ap.add_argument("--labeled", type=Path, default=Path("data/labeled"))
    ap.add_argument("--workdir", type=Path, default=Path("data/cv"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--train-sizes", type=int, nargs="*", default=[])
    ap.add_argument("--test-sizes", type=int, nargs="*", default=[])
    ap.add_argument("--ns", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--label-mode", choices=["process", "outcome"], default="process",
                    help="outcome = train the verifier on final plan validity only (ablation of step labels)")
    ap.add_argument("--dedup", action="store_true",
                    help="group folds by problem identity so identical (init, goal) problems never straddle train/test")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    recs = read_jsonl(args.runs)
    by_id = {r["id"]: r for r in recs}
    ids_by_size = {}
    for r in recs:
        ids_by_size.setdefault(r["n_blocks"], []).append(r["id"])
    rows = [r for s in ("train", "val", "test") for r in read_jsonl(args.labeled / f"{s}.jsonl")]
    here = Path(__file__).resolve().parent

    pooled, aucs = {}, {}
    for name, tr, va, te in make_folds(ids_by_size, args.folds, args.train_sizes, args.test_sizes,
                                         (lambda i: problem_key(args.problems, i)) if args.dedup else (lambda i: i)):
        d = args.workdir / name
        d.mkdir(parents=True, exist_ok=True)
        for split, ids in (("train", tr), ("val", va), ("test", te)):
            write_split(rows, ids, d / f"{split}.jsonl")
        if args.scorer == "feature":
            subprocess.run([sys.executable, str(here / "baseline_features.py"), "--labeled", str(d), "--out", str(d / "model")], check=True)
            model_path = d / "model" / "scorer.pkl"
        else:
            subprocess.run([sys.executable, str(here / "train_verifier.py"), "--labeled", str(d), "--problems", str(args.problems),
                            "--model", args.model, "--out", str(d / "model"), "--epochs", str(args.epochs),
                            "--batch", str(args.batch), "--label-mode", args.label_mode], check=True)
            model_path = d / "model"
        scorer = load_scorer(args.scorer, model_path, args.problems)
        res = eval_problems(scorer, [by_id[i] for i in te], args.ns)
        pooled.update(res)
        print(f"{name}: {len(te)} held-out problems done", flush=True)
        del scorer

    summary = summarize(pooled, args.ns)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "per_problem": pooled}, indent=1))
    print(f"\n{summary['n_problems']} held-out problems  (scorer={args.scorer}, "
          f"{'train ' + str(args.train_sizes) + ' -> test ' + str(args.test_sizes) if args.test_sizes else str(args.folds) + '-fold CV'})")
    print(f"{'N':>3} {'tokens':>7} {'random':>7} {'SC':>6} " + " ".join(f"{a:>10}" for a in AGGS) + f" {'oracle':>7}   legal_sum - SC [95% CI]  W/L")
    for n in args.ns:
        m = summary["by_n"][str(n)]
        d = m["legal_sum_minus_sc"]
        print(f"{n:>3} {m['tokens_per_problem']:>7.0f} {m['random']:>7.1%} {m['sc']:>6.1%} "
              + " ".join(f"{m[a]:>10.1%}" for a in AGGS) + f" {m['oracle']:>7.1%}   "
              f"{d['mean']:+.1%} [{d['ci95'][0]:+.1%}, {d['ci95'][1]:+.1%}]  {d['wins']}/{d['losses']}")


if __name__ == "__main__":
    main()
