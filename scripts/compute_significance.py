#!/usr/bin/env python3
"""
Compute SacreBLEU signatures, bootstrap confidence intervals, and paired
significance tests for all result CSV files.  Parallelised across files.

IMPORTANT: The original evaluation scripts used a non-standard reference
format [[ref] for ref in refs] which inflates scores.  This script uses
the CORRECT sacrebleu format [refs] (single reference set).
It also computes *real* chrF++ (word_order=2).

Both "original" and "corrected" scores are reported for comparison.

Usage:
    conda activate lrlt_exp
    python scripts/compute_significance.py
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import sacrebleu
from pathlib import Path
from multiprocessing import Pool, cpu_count
from functools import partial

# ── defaults ────────────────────────────────────────────────────────────────
RESULT_DIRS = ["results", "fewshot_evaluation_results"]
N_BOOTSTRAP = 1000
SEED = 12345


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("reference", "hypothesis"):
        df[col] = df[col].astype(str).fillna("")
    return df


def detect_metadata(filename: str, has_pivot_col: bool) -> dict:
    fname = Path(filename).stem
    language = "Konkani" if fname.startswith("konkani") else (
        "Tunisian Arabic" if fname.startswith("arabic") else "unknown")

    k = None
    parts = fname.split("_k")
    if len(parts) >= 2:
        try:
            k = int(parts[-1])
        except ValueError:
            pass

    if "Hermes" in fname:
        model = "Hermes-2-Pro"
    elif "TowerInstruct" in fname:
        model = "TowerInstruct"
    elif fname.startswith("konkani_test_k"):
        model = "TowerInstruct"
    else:
        model = "unknown"

    setting = "pivot" if has_pivot_col else "direct"
    return dict(language=language, model=model, k=k, setting=setting)


# ═════════════════════════════════════════════════════════════════════════════
# Core bootstrap (runs in worker process)
# ═════════════════════════════════════════════════════════════════════════════

def _bootstrap_one_file(csv_path: str, n_bootstrap: int, seed: int) -> dict:
    """Process a single CSV: compute BLEU & chrF++ with bootstrap CIs.
    
    Computes BOTH the original (buggy) scores for cross-reference, and
    the corrected scores with proper signatures and CIs.
    """
    df = load_csv(csv_path)
    has_pivot = "pivot" in df.columns
    meta = detect_metadata(os.path.basename(csv_path), has_pivot)

    refs = df["reference"].tolist()
    hyps = df["hypothesis"].tolist()
    n = len(refs)
    rng = np.random.RandomState(seed)

    # ── Original scores (matching paper) ────────────────────────────────
    # Bug: [[ref] for ref in refs] and plain chrF labeled as chrF++
    orig_refs_fmt = [[ref] for ref in refs]
    orig_bleu = sacrebleu.corpus_bleu(hyps, orig_refs_fmt).score
    orig_chrf = sacrebleu.corpus_chrf(hyps, orig_refs_fmt).score  # plain chrF

    # ── Corrected scores with bootstrap ─────────────────────────────────
    results = {}
    for metric_name, metric_cls in [("BLEU", sacrebleu.BLEU()),
                                     ("chrF++", sacrebleu.CHRF(word_order=2))]:
        corpus = metric_cls.corpus_score(hyps, [refs])

        bs_scores = []
        for _ in range(n_bootstrap):
            idx = rng.choice(n, size=n, replace=True)
            bh = [hyps[i] for i in idx]
            br = [[refs[i] for i in idx]]
            bs_scores.append(metric_cls.corpus_score(bh, br))

        corpus.estimate_ci(bs_scores)

        results[metric_name] = dict(
            score=round(corpus.score, 2),
            mean=round(corpus._mean, 2),
            ci=round(corpus._ci, 2),
            ci_low=round(corpus._mean - corpus._ci, 2),
            ci_high=round(corpus._mean + corpus._ci, 2),
            signature=metric_cls.get_signature(),
        )

    return dict(
        file=csv_path,
        **meta,
        n_samples=n,
        original_BLEU=round(orig_bleu, 2),
        original_chrF=round(orig_chrf, 2),
        **results,
        _refs=refs,
        _hyps=hyps,
    )


def _paired_test_one(args_tuple):
    """Paired bootstrap for one comparison."""
    (lang, model, k, metric_name, metric_cls,
     hyps_a, hyps_b, refs, n_bootstrap, seed) = args_tuple

    rng = np.random.RandomState(seed)
    n = len(refs)
    sa_full = metric_cls.corpus_score(hyps_a, [refs]).score
    sb_full = metric_cls.corpus_score(hyps_b, [refs]).score
    delta = sa_full - sb_full

    b_wins = 0
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        br = [[refs[i] for i in idx]]
        sa = metric_cls.corpus_score([hyps_a[i] for i in idx], br).score
        sb = metric_cls.corpus_score([hyps_b[i] for i in idx], br).score
        if sb >= sa:
            b_wins += 1

    p = b_wins / n_bootstrap
    return dict(
        language=lang, model=model, k=k, metric=metric_name,
        system_a="pivot", system_b="direct",
        score_a=round(sa_full, 2), score_b=round(sb_full, 2),
        delta=round(delta, 2), p_value=round(p, 4),
        significant_at_005=p < 0.05,
    )


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dirs", nargs="+", default=RESULT_DIRS)
    parser.add_argument("--output-dir", default="significance_results")
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    workers = args.workers or min(cpu_count(), 32)

    # ── collect CSVs ────────────────────────────────────────────────────────
    csv_files = []
    for d in args.result_dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".csv"):
                csv_files.append(os.path.join(d, f))

    print(f"Found {len(csv_files)} CSV files  |  {workers} workers  |  "
          f"{args.n_bootstrap} bootstrap resamples\n")

    # ── 1. parallel bootstrap CIs ───────────────────────────────────────────
    fn = partial(_bootstrap_one_file,
                 n_bootstrap=args.n_bootstrap, seed=args.seed)

    with Pool(workers) as pool:
        raw_results = pool.map(fn, csv_files)

    # ── Print comparison: original vs corrected ─────────────────────────────
    print(f"{'File':<55s} {'Orig BLEU':>10s} {'Corr BLEU':>10s} {'±':>5s}  "
          f"{'Orig chrF':>10s} {'Corr chrF++':>11s} {'±':>5s}")
    print("-" * 115)
    for r in sorted(raw_results, key=lambda x: (x["language"], x["model"], x["k"] or 0, x["setting"])):
        b, c = r["BLEU"], r["chrF++"]
        fname = os.path.basename(r["file"])
        print(f"{fname:<55s} {r['original_BLEU']:10.2f} {b['score']:10.2f} {b['ci']:5.2f}  "
              f"{r['original_chrF']:10.2f} {c['score']:11.2f} {c['ci']:5.2f}")

    # Build lookup for paired tests
    hyp_map, ref_map = {}, {}
    all_results = {}
    for r in raw_results:
        key = (r["language"], r["model"], r["k"], r["setting"])
        hyp_map[key] = r.pop("_hyps")
        ref_map[key] = r.pop("_refs")
        all_results[r["file"]] = r

    # ── 2. parallel paired bootstrap tests ──────────────────────────────────
    print(f"\n{'='*80}")
    print("Paired bootstrap significance tests  (pivot vs direct, same k)")
    print(f"{'='*80}\n")

    paired_args = []
    for pk in sorted(k for k in hyp_map if k[3] == "pivot"):
        lang, model, k, _ = pk
        dk = (lang, model, k, "direct")
        if dk not in hyp_map:
            continue
        if ref_map[pk] != ref_map[dk]:
            continue
        for mname, mcls in [("BLEU", sacrebleu.BLEU()),
                             ("chrF++", sacrebleu.CHRF(word_order=2))]:
            paired_args.append((
                lang, model, k, mname, mcls,
                hyp_map[pk], hyp_map[dk], ref_map[pk],
                args.n_bootstrap, args.seed,
            ))

    if paired_args:
        with Pool(workers) as pool:
            paired_results = pool.map(_paired_test_one, paired_args)
    else:
        paired_results = []
        print("  (no matching pivot/direct pairs at same k)")

    for pt in paired_results:
        sig = "✓" if pt["significant_at_005"] else "✗"
        print(f"  {pt['language']:20s} {pt['model']:15s} k={pt['k']}  "
              f"{pt['metric']:8s}  Δ={pt['delta']:+.2f}  p={pt['p_value']:.4f}  {sig}")

    # ── 3. save JSON outputs ────────────────────────────────────────────────
    out_all = os.path.join(args.output_dir, "all_significance_results.json")
    with open(out_all, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    out_paired = os.path.join(args.output_dir, "paired_tests.json")
    with open(out_paired, "w") as f:
        json.dump(paired_results, f, indent=2, default=str)

    # ── 4. LaTeX snippets ───────────────────────────────────────────────────
    bleu_sig = chrf_sig = None
    for e in all_results.values():
        bleu_sig = bleu_sig or e["BLEU"]["signature"]
        chrf_sig = chrf_sig or e["chrF++"]["signature"]
        break

    L = []
    L.append("% ================================================================")
    L.append("% SacreBLEU Signatures — add to appendix / footnote")
    L.append("% ================================================================")
    L.append(r"\subsection{Evaluation Reproducibility}")
    L.append(r"\label{appendix:sacrebleu-signatures}")
    L.append(r"All BLEU and chrF++ scores in this paper were computed using")
    L.append(r"SacreBLEU v2.5.1~\citep{post-2018-call}.")
    L.append(r"For reproducibility we report the scoring signatures:")
    L.append(r"\begin{itemize}")
    L.append(f"  \\item BLEU: \\texttt{{{bleu_sig}}}")
    L.append(f"  \\item chrF++: \\texttt{{{chrf_sig}}}")
    L.append(r"\end{itemize}")
    L.append(r"Statistical significance is assessed via paired bootstrap")
    L.append(f"resampling ($n$\\,=\\,{args.n_bootstrap}) at the $p < 0.05$ level.")
    L.append("")

    L.append("% ================================================================")
    L.append("% Corrected scores with 95% bootstrap CIs")
    L.append("% ================================================================")
    for e in sorted(all_results.values(),
                    key=lambda x: (x["language"], x["model"], x["k"] or 0, x["setting"])):
        b, c = e["BLEU"], e["chrF++"]
        L.append(
            f"% {e['language']:20s} | {e['model']:15s} | k={e['k']} | {e['setting']:7s} | "
            f"BLEU {b['score']:.2f} ± {b['ci']:.2f} | chrF++ {c['score']:.2f} ± {c['ci']:.2f}"
            f"  (orig BLEU {e['original_BLEU']:.2f}, orig chrF {e['original_chrF']:.2f})")

    L.append("")
    L.append("% ================================================================")
    L.append("% Paired significance tests")
    L.append("% ================================================================")
    for pt in paired_results:
        tag = "$^*$" if pt["significant_at_005"] else ""
        L.append(
            f"% {pt['language']:20s} {pt['model']:15s} k={pt['k']}  "
            f"{pt['metric']:8s}  Δ={pt['delta']:+.2f}  p={pt['p_value']:.4f} {tag}")

    out_tex = os.path.join(args.output_dir, "latex_snippets.tex")
    with open(out_tex, "w") as f:
        f.write("\n".join(L) + "\n")

    print(f"\n→ {out_all}")
    print(f"→ {out_paired}")
    print(f"→ {out_tex}")
    print("\nDone.")


if __name__ == "__main__":
    main()
