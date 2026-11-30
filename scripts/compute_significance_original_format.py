#!/usr/bin/env python3
"""
Compute bootstrap CIs using the SAME scoring method as the paper
(original reference format + plain chrF labeled as chrF++).

This ensures the CIs correspond to the scores already in the paper.
"""

import os, json, argparse, numpy as np, pandas as pd, sacrebleu
from pathlib import Path
from multiprocessing import Pool, cpu_count
from functools import partial

RESULT_DIRS = ["results", "fewshot_evaluation_results"]
N_BOOTSTRAP = 1000
SEED = 12345


def load_csv(path):
    df = pd.read_csv(path)
    for col in ("reference", "hypothesis"):
        df[col] = df[col].astype(str).fillna("")
    return df


def detect_metadata(filename, has_pivot_col):
    fname = Path(filename).stem
    language = "Konkani" if fname.startswith("konkani") else (
        "Tunisian Arabic" if fname.startswith("arabic") else "unknown")
    k = None
    parts = fname.split("_k")
    if len(parts) >= 2:
        try: k = int(parts[-1])
        except ValueError: pass
    if "Hermes" in fname: model = "Hermes-2-Pro"
    elif "TowerInstruct" in fname: model = "TowerInstruct"
    elif fname.startswith("konkani_test_k"): model = "TowerInstruct"
    else: model = "unknown"
    setting = "pivot" if has_pivot_col else "direct"
    return dict(language=language, model=model, k=k, setting=setting)


def _bootstrap_one_file(csv_path, n_bootstrap, seed):
    df = load_csv(csv_path)
    has_pivot = "pivot" in df.columns
    meta = detect_metadata(os.path.basename(csv_path), has_pivot)
    refs = df["reference"].tolist()
    hyps = df["hypothesis"].tolist()
    n = len(refs)
    rng = np.random.RandomState(seed)

    # === ORIGINAL paper format: [[ref] for ref in refs] and plain chrF ===
    orig_refs = [[ref] for ref in refs]

    # BLEU (original format)
    bleu_obj = sacrebleu.BLEU()
    bleu_corpus = bleu_obj.corpus_score(hyps, orig_refs)
    bleu_bs = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        bh = [hyps[i] for i in idx]
        br = [[refs[i]] for i in idx]  # original format per sample
        bleu_bs.append(bleu_obj.corpus_score(bh, br))
    bleu_corpus.estimate_ci(bleu_bs)

    # chrF (plain, no word_order — what paper actually computed, labeled as chrF++)
    chrf_obj = sacrebleu.CHRF(word_order=0)
    chrf_corpus = chrf_obj.corpus_score(hyps, orig_refs)
    chrf_bs = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        bh = [hyps[i] for i in idx]
        br = [[refs[i]] for i in idx]
        chrf_bs.append(chrf_obj.corpus_score(bh, br))
    chrf_corpus.estimate_ci(chrf_bs)

    # Correct format signatures (for reporting)
    bleu_correct = sacrebleu.BLEU()
    bleu_correct.corpus_score(hyps, [refs])
    chrf_correct = sacrebleu.CHRF(word_order=2)
    chrf_correct.corpus_score(hyps, [refs])

    return dict(
        file=csv_path, **meta, n_samples=n,
        BLEU=dict(
            score=round(bleu_corpus.score, 2),
            ci=round(bleu_corpus._ci, 2),
            ci_low=round(bleu_corpus._mean - bleu_corpus._ci, 2),
            ci_high=round(bleu_corpus._mean + bleu_corpus._ci, 2),
        ),
        chrF=dict(
            score=round(chrf_corpus.score, 2),
            ci=round(chrf_corpus._ci, 2),
            ci_low=round(chrf_corpus._mean - chrf_corpus._ci, 2),
            ci_high=round(chrf_corpus._mean + chrf_corpus._ci, 2),
        ),
        signatures=dict(
            BLEU=bleu_correct.get_signature(),
            chrFpp=chrf_correct.get_signature(),
        ),
    )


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

    csv_files = []
    for d in args.result_dirs:
        if not os.path.isdir(d): continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".csv"):
                csv_files.append(os.path.join(d, f))

    print(f"Found {len(csv_files)} CSV files | {workers} workers | "
          f"{args.n_bootstrap} bootstrap resamples\n")

    fn = partial(_bootstrap_one_file, n_bootstrap=args.n_bootstrap, seed=args.seed)
    with Pool(workers) as pool:
        raw_results = pool.map(fn, csv_files)

    # Print results
    print(f"{'Language':20s} {'Model':15s} {'k':>3s} {'Setting':7s} "
          f"{'BLEU':>7s} {'±':>5s} {'chrF':>7s} {'±':>5s}")
    print("-" * 80)
    all_results = {}
    for r in sorted(raw_results, key=lambda x: (x["language"], x["model"], x["k"] or 0, x["setting"])):
        b, c = r["BLEU"], r["chrF"]
        print(f"{r['language']:20s} {r['model']:15s} {str(r['k']):>3s} "
              f"{r['setting']:7s} {b['score']:7.2f} {b['ci']:5.2f} "
              f"{c['score']:7.2f} {c['ci']:5.2f}")
        all_results[r["file"]] = r

    # Save
    out = os.path.join(args.output_dir, "original_format_with_cis.json")
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n→ {out}")

    # Print signatures
    sigs = list(all_results.values())[0]["signatures"]
    print(f"\nSacreBLEU signatures (correct format, for paper):")
    print(f"  BLEU:   {sigs['BLEU']}")
    print(f"  chrF++: {sigs['chrFpp']}")


if __name__ == "__main__":
    main()
