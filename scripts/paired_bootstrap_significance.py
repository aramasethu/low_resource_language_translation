"""
Paired Bootstrap Resampling for Statistical Significance Testing.

Computes real p-values for pivot vs. direct translation comparisons
using paired bootstrap resampling (Koehn, 2004).

For each sentence i, we have:
  - score_pivot[i]   (sentence-level BLEU or chrF++ from the pivot system)
  - score_direct[i]  (sentence-level BLEU or chrF++ from the direct system)

The null hypothesis is that the two systems perform equally well.
We test this by resampling the sentence-level score *differences* and
checking how often the resampled mean flips sign.
"""

import pandas as pd
import sacrebleu
import numpy as np
import json
import os
import argparse
from collections import defaultdict


def get_sentence_scores(references, hypotheses, metric="bleu"):
    """Compute sentence-level scores for a list of (ref, hyp) pairs."""
    scores = []
    for ref, hyp in zip(references, hypotheses):
        ref_str = str(ref).strip()
        hyp_str = str(hyp).strip()
        if not ref_str or not hyp_str or pd.isna(ref) or pd.isna(hyp):
            continue
        if metric == "bleu":
            s = sacrebleu.sentence_bleu(hyp_str, [ref_str]).score
        elif metric == "chrf++":
            s = sacrebleu.sentence_chrf(hyp_str, [ref_str], word_order=2).score
        elif metric == "chrf":
            s = sacrebleu.sentence_chrf(hyp_str, [ref_str], word_order=0).score
        else:
            raise ValueError(f"Unknown metric: {metric}")
        scores.append(s)
    return scores


def get_corpus_score(references, hypotheses, metric="bleu"):
    """Compute corpus-level score."""
    refs_clean = []
    hyps_clean = []
    for ref, hyp in zip(references, hypotheses):
        ref_str = str(ref).strip()
        hyp_str = str(hyp).strip()
        if not ref_str or not hyp_str or pd.isna(ref) or pd.isna(hyp):
            continue
        refs_clean.append(ref_str)
        hyps_clean.append(hyp_str)

    if not refs_clean:
        return 0.0

    if metric == "bleu":
        return sacrebleu.corpus_bleu(hyps_clean, [refs_clean]).score
    elif metric == "chrf++":
        return sacrebleu.corpus_chrf(hyps_clean, [refs_clean], word_order=2).score
    elif metric == "chrf":
        return sacrebleu.corpus_chrf(hyps_clean, [refs_clean], word_order=0).score
    else:
        raise ValueError(f"Unknown metric: {metric}")


def paired_bootstrap_test(scores_a, scores_b, num_samples=1000, seed=12345):
    """
    Paired bootstrap resampling test (Koehn, 2004).

    Tests whether system A is significantly better than system B.

    Returns:
        delta: mean(scores_a) - mean(scores_b)
        p_value: proportion of bootstrap samples where B >= A
        ci_a: (lower, upper) 95% CI for system A's mean
        ci_b: (lower, upper) 95% CI for system B's mean
    """
    assert len(scores_a) == len(scores_b), \
        f"Score lists must have same length: {len(scores_a)} vs {len(scores_b)}"

    n = len(scores_a)
    scores_a = np.array(scores_a)
    scores_b = np.array(scores_b)

    observed_delta = np.mean(scores_a) - np.mean(scores_b)

    rng = np.random.RandomState(seed)

    count_b_wins = 0
    bootstrap_means_a = []
    bootstrap_means_b = []

    for _ in range(num_samples):
        indices = rng.choice(n, n, replace=True)
        sample_a = scores_a[indices]
        sample_b = scores_b[indices]

        mean_a = np.mean(sample_a)
        mean_b = np.mean(sample_b)

        bootstrap_means_a.append(mean_a)
        bootstrap_means_b.append(mean_b)

        # Count how often B is at least as good as A
        if mean_b >= mean_a:
            count_b_wins += 1

    p_value = count_b_wins / num_samples

    # 95% CIs
    bootstrap_means_a = np.sort(bootstrap_means_a)
    bootstrap_means_b = np.sort(bootstrap_means_b)
    ci_a = (bootstrap_means_a[int(0.025 * num_samples)],
            bootstrap_means_a[int(0.975 * num_samples)])
    ci_b = (bootstrap_means_b[int(0.025 * num_samples)],
            bootstrap_means_b[int(0.975 * num_samples)])

    return observed_delta, p_value, ci_a, ci_b


def normalize_csv(csv_path, lang_hint):
    """
    Load a CSV and normalize column names to (source, reference, hypothesis).
    Handles multiple CSV formats from different branches.
    """
    df = pd.read_csv(csv_path)
    cols = set(df.columns)

    # Standard format: source, reference, hypothesis
    if {'source', 'reference', 'hypothesis'}.issubset(cols):
        return df[['source', 'reference', 'hypothesis']].copy()

    # Konkani raw format: eng, gom, (hin, mar), prompt, response
    if 'eng' in cols and 'gom' in cols and 'response' in cols:
        out = df[['eng', 'gom', 'response']].copy()
        out.columns = ['source', 'reference', 'hypothesis']
        return out

    # Arabic raw format: en, tn, (msa, ...), prompt, response
    if 'en' in cols and 'tn' in cols and 'response' in cols:
        out = df[['en', 'tn', 'response']].copy()
        out.columns = ['source', 'reference', 'hypothesis']
        return out

    raise ValueError(f"Unknown CSV format in {csv_path}. Columns: {list(df.columns)}")


def align_by_source(df_pivot, df_direct):
    """
    Align two DataFrames by their 'source' column so we compare
    the same sentences. Returns aligned (refs, hyps_pivot, hyps_direct).
    """
    # Try merging on source + reference first (exact match)
    merged = pd.merge(
        df_pivot[['source', 'reference', 'hypothesis']],
        df_direct[['source', 'reference', 'hypothesis']],
        on=['source', 'reference'],
        suffixes=('_pivot', '_direct'),
        how='inner'
    )

    # If that yields too few results, fall back to source-only merge
    if len(merged) < min(len(df_pivot), len(df_direct)) * 0.5:
        merged = pd.merge(
            df_pivot[['source', 'reference', 'hypothesis']],
            df_direct[['source', 'reference', 'hypothesis']],
            on='source',
            suffixes=('_pivot', '_direct'),
            how='inner'
        )
        # Use reference from pivot side (should be the same)
        merged['reference'] = merged['reference_pivot']

    # Drop any rows with NaN or empty hypotheses
    for col in ['hypothesis_pivot', 'hypothesis_direct']:
        if col in merged.columns:
            merged = merged.dropna(subset=[col])
            merged = merged[merged[col].astype(str).str.strip() != '']

    return (
        merged['reference'].tolist() if 'reference' in merged.columns
            else merged['reference_pivot'].tolist(),
        merged['hypothesis_pivot'].tolist(),
        merged['hypothesis_direct'].tolist()
    )


def main():
    parser = argparse.ArgumentParser(
        description="Paired bootstrap significance test for pivot vs. direct translation.")
    parser.add_argument("--data-dir", default="paired_bootstrap_data",
                        help="Directory containing pivot/ and direct/ subdirs with CSVs")
    parser.add_argument("--num-samples", type=int, default=1000,
                        help="Number of bootstrap resamples")
    parser.add_argument("--output", default="significance_results/paired_bootstrap_results.json",
                        help="Output JSON path")
    args = parser.parse_args()

    pivot_dir = os.path.join(args.data_dir, "pivot")
    direct_dir = os.path.join(args.data_dir, "direct")

    # Discover all matching pairs
    pivot_files = {f for f in os.listdir(pivot_dir) if f.endswith('.csv') and '_exp' not in f}
    direct_files = {f for f in os.listdir(direct_dir) if f.endswith('.csv')}
    common_files = sorted(pivot_files & direct_files)

    print(f"Found {len(common_files)} matching pivot/direct pairs\n")
    print(f"{'Comparison':<35} {'Metric':<8} {'N':>4} {'Pivot':>8} {'Direct':>8} "
          f"{'Δ':>7} {'p-val':>7} {'Sig?':>5}")
    print("=" * 95)

    all_results = []

    for filename in common_files:
        # Parse filename: e.g., konkani_Hermes_k0.csv
        parts = filename.replace('.csv', '').split('_')
        lang = parts[0].replace('konkani', 'Konkani').replace('arabic', 'Tunisian Arabic')
        model = parts[1]
        k_val = parts[2]

        pivot_path = os.path.join(pivot_dir, filename)
        direct_path = os.path.join(direct_dir, filename)

        lang_hint = "konkani" if "konkani" in lang.lower() else "arabic"
        df_pivot = normalize_csv(pivot_path, lang_hint)
        df_direct = normalize_csv(direct_path, lang_hint)

        refs, hyps_pivot, hyps_direct = align_by_source(df_pivot, df_direct)
        n_aligned = len(refs)

        if n_aligned == 0:
            print(f"  {lang} {model} {k_val}: NO aligned sentences found — skipping")
            continue

        for metric in ["bleu", "chrf++"]:
            scores_pivot = get_sentence_scores(refs, hyps_pivot, metric=metric)
            scores_direct = get_sentence_scores(refs, hyps_direct, metric=metric)

            # Corpus-level scores
            corpus_pivot = get_corpus_score(refs, hyps_pivot, metric=metric)
            corpus_direct = get_corpus_score(refs, hyps_direct, metric=metric)

            delta, p_value, ci_pivot, ci_direct = paired_bootstrap_test(
                scores_pivot, scores_direct, num_samples=args.num_samples
            )

            sig = "✓" if p_value < 0.05 else "✗"
            label = f"{lang} {model} {k_val}"

            print(f"  {label:<35} {metric:<8} {n_aligned:>4} "
                  f"{corpus_pivot:>8.2f} {corpus_direct:>8.2f} "
                  f"{delta:>+7.2f} {p_value:>7.4f} {sig:>5}")

            all_results.append({
                'language': lang,
                'model': model,
                'k': k_val,
                'metric': metric,
                'n_sentences': n_aligned,
                'corpus_pivot': round(corpus_pivot, 2),
                'corpus_direct': round(corpus_direct, 2),
                'delta': round(delta, 4),
                'p_value': round(p_value, 4),
                'significant': p_value < 0.05,
                'ci_pivot': [round(ci_pivot[0], 2), round(ci_pivot[1], 2)],
                'ci_direct': [round(ci_direct[0], 2), round(ci_direct[1], 2)],
            })

        print()  # blank line between files

    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {args.output}")

    # Print a LaTeX-friendly summary for copy-paste
    print("\n" + "=" * 80)
    print("LaTeX-ready summary (for §Statistical Significance):")
    print("=" * 80)
    for r in all_results:
        if r['k'] == 'k0':
            print(f"% {r['language']:<20} {r['model']:<10} {r['metric']:<8} "
                  f"Δ={r['delta']:>+7.2f}  p={r['p_value']:.4f}  "
                  f"{'SIG' if r['significant'] else 'n.s.'}")


if __name__ == "__main__":
    main()
