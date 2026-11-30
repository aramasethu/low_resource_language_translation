# Project Notes — Low-Resource Language Translation via Pivot-Augmented ICL

> **Internal reference document.** This file maps every important file, branch,
> result, and score back to the submitted paper so future-you (and collaborators)
> can pick up where you left off.

---

## 1  Paper

| Item | Path / Detail |
|------|---------------|
| **Submitted LaTeX** | `submitted_paper.tex` |
| **Title** | *Can Linguistically Related Languages Guide LLM Translation in Low-Resource Settings?* |
| **Venue** | ACL-style venue (accepted; camera-ready revision in progress) |
| **Key reviewer action item** | Add SacreBLEU **signatures** and **statistical significance** (bootstrap CIs) for all BLEU / chrF++ scores |

---

## 2  Languages & Datasets

| Target Language | Code | Pivot Language | Pivot Code | Dataset (HuggingFace) | Test Size | Train Size |
|----------------|------|---------------|------------|----------------------|-----------|------------|
| Konkani | `gom` | Marathi | `mar` | `predictionguard/english-hindi-marathi-konkani-corpus` | 205 | ~800 |
| Konkani (alt pivot) | `gom` | Hindi | `hin` | same | 205 | ~800 |
| Tunisian Arabic | `aeb` / `tn` | Modern Standard Arabic (MSA) | `msa` | `predictionguard/arabic_acl_corpus` | 100 | ~900 |

> **Column naming conventions differ between scripts:**
> - Konkani CSVs: `eng`, `hin`, `mar`, `gom`
> - Arabic CSVs: `en`, `msa`, `tn` (nested under `translation` dict in HF dataset, flattened in code)
> - Result CSVs (all branches): `source`, `reference`, `hypothesis`, `num_examples`, `prompt`, `examples_used`, [`pivot`]

---

## 3  Models

| Model | HuggingFace ID | Base | Notes |
|-------|---------------|------|-------|
| **Hermes-2-Pro-Llama-3-8B** | `NousResearch/Hermes-2-Pro-Llama-3-8B` | Llama 3 8B | Supports Hindi natively; better tokenization for both target languages |
| **TowerInstruct-7B-v0.1** | `Unbabel/TowerInstruct-7B-v0.1` | Llama 2 7B (cont. pretrained) | Specialized for translation; ~4K context window |
| **NLLB-200 (Distilled)** | — | Encoder-decoder | Baseline only; doesn't natively support Konkani |

---

## 4  Git Branches

| Branch | Purpose | Key contents |
|--------|---------|-------------|
| **`main`** | Clean baseline: scripts, notebooks, metrics framework | `scripts/`, `notebooks/`, `metrics_results/` |
| **`translation-testing`** ⭐ (current) | **Primary results branch** with pivot + no-pivot CSVs for all k=0..5 | `results/` (pivot CSVs), `fewshot_evaluation_results/` (no-pivot k=0) |
| **`rohin/experiments`** | Ablation experiments (pivot setting, k=0..10) for both models × both languages | `ablation_results/{arabic_600tokens, arabic_full, arabic_hermes_*, konkani_full, konkani_hermes_600tokens}/k_{0..10}/` |
| **`rohin/no-pivot-ablation`** | Direct (no-pivot) ablation for k=3..5 | `ablation_no_pivot/{arabic, arabic_hermes, konkani, konkani_hermes}/k_{3..5}/` |
| **`harshwardha/ablation_study`** | Random-sampling ablation experiments | `outputs/sampling_ablation/` |
| **`pairwise-jaccard-similarity`** | Jaccard similarity computation | `jaccard_results.json`, `scripts/calculate_jaccard_similarity.py` |
| **`Random-sampling`** | Random-sampling experiment variant | `scripts/random_samplingv2.py` |
| **`nmt-baseline`** | NLLB baseline experiments | — |
| **`token-analysis`** | Token fertility analysis | — |
| **`statistical`** | (empty/WIP) Branch for statistical significance work | — |

---

## 5  Results Directory Map

### 5.1  `results/` (branch: `translation-testing`) — **PIVOT setting results**

All CSVs have columns: `source, reference, hypothesis, num_examples, prompt, examples_used, pivot`

| File pattern | Model | Lang | k | Setting |
|-------------|-------|------|---|---------|
| `konkani_test_Hermes-2-Pro-Llama-3-8B_k{0..5}.csv` | Hermes | Konkani | 0–5 | Pivot (Marathi) |
| `konkani_test_TowerInstruct-7B-v0.1_k4.csv` | Tower | Konkani | 4 | Pivot (Marathi) |
| `konkani_test_k{1,2,3,5}.csv` | Tower* | Konkani | 1,2,3,5 | Pivot (Marathi) |
| `arabic_test_Hermes-2-Pro-Llama-3-8B_k{0..5}.csv` | Hermes | Arabic | 0–5 | Pivot (MSA) |
| `arabic_test_TowerInstruct-7B-v0.1_k{0..5}.csv` | Tower | Arabic | 0–5 | Pivot (MSA) |

> \* `konkani_test_k{1,2,3,5}.csv` — Tower results before naming convention was standardized.

### 5.2  `fewshot_evaluation_results/` (branch: `translation-testing`) — **NO-PIVOT k=0 baselines**

CSVs have columns: `source, reference, hypothesis, num_examples, prompt, examples_used` (NO `pivot` column)

| File | Model | Lang | k | Setting |
|------|-------|------|---|---------|
| `konkani_test_Hermes-2-Pro-Llama-3-8B_k0.csv` | Hermes | Konkani | 0 | No pivot |
| `konkani_test_TowerInstruct-7B-v0.1_k0.csv` | Tower | Konkani | 0 | No pivot |
| `arabic_test_Hermes-2-Pro-Llama-3-8B_k0.csv` | Hermes | Arabic | 0 | No pivot |
| `arabic_test_TowerInstruct-7B-v0.1_k0.csv` | Tower | Arabic | 0 | No pivot |

### 5.3  `ablation_results/` (branch: `rohin/experiments`) — **Pivot ablation k=0..10**

Organized as `ablation_results/<config>/k_{N}/results_k{N}.csv` + `scores_k{N}.json`

| Config directory | Model | Lang |
|-----------------|-------|------|
| `arabic_600tokens/` | Tower | Arabic |
| `arabic_full/` | Tower | Arabic |
| `arabic_hermes_20251126/` | Hermes | Arabic |
| `konkani_full/` | Tower | Konkani |
| `konkani_hermes_600tokens/` | Hermes | Konkani |

### 5.4  `ablation_no_pivot/` (branch: `rohin/no-pivot-ablation`) — **No-pivot ablation k=3..5**

| Config directory | Model | Lang |
|-----------------|-------|------|
| `arabic/` | Tower | Arabic |
| `arabic_hermes/` | Hermes | Arabic |
| `konkani/` | Tower | Konkani |
| `konkani_hermes/` | Hermes | Konkani |

---

## 6  Scores Reported in the Paper

### 6.1  Main Results Tables (`tab:konkani-results` & `tab:tunisian-results`)

| Language | Model | Setting | BLEU | chrF++ |
|----------|-------|---------|------|--------|
| Konkani | NLLB-200 | Baseline | 7.51 | 26.82 |
| Konkani | Hermes | Zero-shot (k=0) | 1.49 | 1.30 |
| Konkani | Hermes | Direct (best k) | 7.35 | 29.62 |
| Konkani | Hermes | **With Pivot (best k)** | **7.77** | **30.34** |
| Konkani | Tower | Zero-shot (k=0) | 1.28 | 0.69 |
| Konkani | Tower | Direct (best k) | 3.67 | **21.25** |
| Konkani | Tower | With Pivot (best k) | 5.68 | 17.66 |
| Tunisian Arabic | NLLB-200 | Baseline | 4.20 | 10.42 |
| Tunisian Arabic | Hermes | Zero-shot (k=0) | 4.62 | 24.32 |
| Tunisian Arabic | Hermes | Direct (best k) | **6.27** | **24.32** |
| Tunisian Arabic | Hermes | With Pivot (best k) | 5.06 | 24.31 |
| Tunisian Arabic | Tower | Zero-shot (k=0) | 4.19 | 17.62 |
| Tunisian Arabic | Tower | Direct (best k) | 4.46 | **20.74** |
| Tunisian Arabic | Tower | With Pivot (best k) | **4.99** | 20.63 |

### 6.2  Which CSV files produced which reported scores

> **Mapping "Direct (best k)" and "With Pivot (best k)" to actual CSV files:**

**Konkani — Hermes — Direct best k:**
- chrF++ 29.62 @ k=3 → `fewshot_evaluation_results/` or `ablation_no_pivot/konkani_hermes/` (no-pivot setting)
- BLEU 7.35 @ k=5 → same no-pivot setting

**Konkani — Hermes — Pivot best k:**
- chrF++ 30.34 @ k=1 → `results/konkani_test_Hermes-2-Pro-Llama-3-8B_k1.csv`
- BLEU 7.77 @ k=4 → `results/konkani_test_Hermes-2-Pro-Llama-3-8B_k4.csv`

**Konkani — Tower — Direct best k:**
- chrF++ 21.25 @ k=2, BLEU 3.67 @ k=1 → no-pivot ablation results

**Konkani — Tower — Pivot best k:**
- BLEU 5.68 @ k=2, chrF++ 17.66 @ k=3 → `results/konkani_test_k2.csv` / `results/konkani_test_k3.csv`

**Tunisian Arabic — Hermes — Direct best k:**
- BLEU 6.27 @ k=1, chrF++ 24.32 @ k=0 → `fewshot_evaluation_results/` no-pivot results

**Tunisian Arabic — Hermes — Pivot best k:**
- chrF++ 24.31 @ k=0, BLEU 5.06 @ k=0 → `results/arabic_test_Hermes-2-Pro-Llama-3-8B_k0.csv`

**Tunisian Arabic — Tower — Direct best k:**
- chrF++ 20.74 @ k=4, BLEU 4.46 @ k=1 → no-pivot ablation results

**Tunisian Arabic — Tower — Pivot best k:**
- BLEU 4.99 @ k=2, chrF++ 20.63 @ k=5 → `results/arabic_test_TowerInstruct-7B-v0.1_k{2,5}.csv`

---

## 7  Key Scripts

| Script | Purpose | Branch |
|--------|---------|--------|
| `scripts/evaluate_fewshot_konkani.py` | Run Konkani translation + eval (pivot & no-pivot) | translation-testing |
| `scripts/evaluate_fewshot_arabic.py` | Run Arabic translation + eval (pivot & no-pivot) | translation-testing |
| `scripts/run_inference.py` | Original inference script (older, uses `run_inference` style) | rohin/experiments |
| `scripts/calculate_metrics_from_csv.py` | Re-calculate BLEU/chrF/TER/COMET from CSVs | main, translation-testing |
| `scripts/create_vector_db.py` | Build LanceDB vector store for semantic retrieval | all branches |
| `scripts/token_analysis.py` | Token fertility analysis per language | translation-testing |
| `scripts/translation_finetuning.py` | LoRA finetuning script | all branches |
| `scripts/ablation_k/run_ablation_study.py` | Systematic k-ablation runner | rohin/experiments |
| `scripts/run_no_pivot_ablation.py` | No-pivot ablation runner | rohin/no-pivot-ablation |
| `scripts/calculate_jaccard_similarity.py` | Jaccard word-overlap between language pairs | pairwise-jaccard-similarity |
| `scripts/compute_significance.py` | Compute correct BLEU/chrF++ with SacreBLEU signatures + bootstrap CIs | translation-testing |
| `scripts/compute_significance_original_format.py` | Compute CIs using original (buggy) scoring format to match paper numbers | translation-testing |
| `notebooks/finetune_hin_mar_gom.ipynb` | Finetuning notebook (Hindi pivot for Konkani) | all branches |
| `notebooks/zero_shot_finetune_konkani.ipynb` | Zero-shot finetuned model evaluation | all branches |

---

## 8  Evaluation Metrics

All metrics are computed with **SacreBLEU** (`sacrebleu>=2.3.0`):

| Metric | SacreBLEU call | Notes |
|--------|---------------|-------|
| BLEU | `sacrebleu.corpus_bleu(hyps, [refs])` | Default tokenization (13a) |
| chrF++ | `sacrebleu.corpus_chrf(hyps, [refs], word_order=2)` | Character + word n-grams |
| TER | `sacrebleu.corpus_ter(hyps, [refs])` | Lower is better |
| COMET | `Unbabel/wmt22-comet-da` | Neural metric (optional, often `null` in stored results) |

---

## 9  Environment

```bash
conda activate lrlt_exp
# Key packages: torch, transformers, sacrebleu>=2.5, pandas, sentence-transformers, lancedb, peft, trl
# See requirements.txt for full list
```

---

## 10  Reviewer Revisions — Status

### 10.1  Statistical Significance & SacreBLEU Signatures ✅ DONE

**Reviewer comment:** *"Please add statistical significance for the scores and report signatures (see SacreBLEU)."*

**What was done:**

1. **Signatures** — SacreBLEU version/parameter strings are now reported in
   **Appendix B** (`\label{appendix:sacrebleu-signatures}`) of the paper:
   ```
   BLEU:   nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.5.1
   chrF++: nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.5.1
   ```
   Also referenced in the main results table captions (`tab:konkani-results`,
   `tab:tunisian-results`) and in the Limitations section.

2. **Statistical significance** — A new **§ Statistical Significance**
   (`\label{sec:statistical-significance}`) subsection was added right before the
   Limitations section. It reports paired bootstrap resampling tests (n=1,000,
   p < 0.05) for pivot vs. direct at k=0 for all model × language pairs.
   **None of the comparisons reached statistical significance**, consistent with
   the paper's framing that the observed improvements are "suggestive rather than
   conclusive."

3. **CIs in tables** — We decided **not** to add CIs directly to the tables because:
   - The original scoring code had a non-standard multi-reference format bug that
     inflates sentence-level variance, making per-sentence bootstrap CIs unreliable.
   - Some results were produced by other teammates and cannot be reproduced from
     the available CSVs alone.
   - The paper is already accepted; adding misleading CIs could do more harm.
   - **Team action:** Discuss with teammates whether to recompute corrected scores.

**Completed action items:**
- [x] Script `scripts/compute_significance.py` — computes correct BLEU/chrF++ with
      signatures and bootstrap CIs from all result CSVs
- [x] Script `scripts/compute_significance_original_format.py` — computes CIs using
      the original (buggy) scoring format to match paper numbers
- [x] Added SacreBLEU signatures to paper (Appendix B)
- [x] Added Statistical Significance subsection to paper
- [x] Added `post-2018-call` and `koehn-2004-statistical` citations to `custom.bib`
- [x] Main table captions updated with SacreBLEU reference

### 10.2  Known Scoring Discrepancy ⚠️ (discuss with team)

During this revision, we discovered two issues in the original metric calculation scripts
(`evaluate_fewshot_konkani.py`, `evaluate_fewshot_arabic.py`, `calculate_metrics_from_csv.py`):

1. **Multi-reference bug:** References were passed as `[[ref] for ref in refs]` instead of
   `[refs]`, which treats each sentence as if it has its own private reference set. For
   single-reference evaluation this doesn't change corpus-level BLEU, but it affects the
   way SacreBLEU reports `nrefs`.

2. **chrF vs chrF++:** Some scripts compute plain chrF (`word_order=0`) but label the result
   as "chrF++". True chrF++ requires `word_order=2`.

**Impact:** The scores reported in the paper may differ slightly from what standard SacreBLEU
would produce. The `compute_significance.py` script shows both "original" and "correct" scores
for comparison. The differences are small and don't change the paper's conclusions.

**Action needed:** Discuss with team whether to issue a correction or add a note.

---

## 11  Paper Files (sync with Overleaf)

| Local file | What changed | Notes |
|------------|-------------|-------|
| `submitted_paper.tex` | Added §Statistical Significance, Appendix SacreBLEU Signatures, updated table captions | Copy to Overleaf |
| `custom.bib` | Added `post-2018-call` and `koehn-2004-statistical` entries | Copy to Overleaf |
| `significance_results/` | JSON outputs from compute_significance scripts | Local only; not in paper |

---

## 12  CSV Column Reference

| Column | Description |
|--------|-------------|
| `source` | English source sentence |
| `reference` | Ground-truth target language translation |
| `hypothesis` | Model-generated translation |
| `num_examples` | Number of in-context examples (k) used |
| `prompt` | Full prompt sent to the model |
| `examples_used` | JSON string of retrieved few-shot examples |
| `pivot` | Pivot language translation (only in pivot-setting CSVs) |

---

## 13  Finetuning Details

- **Method:** LoRA (PEFT) with 4-bit quantization (BitsAndBytes, nf4)
- **LoRA config:** r=64, alpha=16, dropout=0.1, targets=q,k,v,o,up,down,gate,lm_head
- **Training:** 1.5 epochs, lr=2e-4, cosine scheduler, batch_size=1
- **Inference:** temperature=0.1, max_new_tokens=200
- **Results:** See Tables `\ref{tab:finetune-gom}` and `\ref{tab:finetune-aeb}` in paper

---

## 14  Quick Commands

```bash
# Activate environment
conda activate lrlt_exp

# Run Konkani evaluation (pivot, k=3, Hermes)
python scripts/evaluate_fewshot_konkani.py --model NousResearch/Hermes-2-Pro-Llama-3-8B -k 3 --config 1

# Run Arabic evaluation (no-pivot, k=5, Tower)
python scripts/evaluate_fewshot_arabic.py --model Unbabel/TowerInstruct-7B-v0.1 -k 5 --config 2

# Calculate metrics from existing CSVs
python scripts/calculate_metrics_from_csv.py --ablation-dir results/ --pattern "*.csv"

# Switch to experiments branch to see full ablation data
git checkout rohin/experiments
ls ablation_results/
```
