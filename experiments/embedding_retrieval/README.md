# corpus-assay: embedding retrieval research archive

Standalone research handoff, 2026-11-28. Extract the ZIP at the corpus-assay repository root to add `experiments/embedding_retrieval/`. This is not a production detector or a scanner integration. No existing repository files, exact or spaced-seed channel behavior, or runtime dependencies need to change.

## Contents

| Directory | Experiment | Main recorded outputs |
| --- | --- | --- |
| [01_semantic_plumbing](01_semantic_plumbing/README.md) | Local vs. whole-document representations, LSH, dual-tree bounds, prefix bounds and native sparse retrieval. Uses hand-authored synonym mapping, **not a learned encoder**. | `results.json`, `native_*.json` |
| [02_learned_encoder](02_learned_encoder/README.md) | Pooled dense and sparse contrastive encoders, hard negatives, held-apart synthetic families and stress-test wording. | `pilot_results.json`, `stress_results.json`, logs |
| [03_late_interaction](03_late_interaction/README.md) | Matched pooling/MaxSim and contextualization ablation; assignment and cross-attention; exact-token lexical controls. | `results.json`, `lexical.json`, logs |
| [04_progressive](04_progressive/README.md) | Joint coarse/fine objectives, four learned attention pools, residual MaxSim, cross-attention and structural verifier. | `summary.json`, `results.json`, `multi_results.json`, `feature_results.json`, logs |
| [05_multicross_and_lexical](05_multicross_and_lexical/README.md) | Four-vector coarse retriever plus cross-attention, lexical containment and structural controls, native parity and timing. | `multicross.json`, `lexical_results.json`, `previous_summary.json`, other JSON, logs and native synthetic fixtures |

This bundle reconstructs the requested research handoff from the five original experiment ZIPs rather than claiming to contain the unpublished PR staging tree. Each original file is copied byte-for-byte. Original README statements describe their historical standalone experiments. The top-level guide, provenance manifest, environment requirements and comparison script are new. The separate later weighted-anchor posting-list experiment is not included; the focus here is the embedding work and its direct lexical controls.

## Quick start

Use a dedicated Python environment (original runs: Python 3.13.5, PyTorch 2.10.0 CPU, NumPy 2.3.5, SciPy, scikit-learn 1.8.0). Install CPU PyTorch for your platform and then the other dependencies. A C++17 compiler is optional for native experiments. No pretrained model weights or external datasets are required.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python summarize_multicross.py
```

The last command reads captured results only. It does not train or modify files. Each round has its own working directory and reproduction commands in its README. Run experiments in a disposable copy of the corresponding round directory: several historical commands write output files in place and would overwrite archived results or logs. Train sequentially to avoid CPU oversubscription. Model checkpoints were not retained; reproduce by retraining. Platform-specific dependency installation and timing may differ.

For a quick execution check of the final embedding architecture (in a disposable copy of `05_multicross_and_lexical/`):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
python experiment.py --models multicross_4 --model-seeds 17 --epochs 1 \
  --train-per-family 4 --dev-per-family 4 --skip-lexical --out smoke_new.json
```

This is a small synthetic smoke run, not a reproduction of full quality results. See the round 5 README for the full two-seed command.

## Main conclusions from the recorded runs

* Local representations avoid the dilution of embedded passages by unrelated document content. The initial toy concept dictionary knows the generator's synonym substitutions; its high recall is a plumbing sanity check, not generalization.
* Contextual token MaxSim improves matched quantity-role ranking (about 86% versus 72% for contextual pooling in round 3), but the calibrated low-FPR decision remains unreliable.
* The round 4 four-vector coarse retriever reaches about 98.2% threshold candidate recall with 2.99 uncapped candidates per positive document, versus 98.3% with 86.32 candidates for a jointly trained single-vector retriever. The coarse objective is important; this is synthetic exhaustive retrieval, not a scalable ANN implementation.
* The final round 5 multi-vector + cross-attention system improves candidate recall and burden over round 4 single-vector + cross-attention. It does not establish better end-to-end detection at a matched FPR. Run `summarize_multicross.py` for a comparison derived from recorded JSON, not manually transcribed numbers.
* Strong lexical retrieval controls can outperform learned retrieval on synthetic inputs that retain distinctive names and quantities. Low-FPR verification and unfamiliar rewriting styles remain the primary quality bottleneck. CPU encoding and scoring microbenchmarks exclude important parts of an integrated scan.

### Context from the subsequent natural-data evaluation

The separate repository [lexical candidate negative-result report](https://github.com/mrcabbage972/corpus-assay/blob/d4da9cebffc42d04fedef07104d3a54918dbf43b/docs/lexical-candidates-negative-result.md) found weak incremental recovery of natural paraphrases, despite more encouraging planted results. Short restatements omit much of the protected item's original wording, examples and signatures. This is a limitation of the synthetic experiments in this archive as well. The learned models here have **not** been evaluated on those natural controls. The next development step should test benchmark-side task span selection, semantic compression and same-template discrimination with independently authorized development data, not further tune against the repeatedly inspected synthetic fixture alone.

## Scope and validation

All included datasets, examples, native fixtures and results originate in the internally generated synthetic development rounds. They do not contain frozen evaluation examples or labels. No protected data or derived representations should be added for training, threshold selection, mining or teacher inference without explicit authorization. Keep future independent final evaluation locked until the detector and protocol are frozen. Code in the generators may execute internally authored synthetic functions to check their labels; do not execute arbitrary corpus code. The experiments are report-only research and should never veto exact matches or automatically remove data.

The historical files include unsuccessful pilots and negative results. No model passes all proposed natural recall, hard-negative FPR and integrated throughput gates. The complete training runs were **not** rerun when creating this ZIP. Packaging validation: source ZIP CRC checks, per-entry SHA-256 preservation (see `PROVENANCE.json`), Python AST syntax checks, JSON parsing, and nine round-5 unit tests passed. The new archive does not claim production scanner test coverage.
