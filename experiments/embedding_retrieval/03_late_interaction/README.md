# Late interaction: synthetic development ablation

**Development only. No real benchmark data, frozen evaluation examples, labels or derived representations accessed; no changes to corpus-assay.**

## Reproduction

```bash
python late_experiment.py --model-seeds 17 29 --retrieval --out results_reproduced.json
python lexical_control.py --out lexical_reproduced.json
```

Dependencies: Python, NumPy, PyTorch CPU, SciPy, scikit-learn. `generator.py` is the unchanged stress-test generator from the earlier learned-encoder development experiment. The run uses the exact same SHA-256 of generated records: `1af7b93b5f283f533234f190ead06b65ce712b5e456a2ebcccc8683d30e052bd`. The included `run.log`, `results.json`, `lexical.log` and `lexical.json` are captured outputs. No network, model downloads, checkpoints or external datasets needed. Models are retrained by the command.

## Design

4,500 training items in 18 domain families; 720 calibration items in six separate families; 720 development items in six further families. 2,160 positive and 8,814 negative calibration pairs; 2,160 positive and 8,835 negative development pairs. Each counterfactual changes number, entity, polarity, quantity roles, or question intent. Paraphrase and negative use same rewriting template. Families and question wording are disjoint within the run. Same underlying three mathematical schemas, name/number vocabulary and hand-authored surfaces. These labels treat changed bindings as distinct instances even where arithmetic answers agree. This is a synthetic test of instance identity, not an adjudication of real contamination.

Matched models: 8,192 hashed word/character-trigram embedding bins, 32d, 262,146–291,363 parameters; 8 epochs, AdamW lr .005, batch 128, seeds 17 and 29, four CPU threads. Context uses two residual width-five convolutions (nine-token receptive field) with layer normalization. Pooling sums contextual or context-free vectors then normalizes. MaxSim averages per-benchmark-token maximum cosine over corpus tokens. Cross-attention verifier uses bidirectional soft alignment followed by learned token interaction and mean/max pooling; not a full transformer cross-encoder. Identical random draws per seed: each positive accompanied by two sampled hard negatives and one random unrelated anchor; shared global binary loss and within-item ranking cross-entropy. One-to-one matching and symmetric MaxSim are inference-only ablations of the contextual MaxSim encoder, not retrained models. One-to-one allows zero-score dummy matches and divides by benchmark token count. This may penalize valid compression. All thresholds chosen on calibration only; approximate 0.5% and 5% pair FPR plus 98% recall thresholds. Retrieval is exact full-index ranking for all 2,160 positive queries against 720 anchors, ties pessimistic. No all-index retrieval experiment for learned cross-attention or inference-only assignment/symmetric variants. Lexical controls use exact-token MaxSim (uniform or train-only IDF-weighted), no model parameters. They are evaluated on the identical dataset.

## Results

Means across two seeds for learned models. Matched ranking gives half credit for ties; raw win/tie fractions are included in JSON. FPR targets refer to calibration, **not** realized development FPR. These are originating-item pair rates, not document-level false-positive rates.

| Model | AUROC | Role swaps | Intent | Recall at cal 0.5% | Dev FPR | Recall at cal 5% | Dev FPR | Top-1 | Top-10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Word pooling | 0.640 | 50.00% | 57.27% | 0.12% | 0.08% | 3.33% | 1.37% | 63.80% | 88.52% |
| Word MaxSim | 0.595 | 50.00% | 54.49% | 5.56% | 1.80% | 16.48% | 7.58% | 95.90% | 99.75% |
| Contextual pooling | 0.599 | 71.96% | 52.59% | 0.86% | 0.53% | 7.34% | 3.94% | 19.40% | 49.05% |
| Contextual MaxSim | 0.686 | 86.16% | 53.31% | 0.02% | 0.01% | 2.55% | 0.67% | 79.33% | 92.13% |
| Symmetric contextual MaxSim | 0.689 | 87.20% | 55.62% | 0.00% | 0.00% | 1.04% | 0.13% | — | — |
| One-to-one contextual assignment | 0.686 | 86.84% | 50.30% | 0.00% | 0.01% | 4.33% | 1.04% | — | — |
| Learned cross-attention | 0.788 | 74.37% | 57.31% | 0.05% | 0.02% | 17.01% | 5.13% | — | — |
| Exact token containment (uniform) | 0.579 | 50.00% | 59.17% | 2.92% | 0.71% | 17.59% | 7.53% | 88.29% | 99.91% |
| Exact token containment (idf) | 0.576 | 50.00% | 59.17% | 8.24% | 8.08% | 16.44% | 11.61% | 98.01% | 100.00% |

Encoding microbenchmark: one CPU thread, 128-example batches, median of three trials, precomputed token IDs and hashed features. Word pool/MaxSim ~1.8/2.3 us/doc; contextual pool/MaxSim ~18.0/19.0 us/doc; cross encoder ~18.4 us/doc. Pre-encoded scoring ~0.30/5.72/0.45/6.05/45.98 us/pair respectively. Excludes text tokenization/hashing, I/O, full-index candidate retrieval, exact scanner and integration. Exact full-index late interaction took ~2.7–3.2 s for 2,160 positive documents on four threads. Not a production throughput test. No approximation or hierarchical pruning implemented in this run. Assignment scoring not separately timed. Earlier 128d pooled model had 100% top-1 recall on the same dataset, but a different tokenizer/feature set, training objective and capacity. Do not claim improvement over that baseline.

## Conclusions and limitations

The 2x2 matched ablation shows preserving token vectors substantially improves retrieval, and contextualizing those tokens substantially improves role-binding comparisons. Word-only encoders tie all role swaps. Contextual MaxSim improves matched role swaps from 72% (contextual pooled) to 86%; bidirectionality/one-to-one constraints add little. The lexical IDF control retrieves 98% of origins top-1, exceeding the learned context-free MaxSim here; shared literal names/numbers make this task relatively easy for lexical retrieval. No model reaches the previously proposed 80% recall at <=0.5% pair FPR. Cross-attention improves AUROC but shows seed-dependent generalization and nearly zero training loss. Intent discrimination remains near chance. The data are reused for exploratory development; no held-out final claims. Real paraphrases, code, long document containment, clean background FPR, and end-to-end throughput are untested. No repository writes. Next: use a larger and less template-dependent development dataset, separately supervised retrieval and relation-aware verification, compare cheap lexical anchor candidates, use a native tokenizer, and measure candidate burden and full-index document FPR. Keep exact and spaced channels independent, and respect all frozen held-out restrictions.
