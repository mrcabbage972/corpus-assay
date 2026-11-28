# Review checks (after d4da9ce)

Scripts behind "Corrections after review" in `docs/lexical-candidates-negative-result.md`,
as run. They read the evaluation's saved outputs (the work-directory layout of
`../README.md`) and the corpus samples, and print aggregates only.

- `tiny_records.py`: the records under 26 bytes (the n-gram floor at n = 13) of a parquet
  file, which the exact-channel regression skipped. Rescan its output with
  `--exact-channel all` to see whether any is exact-matched.
- `funnel.py`: the first stage at which each tulu3 test plant and each confirmed
  CodeAlpaca rephrasing drops out (shared feature, 15 features, threshold 0.45, top 5,
  shared run of 19 characters), plus two counterfactuals: the shared-run filter before
  the cap, and an index without the df cap (`build_lexical_index_rust(...,
  max_df=1_000_000_000, max_share=1.0)`).
- `cap_rescore.py`: for the documents of a scan whose top-5 list was full, the pairs
  that the filter-first order keeps and the order as run does not.
- `new_pairs.py`: those pairs in `judge.py`'s format (excerpt as in
  `vm_corpora/pairs_corpus.py`), for `JUDGE_MODEL=claude-sonnet-5-5 python -I judge.py
  run ...`.
