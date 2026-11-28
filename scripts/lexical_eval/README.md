# Lexical candidate channel: evaluation harness (as run)

Research scripts behind the numbers in `docs/experimental-lexical-candidates.md` and
`docs/lexical-candidates-negative-result.md`.
They are not part of the package. They were run once, on a Mac and a GCP VM. LLM
calls go through the Claude Code CLI (`claude -p`, see `llm.py`).

## Inputs

- A corpus-assay index with its `.items.text.jsonl` sidecar (`E.native`, 45,187 items;
  GPQA-Diamond text blanked). An index of question fields only (`EQ.native`) is used
  for the exact channel.
- tulu3 DPO conversations (`messages` column), as background text and as hosts for
  planted items.
- The LMSYS llm-decontaminator GPT-4 GSM8K rephrasings (`rephrase_gsm8k.jsonl`).

## Steps

| Step | Script | Notes |
| --- | --- | --- |
| Pick items | `select_items.py` | Per benchmark, up to 100 test and 50 dev items |
| Rewrite them | `paraphrase.py` | Sonnet 5.5, `reword` and `restructure`; IFEval retried one item at a time (prompt v2) |
| Check rewrites | `verify.py` | Opus 5.5: same item, not near-verbatim. The LMSYS set rerun with `external-allow-answer` (its rewrites append the answer) |
| Build corpora | `prep_eval.py` | Planted dev and test docs (tulu3 hosts) and two 25k background halves |
| Scan | `run_eval.sh` | `baselines` (n-gram, exact) and `sweep` (lexical) per split |
| Recall and background rate | `eval_analyze.py` | |
| Judge pairs | `judge.py` | `pairs` builds excerpts, `run` labels them; `JUDGE_MODEL` selects the model |
| Judge agreement | `agreement.py` | A cheaper judge against the Opus labels |
| Choose settings | `select_precision.py` | Most recall on missed plants with precision >= 50%, on dev |
| GCP run | `vm/job.sh`, `vm/vm_plant.py`, `vm/vm_pairs.py` | One MixtureVitae shard |
| Three-corpus run | `vm_corpora/` (`job.sh`, `sample_corpus.py`, `plant_corpus.py`, `pairs_corpus.py`, `files_*.tsv`) | Uniform random samples of FineWeb (sample-10BT), Comma v0.1 and MixtureVitae v1 (all files), planted items, scans, stratified judge pairs |
| Corpus and control reports | `vm_corpora/analyze_corpora.py`, `vm_corpora/analyze_controls.py` | Candidate rates, judged precision, planted recall; per control, the documented benchmark's real pairs |
| Positive controls | `vm_corpora/job_controls.sh`, `controls.py`, `files_controls.tsv` | Datasets with rephrased benchmark samples documented by LMSYS: MATHInstruct (before 30 Sep 2023), WizardLM-Evol-Instruct 143k, FLAN CoT 184k |
| Shared-run cut-off | `refit_lcs.py` | `--lexical-min-lcs` chosen on dev from the scanner's `lcs_chars`, reported on test |
| Evidence check | `evidence_check.py` | Whether text evidence (shared runs, phrases, numbers, order) separates real candidates from same-topic ones |

## Review checks

`review/` holds the checks run after a review of `d4da9ce`: the exact-channel
regression's reach, the stage at which positives drop out, and the top-5 cap order.
See `review/README.md`.

## Known flaws of this run

- **The background halves are not a random split.** `prep_eval.py` cuts the 50k
  background in two by position. The sample is stored in tulu3 file order, which
  groups conversations by source, so dev and test background come from different
  tulu3 subsets. Item splits (planted documents) are random per benchmark.
- **The MixtureVitae run used one file of the already-decontaminated release**
  (`ontocord/MixtureVitae-v1-decontaminated`, `synthetic_instruct/os-q2-2`). One file of
  one synthetic generator is a biased subset, and a decontaminated release holds little
  real contamination. Its precision (0.7%) says nothing general about MixtureVitae or
  raw corpora. The planted-item recall used hosts from that same file.

LLM cost of the whole run: $70.70 at list prices (Sonnet 5.5 paraphrases $12.82; Opus 5.5
rewrite checks $36.57; judging, Opus, Sonnet and Haiku, $21.30).
