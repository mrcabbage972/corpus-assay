# Experimental: lexical candidate channel

> **Status: evaluated, not merged.** This channel lives on the `lexical-candidates` branch
> only. On real data it found almost none of the paraphrased contamination that the n-gram
> and exact channels miss; see
> [lexical-candidates-negative-result.md](lexical-candidates-negative-result.md).
> Candidates never flag a document, and `filter` ignores them.

A reworded copy of a benchmark item keeps most of the item's words but few of its
13-word runs, so the n-gram channel misses it: of the paraphrased items planted in the
evaluation below, the n-gram and exact channels together caught 13-14%. The lexical
channel looks for that trace. It lists, for each sub-document, the protected items
whose rare words and word pairs the sub-document holds within one stretch of text.

## How it works

**Features.** Each protected item is tokenized with the scan's own normalization
(the same tokens the n-gram channel hashes). Its features are:

- `u`: each distinct token;
- `p`: each unordered pair of different tokens at most 6 positions apart;
- `n`: each unordered pair of distinct number tokens.

**Index.** Features held by more than `--max-df` items (default 10, or more than 20%
of them) are dropped: common words carry no evidence and would make every lookup
slow. A kept feature `f` weighs `factor · (1 + ln((N+1) / (df(f)+1)))`, with factor 1
for words, 0.2 for word pairs and 2 for number pairs. Each item's weights are
normalized to sum to 1. `build-lexical-index` writes, per feature, the items that
hold it and its share of each item's weight.

**Scan.** A sub-document's tokens are cut into windows of 64 tokens (stride 32, plus
a last window aligned to the end). In a window, each distinct feature adds its weight
to every item that holds it. A window counts for an item only when it matches at least
`--lexical-min-features` of the item's distinct features (default 15). The item's
score is the best such window's total: the share of the item's feature weight found
in one place. Items scoring at least `--lexical-threshold` (default 0.45) are
candidates, at most `--lexical-max-candidates` (default 5) per sub-document,
strongest first. The cap applies before the shared-run check below, so a candidate
ranked sixth is never checked even when a higher-ranked one fails it; the evaluation
found no recall lost this way (see the negative-result report).

**Shared-run check.** Text on the same subject as an item shares its rare words, but
seldom a long run of it. Each candidate records `lcs_chars`: the longest common
substring of the item's text (question and choices) and the sub-document, both
light-normalized (NFKC, lowercase, whitespace collapsed). Candidates with
`lcs_chars` below `--lexical-min-lcs` (default 19) are dropped; `0` keeps them all.

The window keeps the evidence local: an item's words scattered over a long document
do not add up. The minimum feature count keeps short items out. Their few words occur
everywhere, and the exact channel (`--exact-channel short`) covers them.

## Usage

```bash
corpus-assay build-lexical-index --index bench.native            # writes bench.native.lexical
corpus-assay scan --config config.yaml --index bench.native --input data/ \
  --out-dir scan_out --lexical-index bench.native.lexical
```

The index is built from the native index's item text sidecar (`.items.text.jsonl`,
written by `build-index` since 0.2.0), under the active normalization config. A scan
refuses a lexical index built from other item text, under another normalization
config, or in another format version.

## Output

`lexical_candidates/<shard>.ndjson` holds one JSON line per sub-document with
candidates:

```json
{"schema_version": 1, "doc_id": "d17-part-0", "row_index": 17, "field": "text",
 "part": 0, "channels": [],
 "candidates": [{"item_id": 812, "score": 0.63, "features": 41, "window": [128, 192],
                 "lcs_chars": 57}]}
```

- `channels` lists the channels that flagged the sub-document (`ngram`, `spaced`,
  `exact`); an empty list means only the lexical channel noticed it.
- `item_id` indexes `.items.meta.json`.
- `features` is the number of the item's distinct features matched in the best window.
- `window` is that window's `[start, end)` in the sub-document's normalized tokens.
- `lcs_chars` is the longest run, in characters, the item's text shares with the
  sub-document (see the shared-run check).

The shard summary gains `lexical_candidate_docs` and `lexical_candidates`.
`_FINAL_SUMMARY.json` gains `total_lexical_candidate_docs`, and `report.md` prints it.
All three are absent (`null`) when the channel is off.

## Evaluation

Method:
- **Index:** 45,187 items of 22 benchmarks; GPQA-Diamond text withheld.
- **Planted items:** 2,748 items (up to 150 per benchmark), split into a tuning (dev)
  set and a held-out test set. Each was planted, at a paragraph break, into a tulu3
  conversation outside the background sample, in three forms:
  - verbatim;
  - reworded by Claude Sonnet 5.5;
  - restructured by Claude Sonnet 5.5, with sentences reordered and recast.
- **Independent paraphrases:** the GPT-4 GSM8K rephrasings published with LMSYS
  llm-decontaminator.
- **Faithfulness check:** Claude Opus 5.5 checked every rewrite. Kept: 97% of
  rewordings, 99% of restructurings, 97% of LMSYS rephrasings.
- **Background:** 25,000 tulu3 conversations for dev and 25,000 for test. A flaw: the
  50,000 were a random sample, but stored in the file's order (grouped by source) and
  cut in half by position, so dev and test come from different tulu3 subsets. Their
  precisions are not comparable as dev and test of one corpus. The planted items were
  split at random.
- **Settings:** chosen on dev only, by a fixed rule: the most recall on plants the
  n-gram and exact channels miss, with at least 50% of candidate documents judged
  real. That gave `--max-df 10`, `--lexical-min-features 15`,
  `--lexical-threshold 0.45`. Then `--lexical-min-lcs` was chosen on dev by a second
  fixed rule: the highest precision that keeps at least 90% of the planted rewrites the
  channel finds. That gave 19.
- **Judge:** whether a candidate document really holds the item (a copy, or the same
  item reworded) was decided by an LLM judge. It was validated on known pairs: 100% of
  planted copies and 98% of planted rewordings recognized; 0 of 150 random pairs
  called contamination.

Held-out test results:

| | n-gram + exact | Lexical, `--lexical-min-lcs 0` | Lexical, default (`19`) |
| --- | ---: | ---: | ---: |
| Verbatim plants found | 99.3% | 95.6% | 95.6% |
| Reworded (Claude) | 14.0% | 27.1% | 25.0% |
| Restructured (Claude) | 13.3% | 44.3% | 39.6% |
| Reworded (GPT-4, LMSYS) | 0.1% | 25.7% | 21.4% |
| Plants both other channels miss, found | - | 31.5% | 27.5% |
| Background documents with a candidate | - | 0.47% | 0.22% |
| Of those, holding a real copy or paraphrase | - | 25% (CI 18-34%) | 56% (CI 42-68%) |

- **Real finds:** 22 of the test background's 25,000 conversations held a copy or
  paraphrase that the n-gram channel did not flag. The shared-run check kept all 22.
- **Dev precision:** on the dev half, from other tulu3 subsets, precision was 51%
  without the check and 73% with it.

Looser settings find more, at lower precision. At `--max-df 5`,
`--lexical-threshold 0.25`, it lists 56% of the missed plants, but only about a
fifth of the candidate documents are real.

**One MixtureVitae shard.** The same settings were run on a single file,
`synthetic_instruct/os-q2-2` (1,544,681 synthetic instruction documents), of the
already-decontaminated release (`ontocord/MixtureVitae-v1-decontaminated`). Both
choices limit what it shows. One file of one synthetic generator is not a sample of
MixtureVitae. A decontaminated release holds little real contamination, so it cannot
measure precision. The run measured cost, and recall with planted items, using that
file's documents as hosts. Recall on the planted test items was unchanged:

- 27% of rewordings, 44% of restructurings and 26% of the GPT-4 rephrasings;
- 31.5% of the plants the n-gram and exact channels missed.

The file gave 9,616 candidate documents (0.62%). Of 294 sampled candidate pairs,
only 2 held a copy or paraphrase (0.7%, CI 0.2-2.4%); 245 were on the same topic,
mostly MMLU. This shows that same-topic text yields false candidates. It is not a
precision estimate for MixtureVitae or for any raw corpus. The score did not separate
topic from copy there: 0 of 17 pairs scoring 0.8 or more were real.

**Random samples of three pretraining corpora.** 200,000 documents were drawn uniformly
from each corpus (every file read; MixtureVitae and Comma reservoir-sampled per file and
allocated by document count), with the default settings:

- FineWeb: `HuggingFaceFW/fineweb` sample-10BT, 14.9M documents;
- Comma v0.1: `common-pile/comma_v0.1_training_dataset`, 244.8M documents;
- MixtureVitae v1: `ontocord/MixtureVitae-v1`, before decontamination, 105.0M documents.

Candidate pairs were judged: all of them where few, else 200 per stratum (shared run of
19 or more, and below).

| | FineWeb | Comma v0.1 | MixtureVitae v1 |
| --- | ---: | ---: | ---: |
| Documents with a candidate | 0.01% | 0.04% | 0.41% |
| Candidate pairs holding a real copy or paraphrase | 0 of 15 | 9 of 84 | 30 of 200 |
| Of those, in documents no other channel flagged | 0 of 6 | 0 of 46 | 11 of 139 |

The n-gram or exact channel flags every real pair in FineWeb and Comma. In MixtureVitae
the lexical channel adds real finds: 10 paraphrases and 1 copy, mostly of coding
problems (LiveCodeBench, MBPP, HumanEval) in `synthetic_instruct`. That is about 48
pairs per 200,000 documents, at about 12 false candidates per real one. With
MixtureVitae, Comma or FineWeb documents as hosts, the planted test items gave the
same recall as with tulu3 hosts (27.5-28.1% of the missed plants).

**Datasets with documented rephrased benchmark samples.** LMSYS (llm-decontaminator)
reports rephrased test samples in these training sets:

| Training set | Rephrased samples (LMSYS) | Found by the lexical channel and no other |
| --- | --- | ---: |
| CodeAlpaca 20k | 18 HumanEval (15 confirmed by the judge used here) | 1 of 15 |
| MATHInstruct, before 30 Sep 2023 | 769 of the 5,000 MATH test problems | 0 MATH500 (1 MMLU paraphrase) |
| WizardLM-Evol-Instruct 143k | 75 MMLU | 0 |
| FLAN CoT 184k | 76 MMLU | 0 |

Natural rephrasings are mostly short restatements of a problem, not full rewrites of
the item. They share too few of the item's rare words to reach the threshold: in
CodeAlpaca, the confirmed paraphrases scored a median of about 0.07 against 0.45. The
planted rewrites therefore overstate recall on real paraphrases. In MATHInstruct most
candidates were template variants (119 of 200 judged), and the real ones were
verbatim copies the other channels also flag.

**Cost.** On a 32-vCPU n2-standard-32 VM with the 45k-item index, scanning the 200,000
FineWeb documents took 45% longer with the channel on, at the defaults (22.7 s to 32.9
s with 32 workers). Without the shared-run check, on the single MixtureVitae file: 30%
(455 s to 590 s), 38% with one worker. Each worker's peak memory grew by about 230 MB
(429 MB to 663 MB).

## Limits

- **Rewordings that replace the rare words** are missed: they leave too little to
  match. The channel finds restructured copies more often than reworded ones.
- **Short items** cannot reach `--lexical-min-features`. COPA, PIQA and WinoGrande
  are the weakest benchmarks.
- **Items longer than a window** can match only in part, which lowers their score.
- **Code benchmarks** (MBPP, LiveCodeBench, HumanEval) draw unrelated code that
  shares rare identifiers. Most false candidates on chat data came from MMLU and these.
- **Languages:** tokens are those of the n-gram normalization (ASCII words and digits).
  Non-English copies are not found.
- **Same-topic text:** documents on a benchmark's subject share its rare words. In
  one synthetic instruction file on MMLU's subjects, under 1% of the candidates were
  real.
- **Cost:** about 30% more scan time and 230 MB more memory per worker for a 45k-item
  index. Each worker holds its own copy of the index.
