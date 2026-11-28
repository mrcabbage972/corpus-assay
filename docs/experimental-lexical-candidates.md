# Experimental: lexical candidate channel

> **Status: experimental, report-only.** The flags, the `.lexical` format and the
> record layout may change in a minor release. Candidates never flag a document, and
> `filter` ignores them. They are leads for review, not findings.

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
strongest first.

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
 "candidates": [{"item_id": 812, "score": 0.63, "features": 41, "window": [128, 192]}]}
```

- `channels` lists the channels that flagged the sub-document (`ngram`, `spaced`,
  `exact`); an empty list means only the lexical channel noticed it.
- `item_id` indexes `.items.meta.json`.
- `features` is the number of the item's distinct features matched in the best window.
- `window` is that window's `[start, end)` in the sub-document's normalized tokens.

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
  `--lexical-threshold 0.45`.
- **Judge:** whether a candidate document really holds the item (a copy, or the same
  item reworded) was decided by an LLM judge. It was validated on known pairs: 100% of
  planted copies and 98% of planted rewordings recognized; 0 of 150 random pairs
  called contamination.

Held-out test results:

| Planted form | n-gram + exact | Lexical candidates |
| --- | ---: | ---: |
| Verbatim | 99.3% | 95.6% |
| Reworded (Claude) | 14.0% | 27.1% |
| Restructured (Claude) | 13.3% | 44.3% |
| Reworded (GPT-4, LMSYS) | 0.1% | 25.7% |

- **Missed plants:** of the plants both other channels miss, the lexical channel
  lists 31.5%.
- **Background candidates:** 0.47% of background documents get a candidate.
- **Precision:** a quarter of those hold a real copy or paraphrase (25%, CI 18-34%).
  On the dev half, from other tulu3 subsets, it was 51%.
- **Real finds:** 22 of the test background's 25,000 conversations held a reworded
  copy that the n-gram channel did not flag.

Looser settings find more, at lower precision. At `--max-df 5`,
`--lexical-threshold 0.25`, it lists 56% of the missed plants, but only about a
fifth of the candidate documents are real.

**A second corpus.** The same settings were run on one MixtureVitae shard,
`synthetic_instruct/os-q2-2` (1,544,681 synthetic instruction documents). It was
taken from the release that was already decontaminated
(`ontocord/MixtureVitae-v1-decontaminated`), which was a poor choice for measuring
precision: most real contamination was removed before this scan. The shard serves
for recall with planted items, cost, and the rate of false candidates. With
MixtureVitae documents as hosts, recall on the planted test items was unchanged:

- 27% of rewordings, 44% of restructurings and 26% of the GPT-4 rephrasings;
- 31.5% of the plants the n-gram and exact channels missed.

The shard itself gave 9,616 candidate documents (0.62%). Of 294 sampled candidate
pairs, only 2 held a copy or paraphrase (0.7%, CI 0.2-2.4%); 245 were on the same
topic, mostly MMLU. That shows the false candidates a topical corpus produces. It is
not an estimate of precision on a raw corpus. The score does not separate topic from
copy: 0 of 17 pairs scoring 0.8 or more were real.

Recall did not depend on the corpus. The share of real candidates did, and no
measurement here comes from a raw, undecontaminated pretraining corpus. Use the
candidates as a review list, and expect many same-topic candidates in a corpus that
covers a benchmark's subjects.

**Cost.** On a 32-vCPU n2-standard-32 VM with the 45k-item index, scanning that shard
took 30% longer with the channel on (455 s to 590 s with 32 workers; 38% with one
worker). Each worker's peak memory grew by about 230 MB (429 MB to 663 MB).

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
- **Topical corpora:** documents on the same subject as a benchmark share its rare
  words. On a synthetic instruction corpus about MMLU's subjects, under 1% of the
  candidates were real.
- **Cost:** about 30% more scan time and 230 MB more memory per worker for a 45k-item
  index. Each worker holds its own copy of the index.
