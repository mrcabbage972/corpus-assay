# Negative result: a lexical channel for reworded benchmark copies

**Summary.** We built and evaluated a report-only "lexical candidate" channel for
corpus-assay, meant to find reworded copies of benchmark items that the 13-gram channel
misses. It found 25-40% of LLM rewrites of benchmark items planted into documents (27.5% of
the plants the other channels miss). But it found 1 of 15 confirmed natural rephrasings of
HumanEval in CodeAlpaca. It found none of the
rephrased MATH and MMLU samples that LMSYS documents in MATHInstruct,
WizardLM-Evol-Instruct and FLAN CoT, beyond what the n-gram and exact channels already
flag. In uniform random samples of FineWeb, Comma v0.1 and MixtureVitae v1, it added real
finds only in MixtureVitae's synthetic instruction data, with about 12 false candidates
per real one. It added 45% to scan time. The channel was not merged. Its code, evaluation
harness and results are on the `lexical-candidates` branch.

The main lesson: **LLM rewrites planted into documents overstate recall on real
paraphrases.** Natural rephrasings of benchmark items are mostly short restatements of
the problem, not rewrites of the whole item, and they share too little of the item's
wording for a lexical method.

## The channel

Each protected item's features are:

- its distinct tokens;
- unordered pairs of different tokens at most 6 positions apart;
- pairs of distinct numbers.

All come from corpus-assay's own normalization. Features held by more than 10 items are
dropped. Each remaining feature is weighted by inverse document frequency, and an
item's weights sum to 1.

A sub-document is cut into 64-token windows (stride 32). An item is a candidate when one
window matches:

- at least 15 of the item's distinct features;
- at least 0.45 of its weight;
- and the item's text shares a run of at least 19 characters with the sub-document
  (light-normalized).

Candidates are written to `lexical_candidates/` and never flag a document. The design and
output are described in [experimental-lexical-candidates.md](experimental-lexical-candidates.md).

## Evaluation

All settings were chosen on dev data, by rules fixed before looking at test data. The
index holds 45,187 items of 22 benchmarks (GPQA-Diamond text withheld).

**Planted items.**
- *Items:* 2,750 items, up to 150 per benchmark, split at random into dev (918) and
  test (1,832). 2,748 were rewritten.
- *Rewrites:* Claude Sonnet 5.5 rewrote each item twice, as a sentence-by-sentence
  rewording and as a freer restructuring.
- *Independent paraphrases:* the GPT-4 GSM8K rephrasings published with LMSYS
  llm-decontaminator.
- *Faithfulness check:* Claude Opus 5.5 checked every rewrite. Kept: 97% of rewordings,
  99% of restructurings, 97% of the LMSYS rephrasings.
- *Planting:* each kept form, plus the verbatim item, was inserted at a paragraph break
  of a host document.

**Judging real contamination.** Whether a candidate document holds the item (a copy, or
the same item reworded) was decided by an LLM judge.
- *Validation:* Opus 5.5 labeled 100% of planted copies as copies, 98% of planted
  rewrites as paraphrases, and 0 of 150 random pairs as either.
- *Cheaper judge:* most labels then came from Sonnet 5.5. It agreed with Opus on 99.4% of
  332 natural candidates and labeled no Opus negative positive.
- *Rejected judge:* Haiku 5.5 counted template variants as copies.

**Corpora.**
- Two 25,000-conversation tulu3 halves.
- Uniform random samples of 200,000 documents each from three pretraining corpora:
  - FineWeb: sample-10BT, 14.9M documents;
  - Comma v0.1: all 2,048 files, 244.8M documents;
  - MixtureVitae v1: all 96 files, before decontamination, 105.0M documents.
- Four training sets in which LMSYS documents rephrased benchmark samples.

### Planted items

Recall on held-out test items, with tulu3 hosts:

| Planted form | n-gram + exact | Lexical |
| --- | ---: | ---: |
| Verbatim | 99.3% | 95.6% |
| Reworded (Claude) | 14.0% | 25.0% |
| Restructured (Claude) | 13.3% | 39.6% |
| Reworded (GPT-4, LMSYS) | 0.1% | 21.4% |
| Plants the other two channels miss | - | 27.5% |

The host corpus hardly mattered: with FineWeb, Comma or MixtureVitae hosts, the channel
found 27.5-28.1% of the missed plants.

### Datasets with documented rephrasings

| Training set | Rephrased samples documented by LMSYS | Found by the lexical channel and no other |
| --- | --- | ---: |
| CodeAlpaca 20k | 18 HumanEval (15 confirmed by our judge) | 1 of 15 |
| MATHInstruct (before 30 Sep 2023) | 769 of the 5,000 MATH test problems | 0 MATH500 items (plus 1 MMLU paraphrase) |
| WizardLM-Evol-Instruct 143k | 75 MMLU | 0 |
| FLAN CoT 184k | 76 MMLU | 0 |

LMSYS publishes item-level decisions only for CodeAlpaca, so recall can be measured
only there. The zeros for the other three are not recall measurements (not 0 of 769,
75 or 76): among the judged candidate pairs, every real pair of the documented
benchmark was a verbatim copy that the n-gram or exact channel also flags. The index
holds MATH500, 500 of the 5,000 MATH test problems, so only that part of MATHInstruct's
769 rephrased problems could have been found at all. In MATHInstruct most candidates
were template variants: problems of the same type with other numbers (119 of 200
judged).

### Random samples of pretraining corpora

| | FineWeb | Comma v0.1 | MixtureVitae v1 |
| --- | ---: | ---: | ---: |
| Documents with a candidate | 0.01% | 0.04% | 0.41% |
| Candidate pairs holding a real copy or paraphrase | 0 of 15 | 9 of 84 | 30 of 200 |
| Of those, in documents no other channel flagged | 0 of 6 | 0 of 46 | 11 of 139 (8%, CI 5-14%) |

The 11 finds in MixtureVitae are 10 paraphrases and 1 copy, mostly of coding problems
(LiveCodeBench, MBPP, HumanEval), in its synthetic instruction data. 11 of 139 is the
share of judged candidate pairs that are real, not a recall: how much paraphrased
contamination the channel misses in these corpora is unknown. In tulu3, with the
shared-run filter, about half of the candidate documents held a real copy (56% on the test
half, 73% on dev). Most of the real pairs no other channel flagged there were verbatim
copies (43 of 48), and the exact channel was not run on that background.

### Cost

On a 32-vCPU machine with the 45k-item index:
- **Time:** scanning 200,000 FineWeb documents took 45% longer with the channel on
  (22.7 s to 32.9 s), so the scan keeps 69% of its throughput. The original semantic
  proposal set a gate of at least 80%, measured differently (against exact-only scans on
  an eight-core machine).
- **Memory:** each worker's peak memory grew by about 230 MB.

## Why it fails

1. **Natural rephrasings are short.**
   - *What they look like:* the 18 CodeAlpaca rephrasings of HumanEval that LMSYS labels
     have a median of about 31 normalized tokens. They restate the task and drop the
     signature, docstring and examples.
   - *Why the score misses them:* 14 of the 15 confirmed ones fail the first gate: their
     best window matches a median of 5 of the item's retained features, and 15 are
     required. The score is the share of the item's whole feature weight found in one
     window, and they score a median of about 0.07 against the 0.45 threshold. Without
     the df cap they match a median of 17 features but still score only about 0.16, so
     what rules them out is the normalization by the whole item, not the feature cap.
   - *Why the bars can't simply drop:* lowering the threshold or the minimum feature count
     far enough to reach them made the candidate list useless on every background tested.
2. **Shared rare words often mean shared topic, not copying.**
   - *Same topic:* in one synthetic instruction file on MMLU's subjects, 245 of 294
     candidate pairs were same-topic text, and 0 of 17 pairs scoring 0.8 or more were real.
   - *Partial fix:* the shared-run filter (a run of 19 or more characters) roughly doubled
     precision. It works because same-topic text seldom shares long runs.
   - *What still gets through:* the filter doesn't separate template variants, which share
     long runs too.
3. **Planted rewrites are easy cases.** An LLM asked to reword an item keeps all of it,
   including the options and every number, so most of its rare words survive. Real
   contamination is seldom like that.

## What else we learned

- **Precision depends on the corpus.** With the filter, the share of real candidates
  ranged from 0% (FineWeb) to about half (tulu3). Without it, it was 0.7% in an
  already-decontaminated file. Recall on planted items did not depend on the corpus.
- **Threshold-safe anchor pruning has little to prune at these settings.** This is the
  prefix filtering of set-similarity joins, which visits only a subset of each item's
  postings. With features capped at 10 items, a 64-token window makes about 308 feature
  lookups and reads about 293 postings; anchors reduce only the second. This is an
  estimate of headroom: no anchor implementation was timed against full postings. It
  cannot fix recall either, since the misses fail on score, not on cost. It also does
  not apply usefully to the n-gram channel: with `min_hits` 3, all but two of an item's
  n-grams would remain anchors.
- **The df cap costs planted recall, not natural recall.** With the same thresholds and
  no cap (13.4M postings instead of 8.0M; the longest list holds 11,423 items instead of
  10), the channel finds 49.6% of the plants the other channels miss instead of 27.5%,
  but none of the 15 CodeAlpaca rephrasings. Its precision on real corpora was not
  measured. Keeping those features is where anchor pruning could pay off.
- **A cheaper judge must be checked against the strong one** on natural candidates, not
  only on planted pairs. On planted pairs Haiku looked fine; on natural ones it called
  template variants copies.

## Corrections after review

A review of the branch at `d4da9ce` found two implementation issues. Neither changes a
reported number.

- **The exact channel skipped sub-documents shorter than 26 bytes.** The lexical
  refactor moved the n-gram length shortcut (under `2 * n` bytes) ahead of the exact
  matcher, so a short sub-document holding an eligible item was never exact-matched.
  This is fixed on the branch (`109500d`), with a regression test. Every scan here used
  `--no-split` with one text field, so only whole records under 26 bytes were affected:
  none in FineWeb, MATHInstruct or FLAN CoT, 18 in Comma, 3 in MixtureVitae, 7 in
  WizardLM and 1,479 in CodeAlpaca. Rescanned with the fix, none of them is
  exact-matched. The lexical channel never scores such records, and every planted
  document is longer.
- **The top-5 cap applies before the shared-run filter.** A sixth-ranked candidate is
  never checked, even when a higher-ranked one fails the filter. Applying the filter
  first changes nothing for the 6,656 planted test documents or the 15 CodeAlpaca
  rephrasings, and keeps the same tulu3 candidate documents. In the corpus samples and
  controls it adds 50 pairs (14 Comma, 34 MixtureVitae, 2 WizardLM). The judge labeled
  none of them real (48 unrelated, 2 same-topic). The tulu3 runs listed up to 50
  candidates; every other run used the default of 5.

Where the plants missed by the n-gram and exact channels, and the confirmed CodeAlpaca
rephrasings, drop out of the pipeline (first failing stage):

| Stage | Missed plants (4,346) | CodeAlpaca (15) |
| --- | ---: | ---: |
| No retained feature shared | 28 | 0 |
| Fewer than 15 features matched in any window | 1,109 | 14 |
| Score below 0.45 | 1,838 | 0 |
| Outside the top 5 | 0 | 0 |
| Shared run under 19 characters | 174 | 0 |
| Found | 1,197 | 1 |

The losses are in the representation and the score, not in the candidate budget.
The scripts behind this section are in `scripts/lexical_eval/review/`.

## Flaws of this evaluation

- **tulu3 split:** the two background halves were cut by file position, so they come
  from different tulu3 subsets. Dev and test precision are therefore not two
  measurements of one corpus. The planted items were split at random.
- **The earlier MixtureVitae run:** a first run used one file of the
  already-decontaminated MixtureVitae release (0.7% precision). It says nothing general
  about MixtureVitae and was superseded by the uniform sample of the raw release.
- **Labels:**
  - Real contamination was labeled by an LLM judge, validated on known pairs and checked
    against a stronger judge.
  - LMSYS's own labels are GPT-4 decisions.
  - Neither was checked by hand.
- **Rewrite sources:** the planted rewrites come from one model family (Claude), plus
  GPT-4 for GSM8K.
- **Language:** tokens are ASCII words and digits, so non-English copies were out of
  scope.

## What might work instead

The approach with evidence for natural paraphrases is LMSYS's: embedding retrieval of
candidates followed by LLM verification. It would be a separate, much more expensive tool
than a scan channel. A cheaper idea we did not test is to score the share of a
*document's* rare features that belong to one item, which would favor short
restatements. It would also favor short same-topic text, so it would need the same
evaluation.

## Reproducing

- **Code:** the `lexical-candidates` branch holds the channel (`src/lexical.rs`,
  `python/corpus_assay/lexical.py`, tests) and the evaluation harness, as run
  (`scripts/lexical_eval/`, see its README).
- **Data:**
  - Dataset revisions are pinned in `scripts/lexical_eval/vm_corpora/files_*.tsv` and
    `files_controls.tsv`.
  - The planted rewrites, judge labels and samples are not in the repository.
- **Spend:** the evaluation cost about $80 in LLM calls at list prices and about $5 of
  compute.
