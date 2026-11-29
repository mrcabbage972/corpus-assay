# corpus-assay development round 5 — local rare-anchor containment

## Scope and results

Isolated synthetic development only; no repository writes, no protected benchmark
material or final held-out data, no downloaded model weights. Reuses round 4
synthetic family split (already viewed development, not a fresh test). Synthetic
wrappers and negative templates are new. All exact/spaced-seed behavior remains
unchanged. The aim is candidate retrieval, NOT a calibrated detector.

Two 6-epoch runs (seeds 17, 29) combine four learned coarse attention pools with
the prior cross-attention verifier. Same training protocol and synthetic dataset
as round 4, including hard negatives. Mean top-1 coarse recall 96.72%, capped
candidate recall 98.33%, mean 3.86 candidates/document on the positive/hard-negative
mixture, correctly attributed detection recall 52.86%, negative document FPR
1.25%. The previous single-vector cross model had 74.97% top-1, 91.36% capped
recall, 15.996 candidates/document, 50.92% detection recall and 0.787% FPR.
Pair-calibrated recall on unseen style 3 is 0.83% (mean of the two seeds), so the
verification bottleneck remains. No pretrained teacher is available locally.

## Integration-ready lexical design (report-only at first)

For each indexed item, extract distinct feature keys and document frequencies
across benchmark items. Normalize an optional auxiliary token stream (ASCII
prototype, lowercasing, simple word-number aliases 0..99, small content-word
stoplist). Do not change the exact channel's tokenizer or normalization.

Feature sets:
- `u:t`: unique normalized token;
- `p:a:b`: unordered pair of different content tokens within six token positions;
- `n:a:b`: unordered pair of distinct numeric literals in the same local span.

Index only features with df <= max(2, 0.2 * N). Weight `u,p,n` by 1,.2,2 times
`1+ln((N+1)/(df+1))`. Compute each item's total retained weight; store postings
`feature -> (item_id, weight/item_total)`. An item with zero retained features is
uncovered (no match, record count); production must additionally require minimum
distinct informative evidence, especially for short items. Do not silently lower
thresholds on uncovered items.

Streaming scan: tokenize once, use 64 content-token windows with stride 32 and a
final aligned window, deduplicate features within each window, accumulate postings
into sparse touched-item scratch space, take the maximum score per item across
windows. A corpus document is a candidate for item b when its score meets the
calibrated threshold. The score is asymmetric (fraction of item weight covered),
not a probability. Emit item ID, location, score, feature evidence and channel ID;
DO NOT combine evidence across unrelated windows or across benchmark items.
The fixed-size window is only a prototype and can miss matches across boundaries
or in longer items. Future multi-scale spans should be calibrated on authorized
new development data. Prototype feature keys use strings; native code packs token
IDs, avoiding hash collisions at this stage. Production hashing must use a stable
versioned scheme and collision checks as appropriate. Add a separate sidecar and
manifest version, tokenizer config digest, df policy, thresholds and input digests.
Never gate or veto exact findings. Use existing reject/stopgram concepts for boilerplate.

The user may want the simpler rare-unigram variant first; it needs one feature
lookup per unique normalized token. Hybrid retrieval is more selective but more
expensive. Absolute posting-length caps, block-max/weighted prefix pruning and
span reuse are next engineering experiments; the relative df cutoff does NOT bound
posting length as the benchmark registry grows. No Rust toolchain in this runtime,
so the supplied native development reference is C++17, not a tested Rust patch.

## Measured lexical results

On 600 development items, 1800 positives, 7878 same-template negatives, 2000
unrelated background samples from eight synthetic templates. 300 calibration
items with 900 positives and 3927 negatives; thresholds selected at 98% candidate
recall on short calibration positives, then frozen across short/wrapped cases.
One learned/normalized TF-IDF control uses round 4 word+char features, another
uses the same local 64-content-token windows as the proposed lexical index. Counts
refer to all threshold candidates (before cap); top-1 counts ties pessimistically.

| Method | Short recall | Mean candidates/positive | Wrapped recall | Background any |
|---|---:|---:|---:|---:|
| Normalized TF-IDF | 97.72% | 23.289 | 78.22% | 57.50% |
| Local TF-IDF | 97.78% | 12.454 | 93.78% | 65.35% |
| Rare unigrams | 97.22% | 1.677 | 97.22% | 0% |
| Rare skip pairs + unigrams | 97.33% | 1.707 | 97.33% | 0% |
| Hybrid local | 97.50% | 1.008 | 97.50% | 0% |
| Rare unigrams + number pairs (no skip pairs) | 91.39% | .940 | 91.39% | 0% |

Hybrid top-1 99.94%; relation schema recall 85%, other five schemas 100%.
With explicit scatter negatives (600 documents containing all indexed words
shuffled into four separate distant groups), global hybrid finds every original
item, local hybrid finds only 2.17%; 12.67% of scatter docs still return some
candidate. At a stricter threshold calibrated to <=0.5% hard-negative doc FPR,
local hybrid has 0% positive recall and 0.546% dev FPR. It is a candidate generator,
not a standalone decontamination gate. The 2000 synthetic background negatives
are not representative of natural background, and zero hits does not demonstrate
a small population false-positive rate. The observed development recall does not
pass the >=98% overall/per-stratum gate.

## Native parity and speed

1,800 fixed docs (300 positives, 300 hard negatives, their 600 wrapped versions,
600 unrelated background docs), ~1 MB raw ASCII text. Indexes of 600 and 3000 items
(the larger one adds unique generated anchor strings from a different seed).
The native scorer reuses weighted postings exported from the Python reference.
Each candidate set compared to reference, then timed over three rounds of 12
repetitions. Every comparison agreed for all exported index variants/sizes.
Thresholds are from the 300-item calibration index, reused for scaling (quality
not re-calibrated or claimed at 3000). Timings include raw ASCII tokenization,
posting lookup/accumulation, and output candidate IDs, but not disk I/O, existing
scanner, final verification, Unicode normalization, or a real-world registry.
Processes may share CPU resources; throughput is indicative only.

| Method | 600 items, us/doc | 3000 items, us/doc |
|---|---:|---:|
| Rare unigrams | 10.69 | 21.69 |
| Unigrams + numeric pairs | 10.71 | 19.23 |
| Skip pairs + unigrams | 13.58 | 26.44 |
| Hybrid | 14.36 | 30.22 |

See native_*.json for MB/s and posting visits. Original incremental budget is ~25
us/core/short doc on different hardware/workload. No production throughput gate
has been passed. The hybrid visits ~771 postings per doc at 600 items, ~3655 at 3000.

## Narrower lexical evidence channels

`numeric_exact.py`: 300 digit-to-number-word paraphrases and 300 changed-number
counterfactuals. Whole-item normalized token equality retrieves all 300 positives
and zero changed-number negatives (against all 300 items), raw equality finds
none. Normalized 13-gram overlap retrieves all positives AND all changed-number
negatives. Whole-item matching, not partial match alone, discriminates this toy
mutation. The simple number-word aliases are ambiguous in real prose, limited
in range, and not suitable as a replacement for raw exact matching. Normalize
hyphenated/space separated spellings only under separately versioned rules; keep
raw evidence, negatives, signs/operators, and use context-sensitive parsing later.

`code_fingerprint.py`: conservative Python single-function AST alpha-fingerprint
(without executing input). Normalize local binders and root function name, respect
comprehension scope, preserve external APIs/attributes, exact constants/operators.
Reject unsupported syntax/signatures/dynamic name lookups; bounded input length.
SHA256 of normalized AST matches all 200 alpha-renaming synthetic positives,
none of 400 changed-constant/operator negatives against all 200 items. Raw lexical
13-grams (>=3 distinct) recover zero of the 200 renamed items; alpha-normalized
13-grams recover all, but return candidates for 78/200 changed-number negatives.
This is a prototype tokenization control, not parity with the real scanner.
AST equality finds none of the more extensive equivalent-code rewrites. Lambda
style is unsupported. Fingerprint equality is not proof of benchmark provenance,
particularly for short/trivial functions or independent implementations. Build a
language-specific tokenizer/parser and include supported-syntax and short/trivial
negative audit before any automatic flagging. No parser or code execution in Rust
scanner has been added.

## Reproduce

From this directory (Python NumPy, SciPy, scikit-learn, PyTorch CPU, g++):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -u experiment.py --models multicross_4 --skip-lexical --out multicross.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u lexical.py
python -u refine.py
python -u stress.py
python -u numeric_exact.py
python -u code_fingerprint.py
python -m unittest -v test_reference
g++ -O3 -std=c++17 rare_native.cpp -o rare_native
python -u native_export.py
for stem in native_600 native_large native_unigram_600 native_unigram_3000 native_skip_600 native_skip_3000 native_hybrid_600 native_hybrid_3000; do
  ./rare_native "$stem.index.tsv" "$stem.docs.tsv"
done
```

9 unit tests pass. Initial sparse dictionary construction bug (enumeration before
filter) and all-empty-feature test bug were corrected; preliminary failure logs
retained, subsequent results and tests succeeded. No pretrained teacher, broader
natural dataset, protected/frozen held-out access, or real scanner integration.
All outputs are synthetic development artifacts. Native TSVs are included for
parity/reproducibility. Previous round summary copied for the cross-model baseline.
