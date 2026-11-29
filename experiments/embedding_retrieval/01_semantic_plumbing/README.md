# corpus-assay semantic development spike

**Status: standalone, synthetic-only, not a contamination detector.** No benchmark items, calibration files, frozen evaluation data, or external model weights are used. No corpus-assay source or exact/spaced channel behavior is changed. The Python program generates all input fixtures internally. The native program is intended exclusively for the generated fixture directory and requires a synthetic marker. Do not point it at actual evaluation data. The marker is a guard against accidental misuse, not a security boundary.

## Reproduce

Requirements: Python 3.10+, NumPy, and optionally a C++17 compiler. Tested using Python 3.13.5, Linux x86-64, one thread, AMD EPYC 9V74. No network needed.

```sh
python prototype.py --export-native-fixture native_fixture > results.json
g++ -O3 -march=native -std=c++17 -Wall -Wextra native.cpp -o native
./native native_fixture > native_results.json
./native native_fixture 2048 > native_scale_2048.json
./native native_fixture 8192 > native_scale_8192.json
```

The reference compares raw signed feature hashing with a **hand-authored, fixture-aware synonym mapping**, not a learned encoder. It constructs 512 synthetic two-sentence protected items, 3,072 corpus documents (512 each of verbatim, alias substitution, embedded alias substitution, reordered clauses, same-template counterfactuals, unrelated filler), 1,024 protected leaves and 16,384 corpus leaves. Fixed cosine threshold 0.82 is an illustrative development choice, not an operating point. The toy dictionary knows the alias substitutions: high recall is a plumbing sanity check, not a generalization result. Some counterfactuals could be related to other generated items; `origin_pair_rate` measures the pair with the source item, not a globally adjudicated FPR. The filler set is deliberately easy. Neither synthetic data nor its thresholds should be represented as held-out evaluation.

## What is implemented

- Whole-document and local-span retrieval, comparing exact dense dot threshold enumeration, random-hyperplane LSH (16 tables x 8 bits), prefix-plus-residual upper bound, and dual-tree centroid/radius upper bounds.
- All benchmark-span coverage diagnostic, distinct from a final verification or deletion policy. It is a loose unordered coverage check, not one-to-one alignment.
- Prefix parity on every leaf pair; dual-tree parity with dense search on 72 stratified documents; all positives retained in the toy setting by local concept retrieval; item-pair recall for LSH against exact full-score candidates.
- Native C++ sparse inverted coordinate accumulation, including signed contributions; no unbounded token cache. Cross-language item-pair parity across all 3,072 base documents. At expanded index sizes, 66 documents checked against native dense retrieval; scale runs use the same corpus and more same-template synthetic items. The native implementation still scans every benchmark leaf for threshold extraction; it is not sublinear in index size.
- Limited single-function Python AST normalization and exact structural hashes. Only the six explicit fixture cases are validated; rejects several unsupported binding/scope constructions. It is not a production Python scope resolver, semantic-equivalence test, or proof of copying. A deliberately independently written equivalent loop collides.

## Metrics and interpretation

The checked-in JSON files are captured runs, not assertions about real-world recall. Timings are median of three single-process trials, on preloaded in-memory strings, including tokenization, feature encoding, span generation, candidate search and collecting candidate item IDs. Exclude disk I/O, Parquet, exact-channel work, final verification and GPU costs. Python uses NumPy/BLAS; the native index build is separately timed. The fixture has only ~0.91 MB of text with repeated patterns. These are microbenchmarks, not comparable directly to the eight-core corpus-assay README benchmark.

- Concept mapping + local maximum: 100% toy alias/embedded origin-pair recall, 100% same-template origin-pair retrieval. Whole pooling misses every embedded case. All-span coverage keeps 100% of toy positives, but retains ~78% of same-template negatives.
- LSH retains ~99.97% of thresholded document-item pairs but retrieves ~303 raw candidate items per document on average; the verified threshold candidate count is much smaller. This is a candidate count problem, not a false-positive rate of a final detector.
- Prefix pruning retains exact threshold parity and performs full dot products for ~31% of span pairs (prefix cost itself remains); tree pruning retains parity in the audit, but still performs full dot products for ~79% of span pairs in that subset.
- Sparse native candidate generation is fast at 512 items and slows sharply at 2,048 and 8,192. Do not extrapolate to a full registry.

## Proposed next development gates (not measured here)

1. Enforce manifest allowlists for authorized development-only benchmark roots, grouped by normalized content and template/clone family before constructing variants. Do not read or regenerate the existing frozen final split; keep every artifact derived from it inaccessible. Use a new approved lock and independent final split for future evaluation only after model, generator, thresholds, code and analysis are frozen. If development provenance is uncertain, use entirely separate public/synthetic sources.
2. Compare lexical/structural fingerprint, dense teacher, inexpensive quantized additive student, directly learned sparse student, and LSH/containment against exhaustive teacher candidates. Report candidate recall independently of verified recall, stratified by transformation, length, language, and template family. Require >=99% retrieval of exhaustive teacher-positive pairs and >=98% retrieval of labeled positives per main stratum as initial gates; include overflow in misses and report CIs. Train only on development pairs. Do not use held-out items as teacher queries or hard-negative mining sources.
3. Keep exact output byte-equivalent on fixed authorized integration fixtures with the optional semantic sidecar on/off. Semantic and spaced outputs have distinct channel records, raw evidence and thresholds. Do not veto exact matches. Opt-in report-only until verified.
4. Benchmark on the README machine/representative authorized shards and full-size protected index: retain >=80% exact-only throughput (>=64,286 docs/s, >=22 MB/s on eight cores) for the paired exact+semantic run; target <=25 microseconds added core time per short document, measured with actual verification, memory, read and write overhead. Also report long-document bytes/s and candidate p95/p99/overflow. For a 500 us verifier and a 10 us verification allowance, mean <=0.02 verifier calls/doc. No unreported top-K truncation.
5. At a development-selected point, target >=80% paraphrase and >=90% rename/light-refactor recall among labeled exact/spaced misses, at least +20 percentage points incremental union recall on targeted positive strata, <=0.5% same-template pair false-positive rate, and <=1e-5 background document FPR (upper 95% confidence bound). Measure independently and bootstrap/group by source families. For zero background errors, at least ~300k effectively independent negatives are needed for the last bound. If these cannot be achieved, keep report-only, not auto-removal.

The most useful next step is a genuinely learned low-cost encoder and candidate verifier on authorized development data, rather than further optimizing this toy tree. The frozen exact detector and previously locked held-out result remain independent.
