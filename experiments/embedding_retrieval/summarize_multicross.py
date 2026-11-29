"""Compare the recorded two-seed synthetic cascades without retraining."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def summarize(path, prefix):
    data = json.loads((ROOT / path).read_text())
    selected = [data['results'][f'{prefix}_{seed}'] for seed in (17, 29)]
    cascade = [r['cascade']['development']['doc_calibrated'] for r in selected]
    return {
        'coarse_top1_pct': 100 * mean(r['retrieval']['top1'] for r in selected),
        'candidate_recall_pct': 100 * mean(r['positive_candidate_recall'] for r in cascade),
        'mean_candidates_mixed': mean(r['mean_candidates'] for r in cascade),
        'correctly_attributed_recall_pct': 100 * mean(r['positive_origin_recall'] for r in cascade),
        'negative_document_fpr_pct': 100 * mean(r['negative_any_flag'] for r in cascade),
    }, data['dataset_sha256']


def main():
    single, digest1 = summarize('04_progressive/results.json', 'cross')
    multi, digest2 = summarize('05_multicross_and_lexical/multicross.json', 'multicross_4')
    assert digest1 == digest2, 'Recorded runs use different synthetic datasets'
    print('Synthetic development only; mean of seeds 17 and 29')
    print(f'Dataset SHA-256: {digest1}')
    print(f'{"Metric":36} {"Single":>10} {"Four":>10}')
    for key in single:
        print(f'{key:36} {single[key]:10.3f} {multi[key]:10.3f}')


if __name__ == '__main__':
    main()
