"""Check deterministic Industrial Beam-50 results and compare paired rows."""
import json
import math
from pathlib import Path
import sys


def summarize(rows, catalog):
    if len(rows) != 4533:
        raise ValueError('Expected all 4533 Industrial test prompts.')
    ranks = []
    metrics = {}
    for row in rows:
        target = row['output'].strip(' "\n')
        pred = [s.strip(' "\n') for s in row['predict']]
        if (len(pred) != 50 or len(set(pred)) != 50 or target not in catalog
                or not set(pred) <= catalog):
            raise ValueError('Expected a valid target and 50 unique catalog SIDs per row.')
        ranks.append(pred.index(target) + 1 if target in pred else 51)
    for k in (1, 3, 5, 10, 16, 20, 50):
        metrics[f'HR@{k}'] = sum(r <= k for r in ranks) / len(rows)
        metrics[f'NDCG@{k}'] = sum(1 / math.log2(r + 1) for r in ranks if r <= k) / len(rows)
        if k in (10, 16, 50):
            for level in (1, 2):
                def prefix(sid):
                    return tuple(sid.strip(' "\n').split('>')[:level])
                groups = [{prefix(s) for s in r['predict'][:k]} for r in rows]
                metrics[f'unique_prefix_{level}@{k}'] = sum(map(len, groups)) / len(rows)
                hits = sum(prefix(r['output']) in g for r, g in zip(rows, groups))
                metrics[f'gt_prefix_{level}@{k}'] = hits / len(rows)
    return metrics, ranks


def main(directory, info, baseline=''):
    catalog = {line.split('\t')[0].strip() for line in Path(info).read_text().splitlines()}
    rows = json.loads((Path(directory) / 'predictions.json').read_text())
    metrics, ranks = summarize(rows, catalog)
    report = {'rows': len(rows), 'metrics': metrics}
    if baseline:
        other = json.loads((Path(baseline) / 'predictions.json').read_text())
        if [(r['input'], r['output']) for r in rows] != [(r['input'], r['output']) for r in other]:
            raise ValueError('Test prompts or targets differ from the baseline.')
        old, previous = summarize(other, catalog)
        report['beam_baseline'] = baseline
        report['beam_metrics'] = old
        report['delta'] = {key: metrics[key] - old[key] for key in old}
        for k in (10, 16, 50):
            report[f'paired@{k}'] = {
                'gained': sum(a > k >= b for a, b in zip(previous, ranks)),
                'lost': sum(a <= k < b for a, b in zip(previous, ranks)),
            }
    (Path(directory) / 'comparison.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
