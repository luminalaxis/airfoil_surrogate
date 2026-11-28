"""두 MLP 학습 결과 비교 (같은 라벨의 공통 converged 케이스, 형상 단위 부트스트랩).
사용: python tools/compare_models.py <이전 ml 폴더> <새 ml 폴더> [바뀐 케이스 목록 파일 ...]"""
import csv, sys, numpy as np
from collections import defaultdict
base = '.'
OLD, NEW = sys.argv[1], sys.argv[2]
changed_files = sys.argv[3:]
L = lambda n: {r['case']: r for r in csv.DictReader(open(f'{base}/runs/ml/{n}/predictions.csv', encoding='utf-8-sig'))}
old, new = L(OLD), L(NEW)
changed = set(w for f in changed_files for w in open(f).read().split())
pred = lambda r, t: float(r.get('ensemble_' + t) or r['mlp_' + t])  # ensemble_*: 예전 실행 간 앙상블 결과
err = lambda r, t: abs(pred(r, t) - float(r[t]))
rng = np.random.default_rng(0)

def boot(d, shapes):
    us = np.unique(shapes); idx = [np.where(shapes == s)[0] for s in us]
    bs = [np.mean(np.concatenate([d[idx[i]] for i in rng.integers(len(us), size=len(us))])) for _ in range(2000)]
    return np.percentile(bs, [2.5, 97.5])

print('== common converged cases (same labels), new - old')
for sp in ['test', 'test_ood']:
    cs = [c for c in new if c in old and new[c]['eval_split'] == sp and new[c]['conv_state'] == 'converged'
          and old[c]['conv_state'] == 'converged' and c not in changed]
    sh = np.array([new[c]['shape'] for c in cs])
    for t in ['cl', 'log10_cd']:
        a = np.array([err(old[c], t) for c in cs]); b = np.array([err(new[c], t) for c in cs])
        lo, hi = boot(b - a, sh)
        print(f'  {sp:8s} {t:8s} n={len(cs)} old {a.mean():.4f} new {b.mean():.4f} diff {b.mean()-a.mean():+.4f} [{lo:+.4f},{hi:+.4f}]')
    ns = [c for c in cs if new[c]['near_stall'] in ('1', '1.0', 'True')]
    print(f'  {sp:8s} near_stall(new def) n={len(ns)} CL old {np.mean([err(old[c],"cl") for c in ns]):.4f} new {np.mean([err(new[c],"cl") for c in ns]):.4f}')
    for lo_a, hi_a in [(9, 11)]:
        m = [c for c in cs if lo_a <= float(new[c]['aoa']) <= hi_a]
        print(f'  {sp:8s} aoa 9-11 n={len(m)} CL old {np.mean([err(old[c],"cl") for c in m]):.4f} new {np.mean([err(new[c],"cl") for c in m]):.4f}')

print('== relabeled cases (new model only; old model never saw/predicted them)')
for sp in ['train', 'val', 'test', 'test_ood']:
    m = [c for c in changed if c in new and new[c]['eval_split'] == sp]
    if m and sp != 'train':
        print(f'  {sp}: n={len(m)} CL MAE {np.mean([err(new[c],"cl") for c in m]):.4f}')
    elif m:
        print(f'  train: n={len(m)} (used for training)')

print('== stall prediction per shape/Re (eval splits, each model on its own converged cases)')
for name, P in [('old', old), ('new', new)]:
    g = defaultdict(list)
    for r in P.values():
        if r['conv_state'] == 'converged' and r['eval_split'] in ('test', 'test_ood'):
            g[(r['eval_split'], r['shape'], r['reynolds'])].append(r)
    res = defaultdict(list)
    for (sp, s, re_), rows in g.items():
        rows.sort(key=lambda r: float(r['aoa']))
        a = np.array([float(r['aoa']) for r in rows]); y = np.array([float(r['cl']) for r in rows])
        p = np.array([pred(r, 'cl') for r in rows]); i = y.argmax()
        if i == len(y) - 1: continue
        res[sp].append((abs(p.max() - y.max()), abs(a[p.argmax()] - a[i])))
    for sp, v in sorted(res.items()):
        v = np.array(v)
        print(f'  {name} {sp:8s} groups={len(v):3d} |dCLmax| {v[:,0].mean():.3f}  |d alpha_stall| {v[:,1].mean():.2f} deg  within 1deg {np.mean(v[:,1]<=1):.0%}')
