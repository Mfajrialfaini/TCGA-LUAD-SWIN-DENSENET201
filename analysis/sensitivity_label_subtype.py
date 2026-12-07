import sys, json
import os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from safeload import load
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = load(os.path.join(ROOT, 'results', 'runs_cache_v3.pkl'))['runs']
q = pd.read_excel(os.path.join(ROOT, 'results', 'Hasil_5_Skenario_v3.xlsx'), sheet_name='Kualitatif')
mac = pd.read_csv(os.path.join(ROOT, 'data', 'cohort_200_wsi.csv'))
tr = mac[mac.split == 'train']
ids_pool = sorted(tr[tr.label == 'Mutant'].slide) + sorted(tr[tr.label == 'Wildtype'].slide)
ids_test = q.wsi_id.tolist()
assert ids_test == sorted(q[q.label=="Mutant"].wsi_id)+sorted(q[q.label!="Mutant"].wsi_id) and len(ids_pool) == 160
yp = np.r_[np.ones(40), np.zeros(120)].astype(int); yt = (q.label == 'Mutant').astype(int).values
# check test ids == macenko test
assert set(ids_test) == set(mac[mac.split == 'test'].slide)
e = pd.read_csv(os.path.join(ROOT, 'data', 'egfr_mutations_50_mutant_patients.csv'))
e['onc'] = e['oncokb']
def cls(r):
    if r['Protein Change'] == 'L858R' or (str(r.Exon).startswith('19/') and r['Mutation Type'] in ('In_Frame_Del', 'In_Frame_Ins')): return 0
    if r.onc in ('Oncogenic', 'Likely Oncogenic'): return 1
    return 2
e['c'] = e.apply(cls, axis=1)
best = e.groupby('slide').c.min()
print('per-patient class (0 classic,1 other oncogenic,2 VUS-only):', best.value_counts().to_dict())
SEEDS = [42, 43, 44]
def ens(agg, bb):
    rr = [R[(agg, bb, 2e-4, 'AdamW', 1, s)] for s in SEEDS]
    return np.mean([r['oof_probs'] for r in rr], 0), np.mean([r['test_probs'] for r in rr], 0)
def boot(y, p, B=2000, seed=3):
    rng = np.random.default_rng(seed); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    v = [roc_auc_score(y[i], p[i]) for i in (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(B))]
    return np.percentile(v, [2.5, 97.5])
out = {}
for name, (agg, bb) in {'Swin-T+ABMIL': ('ABMIL', 'Swin'), 'Swin-T+CLAM': ('CLAM', 'Swin'), 'DenseNet201+ABMIL': ('ABMIL', 'Dense')}.items():
    po, pt = ens(agg, bb)
    for setn, ids, y, p in (('OOF', ids_pool, yp, po), ('Test', ids_test, yt, pt)):
        c = np.array([best.get(i, -1) for i in ids])
        assert ((c >= 0) == (y == 1)).all(), 'mutant ids mismatch'
        for sub, keep in (('all', y >= 0), ('excl_VUS_only', (y == 0) | (c <= 1)), ('classic_only', (y == 0) | (c == 0))):
            yy, pp = y[keep], p[keep]
            lo, hi = boot(yy, pp)
            out[(name, setn, sub)] = (int(yy.sum()), roc_auc_score(yy, pp), lo, hi)
        # mean rank of VUS-only mutants among wildtypes
        vus = p[c == 2]; wt = p[y == 0]
        out[(name, setn, 'VUS_vs_WT_auc')] = (len(vus), float(np.mean([(v > wt).mean() + .5 * (v == wt).mean() for v in vus])) if len(vus) else np.nan, np.nan, np.nan)
df = pd.DataFrame([dict(model=k[0], set=k[1], subset=k[2], n_mut=v[0], auroc=round(v[1], 3), lo=round(v[2], 3), hi=round(v[3], 3)) for k, v in out.items()])
print(df.to_string(index=False)); df.to_csv(os.path.join(ROOT, 'results', 'sensitivity_label_subtype.csv'), index=False)
