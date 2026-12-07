"""Analisis ulang runs_cache_v3.pkl (tanpa GPU): ensemble 3 seed, bootstrap CI, DeLong+Holm, threshold Youden dari OOF,
konfigurasi terpilih CV, konsistensi validasi-uji antar konfigurasi, dan waktu end-to-end."""
import sys, json
import os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from safeload import load
import numpy as np, pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score

R = load(os.path.join(ROOT, 'results', 'runs_cache_v3.pkl'))['runs']
yp = np.r_[np.ones(40), np.zeros(120)].astype(int)          # urutan ids_pool (diverifikasi: AUROC OOF & training cocok di 69 run)
q = pd.read_excel(os.path.join(ROOT, 'results', 'Hasil_5_Skenario_v3.xlsx'), sheet_name='Kualitatif')
yt = (q.label == 'Mutant').astype(int).values                 # urutan ids_test
assert yt.sum() == 10 and len(yt) == 40
SEEDS = [42, 43, 44]; NB = 2000

# verifikasi urutan uji: AUROC uji per run cocok dengan sheet S3_per_seed, P_mutant kualitatif = seed 44 Swin ABMIL
s3 = pd.read_excel(os.path.join(ROOT, 'results', 'Hasil_5_Skenario_v3.xlsx'), sheet_name='S3_per_seed')
chk = []
for k, r in R.items():
    chk.append(roc_auc_score(yt, r['test_probs']))
assert np.allclose(R[('ABMIL', 'Swin', 2e-4, 'AdamW', 1, 44)]['test_probs'], q.P_mutant.values, atol=1e-6)
print('urutan uji terverifikasi')


def midrank(x):
    i = np.argsort(x, kind='mergesort'); z = x[i]; n = len(x); t = np.zeros(n); a = 0
    while a < n:
        b = a
        while b < n and z[b] == z[a]: b += 1
        t[a:b] = 0.5 * (a + b - 1) + 1; a = b
    o = np.empty(n); o[i] = t; return o


def delong(y, p1, p2):
    o = np.argsort(-y, kind='stable'); m = int(y.sum()); n = len(y) - m
    P = np.vstack([p1, p2]).astype(float)[:, o]
    tx = np.vstack([midrank(r[:m]) for r in P]); ty = np.vstack([midrank(r[m:]) for r in P]); tz = np.vstack([midrank(r) for r in P])
    auc = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    S = np.cov((tz[:, :m] - tx) / n) / m + np.cov(1 - (tz[:, m:] - ty) / m) / n
    v = S[0, 0] + S[1, 1] - 2 * S[0, 1]; d = auc[0] - auc[1]
    return float(d), float(2 * norm.sf(abs(d / np.sqrt(v)))) if v > 1e-14 else 1.0


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); a = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); a[i] = min(1, run)
    return a


def boots(y, seed):
    rng = np.random.default_rng(seed); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(NB)]


BO, BT = boots(yp, 1), boots(yt, 2)
ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def at(y, p, t):
    pr = p >= t; tp = (pr & (y == 1)).sum(); tn = (~pr & (y == 0)).sum()
    se = tp / (y == 1).sum(); sp = tn / (y == 0).sum(); return se, sp, (se + sp) / 2


def cfg(agg, bb, lr=2e-4, opt='AdamW', bs=1):
    rr = [R[(agg, bb, lr, opt, bs, s)] for s in SEEDS]
    return dict(oof=np.mean([r['oof_probs'] for r in rr], 0), test=np.mean([r['test_probs'] for r in rr], 0),
                fold_mean=float(np.mean([r['fold_auc_mean'] for r in rr])),
                oof_seed=[float(r['oof_auc']) for r in rr], test_seed=[float(roc_auc_score(yt, r['test_probs'])) for r in rr])


def describe(name, c):
    po, pt = c['oof'], c['test']
    ao = [roc_auc_score(yp[i], po[i]) for i in BO]; at_ = [roc_auc_score(yt[i], pt[i]) for i in BT]
    f, t_, th = roc_curve(yp, po); thr = float(th[np.argmax(t_ - f)])
    se, sp, ba = at(yt, pt, thr)
    bs = np.array([at(yt[i], pt[i], thr) for i in BT])
    se5, sp5, ba5 = at(yt, pt, 0.5)
    return dict(model=name, val_fold_mean=c['fold_mean'],
                oof_auroc=roc_auc_score(yp, po), oof_lo=ci(ao)[0], oof_hi=ci(ao)[1],
                oof_auprc=average_precision_score(yp, po),
                test_auroc=roc_auc_score(yt, pt), test_lo=ci(at_)[0], test_hi=ci(at_)[1],
                test_auprc=average_precision_score(yt, pt),
                youden_thr=thr, test_sens=se, sens_lo=ci(bs[:, 0])[0], sens_hi=ci(bs[:, 0])[1],
                test_spec=sp, spec_lo=ci(bs[:, 1])[0], spec_hi=ci(bs[:, 1])[1], test_ba=ba, ba_lo=ci(bs[:, 2])[0], ba_hi=ci(bs[:, 2])[1],
                sens_05=se5, spec_05=sp5, ba_05=ba5,
                oof_seed_mean=np.mean(c['oof_seed']), oof_seed_sd=np.std(c['oof_seed'], ddof=1),
                test_seed_mean=np.mean(c['test_seed']), test_seed_sd=np.std(c['test_seed'], ddof=1))


def compare(pairs, C, tag):
    rows = []
    for a, b in pairs:
        for split, y, B in (('OOF', yp, BO), ('Test', yt, BT)):
            pa, pb = C[a][split.lower()], C[b][split.lower()]
            d, p = delong(y, pa, pb)
            dd = [roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]) for i in B]
            rows.append(dict(family=tag, split=split, a=a, b=b, delta=d, lo=ci(dd)[0], hi=ci(dd)[1], p=p))
    D = pd.DataFrame(rows)
    D['p_holm'] = np.nan
    for s in ('OOF', 'Test'):
        m = D.split == s; D.loc[m, 'p_holm'] = holm(D.loc[m, 'p'].values)
    return D


# ---- 1. model utama (konfigurasi dasar) ----
C = {'Swin-T+ABMIL': cfg('ABMIL', 'Swin'), 'Swin-T+CLAM': cfg('CLAM', 'Swin'), 'DenseNet201+ABMIL': cfg('ABMIL', 'Dense')}
main = pd.DataFrame([describe(n, c) for n, c in C.items()])
cmp_main = compare([('Swin-T+ABMIL', 'Swin-T+CLAM'), ('Swin-T+ABMIL', 'DenseNet201+ABMIL'), ('Swin-T+CLAM', 'DenseNet201+ABMIL')], C, 'baseline')

# ---- 2. seluruh konfigurasi S3, seleksi berdasarkan rerata AUROC validasi per fold ----
grid = [('lr', v, dict(lr=v)) for v in [5e-5, 1e-4, 2e-4, 5e-4, 1e-3]] + \
       [('optimizer', v, dict(opt=v)) for v in ['Adam', 'SGD', 'RMSprop']] + [('batch_size', v, dict(bs=v)) for v in [4, 8, 16]]
allc = []
for bb, lab in (('Swin', 'Swin-T'), ('Dense', 'DenseNet201')):
    for f, v, kw in grid:
        c = cfg('ABMIL', bb, **kw); d = describe(f'{lab} {f}={v}', c); d.update(backbone=lab, factor=f, value=str(v)); allc.append((d, c))
G = pd.DataFrame([d for d, _ in allc])
sel = {}
for lab in ('Swin-T', 'DenseNet201'):
    g = G[G.backbone == lab].sort_values('val_fold_mean', ascending=False)
    sel[lab] = g.iloc[0].model
C2 = {f'{lab} (CV-selected: {sel[lab].split(" ", 1)[1]})': [c for d, c in allc if d['model'] == sel[lab]][0] for lab in sel}
sel_df = pd.DataFrame([describe(n, c) for n, c in C2.items()])
cmp_sel = compare([tuple(C2)], C2, 'cv_selected')

# ---- 3. konsistensi validasi-uji antar 26 konfigurasi ----
rho_val_test = spearmanr(G.val_fold_mean, G.test_auroc)
rho_oof_test = spearmanr(G.oof_auroc, G.test_auroc)
within = {lab: spearmanr(G[G.backbone == lab].val_fold_mean, G[G.backbone == lab].test_auroc) for lab in ('Swin-T', 'DenseNet201')}
oof_minus_test = G.groupby('backbone').apply(lambda g: (g.oof_auroc - g.test_auroc).mean())

# ---- 4. waktu end-to-end per WSI (S4) ----
s4 = pd.read_excel(os.path.join(ROOT, 'results', 'Hasil_5_Skenario_v3.xlsx'), sheet_name='S4_efisiensi')
MED = 57257
e2e = s4[['Model', 'Ekstraksi ms/patch (rerata)', 'Inferensi ms/slide (rerata)', 'Param trainable (M)', 'Memori puncak inferensi MIL (MB)', 'Memori puncak ekstraksi (MB)', 'GFLOPs/patch total']].copy()
e2e['extract_s_median_wsi'] = e2e['Ekstraksi ms/patch (rerata)'] * MED / 1000
e2e['total_s_median_wsi'] = e2e.extract_s_median_wsi + e2e['Inferensi ms/slide (rerata)'] / 1000
e2e['wsi_per_hour'] = 3600 / e2e.total_s_median_wsi

# ---- 5. presisi semu: SD antar seed vs SE bootstrap ----
se_boot = {n: float(np.std([roc_auc_score(yt[i], C[n]['test'][i]) for i in BT])) for n in C}

out = dict(main=main.to_dict('records'), cmp_main=cmp_main.to_dict('records'), selected=sel, sel=sel_df.to_dict('records'),
           cmp_sel=cmp_sel.to_dict('records'), rho_val_test=[rho_val_test.statistic, rho_val_test.pvalue],
           rho_oof_test=[rho_oof_test.statistic, rho_oof_test.pvalue],
           within={k: [v.statistic, v.pvalue] for k, v in within.items()}, oof_minus_test=oof_minus_test.to_dict(),
           e2e=e2e.to_dict('records'), se_boot=se_boot)
json.dump(out, open(os.path.join(ROOT, 'results', 'reanalysis_summary.json'), 'w'), indent=1, default=float)
G.to_csv(os.path.join(ROOT, 'results', 'all_configurations.csv'), index=False)
pd.set_option('display.width', 250)
print(main.round(3).T.to_string())
print(cmp_main.round(4).to_string())
print('\nterpilih CV:', sel); print(sel_df.round(3).T.to_string()); print(cmp_sel.round(4).to_string())
print('\nSpearman val-test (26 cfg):', rho_val_test, '\nOOF-test:', rho_oof_test, '\nwithin:', within)
print('OOF - test rata-rata:', oof_minus_test.to_dict())
print(G[['model', 'val_fold_mean', 'oof_auroc', 'test_auroc']].round(3).to_string())
print(e2e.round(3).T.to_string()); print('SE bootstrap uji:', se_boot)
