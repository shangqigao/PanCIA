"""Site probe by feature group (29 Nov 2026; kept for the paper, user decision): how well does each feature group of the stage-1
candidate graph predict the R2Seg collection (= cancer site) a candidate comes from? DESIGN SET ONLY.
Finding to report: acquisition-protocol features (largest spacing, CT / MR, slices spanned, slices x spacing, thickness / spacing)
predict the site almost perfectly - a confounder / shortcut (MR for breast / prostate / cervix, collection-specific CT protocols),
not a property of the candidate, so they are excluded from the classifier ('noproto'); the anatomical location / graph features
predict the site well for genuine anatomical reasons (organ-level location); candidate shape predicts the cancer type only weakly.
Rows: in-scope candidates of the design tumour scans (strict truth T / F), and true tumours only. Model: HistGradientBoosting
multiclass (150 iterations, lr 0.05), 5 folds by scan (crc32 of ds/case, deterministic). Metrics: macro one-vs-rest AUC, accuracy,
chance accuracy (largest class), per-site AUC.
Output: ledger/decision_s1/clf_site_probe/{probe.txt, probe.csv}. Usage: python s1_clf_site_probe.py"""
import os, sys, zlib, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q   # noqa: E402

OD = os.path.join(Q.L, 'decision_s1', 'clf_site_probe')


def groups(cols):
    geo = ['lml', 'lel', 'sph', 'thick_mm', 'lld', 'measurable']; acq = ['maxsp', 'ct', 'nsl', 'nsl_mm', 'thk_rel']
    loc = [c for c in cols if c.startswith(('dom', 'host_cat', 'member', 'bord'))] + ['V', 'W', 'R']; grp = ['group_n', 'g_lml', 'g_ld']
    loc_nohost = [c for c in loc if not c.startswith('host_cat=') and c != 'W']     # 29 Nov: without host KB category and CT-only W
    hostcat = [c for c in cols if c.startswith('host_cat=')]
    return {'acquisition protocol': acq, 'location / graph': loc, 'location / graph without host category and W': loc_nohost,
            'host KB category only': hostcat, 'geometry (shape, size)': geo, 'fragment group': grp,
            'geometry + group': geo + grp, 'all but acquisition': geo + loc + grp, 'all': geo + acq + loc + grp}


def probe(d, X, rows, cols):
    x = d[rows]; y = x.site.to_numpy(); cl = np.unique(y)
    fold = (x.ds + '/' + x.case).map(lambda c: zlib.crc32(c.encode()) % 5).to_numpy(); p = np.zeros((len(x), len(cl)))
    for k in range(5):
        tr, te = fold != k, fold == k
        m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=0).fit(X.loc[x.index[tr], cols], y[tr])
        p[np.ix_(te, np.searchsorted(cl, m.classes_))] = m.predict_proba(X.loc[x.index[te], cols])
    per = {c: round(roc_auc_score(y == c, p[:, i]), 3) for i, c in enumerate(cl)}
    return round(float(np.mean(list(per.values()))), 3), round(float((cl[p.argmax(1)] == y).mean()), 3), per


def main():
    os.makedirs(OD, exist_ok=True); d, X = Q.build(); G = groups(list(X.columns))
    base = (~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F']); rows, out = [], []
    for nm, r in (('all candidates', base), ('true tumours only', base & (d.lab == 'T'))):
        out.append(f'\n== {nm}: n {int(r.sum())}, chance accuracy {d[r].site.value_counts(normalize=True).max():.3f}')
        for g, cols in G.items():
            a, acc, per = probe(d, X, r, cols)
            rows.append(dict(rows=nm, group=g, n_features=len(cols), macro_auc=a, accuracy=acc, **{f'auc_{k}': v for k, v in per.items()}))
            out.append(f'{g:24s} macro AUC {a:.3f}  accuracy {acc:.3f}  {per}')
    pd.DataFrame(rows).to_csv(os.path.join(OD, 'probe.csv'), index=False)
    txt = '\n'.join(out); print(txt); open(os.path.join(OD, 'probe.txt'), 'w').write(txt)


if __name__ == '__main__':
    main()
