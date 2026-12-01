"""Protocol vs anatomy check for the appearance features (1 Dec 2026, user request). DESIGN SET ONLY.
Same organ, two datasets: lung candidates of Lung_Tumor_00 (MSD) vs Lung_Tumor_01 (NSCLC-Radiomics). If a feature block separates the
two datasets well, it carries dataset identity (protocol, and possibly lung-cancer subtype / case mix, which differ between them).
Binary probe (HistGradientBoosting, 5-fold by scan, crc32), AUC, for: acquisition protocol, geometry, S0 (noproto_nohost_noloc),
appearance block, S0 + appearance (SA). Rows: in-scope tumour-scan T/F candidates of the lung site; also true candidates only.
1 Dec: --extra adds a further MSD lung sample outside v1 / v2 / v3 (jobs_lungx.csv; step 2g, 4g --wa tag lungx_wa, augmentation
folder augment_lungx), because the design set holds only 4 MSD scans; used for this probe only.
Output: ledger/decision_s1/wa_round/lung_dataset_probe[_extra].txt.
Usage: S1_GRAPH=design_wa.csv python s1_lung_dataset_probe.py [--extra]"""
import os, sys, zlib
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_clf_validate as V   # noqa: E402


def probe(x, X, cols, y):
    fold = (x.ds + '/' + x.case).map(lambda c: zlib.crc32(c.encode()) % 5).to_numpy(); p = np.zeros(len(x))
    for k in range(5):
        tr, te = fold != k, fold == k
        if len(np.unique(y[tr])) < 2: return np.nan
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X.loc[x.index[tr], cols], y[tr])
        p[te] = m.predict_proba(X.loc[x.index[te], cols])[:, 1]
    return round(float(roc_auc_score(y, p)), 3)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--extra', action='store_true'); a = ap.parse_args()
    d, X = Q.build(); S = V.sets(list(X.columns))
    if a.extra:
        d2, X2 = Q.build(graph='lungx_wa.csv', aug='augment_lungx')
        new = ~d2.set_index(['ds', 'case']).index.isin(d.set_index(['ds', 'case']).index)
        d2, X2 = d2[new], X2[new].reindex(columns=X.columns, fill_value=0.0)
        d = pd.concat([d, d2], ignore_index=True); X = pd.concat([X, X2], ignore_index=True)
    x0 = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F']) & d.ds.str.startswith('Lung')]
    geo = ['lml', 'lel', 'sph', 'thick_mm', 'nsl_mm', 'lld', 'measurable', 'g_lml', 'g_ld', 'group_n']
    blocks = {'acquisition protocol': [c for c in V.PROTO if c in X and c != 'W'], 'geometry': geo, 'S0 (15)': S['noproto_nohost_noloc'],
              'appearance block (12)': S['a_only'], 'S0 + appearance (SA, 27)': S['noloc_a']}
    out = []
    for nm, x in (('all lung candidates', x0), ('true lung candidates', x0[x0.lab == 'T']), ('false lung candidates', x0[x0.lab == 'F'])):
        y = (x.ds == 'Lung_Tumor_01').to_numpy().astype(int)
        sc = x[['ds', 'case']].drop_duplicates().ds.value_counts().to_dict()
        out.append(f'\n== {nm}: rows {len(x)} (Lung_Tumor_01 share {y.mean():.2f}); scans {sc}')
        for b, cols in blocks.items(): out.append(f'  {b:28s} AUC {probe(x, X, cols, y)}')
    txt = '\n'.join(out); print(txt)
    open(os.path.join(Q.L, 'decision_s1', 'wa_round', 'lung_dataset_probe' + ('_extra' if a.extra else '') + '.txt'), 'w').write(txt)


if __name__ == '__main__':
    main()
