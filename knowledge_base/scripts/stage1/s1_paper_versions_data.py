"""Data for the paper's S0-vs-SA figure and the site-probe figure (1 Dec 2026). DESIGN SET ONLY; reads existing outputs (design_wa).
Writes ledger/decision_s1/paper_figdata/{versions_site_auc.csv, appearance_probe.csv}.
Usage: S1_GRAPH=design_wa.csv python s1_paper_versions_data.py [--versions_only]
2 Dec 2026 (user): both schemes use the raw out-of-fold probabilities of the nested decision runs (clf_decide_lesion_<set>[_cvscan]
__design_wa/cands.csv); the LOSO panel previously used the isotonic-calibrated scores of s1_clf_validate. --versions_only writes
versions_site_auc.csv and versions_gain.csv (scan bootstrap, 300) without re-running the appearance probe."""
import os, sys, zlib
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_clf_validate as V, s1_indomain_summary as I, s1_wa_summary as W, s1_indomain_summary as S1I   # noqa: E402
OD = os.path.join(Q.L, 'decision_s1', 'paper_figdata')


def probe(x, X, cols):
    fold = (x.ds + '/' + x.case).map(lambda c: zlib.crc32(c.encode()) % 5).to_numpy(); y = x.site.to_numpy(); cl = np.unique(y)
    p = np.zeros((len(x), len(cl)))
    for k in range(5):
        tr, te = fold != k, fold == k
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X.loc[x.index[tr], cols], y[tr])
        p[np.ix_(te, np.searchsorted(cl, m.classes_))] = m.predict_proba(X.loc[x.index[te], cols])
    return round(float(np.mean([roc_auc_score(y == c, p[:, i]) for i, c in enumerate(cl)])), 3)


def main():
    os.makedirs(OD, exist_ok=True); d, X = Q.build(); S = V.sets(list(X.columns))
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])].copy(); x['y'] = (x.lab == 'T').astype(int)
    I.TAG = '__' + Q.GRAPH[:-4]; loso = {k: I.scores(d, n) for k, n in (('S0', 'noproto_nohost_noloc'), ('SA', 'noloc_a'))}
    I.TAG = '_cvscan__' + Q.GRAPH[:-4]; scan = {k: I.scores(d, n) for k, n in (('S0', 'noproto_nohost_noloc'), ('SA', 'noloc_a'))}
    for sc in (loso, scan):
        assert all(v is not None and v[x.index].notna().all() for v in sc.values()), 'scores missing'
    rows = []
    for scheme, sc in (('loso', loso), ('scan', scan)):
        for (mode, site), g in x.groupby(['mode', 'site']):
            rows.append(dict(scheme=scheme, mode=mode, site=site, S0=Q.auc(g.y, sc['S0'][g.index]), SA=Q.auc(g.y, sc['SA'][g.index])))
    pd.DataFrame(rows).to_csv(os.path.join(OD, 'versions_site_auc.csv'), index=False)
    big = d.lml >= np.log10(1.35); gr = []
    for scheme, sc in (('loso', loso), ('scan', scan)):
        for m, v in S1I.boot(d, sc['SA'], sc['S0']).items(): gr.append(dict(scheme=scheme, mode=m, subset='all', median=v[0], lo=v[1], hi=v[2]))
        for nm, sub in (('>=1.35ml', big), ('<1.35ml', ~big)):
            a1, a0 = W.within(d, sc['SA'], sub), W.within(d, sc['S0'], sub)
            for m in a1: gr.append(dict(scheme=scheme, mode=m, subset=nm, median=round(a1[m] - a0[m], 3), lo=None, hi=None))
    g = pd.DataFrame(gr); g.to_csv(os.path.join(OD, 'versions_gain.csv'), index=False); print(g.to_string(index=False))
    if '--versions_only' in sys.argv: return
    pr = [dict(rows='all candidates', block='appearance', auc=probe(x, X, S['a_only'])),
          dict(rows='true tumours only', block='appearance', auc=probe(x[x.y == 1], X, S['a_only']))]
    pd.DataFrame(pr).to_csv(os.path.join(OD, 'appearance_probe.csv'), index=False); print(pr)


if __name__ == '__main__':
    main()
