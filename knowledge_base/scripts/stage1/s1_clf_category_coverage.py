"""Category coverage check (29 Nov 2026, user request). DESIGN SET ONLY; no model is trained, jobs_v3.csv never read.
Question: under leave-one-site-out, a one-hot value shared by only one or two sites acts as a site label; when its site is held out,
the model's knowledge of that value comes from the remaining site(s) only (bladder <- colon, prostate <- cervix via host_cat).
For every categorical column (dom, member, and host_cat for reference, although it is no longer used) and every value:
  - training rows (in scope, tumour scans, strict T/F, three modes pooled) per site; contributing site = >= MIN_ROWS rows;
  - per site, the T fraction of the value; the 'borrowed' T fraction when that site is held out = mean over the OTHER
    contributing sites (sites count equally), and how many other sites it rests on.
Exposure per held-out site: share of its T and F rows whose value rests on <= 1 other contributing site (fragile) or none (unseen).
Output: ledger/decision_s1/clf_category_coverage/{values.csv, borrowed.csv, exposure.csv, report.txt}.
Usage: python s1_clf_category_coverage.py"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from s1_clf_quick import build, L   # noqa: E402
OD = os.path.join(L, 'decision_s1', 'clf_category_coverage'); MIN_ROWS = 10
COLS = ('dom', 'member', 'host_cat')


def main():
    os.makedirs(OD, exist_ok=True)
    d, _ = build()
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])].copy(); x['y'] = (x.lab == 'T').astype(int)
    for c in COLS: x[c] = x[c].fillna('none').astype(str)
    sites = sorted(x.site.unique()); vals, bor, expo, out = [], [], [], []
    out.append(f'training rows {len(x)}; sites {len(sites)}; contributing site = >= {MIN_ROWS} rows of the value')
    for c in COLS:
        t = x.groupby([c, 'site']).y.agg(['size', 'sum']).reset_index(); t.columns = [c, 'site', 'n', 'nT']
        t['fT'] = t.nT / t.n; t['contrib'] = t.n >= MIN_ROWS
        for v, g in t.groupby(c):
            gc = g[g.contrib]
            vals.append(dict(col=c, value=v, rows=int(g.n.sum()), T=int(g.nT.sum()), n_sites=int(len(gc)),
                             sites=';'.join(f'{r.site}({r.n},{r.fT:.2f})' for r in gc.itertuples())))
            for r in gc.itertuples():
                oth = gc[gc.site != r.site]
                bor.append(dict(col=c, value=v, site=r.site, n=int(r.n), fT_own=round(r.fT, 3), n_other=len(oth),
                                fT_borrowed=round(oth.fT.mean(), 3) if len(oth) else np.nan,
                                shift=round(oth.fT.mean() - r.fT, 3) if len(oth) else np.nan))
        nsite = t[t.contrib].groupby(c).site.apply(set).to_dict()
        for s in sites:
            xs = x[x.site == s]
            nother = xs[c].map(lambda v: len(nsite.get(v, set()) - {s}))
            for lab, m in (('T', xs.y == 1), ('F', xs.y == 0)):
                if m.sum() == 0: continue
                expo.append(dict(col=c, site=s, cls=lab, n=int(m.sum()), unseen=round((nother[m] == 0).mean(), 3),
                                 fragile_le1=round((nother[m] <= 1).mean(), 3), le2=round((nother[m] <= 2).mean(), 3)))
    V, B, E = pd.DataFrame(vals), pd.DataFrame(bor), pd.DataFrame(expo)
    V.to_csv(os.path.join(OD, 'values.csv'), index=False); B.to_csv(os.path.join(OD, 'borrowed.csv'), index=False)
    E.to_csv(os.path.join(OD, 'exposure.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
    for c in COLS:
        out += [f'\n== {c}: values (rows, T, contributing sites with (rows, T fraction)) ==', V[V.col == c].drop(columns='col').sort_values('rows', ascending=False).to_string(index=False)]
        b = B[(B.col == c) & ((B.n_other <= 1) | (B['shift'].abs() >= 0.2))]
        out += [f'\n-- {c}: held-out site gets a fragile (<= 1 other site) or shifted (|borrowed - own| >= 0.2) prior --',
                b.drop(columns='col').sort_values(['site', 'n'], ascending=[True, False]).to_string(index=False) if len(b) else '(none)']
        out += [f'\n-- {c}: exposure of each held-out site (share of its rows whose value rests on 0 / <=1 / <=2 other sites) --',
                E[E.col == c].drop(columns='col').pivot(index='site', columns='cls', values=['unseen', 'fragile_le1', 'le2']).to_string()]
    txt = '\n'.join(out); print(txt); open(os.path.join(OD, 'report.txt'), 'w').write(txt)


if __name__ == '__main__':
    main()
