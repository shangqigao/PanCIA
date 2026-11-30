"""Sanity report for the 30 Nov final feature round (claude/stage1_final_feature_round_plan_2026-11-30.md, section 3), read BEFORE any
classifier result. DESIGN SET ONLY. Checks on graph_v3/design_wa.csv:
  1. every step-4g column of design_r.csv identical (the --wa run must not change the graph);
  2. per site x mode: rows, errors, missing rate of each new feature (in-scope tumour-scan T/F rows and tumour-free rows);
  3. nu at the [2, 100] bounds; constant / degenerate columns; ring size; quantiles of each new feature.
Output: ledger/decision_s1/wa_round/sanity.txt. Usage: python s1_wa_sanity.py"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q   # noqa: E402
OD = os.path.join(Q.L, 'decision_s1', 'wa_round')


def main():
    os.makedirs(OD, exist_ok=True); g = os.path.join(Q.L, 'graph_v3')
    a = pd.read_csv(os.path.join(g, Q.GRAPH if Q.GRAPH != 'design_r.csv' else 'design_wa.csv'), low_memory=False); b = pd.read_csv(os.path.join(g, 'design_r.csv'), low_memory=False)
    for x in (a, b): x['case'] = x.case.astype(str)
    out = [f'{Q.GRAPH} rows {len(a)}, scans {a[["ds","case"]].drop_duplicates().shape[0]}; design_r rows {len(b)}, scans {b[["ds","case"]].drop_duplicates().shape[0]}']
    err = a[a.note.astype(str).str.startswith('error')]
    an = a[a.get('a_note', pd.Series(dtype=str)).astype(str).str.startswith('appearance')] if 'a_note' in a else a.iloc[:0]
    out.append(f'appearance errors (rows kept, features NaN): {len(an)} ' + ('' if an.empty else str(an[["ds", "case", "mode", "cid", "a_note"]].head(10).values.tolist())))
    out.append(f'error rows: {len(err)} ' + ('' if err.empty else str(err[["ds", "case", "note"]].head(10).values.tolist())))
    k = ['ds', 'case', 'mode', 'cid']; m = b.merge(a, on=k, how='left', suffixes=('', '_wa'), indicator=True)
    out.append(f'design_r rows missing from design_wa: {(m._merge != "both").sum()}')
    mi = b.merge(a, on=k, how='inner', suffixes=('', '_wa'))           # inner merge: no NaN-induced dtype change
    bad = {c: int((mi[c].astype(str) != mi[c + '_wa'].astype(str)).sum()) for c in b.columns if c not in k}
    out.append('step-4g columns differing (must be empty): ' + str({c: v for c, v in bad.items() if v}))
    a = a[a.note.isna() | (a.note == '')].copy()
    for c in ('in_scope', 'tumour_free'): a[c] = a[c].astype(str) == 'True'
    x = a[a.in_scope & ~a.tumour_free & a.lab.isin(['T', 'F'])]; tf = a[a.tumour_free]
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    out += ['\nMissing rate, in-scope tumour-scan T/F rows, by site (modes pooled):', x.groupby('site')[Q.NEWF].apply(lambda h: h.isna().mean()).round(2).T.to_string(),
            '\nMissing rate by mode:', x.groupby('mode')[Q.NEWF].apply(lambda h: h.isna().mean()).round(2).T.to_string(),
            '\nMissing rate by class (T / F) - a large gap means missingness itself separates the classes:', x.groupby('lab')[Q.NEWF].apply(lambda h: h.isna().mean()).round(2).T.to_string(),
            '\nMissing rate, tumour-free rows:', tf[Q.NEWF].isna().mean().round(2).to_string()]
    for c in ('nu_c_I', 'nu_r_I'):
        v = pd.to_numeric(a[c], errors='coerce').dropna()
        out.append(f'{c}: n {len(v)}, at lower bound (<= 2.05) {(v <= 2.05).mean():.2f}, at upper bound (>= 99) {(v >= 99).mean():.2f}')
    q = x[Q.NEWF].apply(pd.to_numeric, errors='coerce')
    out += ['\nQuantiles (in-scope tumour-scan rows):', q.describe(percentiles=[.01, .25, .5, .75, .99]).T.round(3).to_string()]
    const = [c for c in Q.NEWF if q[c].nunique(dropna=True) <= 1]
    out.append(f'constant columns: {const}')
    rn = pd.to_numeric(x.ring_n, errors='coerce'); out.append(f'ring_n: {rn.describe().round(0).to_dict()}')
    txt = '\n'.join(out); print(txt); open(os.path.join(OD, 'sanity.txt'), 'w').write(txt)


if __name__ == '__main__':
    main()
