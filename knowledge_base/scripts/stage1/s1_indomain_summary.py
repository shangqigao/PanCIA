"""In-domain (seen cancer type) version of stage 1: verdict for SA = noloc_a (S0 + 12 appearance features) against S0 =
noproto_nohost_noloc, under 5-fold cross-validation by scan (every site seen in training), pre-registered in
claude/stage1_indomain_version_plan_2026-12-01.md. DESIGN SET ONLY. Reads s1_clf_decide_lesion.py --cv scan outputs (design_wa):
cands.csv (held-out candidate probabilities), lesions.csv, groups.csv of both sets.
  D1: scan-bootstrap (300) within-site AUC gain SA - S0: 95% CI lower bound > 0 in >= 2 of 3 modes, point estimate >= 0 in all 3.
  D2: detection miss among decidable lesions <= S0's + 1 point in every mode; screening miss < S0's in >= 2 of 3 modes; tumour-free
      scans with an accepted group in screening mode <= S0's + 2 in every mode.
Pass -> SA is the in-domain version; fail -> the in-domain version is S0 too. Descriptive: per-site AUC and lesion misses, SWA.
Output: ledger/decision_s1/wa_round/indomain_summary.txt. Usage: S1_GRAPH=design_wa.csv python s1_indomain_summary.py"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_wa_summary as W   # noqa: E402
TAG = '_cvscan__' + Q.GRAPH[:-4]; S0 = 'noproto_nohost_noloc'; SA = 'noloc_a'; K = ['ds', 'case', 'mode', 'cid']


def scores(d, name):
    f = os.path.join(Q.L, 'decision_s1', f'clf_decide_lesion_{name}{TAG}', 'cands.csv')
    if not os.path.exists(f): return None
    c = pd.read_csv(f, low_memory=False); c['case'] = c.case.astype(str)
    m = d[K].merge(c[K + ['p']], on=K, how='left')
    return pd.Series(m.p.to_numpy(), index=d.index)


def decision(name):
    W.TAG = TAG; return W.decision(name)


def boot(d, a, b, n=300, seed=0):
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])].copy(); x['y'] = (x.lab == 'T').astype(int); x['a'] = a[x.index]; x['b'] = b[x.index]
    rng = np.random.default_rng(seed); res = {}
    for mode, g in x.groupby('mode'):
        scans = g[['ds', 'case']].drop_duplicates().to_numpy(); idx = {tuple(k): v.index.to_numpy() for k, v in g.groupby(['ds', 'case'])}
        diffs = []
        for _ in range(n):
            h = g.loc[np.concatenate([idx[tuple(k)] for k in scans[rng.integers(len(scans), size=len(scans))]])]
            diffs.append(np.nanmean([Q.auc(q.y, q.a) - Q.auc(q.y, q.b) for _, q in h.groupby('site')]))
        res[mode] = (round(float(np.median(diffs)), 3), round(float(np.quantile(diffs, .025)), 3), round(float(np.quantile(diffs, .975)), 3))
    return res


def main():
    d, X = Q.build(); out = [f'4g output {Q.GRAPH}; 5-fold by scan (seen cancer types); reference S0 = {S0}']
    s0, sa = scores(d, S0), scores(d, SA)
    if s0 is None or sa is None: print('missing cands.csv (run s1_clf_decide_lesion.py --cv scan for both sets)'); return
    w0, wa = W.within(d, s0), W.within(d, sa); dec0, deca = decision(S0), decision(SA)
    b = boot(d, sa, s0)
    d1 = sum(v[1] > 0 for v in b.values()) >= 2 and all(v[0] >= 0 for v in b.values())
    d2 = all(deca[m]['det_miss'] <= dec0[m]['det_miss'] + 1 for m in deca) and sum(deca[m]['scr_miss'] < dec0[m]['scr_miss'] for m in deca) >= 2 \
        and all(deca[m]['tf_scr'] <= dec0[m]['tf_scr'] + 2 for m in deca)
    fmt = lambda D: {m: {k: round(float(v), 1) for k, v in D[m].items()} for m in D}
    out += [f'within-site AUC S0 {({m: round(v, 3) for m, v in w0.items()})}; SA {({m: round(v, 3) for m, v in wa.items()})}',
            f'D1 bootstrap gain SA - S0 (median, 95% CI): {b} -> {"PASS" if d1 else "FAIL"}',
            f'D2 decision S0 {fmt(dec0)}', f'   decision SA {fmt(deca)} -> {"PASS" if d2 else "FAIL"}']
    swa = scores(d, 'noloc_wa')
    if swa is not None: out.append(f'descriptive SWA: within-site AUC {({m: round(v, 3) for m, v in W.within(d, swa).items()})}; decision {fmt(decision("noloc_wa"))}')
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])].copy(); x['y'] = (x.lab == 'T').astype(int); x['a'] = sa[x.index]; x['b'] = s0[x.index]
    ps = x.groupby(['mode', 'site']).apply(lambda h: pd.Series(dict(S0=Q.auc(h.y, h.b), SA=Q.auc(h.y, h.a)))).round(3)
    out.append('per-site within-site AUC:\n' + ps.unstack('mode').to_string())
    out.append(f'\nVERDICT: in-domain version = {"SA (noloc_a)" if (d1 and d2) else "S0 (noproto_nohost_noloc)"}')
    txt = '\n'.join(out); print(txt); open(os.path.join(Q.L, 'decision_s1', 'wa_round', 'indomain_summary.txt'), 'w').write(txt)


if __name__ == '__main__':
    main()
