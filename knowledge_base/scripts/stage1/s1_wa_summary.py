"""Verdict of the 30 Nov final feature round against the pre-stated rule (claude/stage1_final_feature_round_plan_2026-11-30.md,
section 4). DESIGN SET ONLY. Reads the outputs of s1_clf_validate.py and s1_clf_decide_lesion.py run with S1_GRAPH=design_wa.csv.
Sets: S0 = noproto_nohost_noloc (reference), SW = noloc_w, SA = noloc_a, SWA = noloc_wa.
  C1: scan-bootstrap (300) within-site AUC gain vs S0 (LOSO): 95% CI lower bound > 0 in >= 2 of 3 modes, point >= 0 in all 3;
      LOSO + LOMO within-site AUC not below S0's by more than 0.01 in any mode.
  C2: detection miss among decidable lesions <= S0's + 1 point in every mode; screening miss < S0's in >= 2 of 3 modes; tumour-free
      scans with an accepted group in screening mode <= S0's + 2 in every mode.
  C3: site probe (macro AUC, 5-fold by scan) <= S0's + 0.03.
Choice: the adoptable set with the most evidence blocks (SWA > SA, SW > S0); none -> S0.
Descriptive (no criterion): per-site within-site AUC, gain for candidates >= 1.35 ml vs smaller, site probe of the appearance block alone.
Output: ledger/decision_s1/wa_round/summary.txt. Usage: S1_GRAPH=design_wa.csv python s1_wa_summary.py"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_clf_validate as V   # noqa: E402
OD = os.path.join(Q.L, 'decision_s1', 'wa_round'); TAG = '__' + Q.GRAPH[:-4]
S0 = 'noproto_nohost_noloc'; SETS = {'SW': 'noloc_w', 'SA': 'noloc_a', 'SWA': 'noloc_wa'}


_D = None


def oof(name, lomo=False):
    """1 Dec 2026: aligned to Q.build() rows by (ds, case, mode, cid), not by row position, because build() now drops scans that left
    the tumour-free reference (the oof files were written before)."""
    global _D
    f = os.path.join(Q.L, 'decision_s1', 'clf_validate' + TAG, f'oof_{name}{"_lomo" if lomo else ""}.csv')
    if not os.path.exists(f): return None
    if _D is None: _D = Q.build()[0]
    o = pd.read_csv(f, low_memory=False); o['case'] = o.case.astype(str); k = ['ds', 'case', 'mode', 'cid']
    m = _D[k].merge(o[k + ['cal']], on=k, how='left', validate='one_to_one')
    assert m.cal.notna().all(), 'oof rows missing for some candidates'
    return pd.Series(m.cal.to_numpy(), index=_D.index)


def within(d, sc, sub=None):
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])].copy(); x['y'] = (x.lab == 'T').astype(int); x['s'] = sc[x.index]
    if sub is not None: x = x[sub[x.index]]
    return {m: float(np.nanmean([Q.auc(h.y, h.s) for _, h in g.groupby('site')])) for m, g in x.groupby('mode')}


def decision(name):
    D = os.path.join(Q.L, 'decision_s1', 'clf_decide_lesion_' + name + TAG)
    if not os.path.exists(os.path.join(D, 'lesions.csv')): return None
    l = pd.read_csv(os.path.join(D, 'lesions.csv'), low_memory=False); g = pd.read_csv(os.path.join(D, 'groups.csv'), low_memory=False)
    for c in ('decidable', 'det_acc', 'scr_acc'): l[c] = l[c].astype(str) == 'True'
    out = {}
    for mode, h in l.groupby('mode'):
        dec = h[h.decidable]; tf = g[(g['mode'] == mode) & (g.truth == 'F_tf') & (g.dec_scr == 'accepted')]
        out[mode] = dict(det_miss=100 * (~dec.det_acc).mean(), scr_miss=100 * (~dec.scr_acc).mean(), tf_scr=tf[['ds', 'case']].drop_duplicates().shape[0])
    return out


def main():
    os.makedirs(OD, exist_ok=True); d, X = Q.build(); S = V.sets(list(X.columns)); out = [f'4g output {Q.GRAPH}; reference S0 = {S0}']
    s0, s0l = oof(S0), oof(S0, True); w0, w0l = within(d, s0), within(d, s0l) if s0l is not None else {}
    dec0 = decision(S0); p0 = V.site_probe(d, X, S[S0])
    out.append(f'S0: within-site AUC {({m: round(v, 3) for m, v in w0.items()})}; LOMO {({m: round(v, 3) for m, v in w0l.items()})}; site probe {p0}; decision ' + str({m: {k: round(float(v), 1) for k, v in dec0[m].items()} for m in dec0} if dec0 else None))
    big = d.lml >= np.log10(1.35); verdict = {}
    for key, name in SETS.items():
        sc, scl = oof(name), oof(name, True)
        if sc is None: out.append(f'\n{key} ({name}): no validation output'); continue
        b = V.boot(d, sc, s0); wl = within(d, scl) if scl is not None else {}; dec = decision(name); pr = V.site_probe(d, X, S[name])
        c1 = sum(v[1] > 0 for v in b.values()) >= 2 and all(v[0] >= 0 for v in b.values()) and bool(wl) and all(wl[m] >= w0l[m] - 0.01 for m in wl)
        c2 = dec is not None and all(dec[m]['det_miss'] <= dec0[m]['det_miss'] + 1 for m in dec) and \
            sum(dec[m]['scr_miss'] < dec0[m]['scr_miss'] for m in dec) >= 2 and all(dec[m]['tf_scr'] <= dec0[m]['tf_scr'] + 2 for m in dec)
        c3 = pr <= p0 + 0.03; verdict[key] = c1 and c2 and c3
        out += [f'\n== {key} ({name}, {len(S[name])} features) ==',
                f'C1 bootstrap gain vs S0 (median, 95% CI): {b}; LOMO within-site AUC {({m: round(v, 3) for m, v in wl.items()})} -> {"PASS" if c1 else "FAIL"}',
                f'C2 decision: ' + (str({m: {k: round(float(v), 1) for k, v in dec[m].items()} for m in dec}) if dec else 'missing') + f' -> {"PASS" if c2 else "FAIL"}',
                f'C3 site probe {pr} (limit {round(p0 + 0.03, 3)}) -> {"PASS" if c3 else "FAIL"}',
                f'descriptive: within-site AUC candidates >= 1.35 ml {({m: round(v - within(d, s0, big)[m], 3) for m, v in within(d, sc, big).items()})} (gain vs S0); '
                f'< 1.35 ml {({m: round(v - within(d, s0, ~big)[m], 3) for m, v in within(d, sc, ~big).items()})}']
        x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])].copy(); x['y'] = (x.lab == 'T').astype(int); x['a'] = sc[x.index]; x['b'] = s0[x.index]
        ps = x.groupby(['mode', 'site']).apply(lambda h: pd.Series(dict(S0=Q.auc(h.y, h.b), set=Q.auc(h.y, h.a)))).round(3)
        out.append('per-site within-site AUC:\n' + ps.unstack('mode').to_string())
    if 'a_only' in S and S['a_only']: out.append(f'\nsite probe of the appearance block alone: {V.site_probe(d, X, S["a_only"])}')
    order = ['SWA', 'SA', 'SW']; chosen = next((k for k in order if verdict.get(k)), None)
    out.append(f'\nVERDICT: adoptable {[k for k in order if verdict.get(k)]}; frozen set = {SETS[chosen] if chosen else S0}')
    txt = '\n'.join(out); print(txt); open(os.path.join(OD, 'summary.txt'), 'w').write(txt)


if __name__ == '__main__':
    main()
