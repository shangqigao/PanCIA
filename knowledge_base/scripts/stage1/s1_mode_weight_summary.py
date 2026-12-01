"""Imbalance diagnostic (1 Dec 2026, user): does giving the agent settings equal training weight change VT's false-group acceptance?
DESIGN SET ONLY; diagnostic, nothing is adopted (claude/mode_weight_diagnostic_plan_2026-12-01.md).
Compares, for S0 (noproto_nohost_noloc) and SA (noloc_a) under nested leave-one-site-out and nested 5-fold by scan, the adopted
weighting (sites equal within class; outputs clf_decide_lesion_<set>[_cvscan]__design_wa, tumour-free reference corrected 1 Dec)
with mode-equal weighting (S1_WEIGHTS=mode; outputs ...__design_wa__wmode). Thresholds are estimated exactly as before (pooled over
the settings, sites equal); only the training weights change.
Per setting: within-site AUC (candidates; in scope, T / F, tumour scans), median group score of false and true groups, false groups
accepted (detection, screening), tumour-free scans with an accepted group (of 135), decidable-lesion miss (detection, screening),
worst site; median fold thresholds; VT false-group acceptance (screening) per site.
Output: ledger/decision_s1/wa_round/mode_weight_summary.txt. Usage: S1_GRAPH=design_wa.csv python s1_mode_weight_summary.py"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q   # noqa: E402
LD = os.path.join(Q.L, 'decision_s1'); K = ['ds', 'case', 'mode', 'cid']
SETS = [('S0', 'noproto_nohost_noloc'), ('SA', 'noloc_a')]; SCH = [('LOSO', ''), ('5-fold', '_cvscan')]


def load(name, cv, w):
    D = os.path.join(LD, f'clf_decide_lesion_{name}{cv}__design_wa' + ('__wmode' if w else ''))
    if not os.path.exists(os.path.join(D, 'groups.csv')): return None
    g = pd.read_csv(os.path.join(D, 'groups.csv'), low_memory=False); l = pd.read_csv(os.path.join(D, 'lesions.csv'), low_memory=False)
    c = pd.read_csv(os.path.join(D, 'cands.csv'), low_memory=False)
    for x in (g, l, c): x['case'] = x.case.astype(str)
    for col in ('decidable', 'det_acc', 'scr_acc'): l[col] = l[col].astype(str) == 'True'
    return g, l, c


def metrics(d, g, l, c):
    neg = Q.tf_negative()
    g = g[(g.truth != 'F_tf') | pd.Series([(a, b) in neg for a, b in zip(g.ds, g.case)], index=g.index)]   # corrected reference
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])][K + ['site', 'lab']].merge(c[K + ['p']], on=K, how='left')
    out = {}
    for m in ['BP', 'BP+VT', 'VT']:
        xm = x[x['mode'] == m]; gm = g[g['mode'] == m]; lm = l[(l['mode'] == m) & l.decidable]
        F = gm[gm.truth == 'F']; T = gm[gm.truth == 'T']; TF = gm[gm.truth == 'F_tf']
        out[m] = dict(auc_within=round(float(np.nanmean([Q.auc(h.lab == 'T', h.p) for _, h in xm.groupby('site')])), 3),
                      S_F_med=round(float(F.S[np.isfinite(F.S)].median()), 3), S_T_med=round(float(T.S[np.isfinite(T.S)].median()), 3),
                      F_acc_det=round(100 * (F.dec_det == 'accepted').mean(), 1), F_acc_scr=round(100 * (F.dec_scr == 'accepted').mean(), 1),
                      TF_det=int(TF[TF.dec_det == 'accepted'][['ds', 'case']].drop_duplicates().shape[0]),
                      TF_scr=int(TF[TF.dec_scr == 'accepted'][['ds', 'case']].drop_duplicates().shape[0]),
                      miss_det=round(100 * (~lm.det_acc).mean(), 1), miss_scr=round(100 * (~lm.scr_acc).mean(), 1),
                      worst_det=round(float(lm.groupby('site').det_acc.apply(lambda q: 100 * (~q).mean()).max()), 1))
    thr = g[['t_det', 't_scr']].drop_duplicates()
    vt = g[(g['mode'] == 'VT') & (g.truth == 'F')].groupby('site').apply(lambda h: f"{100 * (h.dec_scr == 'accepted').mean():.0f}% ({len(h)})")
    return pd.DataFrame(out).T, (round(float(thr.t_det.median()), 3), round(float(thr.t_scr.median()), 3)), vt


def main():
    d, _ = Q.build(); lines = ['Imbalance diagnostic: adopted weights (sites equal) vs mode-equal weights. Tumour-free reference: 135 scans.', '']
    for sv, name in SETS:
        for sc, cv in SCH:
            a, b = load(name, cv, False), load(name, cv, True)
            if a is None or b is None: lines.append(f'== {sv} {sc}: missing outputs'); continue
            ma, ta, va = metrics(d, *a); mb, tb, vb = metrics(d, *b)
            lines += [f'== {sv}, {sc} ==', f'median fold thresholds (t_det, t_scr): adopted {ta}; mode-equal {tb}',
                      'adopted weights:', ma.to_string(), 'mode-equal weights:', mb.to_string(),
                      'change (mode-equal - adopted):', (mb - ma).round(3).to_string(),
                      'VT false groups accepted in screening mode by held-out site (n false groups): adopted ' + va.to_dict().__str__(),
                      '                                                                  mode-equal ' + vb.to_dict().__str__(), '']
    os.makedirs(os.path.join(LD, 'wa_round'), exist_ok=True)
    open(os.path.join(LD, 'wa_round', 'mode_weight_summary.txt'), 'w').write('\n'.join(lines)); print('\n'.join(lines))


if __name__ == '__main__':
    main()
