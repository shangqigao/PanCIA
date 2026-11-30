"""Stage-1 decision with the 'noproto' classifier, fragment groups as the decision unit (29 Nov 2026; user decisions: classifier
'noproto' = protocol shortcuts removed, physical size kept; two user-selectable accept thresholds; error tolerance 5% like a
significance level). DESIGN SET ONLY; jobs_v3.csv never read. Exploratory validation of the rule before the gate.

Evidence: HistGradientBoosting probability of each candidate (features: s1_clf_validate 'noproto'; site- and class-equal weights).
Group score S = max over non-explained members; S_elig = max over ELIGIBLE members (measurable per RECIST, inside a usable organ or
the g3 node core, not explained; S0 / O0 as decided).
Group truth (design tumour scans): true group = any member true (strict truth); false group = no true / partial member and at least
one member in scope. Tumour-free scans: every group false; reported only, never used to choose anything.
Thresholds (alpha = 0.05, sites count equally: site-weighted quantiles of group scores):
  t_det  = alpha quantile of true-group scores  -> at most 5% of true groups below it (detection, cancer cohorts);
  t_scr  = (1 - alpha) quantile of false-group scores -> at most 5% of false groups above it (screening).
Decision (the user chooses the mode):
  rejected : all members explained, or S < t_det (both modes);
  detection mode: accepted if S_elig >= t_det; screening mode: accepted if S_elig >= max(t_scr, t_det);
  uncertain: otherwise (reason: 'between' | 'small' | 'region').
Nested validation: outer leave-one-site-out; in each outer fold an inner leave-one-site-out over the training sites gives honest
group scores, from which t_det / t_scr are taken (nothing from the held-out site); the outer model scores the held-out site.
Optional --lomo: also leave the tested agent mode out of training (outer and inner). Reported per mode and per held-out site:
realised false-negative rate of true groups (target <= 5%), realised false-positive rate of false groups in screening (target <= 5%),
accepted / uncertain / rejected for true and false groups, tumour scans with an accepted true group, scans losing all true groups,
tumour-free groups accepted per scan and scans with any, threshold spread across folds.
Final fit on all design sites: model + thresholds saved for freezing (decision_s1/clf_decide/final/).
Output: ledger/decision_s1/clf_decide[_lomo]/{report.txt, groups.csv, candidates.csv}. Usage: python s1_clf_decide.py [--lomo] [--final]"""
import os, sys, json, pickle, argparse, warnings, time
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q          # noqa: E402
import s1_clf_validate as V       # noqa: E402

GK = ['ds', 'case', 'mode', 'group']; ALPHA = 0.05


def wq(v, w, q):
    o = np.argsort(v); v, w = np.asarray(v)[o], np.asarray(w)[o]; c = np.cumsum(w) / w.sum()
    return float(v[min(np.searchsorted(c, q), len(v) - 1)])


def group_table(d, score):
    x = d.assign(s=score, nexp=~d.expl, elig=d.member == 'unexplained')
    x['s_ne'] = x.s.where(x.nexp, -np.inf); x['s_el'] = x.s.where(x.elig, -np.inf)
    g = x.groupby(GK).agg(site=('site', 'first'), tumour_free=('tumour_free', 'first'), S=('s_ne', 'max'), S_elig=('s_el', 'max'),
                          all_expl=('expl', 'all'), anyT=('lab', lambda s: bool((s == 'T').any())), anyP=('lab', lambda s: bool((s == 'P').any())),
                          any_scope=('in_scope', 'any'), small_only=('member', lambda s: bool(((s == 'U-size') | (s == 'explained')).all())),
                          n=('cid', 'size')).reset_index()
    g['truth'] = np.where(g.tumour_free, 'F_tf', np.where(g.anyT, 'T', np.where(~g.anyP & g.any_scope, 'F', 'excl')))
    return g


def thresholds(g):
    def site_w(h):
        return 1.0 / h.groupby('site').site.transform('size')
    T = g[(g.truth == 'T') & ~g.all_expl]; F = g[(g.truth == 'F') & ~g.all_expl]
    return wq(T.S, site_w(T), ALPHA), wq(F.S, site_w(F), 1 - ALPHA)


def decide(g, t_det, t_scr):
    rej = g.all_expl | (g.S < t_det)
    acc_det = ~rej & (g.S_elig >= t_det); acc_scr = ~rej & (g.S_elig >= max(t_scr, t_det))
    reason = np.where(g.small_only, 'small', 'region')
    g = g.assign(rej=rej, dec_det=np.where(rej, 'rejected', np.where(acc_det, 'accepted', 'uncertain')),
                 dec_scr=np.where(rej, 'rejected', np.where(acc_scr, 'accepted', 'uncertain')))
    g['reason_scr'] = np.where(g.dec_scr == 'uncertain', np.where(g.S_elig >= t_det, 'between', reason), '')
    return g


def fitpred(d, X, cols, tr, te):
    y = (d.lab == 'T').astype(int)
    return Q.model().fit(X.loc[tr, cols], y[tr], sample_weight=Q.weights(d[tr])).predict_proba(X.loc[te, cols])[:, 1]


def nested(d, X, cols, lomo):
    tr_all = (~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])
    out_g, thr = [], {}
    for s in sorted(d[tr_all].site.unique()):
        for mo in (('BP', 'VT', 'BP+VT') if lomo else (None,)):
            keep = (d['mode'] != mo) if mo else pd.Series(True, index=d.index)
            tr = tr_all & (d.site != s) & keep
            inner = pd.Series(np.nan, index=d.index)
            for s2 in sorted(d[tr].site.unique()):
                a = tr & (d.site != s2); b = (d.site == s2) & (~d.tumour_free) & keep
                inner[b] = fitpred(d, X, cols, a, b)
            gi = group_table(d[inner.notna()], inner[inner.notna()])
            t_det, t_scr = thresholds(gi); thr[(s, mo)] = (t_det, t_scr)
            te = (d.site == s) & ((d['mode'] == mo) if mo else True)
            sc = pd.Series(np.nan, index=d.index); sc[te] = fitpred(d, X, cols, tr, te)
            go = decide(group_table(d[te], sc[te]), t_det, t_scr); go['t_det'], go['t_scr'] = t_det, t_scr; out_g.append(go)
    return pd.concat(out_g, ignore_index=True), thr


def report(g, thr, ntf):
    out = []
    td = np.array([v[0] for v in thr.values()]); ts = np.array([v[1] for v in thr.values()])
    out.append(f'fold thresholds: t_det median {np.median(td):.3f} (range {td.min():.3f}-{td.max():.3f}); '
               f't_scr median {np.median(ts):.3f} (range {ts.min():.3f}-{ts.max():.3f})')
    rows = []
    for mode, h in g.groupby('mode'):
        T = h[h.truth == 'T']; F = h[h.truth == 'F']; tf = h[h.truth == 'F_tf']
        site_fn = T.groupby('site').rej.mean() * 100; site_fp = F.groupby('site').apply(lambda q: (q.dec_scr == 'accepted').mean() * 100)
        sc = T.groupby(['ds', 'case'])
        for m in ('det', 'scr'):
            dec = f'dec_{m}'
            rows.append(dict(mode=mode, setting='detection' if m == 'det' else 'screening',
                             T_acc=round((T[dec] == 'accepted').mean() * 100, 1), T_unc=round((T[dec] == 'uncertain').mean() * 100, 1),
                             T_rej=round(T.rej.mean() * 100, 1), worst_site_FN=round(site_fn.max(), 1),
                             F_acc=round((F[dec] == 'accepted').mean() * 100, 1), F_rej=round(F.rej.mean() * 100, 1),
                             worst_site_FP=round(site_fp.max(), 1) if m == 'scr' else np.nan,
                             prec_acc=round((T[dec] == 'accepted').sum() / max((T[dec] == 'accepted').sum() + (F[dec] == 'accepted').sum(), 1), 2),
                             scans_T_acc=round(sc[dec].apply(lambda q: (q == 'accepted').any()).mean() * 100, 1),
                             scans_lost_all_T=round(sc.rej.all().mean() * 100, 1),
                             tf_acc_per_scan=round((tf[dec] == 'accepted').sum() / ntf, 2),
                             tf_scans_any=int(tf[tf[dec] == 'accepted'][['ds', 'case']].drop_duplicates().shape[0])))
    out += ['\nGroups (true = has a true member; false = in scope, no true / partial member; tumour-free reported only):', pd.DataFrame(rows).to_string(index=False)]
    T = g[g.truth == 'T']
    out += ['\nRealised false-negative rate of true groups by held-out site (target <= 5%):',
            (T.groupby(['mode', 'site']).rej.mean() * 100).round(1).unstack(0).to_string()]
    F = g[g.truth == 'F']
    out += ['\nRealised false-positive rate (screening accepted) of false groups by held-out site (target <= 5%):',
            F.groupby(['mode', 'site']).apply(lambda q: (q.dec_scr == 'accepted').mean() * 100).round(1).unstack(0).to_string()]
    out += ['\nTumour scans with an accepted true group by site (detection / screening):',
            T.groupby(['mode', 'site', 'ds', 'case']).agg(a=('dec_det', lambda q: (q == 'accepted').any()), b=('dec_scr', lambda q: (q == 'accepted').any()))
             .groupby(['mode', 'site']).mean().mul(100).round(0).unstack(0).to_string()]
    out += ['\nUncertain true groups in screening, by reason:', T[T.dec_scr == 'uncertain'].groupby('mode').reason_scr.value_counts().unstack(fill_value=0).to_string()]
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--lomo', action='store_true'); ap.add_argument('--final', action='store_true'); a = ap.parse_args()
    d, X = Q.build(); d['expl'] = d.member == 'explained'; cols = V.sets(list(X.columns))['noproto']
    ntf = d[d.tumour_free][['ds', 'case']].drop_duplicates().shape[0]
    od = os.path.join(Q.L, 'decision_s1', 'clf_decide' + ('_lomo' if a.lomo else '')); os.makedirs(od, exist_ok=True)
    if a.final:
        tr_all = (~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F']); y = (d.lab == 'T').astype(int)
        inner = pd.Series(np.nan, index=d.index)
        for s2 in sorted(d[tr_all].site.unique()):
            b = (d.site == s2); inner[b] = fitpred(d, X, cols, tr_all & (d.site != s2), b)
        t_det, t_scr = thresholds(group_table(d[inner.notna()], inner[inner.notna()]))
        m = Q.model().fit(X.loc[tr_all, cols], y[tr_all], sample_weight=Q.weights(d[tr_all]))
        fd = os.path.join(Q.L, 'decision_s1', 'clf_decide', 'final'); os.makedirs(fd, exist_ok=True)
        pickle.dump(dict(model=m, cols=cols), open(os.path.join(fd, 'model.pkl'), 'wb'))
        json.dump(dict(t_det=t_det, t_scr=t_scr, alpha=ALPHA, features=cols, note='design set (v1 + v2 jobs), LOSO-honest thresholds'),
                  open(os.path.join(fd, 'thresholds.json'), 'w'), indent=1)
        print(f'final: t_det {t_det:.4f}, t_scr {t_scr:.4f}; saved in {fd}'); return
    t0 = time.time(); g, thr = nested(d, X, cols, a.lomo)
    txt = f'Stage-1 decision, noproto classifier, groups, nested LOSO{" + LOMO" if a.lomo else ""}; alpha {ALPHA}; {time.time() - t0:.0f}s\n' + report(g, thr, ntf)
    g.to_csv(os.path.join(od, 'groups.csv'), index=False); print(txt); open(os.path.join(od, 'report.txt'), 'w').write(txt)


if __name__ == '__main__':
    main()
