"""Stage 2, graph v20: fit and check q(g | x, b_o), the credibility of an accepted group's outline (pancia_kb/stage2/cred.py).

  python s2c_cred_fit.py --table            build credibility/group_table.csv (one row per accepted group of the training scans; scoring scans left out)
  python s2c_cred_fit.py --target g_in      held-out checks for one variable (also g_out): organ type seen (5 folds by scan) and not seen (leave one
                                            site out, nested: precision and tau are estimated without the held-out site); writes cred_eval_<target>.csv
  python s2c_cred_fit.py --final            fit on all training groups; writes credibility/cred_model.joblib and knowledge_base/stage2/stage2_cred_fit.json
Three predictive distributions are compared on unseen organ types: (A) Beta within the organ mixed over the organ-level offset b_o ~ N(0, tau^2)
(the model of graph v20); (B) the same Beta without the offset; (C) one wider Beta fitted on leave-one-site-out predictions (the prototype)."""
import os, sys, json, time, argparse
import numpy as np, pandas as pd
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from pancia_kb.stage2 import cred as CR, paths

O = paths.out_dir('credibility'); TABLE = os.path.join(O, 'group_table.csv')


def auc(s, t):
    s = np.asarray(s, float); t = np.asarray(t, bool); rk = pd.Series(s).rank().values; n1 = t.sum(); n0 = (~t).sum()
    return float((rk[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def oof_scan(T, tg, w, rows, k=5):
    """out-of-fold means inside `rows`, folds by scan (all outline versions of a scan in one fold)"""
    from sklearn.model_selection import GroupKFold
    idx = np.flatnonzero(rows); mu = np.full(len(T), np.nan); g = (T.ds + '/' + T.case).values[idx]
    for tr, te in GroupKFold(k).split(idx, groups=g):
        a = np.zeros(len(T), bool); a[idx[tr]] = True; mu[idx[te]] = CR.predict_mean(CR.fit_mean(T, tg, w, a), T.iloc[idx[te]])
    return mu


def oof_site(T, tg, w, rows):
    """leave-one-site-out means inside `rows`"""
    mu = np.full(len(T), np.nan); site = T.site.values
    for s in sorted(set(site[rows])):
        te = rows & (site == s); mu[te] = CR.predict_mean(CR.fit_mean(T, tg, w, rows & (site != s)), T[te])
    return mu


def recentre(y, mu, w, site, rows, scale='logit'):
    off = CR.site_offsets(y[rows], mu[rows], w[rows], site[rows], scale); return CR.apply_offset(np.where(np.isfinite(mu), mu, 0.5), np.array([off.get(s, (0.0,))[0] for s in site]), scale), off


def describe(nm, y, mu, w, site):
    f = y < 0.6; ws = [spearmanr(mu[site == s], y[site == s])[0] for s in sorted(set(site))]; off = CR.site_offsets(y, mu, w, site, 'g')
    return (f"  {nm:26s} Spearman {spearmanr(mu, y)[0]:+.3f} | within site {np.mean(ws):+.3f} | AUC for g < 0.6 {auc(-mu, f):.3f} | mean abs error {np.sum(w * np.abs(mu - y)) / w.sum():.3f}"
            f" | site-level error (g scale): mean abs {np.mean([abs(v[0]) for v in off.values()]):.3f}, worst {max(off, key=lambda s: abs(off[s][0]))[:8]} {max(off.values(), key=lambda v: abs(v[0]))[0]:+.2f}")


def check(nm, y, mu, phi, tau, w, site, scale='logit'):
    q = np.array([CR.quantile([0.1, 0.9], m, p, t, scale)[0] for m, p, t in zip(mu, phi, tau)]); cov = (y >= q[:, 0]) & (y <= q[:, 1]); ll = np.array([CR.logpdf(a, m, p, t, scale) for a, m, p, t in zip(y, mu, phi, tau)])
    by = {s: float(np.sum(w[site == s] * cov[site == s]) / w[site == s].sum()) for s in sorted(set(site))}
    return (f"  {nm:38s} coverage of the 80 % interval {np.sum(w * cov) / w.sum():.3f} | width {np.sum(w * (q[:, 1] - q[:, 0])) / w.sum():.3f} | mean log density {np.sum(w * ll) / w.sum():+.3f}"
            f" | sites below 0.70: {' '.join(f'{s[:8]} {v:.2f}' for s, v in by.items() if v < 0.70) or 'none'}"), cov


def cache(name, n, fn):
    """a long check is resumable: results of one held-out site are kept in credibility/cred_cache (deleted by hand when the table changes)"""
    f = os.path.join(O, 'cred_cache', name + '.json'); os.makedirs(os.path.dirname(f), exist_ok=True)
    if os.path.exists(f):
        r = json.load(open(f))
        if r['n'] == n: return r
    r = fn(); r['n'] = n; json.dump(r, open(f, 'w')); return r


def nested(T, tg, w, site, s):
    """leave-one-site-out predictions inside the other sites (for tau and the precision without site s) and the prediction for site s"""
    tr = site != s; te = ~tr
    return cache(f'{tg}__{s}__v2', len(T), lambda: dict(mu_lo=np.where(tr, oof_site(T, tg, w, tr), -1.0).tolist(), mu=CR.predict_mean(CR.fit_mean(T, tg, w, tr), T[te]).tolist()))


def evaluate(T, tg, log):
    T = T[T[tg].notna()].reset_index(drop=True); w = CR.weights(T); y = np.clip(T[tg].values, 0.01, 0.99); site = T.site.values; allr = np.ones(len(T), bool); n = len(T); t0 = time.time()
    log(f'== {tg}: {n} accepted groups, {(T.ds + T.case).nunique()} scans, {T.site.nunique()} sites (sites equal; scans equal within a site; groups equal within a scan)')
    mu_s = np.array(cache(f'{tg}__seen', n, lambda: dict(mu=oof_scan(T, tg, w, allr).tolist()))['mu']); phi_s = CR.fit_phi(y, mu_s, w)
    log('organ type seen in training (5 folds by scan):'); log(describe('means', y, mu_s, w, site)); log(check(f'Beta, phi {phi_s:.2f}, no offset (route ID)', y, mu_s, np.full(n, phi_s), np.zeros(n), w, site)[0])
    mu_u = np.full(n, np.nan); phi_wide = np.zeros(n); ST = {sc: dict(tau=np.zeros(n), phi=np.zeros(n)) for sc in ('logit', 'g')}
    for s in sorted(set(site)):
        tr = site != s; te = ~tr
        r = nested(T, tg, w, site, s)
        mu_lo = np.array(r['mu_lo']); mu_u[te] = r['mu']; phi_wide[te] = CR.fit_phi(y[tr], mu_lo[tr], w[tr])
        for sc in ST:
            mu_rc, off = recentre(y, mu_lo, w, site, tr, sc); ST[sc]['tau'][te] = CR.fit_tau(off); ST[sc]['phi'][te] = CR.fit_phi(y[tr], mu_rc[tr], w[tr])
    log(f'organ type not seen (leave one site out; tau and precisions estimated without the held-out site): wide phi {phi_wide.mean():.2f}; ' + '; '.join(f"offset on the {sc} scale: tau {v['tau'].mean():.3f} (range {v['tau'].min():.3f}-{v['tau'].max():.3f}), phi within organ {v['phi'].mean():.2f}" for sc, v in ST.items()))
    log(describe('means', y, mu_u, w, site)); mu_r, _ = recentre(y, mu_u, w, site, allr); log(describe('means, site level corrected', y, mu_r, w, site))
    for nm, p, t, sc in (('(A) Beta x offset, logit scale', ST['logit']['phi'], ST['logit']['tau'], 'logit'), ('(A\') Beta x offset, g scale', ST['g']['phi'], ST['g']['tau'], 'g'), ('(B) Beta within organ, no offset', ST['logit']['phi'], np.zeros(n), 'logit'), ('(C) one wider Beta (prototype)', phi_wide, np.zeros(n), 'logit')): log(check(nm, y, mu_u, p, t, w, site, sc)[0])
    phi_c = ST['logit']['phi']; tau = ST['logit']['tau']
    E = T[['ds', 'case', 'setting', 'group', 'site', tg]].copy(); E['mu_seen'] = mu_s; E['phi_seen'] = phi_s; E['mu_unseen'] = mu_u; E['phi_unseen'] = phi_c; E['tau_unseen'] = tau; E['phi_wide'] = phi_wide
    E.to_csv(os.path.join(O, f'cred_eval_{tg}.csv'), index=False); log(f'   written cred_eval_{tg}.csv   ({time.time() - t0:.0f} s)')


def final(T, log, out_path=None):
    import joblib
    out = dict(date=time.strftime('%Y-%m-%d'), features=CR.FEAT, unit='accepted group', offset_scale='logit', n_groups=len(T), n_scans=int((T.ds + T.case).nunique()), sites=sorted(T.site.unique()), targets={}); M = {}; LO = {}
    for tg in CR.TARGETS:
        D = T[T[tg].notna()].reset_index(drop=True); w = CR.weights(D); y = np.clip(D[tg].values, 0.01, 0.99); site = D.site.values; allr = np.ones(len(D), bool)
        phi_id = CR.fit_phi(y, oof_scan(D, tg, w, allr), w); mu_lo = oof_site(D, tg, w, allr); mu_rc, off = recentre(y, mu_lo, w, site, allr)
        out['targets'][tg] = dict(phi_id=phi_id, phi_ood=CR.fit_phi(y, mu_rc, w), tau=CR.fit_tau(off), site_offsets={s: round(v[0], 4) for s, v in off.items()}, n=len(D)); M[tg] = CR.fit_mean(D, tg, w)
        LO[tg] = {}
        for s in sorted(set(site)):
            tr = site != s; ml = np.array(nested(D, tg, w, site, s)['mu_lo']); mrc, off_s = recentre(y, ml, w, site, tr)
            LO[tg][s] = dict(model=CR.fit_mean(D, tg, w, tr), phi=CR.fit_phi(y[tr], mrc[tr], w[tr]), tau=CR.fit_tau(off_s))
        out['targets'][tg]['held_out_site'] = {s: dict(phi=round(v['phi'], 3), tau=round(v['tau'], 3)) for s, v in LO[tg].items()}
        log(f"{tg}: route ID phi {phi_id:.2f}; route OOD phi {out['targets'][tg]['phi_ood']:.2f}, tau {out['targets'][tg]['tau']:.3f}; site offsets (leave one site out) {out['targets'][tg]['site_offsets']}")
    from sklearn.model_selection import GroupKFold
    scan = (T.ds + '/' + T.case).values; fold_of = {}; FO = {tg: [] for tg in CR.TARGETS}; w = CR.weights(T)          # 5 folds by scan: a training scan is predicted on route ID by the model that did not see it
    for k, (tr, te) in enumerate(GroupKFold(5).split(T, groups=scan)):
        fold_of.update({sc: k for sc in set(scan[te])}); a = np.zeros(len(T), bool); a[tr] = True
        for tg in CR.TARGETS: FO[tg].append(CR.fit_mean(T, tg, w, a))
    joblib.dump(dict(models=M, loso=LO, folds=FO, fold_of=fold_of, fit=out), out_path or os.path.join(O, 'cred_model.joblib'))
    if out_path: log('written ' + out_path + ' (a copy for another machine; the fitted values in the repository are left as they are)'); return
    json.dump(out, open(paths.fit_path('stage2_cred_fit.json'), 'w'), indent=1); log('written credibility/cred_model.joblib and ' + paths.fit_path('stage2_cred_fit.json'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--table', action='store_true'); ap.add_argument('--target', default=None); ap.add_argument('--final', action='store_true'); ap.add_argument('--out', default=None, help='with --final: write the model to this path only'); a = ap.parse_args()
    if a.table:
        ev = json.load(open(os.path.join(paths.out_dir('bfield'), 'v8fit_ID.manifest.json')))['picks']['eval']; T = CR.build_table(exclude=ev); T.to_csv(TABLE, index=False)
        print(f'group_table.csv: {len(T)} accepted groups, {(T.ds + T.case).nunique()} scans, by site {T.site.value_counts().to_dict()}'); return
    T = pd.read_csv(TABLE, dtype={'case': str, 'group': str}); tag = a.target or ('final_copy' if a.out else 'final'); fh = open(os.path.join(O, f'cred_fit_{tag}.report.txt'), 'w')
    def log(s): print(s, flush=True); fh.write(s + '\n'); fh.flush()
    if a.final: final(T, log, a.out)
    else: evaluate(T, a.target, log)


if __name__ == '__main__':
    main()
