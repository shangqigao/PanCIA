"""S6 review point (descriptive; S7 is the gate): the interface-g spatial prior on held-out data.
  per site s   the fold fit without s (validation_g/folds/fit_<s>.json) scores the true-group samples of s, with q from ID_loso[s] and the
               keep rule of that fit (within r of a member or in the true-host territory). Weighted (scans equal, settings share a scan):
               log loss, Brier, reliability; tumour inside / beyond the outline xi and the mean prior there; the outline itself as a
               baseline (pi = 1 inside xi, 0 outside: Brier, and the share of tumour it misses). Reference: the v8.6 fold fit without s
               (validation_agents/folds_agent_beyond/fit_<s>.json) on the same rows with its extra inputs at their interface-g values
               (no KB region, u = 0, outline_beyond_xi = 0); reference only (it was fitted on other outlines).
  settings     fit_no_<setting> scores that setting's samples; compared with the full fit on the same rows (in-sample for the full fit)
Output: clinical/PanCIA_outputs/stage2/validation_g/fit_report.txt. Usage: python s2g_fit_report.py [--max-rows 3e5]"""
import os, sys, json, argparse, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
import s2g_fit as GF                                                       # noqa: E402
from pancia_kb.stage2 import paths, fit as FT, prior as PR, interface_g as IG   # noqa: E402

EPS = 1e-6


def sd_min(V, Lg):
    out = np.full(len(V['t']), np.inf, np.float32); np.minimum.at(out, Lg['grp'], Lg['sd']); return out


def metrics(p, V, xi_in):
    t, w = V['t'], V['w'] / V['w'].sum(); pc = np.clip(p, EPS, 1 - EPS)
    ll = float(-(w * (t * np.log(pc) + (1 - t) * np.log(1 - pc))).sum()); br = float((w * (p - t) ** 2).sum())
    wt = (w * t).sum(); wn = (w * (1 - t)).sum()
    beyond = (~xi_in) & (t == 1); inside = xi_in & (t == 1)
    mean = lambda m: float((w[m] * p[m]).sum() / max(w[m].sum(), 1e-12)) if m.any() else float('nan')
    return dict(logloss=round(ll, 4), brier=round(br, 4), tum_beyond_xi=round(float(w[beyond].sum() / max(wt, 1e-12)), 3),
                pi_tum_in=round(mean(inside), 3), pi_tum_beyond=round(mean(beyond), 3), pi_bg_in=round(mean(xi_in & (t == 0)), 3),
                pi_bg_out=round(mean((~xi_in) & (t == 0)), 4), outline_brier=round(float((w * (xi_in.astype(float) - t) ** 2).sum()), 4),
                bg_in_xi=round(float(w[xi_in & (t == 0)].sum() / max(wn, 1e-12)), 4))


def p_g(fit, V, Lg):
    return -np.expm1(-GF.prob(fit['eta'], V, Lg))


def p_v86(fit, V, Lg):
    n = len(Lg['q']); X = PR.basis(Lg['q'], Lg['sd'], Lg['ih'], Lg['io'], 0.0, Lg['dh'], Lg['do'], dtp=Lg['dtp'], unagreed=np.zeros(n), beyond=True)
    S, _ = FT.noisy_or_S(X.astype(np.float64), Lg['grp'], len(V['t']), np.asarray(fit['eta'], float)); return -np.expm1(-S)


def reliability(p, V, bins=(0, .05, .2, .4, .6, .8, 1.0001)):
    w = V['w']; out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.any(): out.append(f'{lo:.2f}-{min(hi, 1):.2f}: {np.average(p[m], weights=w[m]):.3f}->{np.average(V["t"][m], weights=w[m]):.3f}')
    return '; '.join(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--max-rows', type=float, default=3e5); a = ap.parse_args()
    VD = paths.out_dir('validation_g'); out = [f'S6 fit review {time.strftime("%Y-%m-%d %H:%M")} (descriptive; S7 is the gate)']
    full = json.load(open(paths.fit_path('stage2_fit_g.json')))
    out.append(f"full fit: r {full['r_mm']:.1f} mm, a_w {full['a_w']:.3g}, b_w {full['b_w']:.3g}, hosts {full['hosts']}")
    rows = []
    for s in GF.SITES:
        ff = os.path.join(VD, 'folds', f'fit_{s}.json')
        if not os.path.exists(ff): out.append(f'{s}: no fold fit'); continue
        fit = json.load(open(ff)); fl = GF.files_of(sites=[s])
        if not fl: continue
        V, Lg = GF.load(fl, IG.load_curve('ID', s), fit['r_mm'], a.max_rows, np.random.default_rng(1))
        xi = sd_min(V, Lg) <= 0; p = p_g(fit, V, Lg)
        r = dict(site=s, files=len(fl), r_mm=round(fit['r_mm'], 1), **metrics(p, V, xi))
        ref = os.path.join(paths.out_dir('validation_agents', 'folds_agent_beyond'), f'fit_{s}.json')
        if os.path.exists(ref):
            m86 = metrics(p_v86(json.load(open(ref)), V, Lg), V, xi); r.update(v86_logloss=m86['logloss'], v86_brier=m86['brier'], v86_pi_tum_beyond=m86['pi_tum_beyond'])
        rows.append(r); out.append(f'{s} reliability (held-out fold fit): ' + reliability(p, V))
    if rows:
        T = pd.DataFrame(rows).set_index('site'); out.insert(2, 'held-out by site (fold fit without the site; q from ID_loso[site]):\n' + T.to_string())
        out.insert(3, 'site mean: ' + T.mean(numeric_only=True).round(4).to_dict().__repr__())
    srows = []
    for st in IG.SETTINGS:
        ff = os.path.join(VD, 'settings', f'fit_no_{st}.json')
        if not os.path.exists(ff): continue
        fit = json.load(open(ff)); fl = GF.files_of(settings=[st])
        V, Lg = GF.load(fl, IG.load_curve('ID'), full['r_mm'], a.max_rows, np.random.default_rng(2))
        xi = sd_min(V, Lg) <= 0
        mo, mf = metrics(p_g(fit, V, Lg), V, xi), metrics(p_g(full, V, Lg), V, xi)
        srows.append(dict(setting=st, held_out_logloss=mo['logloss'], full_fit_logloss=mf['logloss'], held_out_brier=mo['brier'], full_fit_brier=mf['brier'],
                          held_out_pi_tum_beyond=mo['pi_tum_beyond'], full_pi_tum_beyond=mf['pi_tum_beyond']))
    if srows: out.append('\nleave one setting out (agent invariance; the full fit is in-sample on these rows):\n' + pd.DataFrame(srows).set_index('setting').to_string())
    f = os.path.join(VD, 'fit_report.txt'); open(f, 'w').write('\n'.join(out) + '\n'); print('\n'.join(out)); print('wrote', f)


if __name__ == '__main__':
    main()
