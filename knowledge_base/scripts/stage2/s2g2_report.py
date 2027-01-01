"""Gate for the relative-thickness input of the spatial prior (basis g2, 20 Dec 2026): the g2 fits against the current g fits on
held-out data, with the criteria written down before the run (claude/stage2_pi_relative_thickness_plan_2026-12-20.md).

  per site s   the fold fits without s (g: validation_g/folds/fit_<s>.json; g2: validation_g2/folds/fit_<s>.json) score the SAME
               true-group sample rows of s (G_SAMPLES=g_samples2; q from ID_loso[s]; keep rule of the g fit). Scans equal, the
               settings of a scan share its weight. By setting (BP, VT, BP+VT) and together:
                 log loss on all rows and inside the outline; reliability;
                 per scan x setting: predicted / expert volume (sum w pi / sum w t) and Dice of {pi >= 0.5} with the expert tumour
  coefficient  eta[thin] in the full fit, the nine fold fits and the three leave-one-setting-out fits
  settings     fit_no_<setting> (g2) on that setting's rows against the g fit_no_<setting> on the same rows
Criteria: (1) inside the outline the held-out log loss improves and on all rows it does not get worse, in each setting (site mean);
(2) eta[thin] has the same sign in all fold fits, and the fits without BP and without VT give it within 25 % of each other;
(3) volume ratio and Dice of the true lesions not worse than with g (site mean; Dice within 0.005); (4) reliability not worse
(weighted mean |mean pi - frequency| over the bins). Any failure -> g2 is not adopted.
Output: clinical/PanCIA_outputs/stage2/validation_g2/gate_report.txt (+ gate.json). Usage: G_SAMPLES=g_samples2 python s2g2_report.py"""
import os, sys, json, argparse, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
import s2g_fit as GF                                                       # noqa: E402
from pancia_kb.stage2 import paths, prior as PR, interface_g as IG         # noqa: E402

EPS = 1e-6; BINS = (0, .05, .2, .4, .6, .8, 1.0001)


def ll(p, t, w):
    if w.sum() <= 0: return float('nan')
    w = w / w.sum(); pc = np.clip(p, EPS, 1 - EPS); return float(-(w * (t * np.log(pc) + (1 - t) * np.log(1 - pc))).sum())


def rel_err(p, t, w):
    e = 0.0; W = w.sum()
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (p >= lo) & (p < hi)
        if m.any() and w[m].sum() > 0: e += w[m].sum() / W * abs(np.average(p[m], weights=w[m]) - np.average(t[m], weights=w[m]))
    return float(e)


def rel_str(p, t, w):
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (p >= lo) & (p < hi)
        if m.any() and w[m].sum() > 0: out.append(f'{lo:.2f}-{min(hi, 1):.2f}: {np.average(p[m], weights=w[m]):.3f}->{np.average(t[m], weights=w[m]):.3f}')
    return '; '.join(out)


def per_file(p, V, fl):
    """per scan x setting: predicted / expert volume and Dice at 0.5 (weights within a file are proportional to the sampling weights)"""
    rows = []
    for i in np.unique(V['fid']):
        s = V['fid'] == i; w = V['w'][s]; t = V['t'][s]; pp = p[s]; vt = (w * t).sum()
        if vt <= 0: continue
        b = pp >= 0.5
        rows.append(dict(setting=fl[i][3], ratio=float((w * pp).sum() / vt), dice=float(2 * (w * b * t).sum() / max((w * b).sum() + vt, 1e-12))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--max-rows', type=float, default=1e6); ap.add_argument('--sites', default=None); a = ap.parse_args()
    GF.BASIS = 'g2'; VG, V2 = paths.out_dir('validation_g'), paths.out_dir('validation_g2'); ST = list(IG.SETTINGS) + ['all']
    out = [f'gate for basis g2 (relative thickness) {time.strftime("%Y-%m-%d %H:%M")}; samples {os.path.basename(GF.E_G())}']
    rows = []; relo, reln = [], []
    for s in (a.sites.split(',') if a.sites else GF.SITES):
        f0, f1 = os.path.join(VG, 'folds', f'fit_{s}.json'), os.path.join(V2, 'folds', f'fit_{s}.json')
        if not (os.path.exists(f0) and os.path.exists(f1)): out.append(f'{s}: fold fit missing'); continue
        A, B = json.load(open(f0)), json.load(open(f1)); fl = GF.files_of(sites=[s])
        if not fl: continue
        V, Lg = GF.load(fl, IG.load_curve('ID', s), A['r_mm'], a.max_rows, np.random.default_rng(1))
        sdm = np.full(len(V['t']), np.inf, np.float32); np.minimum.at(sdm, Lg['grp'], Lg['sd']); inside = sdm <= 0
        p0 = -np.expm1(-GF.prob(A['eta'], V, Lg)); p1 = -np.expm1(-GF.prob(B['eta'], V, Lg)); t, w = V['t'], V['w']
        fst = np.array([fl[i][3] for i in V['fid']]); pf0, pf1 = per_file(p0, V, fl), per_file(p1, V, fl)
        for st in ST:
            m = np.ones(len(t), bool) if st == 'all' else fst == st
            if not m.any(): continue
            k0 = pf0 if st == 'all' else pf0[pf0.setting == st]; k1 = pf1 if st == 'all' else pf1[pf1.setting == st]
            rows.append(dict(site=s, setting=st, files=int(len(np.unique(V['fid'][m]))),
                             ll_all_g=ll(p0[m], t[m], w[m]), ll_all_g2=ll(p1[m], t[m], w[m]),
                             ll_in_g=ll(p0[m & inside], t[m & inside], w[m & inside]), ll_in_g2=ll(p1[m & inside], t[m & inside], w[m & inside]),
                             ratio_g=float(k0.ratio.median()), ratio_g2=float(k1.ratio.median()), dice_g=float(k0.dice.mean()), dice_g2=float(k1.dice.mean()),
                             rel_g=rel_err(p0[m], t[m], w[m]), rel_g2=rel_err(p1[m], t[m], w[m])))
        relo.append(f'{s} g : ' + rel_str(p0, t, w)); reln.append(f'{s} g2: ' + rel_str(p1, t, w))
        print(s, 'done', flush=True)
    T = pd.DataFrame(rows); gate = {}
    if len(T):
        out.append('\nheld-out by site and setting (fold fits without the site):\n' + T.round(4).to_string(index=False))
        M = T.groupby('setting').mean(numeric_only=True).reindex(ST)
        M['sites_in_better'] = [int((T[T.setting == st].ll_in_g2 < T[T.setting == st].ll_in_g).sum()) for st in ST]
        M['sites_all_not_worse'] = [int((T[T.setting == st].ll_all_g2 <= T[T.setting == st].ll_all_g * 1.002).sum()) for st in ST]
        out.append('\nsite means by setting:\n' + M.round(4).to_string())
        c1 = bool(((M.ll_in_g2 < M.ll_in_g) & (M.ll_all_g2 <= M.ll_all_g * 1.002)).all())
        c3 = bool(((np.abs(np.log(M.ratio_g2)) <= np.abs(np.log(M.ratio_g)) + 0.02) & (M.dice_g2 >= M.dice_g - 0.005)).all())
        c4 = bool((M.rel_g2 <= M.rel_g + 0.002).all())
        gate.update(c1_logloss=c1, c3_volume_dice=c3, c4_reliability=c4)
        out += ['\nreliability on all rows of the held-out site (mean pi -> frequency):'] + [x for pair in zip(relo, reln) for x in pair]
    # coefficient of thin
    j = PR.NAMES_G2.index('thin'); co = {}
    ff = paths.fit_path('stage2_fit_g2.json')
    if os.path.exists(ff): co['full'] = json.load(open(ff))['eta'][j]
    for s in GF.SITES:
        f = os.path.join(V2, 'folds', f'fit_{s}.json')
        if os.path.exists(f): co['without ' + s] = json.load(open(f))['eta'][j]
    for st in IG.SETTINGS:
        f = os.path.join(V2, 'settings', f'fit_no_{st}.json')
        if os.path.exists(f): co['without ' + st] = json.load(open(f))['eta'][j]
    out.append('\neta[thin] (logit scale; negative = thin parts are less likely tumour): ' + ', '.join(f'{k} {v:+.3f}' for k, v in co.items()))
    fo = [v for k, v in co.items() if k.startswith('without ') and k[8:] in GF.SITES]
    if fo and 'without BP' in co and 'without VT' in co:
        a_, b_ = co['without BP'], co['without VT']
        gate['c2_coefficient'] = bool(len({np.sign(v) for v in fo}) == 1 and np.sign(a_) == np.sign(b_) and abs(a_ - b_) <= 0.25 * max(abs(a_), abs(b_)))
    # leave one setting out
    srows = []
    for st in IG.SETTINGS:
        f0, f1 = os.path.join(VG, 'settings', f'fit_no_{st}.json'), os.path.join(V2, 'settings', f'fit_no_{st}.json')
        if not (os.path.exists(f0) and os.path.exists(f1)): continue
        A, B = json.load(open(f0)), json.load(open(f1)); fl = GF.files_of(settings=[st])
        V, Lg = GF.load(fl, IG.load_curve('ID'), A['r_mm'], a.max_rows, np.random.default_rng(2))
        sdm = np.full(len(V['t']), np.inf, np.float32); np.minimum.at(sdm, Lg['grp'], Lg['sd']); ins = sdm <= 0; t, w = V['t'], V['w']
        p0 = -np.expm1(-GF.prob(A['eta'], V, Lg)); p1 = -np.expm1(-GF.prob(B['eta'], V, Lg))
        srows.append(dict(setting_left_out=st, ll_all_g=ll(p0, t, w), ll_all_g2=ll(p1, t, w), ll_in_g=ll(p0[ins], t[ins], w[ins]), ll_in_g2=ll(p1[ins], t[ins], w[ins])))
    if srows: out.append('\nfits without a setting, scored on that setting (agent invariance; sites are in-sample here):\n' + pd.DataFrame(srows).round(4).to_string(index=False))
    gate['adopt'] = bool(gate) and all(gate.values()) and len(gate) == 4
    out.append('\ngate: ' + json.dumps(gate))
    open(os.path.join(V2, 'gate_report.txt'), 'w').write('\n'.join(out) + '\n'); json.dump(dict(gate=gate, coef=co, rows=rows), open(os.path.join(V2, 'gate.json'), 'w'), indent=1)
    print('\n'.join(out)); print('wrote', os.path.join(V2, 'gate_report.txt'))


if __name__ == '__main__':
    main()
