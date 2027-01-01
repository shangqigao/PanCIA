"""S6 fit for interface g (claude/stage2_interface_g_S6_plan_2026-12-05.md; decided 6 Dec): r, eta (basis prior.NAMES_G, noisy-OR over the
lesions of a scan x setting window, as run.py combines a cluster), (a_w, b_w) and nu / nu prior on the samples of s2g_build.py.
  q        recomputed from the stored member index (mL) and raw member scores (meta pL) with the frozen S1 calibration curve: ID for
           the full fit; ID_loso[site] for the fold fit without that site (so the held-out site never shapes q); normalised per group
  weights  sites equal; scans equal within a site; the settings of a scan share its weight equally; within a file the sampling weights
           (count / sampled), renormalised; uniform subsample to --max-rows (as s2_fit.py)
  keep     voxels within r of a member or in the lesion's true-host territory (as s2_fit.py)
  nu       not refitted (unchanged): nu and the nu cell prior are copied from the v8.6 fit with the same held-out collections
           (stage2_fit_agent_beyond.json; validation_agents/folds_agent_beyond/fit_<site>.json)
Usage: python s2g_fit.py                         -> knowledge_base/knowledge_base/stage2/stage2_fit_g.json (+ _report.txt)
       python s2g_fit.py --site kidney           -> stage2/validation_g/folds/fit_kidney.json   (fold fit for S7)
       python s2g_fit.py --drop-setting VT       -> stage2/validation_g/settings/fit_no_VT.json  (agent-invariance check)
20 Dec: --basis g2 adds the relative thickness of the outline (prior.NAMES_G2; samples with thinL, G_SAMPLES=g_samples2). Outputs go to
       stage2_fit_g2.json and stage2/validation_g2/{folds,settings}/; nu and the nu cell prior are copied from the current files
       (stage2_fit_g_nov3.json, validation_g/folds_nov3/fit_<site>.json), so a g2 fold fit can replace a folds_nov3 file as it is."""
import os, sys, json, glob, argparse, datetime
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from pancia_kb.stage2 import paths, fit as FT, prior as PR, features as F, expert as EX, interface_g as IG, VERSION   # noqa: E402

E_G = lambda: paths.out_dir(os.environ.get('G_SAMPLES', 'g_samples'))
BASIS = 'g'
SITES = sorted(set(EX.SITE_ENTITY.values()))


def files_of(sites=None, drop_sites=(), settings=None):
    out = []
    for f in sorted(glob.glob(os.path.join(E_G(), 'samples', '*.npz'))):
        ds, case, st = os.path.basename(f)[:-4].split('__')
        s = EX.SITE_OF[ds]
        if s in drop_sites or (sites and s not in sites) or (settings and st not in settings): continue
        out.append((f, ds, case, st))
    return out


def file_weights(fl):
    """sites equal, scans equal within a site, a scan's settings equal"""
    scans = sorted({(ds, case) for _, ds, case, _ in fl})
    sw = dict(zip(scans, FT.site_weights([EX.SITE_OF[d] for d, _ in scans])))
    nset = pd.Series([(ds, case) for _, ds, case, _ in fl]).value_counts().to_dict()
    return np.array([sw[(ds, case)] / nset[(ds, case)] for _, ds, case, _ in fl])


def q_from(mL, pL, curve):
    pc = IG.apply_curve(curve, pL); qn = (pc / max(float(pc.max()), 1e-12)).astype(np.float32)
    return np.where(mL >= 0, qn[np.clip(mL, 0, None)], 0.0).astype(np.float32)


def load(fl, curve, r, max_rows, rng, check_q=False):
    """long-format rows over the files: voxel arrays and voxel x lesion arrays (grp = voxel row)"""
    fw = file_weights(fl); per = max(1000, int(max_rows / max(len(fl), 1)))
    V = {k: [] for k in ('t', 'w', 'ns', 'n1', 'fid')}; Lg = {k: [] for k in ('grp', 'q', 'sd', 'dtp', 'ih', 'io', 'dh', 'do')}; n = 0; dq = 0.0
    LC = [('sd', 'sdL'), ('dtp', 'dtpL'), ('ih', 'ihL'), ('io', 'ioL'), ('dh', 'dhL'), ('do', 'doL')]
    if BASIS == 'g2': Lg['thin'] = []; LC.append(('thin', 'thinL'))
    for i, (f, ds, case, st) in enumerate(fl):
        z = np.load(f, allow_pickle=False); m = json.loads(str(z['meta']))
        keep = (z['d_anchor'] <= r) | (z['in_h'] > 0)
        if not keep.any(): continue
        w = z['w'].astype(np.float64); idx = np.flatnonzero(keep)
        take = idx if len(idx) <= per else np.sort(rng.choice(idx, per, replace=False))
        ww = w[take] / w[take].sum() * fw[i]
        V['t'].append(z['t'][take].astype(np.float64)); V['w'].append(ww); V['ns'].append(z['ns'][take]); V['n1'].append(z['n1'][take])
        V['fid'].append(np.full(len(take), i, np.int32))
        for j in range(m['n_lesions']):
            q = q_from(z['mL'][take, j], m['pL'][j], curve)
            if check_q: dq = max(dq, float(np.abs(q - z['qL'][take, j]).max()))
            Lg['grp'].append(np.arange(len(take)) + n); Lg['q'].append(q)
            for k, c in LC:
                Lg[k].append(z[c][take, j])
        n += len(take)
    V = {k: np.concatenate(v) for k, v in V.items()}; Lg = {k: np.concatenate(v) for k, v in Lg.items()}
    if check_q: print(f'q recomputed from mL / pL with the ID curve: max |diff| to the stored q = {dq:.2e}')
    return V, Lg


def design(Lg, basis=None):
    return PR.basis_g(Lg['q'], Lg['sd'], Lg['ih'], Lg['io'], Lg['dh'], Lg['do'], Lg['dtp'], thin=Lg['thin'] if (basis or BASIS) == 'g2' else None)


def prob(eta, V, Lg):
    S, _ = FT.noisy_or_S(design(Lg, 'g2' if len(eta) == PR.P_G2 else 'g').astype(np.float64), Lg['grp'], len(V['t']), np.asarray(eta, float))
    return S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--site', default=None, choices=SITES); ap.add_argument('--drop-setting', default=None, choices=IG.SETTINGS)
    ap.add_argument('--max-rows', type=float, default=1.5e6); ap.add_argument('--out', default=None); ap.add_argument('--basis', default='g', choices=('g', 'g2'))
    a = ap.parse_args()
    global BASIS
    BASIS = a.basis; g2 = BASIS == 'g2'; VD = 'validation_g2' if g2 else 'validation_g'; NAMES = PR.NAMES_G2 if g2 else PR.NAMES_G
    drop = (a.site,) if a.site else (); excl = [d for d, s in EX.SITE_ENTITY.items() if s == a.site]
    settings = [s for s in IG.SETTINGS if s != a.drop_setting]
    curve = IG.load_curve('ID', a.site) if a.site else IG.load_curve('ID')
    out = a.out or (os.path.join(paths.out_dir(VD, 'folds'), f'fit_{a.site}.json') if a.site else
                    (os.path.join(paths.out_dir(VD, 'settings'), f'fit_no_{a.drop_setting}.json') if a.drop_setting else
                     paths.fit_path('stage2_fit_g2.json' if g2 else 'stage2_fit_g.json')))
    fl = files_of(drop_sites=drop, settings=settings)
    print(f'basis {BASIS}; {len(fl)} scan x setting files; held-out site {a.site}; settings {settings}; q curve {"ID_loso[" + a.site + "]" if a.site else "ID"}', flush=True)
    E = E_G()
    rr = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(E, 'r_rows*.csv'))], ignore_index=True)
    rr['setting'] = rr.case.astype(str).str.split('__').str[-1]; rr['case'] = rr.case.astype(str).str.rsplit('__', n=1).str[0]
    rr = rr[~rr.ds.map(EX.SITE_OF).isin(drop) & rr.setting.isin(settings)]
    # r: sites equal, scans equal within a site (fit_r per (ds, case)); every lesion row of a scan (all settings) shares its weight
    r = FT.fit_r(rr.to_dict('records'), site_of=EX.SITE_OF)
    print(f'r = {r:.1f} mm (site-weighted 95th percentile of {len(rr)} lesions)', flush=True)
    V, Lg = load(fl, curve, r, a.max_rows, np.random.default_rng(0), check_q=not a.site)
    print(f'{len(V["t"])} voxel rows, {len(Lg["grp"])} voxel x lesion rows', flush=True)
    Xl = design(Lg)
    eta, info = FT.fit_eta_noisy_or(Xl, Lg['grp'], V['t'], V['w'])
    S, _ = FT.noisy_or_S(Xl.astype(np.float64), Lg['grp'], len(V['t']), eta); del Xl
    p = -np.expm1(-S); zl = FT.logit_from_S(S); cal = FT.calibration(p, V['t'], V['w'])
    om, om_site = [], []
    for i in np.unique(V['fid']):
        s = V['fid'] == i
        if V['t'][s].sum() < 20: continue
        om.append(FT.fit_omega_case(zl[s], V['ns'][s], V['n1'][s], V['t'][s], V['w'][s])); om_site.append(EX.SITE_OF[fl[i][1]])
    a_w, b_w = FT.gamma_moments(om, FT.site_weights(om_site))
    # nu and the nu cell prior are not refitted (plan: unchanged): copied from the v8.6 fit with the same held-out site
    ref = os.path.join(paths.out_dir('validation_agents', 'folds_agent_beyond'), f'fit_{a.site}.json') if a.site else paths.fit_path('stage2_fit_agent_beyond.json')
    if g2: ref = os.path.join(paths.out_dir('validation_g', 'folds_nov3'), f'fit_{a.site}.json') if a.site else paths.fit_path('stage2_fit_g_nov3.json')
    R0 = json.load(open(ref)); nu, nu_prior = float(R0['nu']), R0['nu_prior']
    assert sorted(R0.get('excluded') or []) == sorted(excl), (ref, R0.get('excluded'), excl)
    H = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(E, 'hosts*.csv'))], ignore_index=True)
    H = H[~H.ds.map(EX.SITE_OF).isin(drop) & H.setting.isin(settings)]
    hosts = dict(lesions=len(H), unknown=int((H.true_key.fillna('') == '').sum()), notes=H.note.fillna('').value_counts().to_dict(),
                 true_host_in_S=float(H[H.true_key.fillna('') != ''].in_S.mean()) if len(H) else None)
    sc = pd.Series([EX.SITE_OF[d] for _, d, _, _ in fl]).value_counts().to_dict()
    res = dict(version=VERSION, date=datetime.date.today().isoformat(), basis=BASIS, eta_names=NAMES, samples=os.path.basename(E), tumour_from='anchor',
               held_out_site=a.site, excluded=excl, settings=settings, q_curve=('ID_loso:' + a.site) if a.site else 'ID', features=F.NAMES,
               nu_prior=nu_prior, eta=[float(x) for x in eta], eta_fit=info, r_mm=r, a_w=a_w, b_w=b_w, nu=nu, **FT.DESIGN,
               omega=dict(n=len(om), median=float(np.median(om)) if om else None), nu_from=ref, nu_source=R0.get('nu_source'), hosts=hosts,
               files_per_site=sc, rows=int(len(V['t'])), calibration_in_sample=cal)
    if g2: res.update({k: R0[k] for k in ('nu_excluded_v3_scans',) if k in R0}, nu_source=R0.get('nu_source'), nu_from=R0.get('nu_from', ref), derived_from=f'g2 fit; nu fields of {os.path.basename(ref)}')
    os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(res, open(out, 'w'), indent=1)
    rep = [f'stage-2 fit, interface {BASIS}, {res["date"]}; held-out site {a.site}; settings {settings}; q curve {res["q_curve"]}',
           f'files (scan x setting) per site {sc}; voxel rows {res["rows"]}; fit {info}',
           f'hosts: {hosts}',
           f'r = {r:.1f} mm; omega n={len(om)} median {res["omega"]["median"]} -> Gamma(a_w={a_w}, b_w={b_w}); nu = {nu:.2f} (copied from {os.path.basename(ref)})', 'eta:'] + \
          [f'  {nm:>12s} {v:+.4f}' for nm, v in zip(NAMES, eta)] + ['in-sample calibration (mean p -> frequency):'] + \
          [f"  {c['bin']}: {c['mean_p']:.3f} -> {c['freq']:.3f} (weight {c['weight']:.3g})" for c in cal]
    for nm, (q, sd, ih, io, dh, do, dt) in {'inside a member (q=1, in host, 5 mm deep)': (1, -5, 1, 0, 10, 0, 0),
                                            'inside a weaker member (q=0.5, in host)': (0.5, -3, 1, 0, 10, 0, 0),
                                            'outline rim (q=1, sd=-1, in host)': (1, -1, 1, 0, 3, 0, 0),
                                            '5 mm outside in plane, in host': (0, 5, 1, 0, 5, 0, 0),
                                            '5 mm outside through plane, in host': (0, 5, 1, 0, 5, 0, 5),
                                            '10 mm outside through plane, in host': (0, 10, 1, 0, 5, 0, 10),
                                            '5 mm outside, other organ': (0, 5, 0, 1, 0, 5, 0),
                                            '5 mm outside, no organ': (0, 5, 0, 0, 0, 0, 0),
                                            '20 mm outside in plane, in host': (0, 20, 1, 0, 10, 0, 0),
                                            '20 mm outside, host unknown, no organ': (0, 20, 0, 0, 0, 0, 0)}.items():
        xb = PR.basis_g([q], [sd], [ih], [io], [dh], [do], [dt], thin=[0.0] if g2 else None)
        rep.append(f'  prior {nm}: {float(PR.sigmoid(xb @ eta)[0]):.4f}')
    if g2:
        for th in (0.0, 0.25, 0.5, 0.75, 0.9):
            xb = PR.basis_g([1], [-1.5], [1], [0], [5], [0], [0], thin=[th])
            rep.append(f'  prior inside the outline (q=1, sd=-1.5, in host) at thin = {th}: {float(PR.sigmoid(xb @ eta)[0]):.4f}')
    open(out.replace('.json', '_report.txt'), 'w').write('\n'.join(rep) + '\n'); print('\n'.join(rep)); print('wrote', out)


if __name__ == '__main__':
    main()
