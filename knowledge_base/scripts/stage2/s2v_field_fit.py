"""Stage 2, graph v18 (c), step 3 (26 Dec 2026): learn the shared amplitude sigma_zeta and correlation length ell of the voxel tumour field,
for the isotropic field and for the field that follows the image structure, by the held-out (block) expert-predictive score
(pancia_kb/stage2/fieldVp.py). Training scans of the v8 manifest, true accepted groups, original outlines. One record per scan; resumable.
Writes scores and counts only.   python s2v_field_fit.py --route ID [--part 0 --parts 2] [--block 8] [--report]"""
import os, sys, json, time, argparse
K0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, K0); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ELLS = (2.5, 5.0, 10.0, 20.0); SIGS = (0.5, 0.7, 0.85, 0.95, 0.99); FIELDS = ('iso', 'img'); SWEEPS, BURN, NVAR = 24, 8, 40


def run_window(r, Xn, sp, block, log):
    from pancia_kb.stage2 import imgdec as ID, fieldV as FV, fieldVp as FP
    import s2m_mean as SM
    cs = np.asarray(r['coords']); t = np.asarray(r['t'], bool); pi = np.clip(np.asarray(r['pi'], float), 1e-6, 1 - 1e-6); n = len(t)
    pad = [int(np.ceil(SM.PAD_MM / sp[a])) for a in range(3)]; sl = tuple(slice(max(0, cs[:, a].min() - pad[a]), min(Xn.shape[a], cs[:, a].max() + pad[a] + 1)) for a in range(3)); off = np.array([s.start for s in sl])
    d = ID.decompose(Xn[sl], sp, kappa=0.1, order=1, iters=20); xr = d['x'][tuple((cs - off).T)]; vis = FP.blocks(cs, sp, block); hid = ~vis
    out = dict(n=n, expert=int(t.sum()), hidden=int(hid.sum()), sp=[float(v) for v in sp], prior=FP.prior_score(pi, t, hid), cells={}, cg_fail=0)
    for f in FIELDS:
        for e in ELLS:
            t0 = time.time(); F = FV.VoxField(cs, sp, seed=11, n_var=NVAR, ell=e, **(dict(x=xr, b_ups=d['b_ups']) if f == 'img' else {}))
            for s in SIGS:
                sc, _, its, fl = FP.heldout(F, pi, t, vis, s, sweeps=SWEEPS, burn=BURN, seed=3); out['cells'][f'{f}|{e:g}|{s:g}'] = round(sc, 5); out['cg_fail'] += fl
            log(f'    {f} ell {e:g}: {time.time() - t0:.0f}s, CG its {its:.0f}, scores ' + ' '.join(f"{out['cells'][f'{f}|{e:g}|{s:g}']:.4f}" for s in SIGS) + f" (prior {out['prior']:.4f})" + (f"; solves not converged so far: {out['cg_fail']}" if out['cg_fail'] else ''))
    return out


def report(path, log=print):
    import glob
    R = [json.loads(l) for p in sorted(glob.glob(path.replace('.jsonl', '.part*.jsonl'))) for l in open(p)]; log(f"errors: {sum('error' in r for r in R)}; solves not converged: {sum(w.get('cg_fail', 0) for r in R for w in r['windows'])}"); R = [r for r in R if r['windows']]; sites = sorted({r['site'] for r in R}); log(f'scans {len(R)}, sites {len(sites)}')
    def sv(r, k): return sum(w['hidden'] * (w['cells'][k] if k != 'prior' else w['prior']) for w in r['windows']) / sum(w['hidden'] for w in r['windows'])
    def sm(k, drop=None):
        per = {}
        for r in R:
            if r['site'] != drop: per.setdefault(r['site'], []).append(sv(r, k))
        return float(np.mean([np.mean(v) for v in per.values()]))
    log(f"prior pi alone: {sm('prior'):.4f}   (held-out expert-predictive log score; scans equal within site, sites equal)")
    keys = {f: [[f'{f}|{e:g}|{s:g}' for s in SIGS] for e in ELLS] for f in FIELDS}; best = {}
    for f in FIELDS:
        M = np.array([[sm(k) for k in row] for row in keys[f]]); i, j = np.unravel_index(M.argmax(), M.shape); best[f] = keys[f][i][j]
        log(f"{'isotropic field' if f == 'iso' else 'field following the image structure'}: rows ell {ELLS} mm, columns sigma_zeta {SIGS}"); log(str(np.round(M, 4))); log(f'  best: ell {ELLS[i]:g} mm, sigma_zeta {SIGS[j]:g}, score {M[i, j]:.4f}')
    for f in FIELDS:
        ch = []
        for s_ in sites:
            M = np.array([[sm(k, drop=s_) for k in row] for row in keys[f]]); i, j = np.unravel_index(M.argmax(), M.shape); k = keys[f][i][j]
            ho = lambda kk: float(np.mean([sv(r, kk) for r in R if r['site'] == s_]))
            ch.append((s_[:6], ELLS[i], SIGS[j], round(ho(k) - ho('prior'), 4), round(ho(k) - ho(k.replace('img|', 'iso|')), 4) if f == 'img' else None))
        log(f'leave one site out, {f}: (held-out site, chosen ell, chosen sigma, held-out score minus prior, held-out image minus isotropic at that cell): ' + str(ch))
    a, b = best['img'], best['iso']; dd = np.array([sv(r, a) - sv(r, b) for r in R]); log(f'image (its best) minus isotropic (its best) per scan: {dd.mean():+.4f} +- {dd.std(ddof=1) / np.sqrt(len(dd)):.4f} ({int((dd > 0).sum())}/{len(dd)} scans better)')
    for f in FIELDS: log(f'by site, {f} best cell minus prior: ' + '  '.join(f"{s_[:6]} {np.mean([sv(r, best[f]) - sv(r, 'prior') for r in R if r['site'] == s_]):+.4f}" for s_ in sites))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', default='ID'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--block', type=float, default=8.0); ap.add_argument('--budget', type=float, default=1e9); ap.add_argument('--max-n', type=int, default=400000); ap.add_argument('--report', action='store_true'); ap.add_argument('--ells', default=None, help='comma-separated correlation lengths in mm (default 2.5,5,10,20)'); a = ap.parse_args()
    global ELLS
    if a.ells: ELLS = tuple(float(v) for v in a.ells.split(','))
    from pancia_kb.stage2 import paths
    O = paths.out_dir('bfield'); outp = os.path.join(O, f'vfit_{a.route}_b{a.block:g}.jsonl')
    if a.report:
        with open(outp.replace('.jsonl', '.report.txt'), 'w') as fh: report(outp, lambda s: (print(s), fh.write(s + '\n')))
        return
    import pandas as pd
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import bwin as BW, expert as EX, region as RG, features as F
    import s2g_build as SB, s2m_mean as SM
    F.image_features = SM._capture; t00 = time.time(); logf = open(os.path.join(O, f'vfit_{a.route}_b{a.block:g}.part{a.part}.log'), 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    man = json.load(open(os.path.join(O, f'v8fit_{a.route}.manifest.json'))); picks = [p for i, p in enumerate(man['picks']['train']) if i % a.parts == a.part]
    outp = outp.replace('.jsonl', f'.part{a.part}.jsonl'); done = {json.loads(l)['scan'] for l in open(outp)} if os.path.exists(outp) else set(); todo = [p for p in picks if f'{p[0]}/{p[1]}' not in done]
    log(f'=== s2v_field_fit route {a.route} part {a.part}/{a.parts} block {a.block:g} mm: {len(todo)} of {len(picks)} scans to do; grid ell {ELLS} sigma {SIGS}; sweeps {SWEEPS} burn {BURN}')
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base')); R_ = os.path.join(BW.LED(), BW.RUNS[a.route])
    c = pd.read_csv(os.path.join(R_, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(R_, 'groups.csv'), low_memory=False)
    for x_ in (c, g): x_['case'] = x_.case.astype(str); x_['group'] = x_.group.astype(str)
    for ds, case in todo:
        key = f'{ds}/{case}'
        if time.time() - t00 > a.budget: log('budget reached'); break
        t0 = time.time(); site = EX.SITE_OF[ds]; rec = dict(scan=key, site=site, windows=[]); log(f'--- {site} {key}')
        try:
            fit = json.load(open(os.path.join(paths.out_dir('validation_g2', 'folds'), f'fit_{site}.json'))); gg = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
            s1 = BW.load_stage1(kb, ds, case, 'BP+VT', a.route, c[(c.ds == ds) & (c.case == case)], gg); E = SB.expert(ds, case, tuple(s1['shape']))
            acc = gg[(gg['mode'] == 'BP+VT') & (gg.dec_det == 'accepted')]; truth = {str(r_.group): str(r_.truth) for r_ in acc.itertuples()}
            del SM.CAP[:]; ws = BW.windows(s1, fit, E, SB, truth=truth)
            for j, w in enumerate(ws):
                real = [v == 'T' for v in w['meta']['truth']]
                if not any(real): continue
                r = RG.build(w, real=real)
                if r is None or np.asarray(r['t']).sum() < 50: continue
                if len(r['t']) > a.max_n: log(f'  window {j}: {len(r["t"])} voxels, over --max-n, skipped'); continue
                Xn, sp, ax = SM.CAP[j]; log(f'  window {j}: {len(r["t"])} voxels'); rec['windows'].append(run_window(r, Xn, sp, a.block, log))
        except Exception as ex:
            log(f'  error {type(ex).__name__}: {ex}'); rec['error'] = str(ex)
        rec['sec'] = round(time.time() - t0); open(outp, 'a').write(json.dumps(rec) + '\n'); log(f'  done {key} {rec["sec"]}s')
    log('=== done')


if __name__ == '__main__': main()
