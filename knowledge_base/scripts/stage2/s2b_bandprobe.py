"""Stage-2 stage A (plan v3): cost of one posterior sweep on REAL training windows, full kernel vs band-limited kernel.
Per window (training scans v1 + v2 + v4 only, never v3; one or more scans per site in the cache order of the lprior cache):
  n voxels, spacing; time of the c(b) table for the spacing; time per step (A, H full, C, D, E) in training mode (expert label t)
  and in inference mode (no t); band fraction after freezing the band (pilot of --pilot full sweeps); time per band-limited sweep.
Hyperparameters provisional (b = 1, sigma_e = 0.5): this measures cost, not fit.
Output: <out>/bfield/bandprobe_<route>.json and a printed table. No patient data printed (only sizes and timings).
Usage: python s2b_bandprobe.py [--route ID] [--n-site 1] [--max-vox 800000] [--pilot 20] [--only ds/case,...]"""
import os, sys, json, time, zlib, argparse, glob
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import fieldA as FA, paths                                       # noqa: E402

B0, SE0 = 1.0, 0.5


def timed(f, reps):
    t = time.time()
    for _ in range(reps): f()
    return (time.time() - t) / reps


def probe(w, pilot, log):
    n = int(w['meta']['n']); sp = tuple(float(v) for v in w['meta']['sp'])
    t0 = time.time(); c, _ = FA.ctable(B0, sp); t_ct = time.time() - t0
    s_eps = FA.eps_precision_scale(sp)
    edges = FA.phys_edges(w['ROI'], sp)
    out = dict(n=n, sp=list(sp), t_ctable=round(t_ct, 1), tumour_t=int(np.asarray(w['t']).sum()))
    for mode in ('train', 'infer'):
        t = w['t'] if mode == 'train' else None
        G = FA.StageA(w['Y'], w['pi'], w['coords'], w['types'], w['allowed'], w['tp'], w['bps'], edges, w['nu'], B0, c, K=w['K'],
                      alpha0=w['alpha0'], t=t, sigma_e=SE0, eps_scale=s_eps, seed=0).init(w['t'])
        for _ in range(2): G.sweep()                                                       # warm-up
        st = {k: round(timed(getattr(G, '_step_' + k), 2), 3) for k in ('A', 'H', 'C', 'D', 'E')}
        out[mode] = dict(step_s=st, sweep_full_s=round(sum(st.values()), 3))
        if mode == 'train':
            t1 = time.time(); frac = G.freeze_band(pilot); out[mode]['pilot_s'] = round(time.time() - t1, 1)
            out[mode]['band_frac'] = round(float(frac), 4)
            out[mode]['sweep_band_s'] = round(timed(G.sweep, 5), 3)                        # includes a full H every 10th sweep
            out[mode]['Hb_s'] = round(timed(lambda: G._step_Hb(G._bk['band']), 2), 3)
        log(f"    {mode}: {out[mode]}")
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', default='ID'); ap.add_argument('--setting', default='BP+VT')
    ap.add_argument('--n-site', type=int, default=1); ap.add_argument('--max-vox', type=int, default=800000)
    ap.add_argument('--pilot', type=int, default=20); ap.add_argument('--only', default=None)
    a = ap.parse_args()
    O = paths.out_dir('bfield'); logf = open(os.path.join(O, f'bandprobe_{a.route}.log'), 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    import pandas as pd
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import bwin as BW, expert as EX
    import s2g_build as SB
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base'))
    R = os.path.join(BW.LED(), BW.RUNS[a.route])
    c = pd.read_csv(os.path.join(R, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(R, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    done = set()
    for f in glob.glob(os.path.join(paths.out_dir('lprior', 'cache'), f'done_{a.route}*.txt')): done |= set(open(f).read().split())
    per = {}
    for key in sorted(done, key=lambda k: (zlib.crc32(k.encode()), k)):
        ds, case = key.split('/'); per.setdefault(EX.SITE_OF[ds], []).append((ds, case))
    picks = [x for s in sorted(per) for x in per[s][:a.n_site]]
    if a.only: picks = [tuple(k.split('/')) for k in a.only.split(',')]
    log(f'bandprobe: route {a.route}, setting {a.setting}, {len(picks)} scans; provisional b = {B0}, sigma_e = {SE0}')
    res = []
    for ds, case in picks:
        site = EX.SITE_OF[ds]
        try:
            fit = json.load(open(os.path.join(paths.out_dir('validation_g', 'folds_nov3'), f'fit_{site}.json')))
            gg = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
            t0 = time.time()
            s1 = BW.load_stage1(kb, ds, case, a.setting, a.route, c[(c.ds == ds) & (c.case == case)], gg)
            if s1 is None: log(f'  {ds}/{case}: no accepted group'); continue
            E = SB.expert(ds, case, tuple(s1['shape']))
            if E is None: log(f'  {ds}/{case}: no expert'); continue
            truth = gg[gg['mode'] == a.setting].set_index('group').truth.to_dict()
            ws = BW.windows(s1, fit, E, SB, truth); t_load = time.time() - t0
        except Exception as e:
            log(f'  {ds}/{case}: error {type(e).__name__}: {e}'); continue
        for j, w in enumerate(ws):
            if w['meta']['n'] > a.max_vox: log(f'  {ds}/{case} c{j}: {w["meta"]["n"]} voxels > max-vox, skipped'); continue
            log(f'  {site} {ds}/{case} c{j}: n {w["meta"]["n"]}, load {t_load:.0f}s')
            try:
                r = probe(w, a.pilot, log); r.update(site=site, scan=f'{ds}/{case}', cluster=j); res.append(r)
            except Exception as e:
                log(f'    error {type(e).__name__}: {e}')
            json.dump(res, open(os.path.join(O, f'bandprobe_{a.route}.json'), 'w'), indent=1)
    if res:
        n = np.array([r['n'] for r in res]); bf = np.array([r['train']['band_frac'] for r in res])
        tf = np.array([r['train']['sweep_full_s'] for r in res]); tb = np.array([r['train']['sweep_band_s'] for r in res])
        ti = np.array([r['infer']['sweep_full_s'] for r in res])
        log(f'summary over {len(res)} windows: voxels median {int(np.median(n))}; band fraction median {np.median(bf):.3f} '
            f'(range {bf.min():.3f}-{bf.max():.3f}); s per training sweep full median {np.median(tf):.2f}, band {np.median(tb):.2f}; '
            f'inference sweep {np.median(ti):.2f}; us per voxel per training sweep full {np.median(tf / n) * 1e6:.1f}, band {np.median(tb / n) * 1e6:.1f}')


if __name__ == '__main__':
    main()
