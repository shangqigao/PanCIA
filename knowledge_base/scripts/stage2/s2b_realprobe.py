"""Stage-2 stage A (plan v4 §5.2): cost and band size of the current sampler on REAL training windows (b = 0.12, tau_t = 0.3, hybrid
scheme with the band dilated by 2 voxels, coarse expert field with the sparse Newton-preconditioned MALA).
Per window (training scans v1 + v2 + v4 only, never v3; the same picks as the 11 Dec bandprobe: one scan per site in the cache order):
  n voxels, spacing, control points of the expert grid; time of c(b) and of the expert-grid calibration;
  training mode (expert label t; provisional sigma_e = 0.5): time per full-kernel step (A, H, C, D, E), pilot time, band fraction
  before / after dilation, time of the eta preconditioner, time per hybrid sweep and its parts (band A, band Hb incl. eta moves, C;
  bulk refresh every 10 sweeps = A outside the band + D + E);
  inference mode (no t): the same without the expert parts;
  projected cost: one sigma_e fit per window ~ 80 light + 510 hybrid sweeps; inference per scan ~ 80 light + 200 hybrid sweeps;
  peak memory.
This measures cost, not fit. Output: <out>/bfield/realprobe_<route>.json (+ .log). Only sizes and timings are written, no patient data.
Usage: python s2b_realprobe.py [--route ID] [--n-site 1] [--max-vox 800000] [--burn 20] [--pilot 20] [--hyb 20] [--cap-mm 40] [--only ds/case,...]
v2 (15 Dec): training windows capped at 40 mm (fieldA.cap_window); light burn-in / pilot; band-step breakdown."""
import os, sys, json, time, zlib, argparse, glob, resource
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import fieldA as FA, paths                                       # noqa: E402

B = 0.12; SE0 = 0.5


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / 1e6 if sys.platform == 'darwin' else r / 1e3, 0)                 # bytes on macOS, kB on Linux


def timed(f, reps):
    t = time.time()
    for _ in range(reps): f()
    return (time.time() - t) / reps


def hybrid_parts(G, reps):
    """time the parts of a hybrid sweep separately (same order as StageA.sweep in hybrid mode)"""
    tA = timed(lambda: G._step_A(G.band), reps); tH = timed(lambda: G._step_Hb(G.band), reps); tC = timed(G._step_C, reps)
    tbulk = timed(lambda: (G._step_A(~G.band), G._step_D(), G._step_E()), 1)
    return dict(A_band=round(tA, 3), Hb_band=round(tH, 3), C=round(tC, 3), bulk_refresh=round(tbulk, 3),
                per_sweep=round(tA + tH + tC + tbulk / G.bulk_every, 3))


def probe(w_full, a, log):
    n = int(w_full['meta']['n']); sp = tuple(float(v) for v in w_full['meta']['sp'])
    t0 = time.time(); c = FA.amp_c(B, sp); t_c = time.time() - t0
    out = dict(n=n, sp=list(sp), t_amp_c=round(t_c, 1), c=round(c, 3), tumour_t=int(np.asarray(w_full['t']).sum()))
    for mode in ('train', 'infer'):
        w = w_full
        if mode == 'train' and a.cap_mm > 0:                                               # training windows capped (15 Dec); inference full
            w, frac = FA.cap_window(w_full, sp, a.cap_mm); out['train_cap'] = dict(mm=a.cap_mm, n=int(w['meta']['n']), kept=round(frac, 3))
        edges = FA.phys_edges(w['ROI'], sp)
        t = w['t'] if mode == 'train' else None
        t0 = time.time()
        G = FA.StageA(w['Y'], w['pi'], w['coords'], w['types'], w['allowed'], w['tp'], w['bps'], edges, w['nu'], B, c, K=w['K'],
                      alpha0=w['alpha0'], t=t, sigma_e=SE0, seed=0, eps_sp=sp if t is not None else None)
        G.init(w['t'] if t is not None else np.asarray(w['pi']) > 0.5)                    # inference never sees the expert label
        r = dict(t_build=round(time.time() - t0, 1))
        if t is not None: r['control_points'] = int(G.CE.m)
        for _ in range(2): G.sweep()                                                       # warm-up
        st = {k: round(timed(getattr(G, '_step_' + k), 2), 3) for k in ('A', 'H', 'C', 'D', 'E')}
        r.update(step_full_s=st, sweep_full_s=round(sum(st.values()), 3))
        r['light_sweep_s'] = round(timed(G.light_sweep, 3), 3)                              # burn-in / pilot kernel (15 Dec)
        for i_ in range(a.burn):
            G.sweep()
            if t is not None and i_ == a.burn // 2: G.eta_precond(*G.LTLB_all()); G.adapt_mala = True   # as in FitSigmaE
        t1 = time.time(); bf = G.freeze_hybrid(a.pilot); r['pilot_s'] = round(time.time() - t1, 1)
        r['band_frac_undilated'] = round(G.band_frac0, 4); r['band_frac'] = round(float(bf), 4)
        if t is not None:
            t1 = time.time(); G.eta_precond(*G.LTLB_all()); r['eta_precond_s'] = round(time.time() - t1, 2)
        G.prof = {}; accs = []; t1 = time.time()
        for _ in range(a.hyb):
            G.sweep()
            if t is not None: accs.append(G.mala_acc)
        r['sweep_hybrid_s'] = round((time.time() - t1) / a.hyb, 3)                         # includes the bulk refresh (every sweep)
        npf = max(G.prof.pop('n', 1), 1); r['band_step_parts_s'] = {k: round(v / npf, 3) for k, v in G.prof.items()}; G.prof = None
        r['hybrid_parts_s'] = hybrid_parts(G, 2)
        if t is not None:                                                                  # Langevin moves of eta: mean acceptance over the
            r['mala_acc_mean'] = round(float(np.mean(accs)), 2)                             # timed hybrid sweeps (5 steps each), first and last
            r['mala_acc_first_last'] = [round(float(np.mean(accs[:5])), 2), round(float(np.mean(accs[-5:])), 2)]
            r['mala_delta'] = round(float(G.pc_delta), 4)
        light, hyb = r['light_sweep_s'], r['sweep_hybrid_s']                              # sigma_e fit: 80 light + ~510 hybrid sweeps
        r['projected_min'] = round(((80 * light + 510 * hyb) if t is not None else (80 * light + 200 * hyb)) / 60, 1)
        out[mode] = r; log(f'    {mode}: {r}')
    out['peak_mb'] = peak_mb()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', default='ID'); ap.add_argument('--setting', default='BP+VT')
    ap.add_argument('--n-site', type=int, default=1); ap.add_argument('--max-vox', type=int, default=800000)
    ap.add_argument('--burn', type=int, default=20); ap.add_argument('--pilot', type=int, default=20); ap.add_argument('--hyb', type=int, default=20)
    ap.add_argument('--only', default=None); ap.add_argument('--cap-mm', type=float, default=40.0)
    a = ap.parse_args()
    O = paths.out_dir('bfield'); logf = open(os.path.join(O, f'realprobe_{a.route}.log'), 'a')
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
    log(f'realprobe v2: route {a.route}, setting {a.setting}, {len(picks)} scans; b = {B}, tau_t = {FA.TAU_T}, provisional sigma_e = {SE0}, '
        f'training windows capped at {a.cap_mm} mm, light burn-in / pilot, eta steps 5, rest refreshed every sweep')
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
                r = probe(w, a, log); r.update(site=site, scan=f'{ds}/{case}', cluster=j); res.append(r)
            except Exception as e:
                import traceback; log(f'    error {type(e).__name__}: {e}\n{traceback.format_exc()}')
            json.dump(res, open(os.path.join(O, f'realprobe_{a.route}.json'), 'w'), indent=1)
    if res:
        n = np.array([r['n'] for r in res]); bf = np.array([r['train']['band_frac'] for r in res])
        th = np.array([r['train']['sweep_hybrid_s'] for r in res]); tf = np.array([r['train']['light_sweep_s'] for r in res])
        ih = np.array([r['infer']['sweep_hybrid_s'] for r in res]); pt = np.array([r['train']['projected_min'] for r in res])
        pi_ = np.array([r['infer']['projected_min'] for r in res])
        log(f'summary over {len(res)} windows: voxels median {int(np.median(n))}; band fraction (dilated) median {np.median(bf):.3f} '
            f'(range {bf.min():.3f}-{bf.max():.3f}); training sweep light median {np.median(tf):.2f}s, hybrid {np.median(th):.2f}s; '
            f'inference hybrid sweep {np.median(ih):.2f}s; projected minutes per window: sigma_e fit median {np.median(pt):.0f} '
            f'(total over these windows {pt.sum():.0f}), inference median {np.median(pi_):.1f}')


if __name__ == '__main__':
    main()
