"""Stage-2 stage A (plan v4 §2, §5.3): MAP of the expert-perturbation scale sigma_e on REAL training windows, b fixed at 0.12
(correlation length 5 mm), tau_t = 0.3. One route (ID or OOD) per process.
Training scans: v1 + v2 + v4 only (the lprior cache lists; never v3), setting BP+VT, the first --n-site scans per site in the cache
order that give at least one window; every solve window (cluster) of a picked scan; training windows capped at --cap-mm from
(pi >= 1/2) U expert tumour (fieldA.cap_window).
Weights (plan): per-voxel mean within a scan, scans equal within a site, sites equal: weight_w = (1/n_sites)(1/n_scans_site)(n_w / n_scan).
Checkpoint every --ckpt-every iterations (compact chain states; exact resume: rerun the same command).
Output: <out>/bfield/sigma_fit_<route>.json (sigma_e_hat, report, trace, windows), .log, .manifest.json, .ckpt.pkl.
Only sizes, timings and the fitted scalar are written (scan identifiers of the public training sets in the manifest).
Usage: python s2b_fit_sigma.py --route ID [--n-site 2] [--cap-mm 40] [--se0 0.5] [--mem-gb 7.5] [--quick] [--only ds/case,...]"""
import os, sys, json, time, zlib, argparse, glob, pickle, resource, gc
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import fieldA as FA, paths                                       # noqa: E402

B = 0.12


def peak_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 30 if sys.platform == 'darwin' else r / 2 ** 20                   # bytes on macOS, kB on Linux


def build_windows(a, picks_fixed, log):
    """windows of the picked scans (picks_fixed: list of (ds, case) to reuse on resume, else chosen here)"""
    import pandas as pd
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import bwin as BW, expert as EX
    import s2g_build as SB
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base'))
    R = os.path.join(BW.LED(), BW.RUNS[a.route])
    c = pd.read_csv(os.path.join(R, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(R, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    if picks_fixed is None:
        done = set()
        for f in glob.glob(os.path.join(paths.out_dir('lprior', 'cache'), f'done_{a.route}*.txt')): done |= set(open(f).read().split())
        per = {}
        for key in sorted(done, key=lambda k: (zlib.crc32(k.encode()), k)):
            ds, case = key.split('/'); per.setdefault(EX.SITE_OF[ds], []).append((ds, case))
        cand = {s: per[s] for s in sorted(per)}
        if a.only: cand = {None: [tuple(k.split('/')) for k in a.only.split(',')]}
    else:
        cand = {None: [tuple(p) for p in picks_fixed]}
    wins, picks = [], []
    for site_key, lst in cand.items():
        got = 0
        for ds, case in lst:
            if picks_fixed is None and site_key is not None and got >= a.n_site: break
            site = EX.SITE_OF[ds]
            try:
                fit = json.load(open(os.path.join(paths.out_dir('validation_g', 'folds_nov3'), f'fit_{site}.json')))
                gg = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
                s1 = BW.load_stage1(kb, ds, case, a.setting, a.route, c[(c.ds == ds) & (c.case == case)], gg)
                if s1 is None: log(f'  {ds}/{case}: no accepted group, next scan'); continue
                E = SB.expert(ds, case, tuple(s1['shape']))
                if E is None: log(f'  {ds}/{case}: no expert labels, next scan'); continue
                ws = BW.windows(s1, fit, E, SB)
            except Exception as e:
                log(f'  {ds}/{case}: error {type(e).__name__}: {e}, next scan'); continue
            mine = []
            for j, w in enumerate(ws):
                sp = tuple(float(v) for v in w['meta']['sp']); n_full = int(w['meta']['n'])
                if a.cap_mm > 0: w, kept = FA.cap_window(w, sp, a.cap_mm)
                if w['meta']['n'] > a.max_vox: log(f'  {ds}/{case} c{j}: {w["meta"]["n"]} voxels > max-vox, skipped'); continue
                if not np.asarray(w['t']).any(): log(f'  {ds}/{case} c{j}: no expert tumour in the window, skipped'); continue
                mine.append(dict(Y=w['Y'], pi=w['pi'], coords=w['coords'], types=w['types'], allowed=w['allowed'], tp=w['tp'], bps=w['bps'],
                                 edges=FA.phys_edges(w['ROI'], sp), nu=w['nu'], K=w['K'], alpha0=w['alpha0'], t=np.asarray(w['t'], bool), sp=sp,
                                 meta=dict(site=site, scan=f'{ds}/{case}', cluster=j, n=int(w['meta']['n']), n_full=n_full, sp=list(sp))))
            if not mine: log(f'  {ds}/{case}: no usable window, next scan'); continue
            wins += mine; picks.append((ds, case)); got += 1
            log(f'  {site} {ds}/{case}: {len(mine)} window(s), voxels {[m["meta"]["n"] for m in mine]} (full {[m["meta"]["n_full"] for m in mine]})')
            del s1, E; gc.collect()
    # weights: per-voxel mean within a scan, scans equal within a site, sites equal
    sites = sorted({w['meta']['site'] for w in wins})
    for w in wins:
        s = w['meta']['site']; scans = sorted({x['meta']['scan'] for x in wins if x['meta']['site'] == s})
        n_scan = sum(x['meta']['n'] for x in wins if x['meta']['scan'] == w['meta']['scan'])
        w['weight'] = (1 / len(sites)) * (1 / len(scans)) * (w['meta']['n'] / n_scan)
    return wins, picks


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', required=True); ap.add_argument('--setting', default='BP+VT')
    ap.add_argument('--n-site', type=int, default=2); ap.add_argument('--cap-mm', type=float, default=40.0)
    ap.add_argument('--max-vox', type=int, default=800000); ap.add_argument('--se0', type=float, default=0.5)
    ap.add_argument('--mem-gb', type=float, default=7.5); ap.add_argument('--ckpt-every', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--quick', action='store_true', help='tiny settings (wiring test)')
    ap.add_argument('--only', default=None); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    O = paths.out_dir('bfield'); base = os.path.join(O, f'sigma_fit_{a.route}{a.tag}')
    logf = open(base + '.log', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    t0 = time.time(); man_p = base + '.manifest.json'; ck = base + '.ckpt.pkl'
    resume = os.path.exists(ck) and os.path.exists(man_p)
    log(f'=== sigma_e fit, route {a.route}, setting {a.setting}, b = {B}, tau_t = {FA.TAU_T}, cap {a.cap_mm} mm, n-site {a.n_site}'
        f'{" (resume)" if resume else ""}{" QUICK" if a.quick else ""}, start {time.strftime("%F %T")}')
    man = json.load(open(man_p)) if resume else None
    wins, picks = build_windows(a, man['picks'] if resume else None, log)
    if not wins: log('no training windows; stop'); return
    log(f'{len(wins)} windows from {len(picks)} scans, {len({w["meta"]["site"] for w in wins})} sites; voxels total '
        f'{sum(w["meta"]["n"] for w in wins)}; load {time.time() - t0:.0f}s, peak memory {peak_gb():.2f} GB')
    if not resume:
        json.dump(dict(route=a.route, setting=a.setting, b=B, tau_t=FA.TAU_T, cap_mm=a.cap_mm, n_site=a.n_site, picks=picks,
                       windows=[dict(w['meta'], weight=round(w['weight'], 6)) for w in wins]), open(man_p, 'w'), indent=1)
    kw = dict(burn=4, pilot=3, k0=3, fd_sweeps=3, min_avg=4, max_iters=5, pc_every=2) if a.quick else {}
    if resume:
        F = FA.FitSigmaE.from_state(wins, pickle.load(open(ck, 'rb')), seed=a.seed, log=log)
        for k, v in kw.items(): setattr(F, k, v)
    else:
        F = FA.FitSigmaE(wins, B, se0=a.se0, seed=a.seed, log=log, **kw)
        log(f'init {time.time() - t0:.0f}s, curvature {F.Hraw:.1f}, posterior sd {F.post_sd:.3f}, peak memory {peak_gb():.2f} GB')
    for w in wins: w.pop('Y', None)                                                          # data now live in the samplers
    if peak_gb() > a.mem_gb:
        log(f'peak memory {peak_gb():.2f} GB > --mem-gb {a.mem_gb}: stop (use fewer scans per site or run the routes one after the other)'); return
    def save():
        st = F.state(); pickle.dump(st, open(ck + '.tmp', 'wb')); os.replace(ck + '.tmp', ck)
        json.dump(dict(route=a.route, b=B, tau_t=FA.TAU_T, sigma_e_hat=F.sigma_e_hat(), report=F.report, trace=F.trace, done=F.done,
                       windows=man['windows'] if man else [dict(w['meta'], weight=round(w['weight'], 6)) for w in wins]),
                  open(base + '.json', 'w'), indent=1)
    while not F.done:
        F.step()
        if F.k % a.ckpt_every == 0 or F.done:
            save(); log(f'it {F.k} sigma_e {F.trace[-1]["sigma_e"]} g {F.trace[-1]["g"]} {F.trace[-1]["sec"]}s/it, peak {peak_gb():.2f} GB, report {F.report}')
    save()
    log(f'=== done: sigma_e_hat {F.sigma_e_hat():.4f}, report {F.report}, total {(time.time() - t0) / 60:.0f} min, end {time.strftime("%F %T")}')


if __name__ == '__main__':
    main()
