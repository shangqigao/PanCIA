"""Stage 2, simplified design v5 (18 Dec 2026): evidence weight w on a grid, sigma_e by MAP for each w, on REAL training windows.
One route (ID or OOD) per process; b = 0.12, tau_t = 0.3, setting BP+VT. Per window: solve region R = {pi >= 0.02}, fixed background
classes anchored 5-35 mm outside, tumour components anchored on the outline core (pancia_kb/stage2/region.py); the tumour-vs-background
evidence is weighted by w.
Scans: v1 + v2 + v4 only (the lprior cache lists; never v3). Per site, in the fixed cache order: the first --n-site scans with a usable
window train sigma_e, the next --n-eval score. For every w of --ws: fit sigma_e (FitSigmaE), then the expert-predictive log score on
the scoring scans at (w, sigma_e-hat); sites equal, scans equal within a site, per-voxel mean within a scan.
Resumable: rerun the same command (finished w are skipped; a running fit continues from its checkpoint).
Output: <out>/bfield/v5fit_<route>.json (per w: sigma_e_hat, report, score, per-site scores), .log, .manifest.json, _w<w>.ckpt.pkl.
Only sizes, timings, fitted scalars and scores are written (scan identifiers of the public training sets in the manifest).
Usage: python s2b_fit_v5.py --route ID [--ws 0,0.01,0.03,0.1] [--n-site 2] [--n-eval 2] [--quick] [--only ds/case,...]"""
import os, sys, json, time, zlib, argparse, glob, pickle, resource, gc
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import fieldA as FA, region as RG, paths                          # noqa: E402

B = 0.12


def peak_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 30 if sys.platform == 'darwin' else r / 2 ** 20                   # bytes on macOS, kB on Linux


def build_windows(a, picks_fixed, log):
    """region windows of the picked scans. picks_fixed: dict(train=[(ds, case)], eval=[...]) to reuse on resume, else chosen here.
    Returns train windows, eval windows, picks"""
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
        cand = {None: [tuple(p) for p in picks_fixed['train'] + picks_fixed['eval']]}
        role_fixed = {tuple(p): 'train' for p in picks_fixed['train']}; role_fixed.update({tuple(p): 'eval' for p in picks_fixed['eval']})
    wins, picks = [], dict(train=[], eval=[])
    for site_key, lst in cand.items():
        got = 0
        for ds, case in lst:
            if picks_fixed is None and site_key is not None and got >= a.n_site + a.n_eval: break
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
                try: r = RG.build(w)
                except Exception as e: log(f'  {ds}/{case} c{j}: region build failed ({type(e).__name__}: {e}), skipped'); continue
                if r is None: log(f'  {ds}/{case} c{j}: no region / no anchor pool, skipped'); continue
                mt = r['meta']; sp = tuple(float(v) for v in r['sp'])
                if not mt['expert_in_region']: log(f'  {ds}/{case} c{j}: no expert tumour in the region ({mt["expert_outside_region"]} outside), skipped'); continue
                mine.append(dict(Y=r['Y'], pi=r['pi'], coords=r['coords'], types=r['types'], allowed=r['allowed'], tp=None, bps=None, edges=r['edges'],
                                 nu=r['nu'], K=r['K'], alpha0=r['alpha0'], t=np.asarray(r['t'], bool), sp=sp, bg_fixed=r['bg_fixed'],
                                 lam_fixed=r['lam_fixed'], tum_fixed=r['tum_fixed'], rho_fixed=r['rho_fixed'],
                                 meta=dict(site=site, scan=f'{ds}/{case}', cluster=j, n=int(mt['n']), n_full=int(mt['n_window']), sp=list(sp),
                                           outline=mt['outline'], core=mt['core'], K=mt['K_fit'], n_bg=len(mt['classes']),
                                           expert_in=mt['expert_in_region'], expert_out=mt['expert_outside_region'])))
            if not mine: log(f'  {ds}/{case}: no usable window, next scan'); continue
            role = role_fixed[(ds, case)] if picks_fixed is not None else ('train' if got < a.n_site else 'eval')
            for m in mine: m['meta']['role'] = role
            wins += mine; picks[role].append((ds, case)); got += 1
            log(f'  {site} {ds}/{case} [{role}]: {len(mine)} window(s), region voxels {[m["meta"]["n"] for m in mine]} (window {[m["meta"]["n_full"] for m in mine]}), '
                f'K {[m["meta"]["K"] for m in mine]}, background classes {[m["meta"]["n_bg"] for m in mine]}')
            del s1, E; gc.collect()
    # weights (within each role): per-voxel mean within a scan, scans equal within a site, sites equal
    out = {}
    for role in ('train', 'eval'):
        W = [w for w in wins if w['meta']['role'] == role]; sites = sorted({w['meta']['site'] for w in W})
        for w in W:
            s = w['meta']['site']; scans = sorted({x['meta']['scan'] for x in W if x['meta']['site'] == s})
            n_scan = sum(x['meta']['n'] for x in W if x['meta']['scan'] == w['meta']['scan'])
            w['weight'] = (1 / len(sites)) * (1 / len(scans)) * (w['meta']['n'] / n_scan)
        out[role] = W
    return out['train'], out['eval'], picks


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', required=True); ap.add_argument('--setting', default='BP+VT')
    ap.add_argument('--ws', default='0,0.01,0.03,0.1'); ap.add_argument('--n-site', type=int, default=2); ap.add_argument('--n-eval', type=int, default=2)
    ap.add_argument('--se0', type=float, default=0.5); ap.add_argument('--mem-gb', type=float, default=7.5); ap.add_argument('--ckpt-every', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--quick', action='store_true', help='tiny settings (wiring test)')
    ap.add_argument('--only', default=None); ap.add_argument('--tag', default='')
    a = ap.parse_args(); WS = [float(v) for v in a.ws.split(',')]
    O = paths.out_dir('bfield'); base = os.path.join(O, f'v5fit_{a.route}{a.tag}')
    logf = open(base + '.log', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    t0 = time.time(); man_p = base + '.manifest.json'; res_p = base + '.json'
    resume = os.path.exists(man_p)
    log(f'=== v5 fit, route {a.route}, setting {a.setting}, b = {B}, tau_t = {FA.TAU_T}, region pi >= {RG.PI_MIN}, w grid {WS}, n-site {a.n_site}, '
        f'n-eval {a.n_eval}{" (resume)" if resume else ""}{" QUICK" if a.quick else ""}, start {time.strftime("%F %T")}')
    man = json.load(open(man_p)) if resume else None
    train, evalw, picks = build_windows(a, man['picks'] if resume else None, log)
    if not train: log('no training windows; stop'); return
    log(f'train: {len(train)} windows / {len(picks["train"])} scans / {len({w["meta"]["site"] for w in train})} sites, {sum(w["meta"]["n"] for w in train)} voxels; '
        f'eval: {len(evalw)} windows / {len(picks["eval"])} scans, {sum(w["meta"]["n"] for w in evalw)} voxels; load {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB')
    if not resume:
        json.dump(dict(route=a.route, setting=a.setting, b=B, tau_t=FA.TAU_T, pi_min=RG.PI_MIN, ws=WS, picks=picks,
                       windows=[dict(w['meta'], weight=round(w['weight'], 6)) for w in train + evalw]), open(man_p, 'w'), indent=1)
    res = json.load(open(res_p)) if os.path.exists(res_p) else {}
    kw = dict(burn=4, pilot=3, k0=3, fd_sweeps=3, min_avg=4, max_iters=5, pc_every=2) if a.quick else {}
    skw = dict(sweeps=6, burn=4, pilot=3) if a.quick else {}
    for ew in WS:
        key = f'{ew:g}'
        if res.get(key, {}).get('score') is not None: log(f'w = {key}: done already (sigma_e {res[key]["sigma_e_hat"]:.4f}, score {res[key]["score"]:.4f})'); continue
        for w in train + evalw: w['ew'] = ew
        ck = f'{base}_w{key}.ckpt.pkl'; t1 = time.time()
        if res.get(key, {}).get('done'):
            se_hat = res[key]['sigma_e_hat']
        else:
            if os.path.exists(ck):
                F = FA.FitSigmaE.from_state(train, pickle.load(open(ck, 'rb')), seed=a.seed, log=log)
                for k, v in kw.items(): setattr(F, k, v)
            else:
                log(f'--- w = {key}: fit sigma_e from {a.se0}')
                F = FA.FitSigmaE(train, B, se0=a.se0, seed=a.seed, log=log, **kw)
                log(f'init {time.time() - t1:.0f}s, curvature {F.Hraw:.1f}, posterior sd {F.post_sd:.3f}, peak {peak_gb():.2f} GB')
            if peak_gb() > a.mem_gb: log(f'peak memory {peak_gb():.2f} GB > --mem-gb {a.mem_gb}: stop'); return
            def save():
                pickle.dump(F.state(), open(ck + '.tmp', 'wb')); os.replace(ck + '.tmp', ck)
                res[key] = dict(w=ew, sigma_e_hat=F.sigma_e_hat(), report=F.report, trace=F.trace, done=F.done); json.dump(res, open(res_p, 'w'), indent=1)
            while not F.done:
                F.step()
                if F.k % a.ckpt_every == 0 or F.done:
                    save(); log(f'it {F.k} sigma_e {F.trace[-1]["sigma_e"]} g {F.trace[-1]["g"]} {F.trace[-1]["sec"]}s/it, report {F.report}')
            save(); se_hat = F.sigma_e_hat(); del F; gc.collect()
            log(f'w = {key}: sigma_e_hat {se_hat:.4f} ({res[key]["report"].get("stop")}), {(time.time() - t1) / 60:.0f} min')
        if res[key]['report'].get('stop') == 'diverged': res[key]['score'] = float('nan'); json.dump(res, open(res_p, 'w'), indent=1); continue
        # expert-predictive log score on the scoring scans
        per = []; t2 = time.time()
        for j, w in enumerate(evalw):
            r = FA.predictive_score(w, B, se_hat, seed=500 + j, **skw); per.append(dict(r, site=w['meta']['site'], scan=w['meta']['scan'], weight=w['weight']))
        sc = float(sum(p['weight'] * p['score'] for p in per)) if per else float('nan')
        by_site = {s: float(sum(p['weight'] * p['score'] for p in per if p['site'] == s) / max(sum(p['weight'] for p in per if p['site'] == s), 1e-300)) for s in sorted({p['site'] for p in per})}
        res[key].update(score=sc, score_by_site=by_site, eval=per); json.dump(res, open(res_p, 'w'), indent=1)
        log(f'w = {key}: expert-predictive score {sc:.4f} on {len(per)} windows ({time.time() - t2:.0f}s); by site {({k: round(v, 3) for k, v in by_site.items()})}')
    ok = {k: v for k, v in res.items() if v.get('score') is not None and v['score'] == v['score']}
    if ok:
        best = max(ok, key=lambda k: ok[k]['score'])
        log('=== summary: ' + '; '.join(f'w {k}: sigma_e {v["sigma_e_hat"]:.3f}, score {v["score"]:.4f}' for k, v in ok.items()) + f' -> best w = {best}')
    log(f'=== done, total {(time.time() - t0) / 60:.0f} min, end {time.strftime("%F %T")}')


if __name__ == '__main__':
    main()
