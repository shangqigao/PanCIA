"""Stage 2, graph v17 (22 Dec 2026; started as design v7, 20 Dec) on REAL training windows; one route (ID or OOD) per process.
Appearance: one Student-t for the accepted tumour (outline core), a fixed mixture of background classes (region.py). The option --wd of 21-22 Dec
(edge evidence d_vw) was removed with that branch of the graph; its runs are v8fit_<route>_wd<w_d>.* (code in PanCIA/_to_delete/2026-12-22/).
Model (pancia_kb/stage2/fieldS.py): a_v = Phi^-1(pi_v) + s (P xi)_v + n_v on the solve region R = {pi >= 0.02}; pi is the prior of a TRUE tumour
(user, 1 Nov and 20 Dec): no recalibration on all accepted groups (alpha = 0, beta = 1). Smooth field xi on the ~5 mm control grid; expert link
with sigma_e = 0.25, tau_t = 0.3 fixed; fixed appearance classes (region.py), evidence weight w.
Training and scoring are CONDITIONAL ON THE TRUE ACCEPTED GROUPS (group truth T of the stage-1 decision table): the prior and the outline of a
window are those of its true groups; the range {pi_L >= 0.02} of every other accepted group (false, or outside the scope of the expert
labels) is hidden; windows without a true group are skipped.
Steps: (1) reference: per-voxel log score of pi as is, and (diagnostic only, not used) the probit calibration on these windows;
       (2) s by FitS (root of the equilibrium score) at w = 0 on the training scans;
       (3) for every w of --ws, on the scoring scans (inference without labels): per-voxel expert-predictive log score and Brier score,
           volume PIT and spread, the share of discordant neighbour pairs of predictive samples (labels t and tumour S).
Scans: v1 + v2 + v4 only (the lprior cache lists; never v3), setting BP+VT; per site the first --n-site scans with a usable window train, the
next --n-eval score. Weights: per-voxel mean within a scan, scans equal within a site, sites equal.
Resumable: rerun the same command. Output: <out>/bfield/v7fit_<route>.json, .log, .manifest.json, .ckpt.pkl.
--prior g2 (21 Dec): the spatial prior with the relative thickness of the outline (validation_g2/folds); same scans as the v7 run; outputs
v8fit_<route>.*; everything else as v7.
Only sizes, timings, fitted scalars and scores are written (scan identifiers of the public training sets in the manifest).
Usage: python s2s_fit.py --route ID [--ws 0,0.002,0.005,0.01] [--n-site 2] [--n-eval 2] [--quick] [--only ds/case,...]"""
import os, sys, json, time, zlib, argparse, glob, pickle, resource, gc
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import fieldA as FA, fieldS as FS, region as RG, paths              # noqa: E402
from scipy.special import ndtri, log_ndtr                                               # noqa: E402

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
                fit = json.load(open(os.path.join(paths.out_dir('validation_g2', 'folds') if a.prior == 'g2' else paths.out_dir('validation_g', 'folds_nov3'), f'fit_{site}.json')))
                assert len(fit['eta']) == (29 if a.prior == 'g2' else 28), (a.prior, len(fit['eta']))
                gg = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
                s1 = BW.load_stage1(kb, ds, case, a.setting, a.route, c[(c.ds == ds) & (c.case == case)], gg)
                if s1 is None: log(f'  {ds}/{case}: no accepted group, next scan'); continue
                E = SB.expert(ds, case, tuple(s1['shape']))
                if E is None: log(f'  {ds}/{case}: no expert labels, next scan'); continue
                acc = gg[(gg['mode'] == a.setting) & (gg.dec_det == 'accepted')]; truth = {str(r_.group): str(r_.truth) for r_ in acc.itertuples()}
                ws = BW.windows(s1, fit, E, SB, truth=truth)
            except Exception as e:
                log(f'  {ds}/{case}: error {type(e).__name__}: {e}, next scan'); continue
            mine = []
            for j, w in enumerate(ws):
                real = [v == 'T' for v in w['meta']['truth']]
                if not any(real): log(f'  {ds}/{case} c{j}: no true accepted group ({w["meta"]["truth"]}), skipped'); continue
                try: r = RG.build(w, real=real)
                except Exception as e: log(f'  {ds}/{case} c{j}: region build failed ({type(e).__name__}: {e}), skipped'); continue
                if r is None: log(f'  {ds}/{case} c{j}: no region / no anchor pool, skipped'); continue
                mt = r['meta']; sp = tuple(float(v) for v in r['sp'])
                if not mt['expert_in_region']: log(f'  {ds}/{case} c{j}: no expert tumour in the region ({mt["expert_outside_region"]} outside), skipped'); continue
                LT, LB = RG.evidence(r)
                mine.append(dict(pi=np.asarray(r['pi'], np.float64), coords=r['coords'], sp=sp, LT=LT, LB=LB, t=np.asarray(r['t'], bool),
                                 edges=(np.asarray(r['edges'][0]), np.asarray(r['edges'][1])), CE=FA.CoarseEps(r['coords'], sp),
                                 meta=dict(site=site, scan=f'{ds}/{case}', cluster=j, n=int(mt['n']), n_full=int(mt['n_window']), sp=list(sp),
                                           outline=mt['outline'], core=mt['core'], K=mt['K_fit'], n_bg=len(mt['classes']),
                                           expert_in=mt['expert_in_region'], expert_out=mt['expert_outside_region'], truth=list(w['meta']['truth']),
                                           n_real=mt['n_real'], hidden=mt['hidden'])))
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


def marginal_ref(wins, al_m=0.0, be_m=1.0):
    """weighted per-voxel log score of P(t = 1) = Phi(al_m + be_m Phi^-1(pi)) (al_m = 0, be_m = 1: pi as is)"""
    tot = 0.0
    for w in wins:
        q = al_m + be_m * ndtri(np.clip(w['pi'], 1e-9, 1 - 1e-9)); t = w['t']
        tot += w['weight'] * float(np.where(t, log_ndtr(q), log_ndtr(-q)).mean())
    return tot


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', required=True); ap.add_argument('--setting', default='BP+VT')
    ap.add_argument('--ws', default='0,0.002,0.005,0.01'); ap.add_argument('--n-site', type=int, default=2); ap.add_argument('--n-eval', type=int, default=2)
    ap.add_argument('--s0', type=float, default=0.95); ap.add_argument('--mem-gb', type=float, default=7.5)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--quick', action='store_true', help='tiny settings (wiring test)')
    ap.add_argument('--only', default=None); ap.add_argument('--tag', default='')
    ap.add_argument('--prior', default='g', choices=('g', 'g2'), help='spatial prior: g = interface g (v7 run); g2 = with the relative thickness of the outline (21 Dec; outputs v8fit_*)')
    a = ap.parse_args(); WS = [float(v) for v in a.ws.split(',')]
    O = paths.out_dir('bfield'); VER = 'v8' if a.prior == 'g2' else 'v7'; base = os.path.join(O, f'{VER}fit_{a.route}{a.tag}')
    logf = open(base + '.log', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    t0 = time.time(); man_p = base + '.manifest.json'; res_p = base + '.json'; ck = base + '.ckpt.pkl'
    resume = os.path.exists(man_p)
    log(f'=== {VER} fit (spatial prior {a.prior}), route {a.route}, setting {a.setting}, sigma_e = {FS.SIGMA_E}, tau_t = {FA.TAU_T}, region pi >= {RG.PI_MIN}, w grid {WS}, n-site {a.n_site}, '
        f'n-eval {a.n_eval}{" (resume)" if resume else ""}{" QUICK" if a.quick else ""}, start {time.strftime("%F %T")}')
    man = json.load(open(man_p)) if resume else None
    picks0 = man['picks'] if resume else None
    v7m = os.path.join(O, f'v7fit_{a.route}{a.tag}.manifest.json')
    if picks0 is None and a.prior == 'g2' and os.path.exists(v7m) and not a.only:
        picks0 = json.load(open(v7m))['picks']; log('scans: the same training and scoring scans as the v7 run (its manifest)')
    train, evalw, picks = build_windows(a, picks0, log)
    if not train: log('no training windows; stop'); return
    log(f'train: {len(train)} windows / {len(picks["train"])} scans / {len({w["meta"]["site"] for w in train})} sites, {sum(w["meta"]["n"] for w in train)} voxels, '
        f'{sum(w["CE"].m for w in train)} control points; eval: {len(evalw)} windows / {len(picks["eval"])} scans, {sum(w["meta"]["n"] for w in evalw)} voxels; '
        f'load {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB')
    if not resume:
        json.dump(dict(route=a.route, setting=a.setting, sigma_e=FS.SIGMA_E, tau_t=FA.TAU_T, pi_min=RG.PI_MIN, ws=WS, picks=picks,
                       windows=[dict(w['meta'], weight=round(w['weight'], 6), control=int(w['CE'].m)) for w in train + evalw]), open(man_p, 'w'), indent=1)
    res = json.load(open(res_p)) if os.path.exists(res_p) else {}
    def dump(): json.dump(res, open(res_p, 'w'), indent=1)
    # (1) calibration
    if 'calibration' not in res:
        al_d, be_d, rep = FS.probit_calibration(train)
        res['calibration'] = dict(alpha_diag=al_d, beta_diag=be_d, **rep, train_logscore_pi=marginal_ref(train), eval_logscore_pi=marginal_ref(evalw) if evalw else None,
                                  eval_logscore_calibrated=marginal_ref(evalw, rep['alpha_marginal'], rep['beta_marginal']) if evalw else None); dump()
    C = res['calibration']; al, be = 0.0, 1.0                           # pi is used as it is (prior of a true tumour)
    kk = float(np.sqrt(1 + FS.SIGMA_E ** 2 + FA.TAU_T ** 2)); C['eval_logscore_model_exact_w0'] = marginal_ref(evalw, 0.0, 1.0 / kk) if evalw else None; dump()
    log(f'pi used as is (alpha 0, beta 1). Diagnostic calibration on these windows (not used): alpha {C["alpha_diag"]:.3f}, beta {C["beta_diag"]:.3f}; '
        f'scoring scans, per-voxel log score: pi as is {C["eval_logscore_pi"]:.4f}, model at w = 0 (exact) {C["eval_logscore_model_exact_w0"]:.4f}, '
        f'diagnostic calibration {C["eval_logscore_calibrated"]:.4f}')
    # (2) s at w = 0
    if not res.get('fit', {}).get('done'):
        kw = dict(sweeps=6, burn=4, burn0=6, max_evals=3) if a.quick else {}
        if os.path.exists(ck):
            F = FS.FitS.from_state(train, pickle.load(open(ck, 'rb')), seed=a.seed, log=log)
        else:
            t1 = time.time(); F = FS.FitS(train, al, be, s0=a.s0, w=0.0, seed=a.seed, log=log, **kw); log(f'init {time.time() - t1:.0f}s, peak {peak_gb():.2f} GB')
        if peak_gb() > a.mem_gb: log(f'peak memory {peak_gb():.2f} GB > --mem-gb {a.mem_gb}: stop'); return
        def save():
            pickle.dump(F.state(), open(ck + '.tmp', 'wb')); os.replace(ck + '.tmp', ck); res['fit'] = dict(evals=F.evals, done=False); dump()
        save(); t1 = time.time(); F.run(log=log, save=save)
        res['fit'] = dict(s_hat=F.s_hat(), report=F.report, evals=F.evals, done=True, minutes=round((time.time() - t1) / 60, 1)); dump(); del F; gc.collect()
    s_hat = res['fit']['s_hat']; log(f'fit: s_hat {s_hat:.4f} (tau {np.sqrt(1 - s_hat ** 2):.3f}), report {res["fit"]["report"]}')
    # (3) scores on the scoring scans
    skw = dict(sweeps=8, burn=6, n_samples=4) if a.quick else dict(sweeps=300, burn=80, n_samples=30)
    res.setdefault('scores', {})
    for ew in WS:
        key = f'{ew:g}'
        if key in res['scores']: log(f'w = {key}: scored already ({res["scores"][key]["score"]:.4f})'); continue
        t1 = time.time(); per = []
        for j, w in enumerate(evalw):
            r = FS.predictive(w, al, be, s_hat, w=ew, seed=500 + j, edges=w['edges'], **skw); per.append(dict(r, site=w['meta']['site'], scan=w['meta']['scan'], weight=w['weight']))
        def wm(k): return float(sum(p['weight'] * p[k] for p in per))
        by_site = {s: float(sum(p['weight'] * p['score'] for p in per if p['site'] == s) / max(sum(p['weight'] for p in per if p['site'] == s), 1e-300)) for s in sorted({p['site'] for p in per})}
        res['scores'][key] = dict(w=ew, score=wm('score'), brier=wm('brier'), disc_pred=wm('disc_pred'), disc_S=wm('disc_S'), disc_expert=wm('disc_expert'),
                                  vol_cv_median=float(np.median([p['vol_pred_sd'] / max(p['vol_pred_mean'], 1) for p in per])),
                                  vol_ratio_median=float(np.median([p['vol_pred_mean'] / max(p['vol_expert'], 1) for p in per])),
                                  vol_pit=[round(p['vol_pit'], 3) for p in per], score_by_site=by_site, eval=per); dump()
        S = res['scores'][key]
        log(f'w = {key}: log score {S["score"]:.4f}, Brier {S["brier"]:.4f}, discordant pairs: label samples {S["disc_pred"]:.3f}, tumour samples {S["disc_S"]:.3f}, expert {S["disc_expert"]:.3f}, '
            f'predicted / expert volume (median) {S["vol_ratio_median"]:.2f}, volume CV within a window (median) {S["vol_cv_median"]:.3f}, '
            f'volume PIT in (0.1, 0.9): {np.mean([(0.1 < v < 0.9) for v in S["vol_pit"]]):.2f} ({time.time() - t1:.0f}s)')
    if res['scores']:
        best = max(res['scores'], key=lambda k: res['scores'][k]['score'])
        log('=== summary: ' + '; '.join(f'w {k}: {v["score"]:.4f}' for k, v in res['scores'].items()) + f' -> best w = {best}; references: pi as is {C["eval_logscore_pi"]:.4f}, model at w = 0 exact {C["eval_logscore_model_exact_w0"]:.4f}')
    log(f'=== done, total {(time.time() - t0) / 60:.0f} min, end {time.strftime("%F %T")}')


if __name__ == '__main__':
    main()
