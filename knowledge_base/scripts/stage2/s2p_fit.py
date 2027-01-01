"""Learned delta prior, P1 fit (claude/stage2_learned_delta_prior_plan_2026-12-06.md; 5 mm control grid, decided 7 Dec 2026).
Model and objective: pancia_kb/stage2/lprior.py (Gaussian variational bound, window_elbo). Data: the window cache of s2p_build.py (stage2/lprior/cache/<route>/...).

  subsample  per site the first --n-site scans (default 30) in the cache's fixed order (crc32 of ds/case) among the scans of the route
             whose cache is complete (done list); all settings and all clusters of those scans
  weights    per-voxel mean within a scan x setting (clusters pooled), settings share a scan, scans equal within a site, sites equal
  fit        Adam on the constrained parameterisation of theta (lprior.Params.to_model: s(r) unimodal with its maximum at the
             outline, territory offsets <= 0) with minibatches of windows (unbiased weighted gradient), --steps (default 300), cosine-decayed rate, Polyak
             average of the last quarter; warm starts of c* kept per window; --workers processes
  folds      --fold all (fit on every site) or --fold <site> (fit without it; the held-out site is scored per voxel); --init-from a fit json
  stages     --stage a: s(x), eps(r), kappa (m = 0)  |  --stage c: also m(x) outside the band B = {r: eps(r) >= max eps / 2} of the
             stage-a fit of the same route and fold (--band-from), theta started from that fit
Outputs: stage2/lprior/fits/<route>/<stage>_<fold>.json (theta, curves, objective on the fit set and the held-out site, trace).
--d1: report of D1 (expert tumour in windows not matched to the cluster's true lesions) per route, site, setting and distance.
Usage: python s2p_fit.py --route ID --stage a --fold all [--workers 3] [--tag _pilot]      python s2p_fit.py --d1 | --report"""
import os, sys, json, time, glob, zlib, argparse
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from pancia_kb.stage2 import paths, lprior as LP                                       # noqa: E402
from scipy.special import expit                                                       # noqa: E402

CACHE = lambda: paths.out_dir('lprior', 'cache')
R_GRID = np.arange(-20.0, 41.0, 1.0)


# ---------------------------------------------------------------------------------------------------------------------- data
def n_roi_of(path):
    """voxels of a cached window inside the fit region (r <= R_MAX)"""
    with np.load(path) as z:
        return int((z['roi'] & (z['r'] <= R_MAX)).sum())


def window_list(route, n_site):
    done = set()
    for f in glob.glob(os.path.join(CACHE(), f'done_{route}*.txt')): done |= set(open(f).read().split())
    rows = []
    for f in glob.glob(os.path.join(CACHE(), route, '*', '*', '*.npz')):
        st, ds = f.split(os.sep)[-3], f.split(os.sep)[-2]; case = os.path.basename(f).rsplit('__c', 1)[0]
        if f'{ds}/{case}' not in done: continue
        rows.append(dict(path=f, setting=st, ds=ds, case=case))
    D = pd.DataFrame(rows)
    if D.empty: return D
    from pancia_kb.stage2 import expert as EX
    D['site'] = D.ds.map(EX.SITE_OF); D['scan'] = D.ds + '/' + D.case
    D['rank'] = D.scan.map(lambda k: zlib.crc32(k.encode()))
    keep = []
    for s, Ds in D.groupby('site'):
        keep += sorted(Ds.scan.unique(), key=lambda k: (zlib.crc32(k.encode()), k))[:n_site]
    D = D[D.scan.isin(keep)].copy()
    D['n_roi'] = [n_roi_of(p) for p in D.path]                       # voxels of the fit region (r <= R_MAX)
    # weights: per voxel within scan x setting; settings share a scan; scans equal within site; sites equal
    D['w'] = 1.0 / D.groupby(['scan', 'setting']).n_roi.transform('sum')
    D['w'] /= D.groupby('scan').setting.transform('nunique')
    D['w'] /= D.groupby('site').scan.transform('nunique')
    D['w'] /= D.site.nunique()                                        # sum_i w_i n_i = 1: the objective is a per-voxel mean
    return D.reset_index(drop=True)


R_MAX = 40.0          # 8 Dec: voxels farther than R_MAX mm from the outline are left out of the fit (beyond the last knot, 30 mm, the
                      # bases are constant and the simulation showed that labels there carry almost no information on the prior; this
                      # halves the voxels overall and cuts the largest windows (whole host organs) 3-4x)


def load_window(path, band=None):
    z = np.load(path); meta = json.loads(str(z['meta']))
    roi = z['roi'] & (z['r'] <= R_MAX)
    idx = np.argwhere(roi)
    r = z['r'][roi].astype(np.float64)
    b = None if band is None else (r >= band[0]) & (r <= band[1])
    return LP.Window(z['pi'][roi].astype(np.float64), r, z['terr'][roi], (z['tl'][roi] > 0).astype(np.float64), idx, meta['sp'],
                     band=b, key=path)


# ---------------------------------------------------------------------------------------------------------------------- workers
def _warm_file(warm_dir, path):
    return os.path.join(warm_dir, f'{zlib.crc32(path.encode()):08x}.npz')


def _work(args):
    """one window: variational objective (and gradient) at theta; warm starts (mu, lam) read from / written to warm_dir"""
    path, th, use_m, band, warm_dir, grad = args
    par = LP.Params(use_m=use_m)
    w = load_window(path, band)
    wf = _warm_file(warm_dir, path)
    if os.path.exists(wf):
        try:
            z = np.load(wf)
            if len(z['c']) == w.nc and len(z['lam']) == w.n: w.c = z['c'].astype(np.float64); w.lam = z['lam'].astype(np.float64)
        except Exception:
            pass
    J, G = LP.window_elbo(w, np.asarray(th), par, grad=grad)
    tmp = wf + f'.{os.getpid()}.tmp.npz'
    np.savez(tmp, c=w.c, lam=w.lam.astype(np.float32)); os.replace(tmp, wf)
    return path, J, G, w.n


def curves(th, par):
    beta, gamma, lk, alpha = par.split(th)
    Br = LP.hat_basis(R_GRID); out = dict(r=R_GRID.tolist())
    for j, nm in enumerate(['host', 'other_organ', 'outside']):
        off = 0.0 if j == 0 else beta[par.nk + j - 1]
        out[f's_{nm}'] = np.exp(Br @ beta[:par.nk] + off).round(4).tolist()
    out['eps'] = (0.5 * expit(Br @ gamma)).round(4).tolist()
    out['kappa'] = float(np.exp(lk))
    if par.use_m: out['m'] = (Br @ alpha).round(4).tolist()
    return out


def band_of(fit):
    """B = {r : eps(r) >= max eps / 2} from a stage-a fit (contiguous range around the maximum)"""
    r = np.array(fit['curves']['r']); e = np.array(fit['curves']['eps']); k = int(np.argmax(e)); half = e[k] / 2
    lo = k
    while lo > 0 and e[lo - 1] >= half: lo -= 1
    hi = k
    while hi < len(e) - 1 and e[hi + 1] >= half: hi += 1
    return float(r[lo]), float(r[hi])


def evaluate(pool, D, th, use_m, band, warm):
    res = pool.map(_work, [(p, th, use_m, band, warm, False) for p in D.path])
    J = {p: j for p, j, _, n in res}
    D = D.assign(J=D.path.map(J))
    per_vox = float((D.w * D.J).sum())                                  # weights already include 1 / voxels of the scan x setting
    by_site = {s: float((x.w * x.J).sum() / (x.w * x.n_roi).sum()) for s, x in D.groupby('site')}
    return per_vox, by_site


def fit(a):
    par = LP.Params(use_m=(a.stage == 'c'))
    D = window_list(a.route, a.n_site)
    if D.empty: sys.exit('no cached windows')
    Dfit = D if a.fold == 'all' else D[D.site != a.fold].copy()
    Dout = None if a.fold == 'all' else D[D.site == a.fold].copy()
    if a.fold != 'all':                                                 # re-normalise: sum_i w_i n_i = 1 (per-voxel mean) in each part
        Dfit['w'] = Dfit.w / (Dfit.w * Dfit.n_roi).sum()
        Dout['w'] = Dout.w / (Dout.w * Dout.n_roi).sum()
    band = None; th = par.init()
    if a.stage == 'c':
        src = json.load(open(a.band_from or os.path.join(paths.out_dir('lprior', 'fits', a.route), f'a_{a.fold}.json')))
        band = band_of(src); th[:len(src['theta'])] = src['theta']
    if a.init_from:                                                       # warm start of theta (e.g. a fold fit from the all-sites fit)
        src = json.load(open(a.init_from)); n0 = min(len(src['theta']), par.n); th[:n0] = src['theta'][:n0]
    warm = paths.out_dir('lprior', 'warm', a.route, a.stage)              # (mu, lam) warm starts per window, shared across folds
    rng = np.random.default_rng(zlib.crc32(f'{a.route}{a.stage}{a.fold}'.encode()))
    p = (Dfit.w * Dfit.n_roi).values; p = p / p.sum(); trace = []; avg = []; t0 = time.time()   # each scan x setting in proportion to its weight
    m_ = np.zeros(par.n); v_ = np.zeros(par.n)
    u = par.from_model(th)                                              # constrained parameterisation (unimodal s, offsets <= 0)
    with Pool(a.workers) as pool:
        for it in range(1, a.steps + 1):
            pick = rng.choice(len(Dfit), size=a.batch, replace=True, p=p)  # importance by weight -> plain mean of per-voxel gradients
            th, Jac = par.to_model(u)
            jobs = [(Dfit.path.iloc[i], th.tolist(), par.use_m, band, warm, True) for i in pick]
            res = pool.map(_work, jobs)
            G = np.zeros(par.n); Jb = 0.0
            for (path, J, g, n), i in zip(res, pick):
                # windows drawn with probability p_i: g_i w_i / p_i is unbiased for the objective's gradient sum_i w_i g_i
                scale = Dfit.w.iloc[i] / p[i]
                G += g * scale / a.batch; Jb += J * scale / a.batch
            G = Jac.T @ G
            lr = a.lr * 0.5 * (1 + np.cos(np.pi * it / a.steps))
            m_ = 0.9 * m_ + 0.1 * G; v_ = 0.999 * v_ + 0.001 * G * G
            u = u + lr * (m_ / (1 - 0.9 ** it)) / (np.sqrt(v_ / (1 - 0.999 ** it)) + 1e-8)
            th = par.to_model(u)[0]
            if it > 0.75 * a.steps: avg.append(th.copy())               # the constraint set is convex: the average satisfies it
            trace.append(dict(it=it, J_batch=round(Jb, 6), sec=round(time.time() - t0, 1)))
            if it % 10 == 0 or it <= 3: print(f'{a.route} {a.stage} {a.fold} step {it}/{a.steps} J_batch {Jb:.5f} {time.time() - t0:.0f}s', flush=True)
        th_f = np.mean(avg, 0) if avg else th
        # the full fit set is scored only for the all-sites fit (it is the expensive pass); a fold scores its held-out site
        J_fit, J_fit_site = evaluate(pool, Dfit, th_f.tolist(), par.use_m, band, warm) if a.fold == 'all' else (None, None)
        J_out = evaluate(pool, Dout, th_f.tolist(), par.use_m, band, warm)[0] if Dout is not None else None
    out = dict(route=a.route, stage=a.stage, fold=a.fold, tag=a.tag, n_site=a.n_site, theta=th_f.tolist(), curves=curves(th_f, par), band=band,
               J_fit_per_voxel=J_fit, J_fit_by_site=J_fit_site, J_heldout_per_voxel=J_out, n_windows=len(Dfit),
               scans=int(Dfit.scan.nunique()), sites=sorted(Dfit.site.unique()), hc=LP.HC, knots=LP.KNOTS.tolist(), steps=a.steps,
               batch=a.batch, lr=a.lr, sec=round(time.time() - t0, 1), trace=trace)
    if a.stage == 'a': out['band_B'] = band_of(out)
    f = os.path.join(paths.out_dir('lprior', 'fits', a.route), f'{a.stage}_{a.fold}{a.tag}.json'); json.dump(out, open(f, 'w'), indent=1)
    print('wrote', f, '| J fit', None if J_fit is None else round(J_fit, 5), '| J held out', None if J_out is None else round(J_out, 5), '| kappa', round(out['curves']['kappa'], 2),
          '| band', out.get('band_B', band))


def d1_report():
    rows = []
    for f in glob.glob(os.path.join(CACHE(), '*', '*', '*', '*.npz')):
        z = np.load(f); m = json.loads(str(z['meta'])); roi = z['roi']; tl = z['tl'][roi]; r = z['r'][roi]; v = float(np.prod(m['sp'])) / 1000
        for lab in (1, 2):
            sel = tl == lab
            if not sel.any(): continue
            h = np.histogram(r[sel], bins=[-1e9, 0, 5, 15, 30, 1e9])[0]
            rows.append(dict(route=m['route'], setting=m['setting'], site=m['site'], label=lab, ml=sel.sum() * v,
                             **{f'ml_{k}': x * v for k, x in zip(['in', '0_5', '5_15', '15_30', 'gt30'], h)}))
    D = pd.DataFrame(rows)
    T = D.groupby(['route', 'setting', 'site', 'label']).sum(numeric_only=True).round(1)
    share = (D[D.label == 2].groupby(['route', 'site']).ml.sum() / D.groupby(['route', 'site']).ml.sum()).round(3)
    txt = 'D1: expert tumour volume (ml) in the cached windows; label 1 = matched to a true accepted lesion of the cluster, 2 = other\n' \
          + T.to_string() + '\n\nshare of label 2 by route x site:\n' + share.to_string() + '\n'
    open(os.path.join(paths.out_dir('lprior', 'fits'), 'd1_report.txt'), 'w').write(txt); print(txt)


def report():
    rows = []; out = []
    for f in sorted(glob.glob(os.path.join(paths.out_dir('lprior', 'fits'), '*', '*.json'))):
        F = json.load(open(f))
        rows.append(dict(route=F['route'], stage=F['stage'], fold=F['fold'] + F.get('tag', ''), J_fit=F['J_fit_per_voxel'], J_heldout=F['J_heldout_per_voxel'],
                         kappa=round(F['curves']['kappa'], 2), band=F.get('band_B', F.get('band')), windows=F['n_windows'], min=round(F['sec'] / 60, 1)))
        if F['fold'] == 'all':
            c = F['curves']; F['route'] = F['route'] + F.get('tag', ''); r = np.array(c['r']); sel = np.isin(r, LP.KNOTS)
            T = pd.DataFrame({k: np.array(v)[sel] for k, v in c.items() if isinstance(v, list) and k != 'r'}, index=r[sel])
            out.append(f'\n{F["route"]} stage {F["stage"]} (all sites): curves at the knots (r, mm); kappa {c["kappa"]:.2f}; band {F.get("band_B", F.get("band"))}\n'
                       + T.round(3).to_string())
    D = pd.DataFrame(rows)
    txt = 'Learned delta prior fits (per-voxel ELBO; held out = the fold site)\n' + (D.to_string(index=False) if len(D) else '(none)') + '\n' + '\n'.join(out)
    if len(D):
        H = D[D.fold != 'all'].groupby(['route', 'stage']).J_heldout.mean()
        txt += '\n\nmean held-out per-voxel ELBO over the 9 folds:\n' + H.to_string() + '\n'
    open(os.path.join(paths.out_dir('lprior', 'fits'), 'report.txt'), 'w').write(txt); print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--route', choices=('ID', 'OOD')); ap.add_argument('--stage', default='a', choices=('a', 'c'))
    ap.add_argument('--fold', default='all'); ap.add_argument('--n-site', type=int, default=30); ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--batch', type=int, default=16); ap.add_argument('--lr', type=float, default=0.05); ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--band-from', default=None); ap.add_argument('--init-from', default=None); ap.add_argument('--d1', action='store_true'); ap.add_argument('--tag', default=''); ap.add_argument('--report', action='store_true')
    a = ap.parse_args()
    if a.d1: return d1_report()
    if a.report: return report()
    fit(a)


if __name__ == '__main__':
    main()
