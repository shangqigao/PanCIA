"""Stage-2 Bayesian field model: hyperparameters Theta = (sigma_g, a_g, b_g, sigma_h, a_h, b_h) as the MAP of their hierarchical
posterior (claude/stage2_bayesian_field_model_plan_2026-12-08.md section 4), by stochastic-approximation Monte Carlo EM:
  per training window two persistent chains: the posterior with Z clamped to the expert label (gibbs.GibbsField, t given) and the field
  prior without data (gibbs.PriorChain; needed because the factor-product prior has a Theta-dependent normaliser); each iteration a few
  sweeps of both, the gradient of log p(Theta | y, t) from the difference of their sufficient statistics (gibbs.theta_gradient), an
  Adam step on log Theta; Theta-hat = mean of the last third of the iterates (the mode of the stochastic-approximation path).
Modes
  --sim   recovery on simulated windows drawn from the model with a known Theta (no patient data)
  --real  training scans (v1 + v2 + v4; never v3): per site the first --n-site scans in the cache order of the window cache, route
          --route, setting --setting; fold fit without the scan's site for eta / r / NW constants / cell tail weights (folds_nov3)
Outputs: clinical/PanCIA_outputs/stage2/bfield/mcem_<mode>_<route>.json (trace, Theta-hat, timing).
Usage: python s2b_mcem.py --sim [--iters 150]      python s2b_mcem.py --real --route ID [--n-site 2] [--iters 120]"""
import os, sys, json, time, zlib, argparse, glob
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import gibbs as GB, vb, paths                                   # noqa: E402

THETA0 = dict(sigma_g=2.0, a_g=2.0, b_g=0.667, sigma_h=3.0, a_h=2.0, b_h=2.0)


def mcem(wins, theta0, iters, sweeps=2, burn=20, lr=0.03, log=print, seed=0):
    """wins: list of dicts with Y, pi, coords, types, allowed, tp, bps, edges, nu, K, alpha0, t, weight"""
    th = dict(theta0); u = np.log([th[k] for k in GB.THETA_KEYS])
    chains = []
    for i, w in enumerate(wins):
        G = GB.GibbsField(w['Y'], w['pi'], w['coords'], w['types'], w['allowed'], w['tp'], w['bps'], w['edges'], w['nu'], th, K=w['K'],
                          alpha0=w['alpha0'], t=w['t'], seed=seed + i).init(w['Z0'])
        Pc = GB.PriorChain(G.E, G.n, w['K'], th, seed=seed + 1000 + i)
        for _ in range(burn): G.sweep(); Pc.sweep()
        chains.append((G, Pc))
    Ntot = sum(G.n for G, _ in chains); m_ = np.zeros(6); v_ = np.zeros(6); trace = []; t0 = time.time()
    for it in range(1, iters + 1):
        P = dict(d2=0, w=0, lw=0, h2=0, wh=0, lwh=0); Q = dict(P); link = 0.0
        for (G, Pc), w in zip(chains, wins):
            G.set_theta(th, w['pi']); Pc.th = dict(th)
            c = w['weight'] * Ntot / G.n                                       # site / scan weights, per-voxel balance
            for _ in range(sweeps):
                G.sweep(); Pc.sweep()
                sp_, sq_ = GB.field_stats(G), GB.field_stats(Pc)
                for k in P: P[k] += c * sp_[k] / sweeps; Q[k] += c * sq_[k] / sweeps
                link += c * GB.link_stat(G) / sweeps
        g = GB.theta_gradient(P, Q, link, th) / Ntot                              # per voxel scale for a stable step size
        m_ = 0.9 * m_ + 0.1 * g; v_ = 0.999 * v_ + 0.001 * g * g
        u = u + lr * (m_ / (1 - 0.9 ** it)) / (np.sqrt(v_ / (1 - 0.999 ** it)) + 1e-8)
        th = dict(zip(GB.THETA_KEYS, np.exp(u).tolist()))
        trace.append(dict(it=it, theta={k: round(v, 4) for k, v in th.items()}, grad=np.round(g, 5).tolist(), sec=round(time.time() - t0, 1)))
        if it % 5 == 0 or it <= 3: log(f'it {it}/{iters} {trace[-1]["theta"]} {time.time() - t0:.0f}s')
    last = trace[-max(1, iters // 3):]
    hat = {k: float(np.exp(np.mean([np.log(r['theta'][k]) for r in last]))) for k in GB.THETA_KEYS}
    return hat, trace


# ---------------------------------------------------------------------------------------------------------------------- simulation
THETA_TRUE = dict(sigma_g=1.2, a_g=3.0, b_g=1.0, sigma_h=1.5, a_h=3.0, b_h=1.5)


def simulate(seed, theta=THETA_TRUE, shape=(30, 30, 12), sp=(1.0, 1.0, 2.5), K=4):
    """one window drawn from the model: fields from the prior chain (200 sweeps), labels by the threshold links, image from Gaussian
    classes (tumour components -1.5 / 0.5 / 1.5 / 2.5, two background classes 0 / 3.5; sd 0.6); pi a soft sphere"""
    rng = np.random.default_rng(seed)
    ROI = np.ones(shape, bool); coords = np.argwhere(ROI); n = len(coords); edges = vb.build_edges(ROI, sp)
    x = coords * np.array(sp); c0 = np.array(shape) * np.array(sp) / 2 + rng.normal(0, 2, 3); R = rng.uniform(5, 9)
    r = np.sqrt(((x - c0) ** 2).sum(1)) - R; pi = np.clip(1 / (1 + np.exp(r / 2.0)), 1e-4, 1 - 1e-4)
    Pc = GB.PriorChain(edges, n, K, theta, seed=seed + 7)
    for _ in range(200): Pc.sweep()
    from scipy.special import ndtri
    tau = 0.1; mu0 = ndtri(pi) * np.sqrt(theta['sigma_g'] ** 2 + tau ** 2)
    T = mu0 + Pc.delta + tau * rng.standard_normal(n) > 0
    s_h = np.sqrt(theta['sigma_h'] ** 2 + tau ** 2); eta = s_h * ndtri(np.array([0.4, 0.5, 0.5]))
    Z = np.full(n, K - 1)
    for k in range(K - 2, -1, -1):
        b = eta[k] + Pc.h[:, k] + tau * rng.standard_normal(n); Z = np.where(b > 0, k, Z)
    bgc = np.where(x[:, 0] < 8, 1, 0)
    Z = np.where(T, Z, K + bgc)
    means = np.array([-1.5, 0.5, 1.5, 2.5, 0.0, 3.5]); Y = (means[Z] + 0.6 * rng.standard_normal(n))[:, None]
    types = np.zeros(n, int); allowed = np.ones((1, 2), bool)
    tp = vb.NW([0.5], 0.01, [[1.0]], 3.0); bps = [vb.NW([0.0], 0.01, [[1.0]], 3.0), vb.NW([3.5], 0.01, [[1.0]], 3.0)]
    Z0 = np.where(T, np.minimum(np.digitize(Y[:, 0], [0.0, 1.0, 2.0]), K - 1), K + bgc)
    return dict(Y=Y, pi=pi, coords=coords, types=types, allowed=allowed, tp=tp, bps=bps, edges=edges, nu=np.full(K + 2, 30.0), K=K,
                alpha0=0.25, t=T, Z0=Z0, weight=1.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sim', action='store_true'); ap.add_argument('--real', action='store_true')
    ap.add_argument('--route', default='ID'); ap.add_argument('--setting', default='BP+VT'); ap.add_argument('--n-site', type=int, default=2)
    ap.add_argument('--iters', type=int, default=120); ap.add_argument('--sweeps', type=int, default=2); ap.add_argument('--n-sim', type=int, default=8)
    ap.add_argument('--max-vox', type=int, default=400000); ap.add_argument('--only', default=None); ap.add_argument('--burn', type=int, default=20)
    a = ap.parse_args()
    O = paths.out_dir('bfield'); logf = open(os.path.join(O, f'mcem_{"sim" if a.sim else "real"}_{a.route}.log'), 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    if a.sim:
        wins = [simulate(s) for s in range(a.n_sim)]
        for w in wins: w['weight'] = 1.0 / len(wins)
        log(f'simulation: {len(wins)} windows, Theta true {THETA_TRUE}, start {THETA0}')
        hat, trace = mcem(wins, THETA0, a.iters, sweeps=a.sweeps, log=log)
        log('Theta-hat ' + json.dumps({k: round(v, 3) for k, v in hat.items()}) + ' | true ' + json.dumps(THETA_TRUE))
        json.dump(dict(mode='sim', theta_true=THETA_TRUE, theta0=THETA0, theta_hat=hat, trace=trace), open(os.path.join(O, 'mcem_sim.json'), 'w'), indent=1)
        return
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
    log(f'real: route {a.route}, setting {a.setting}, {len(picks)} training scans ({a.n_site} per site, cache order)')
    wins = []; fits = {}
    for ds, case in picks:
        site = EX.SITE_OF[ds]
        if site not in fits: fits[site] = json.load(open(os.path.join(paths.out_dir('validation_g', 'folds_nov3'), f'fit_{site}.json')))
        gg = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
        try:
            s1 = BW.load_stage1(kb, ds, case, a.setting, a.route, c[(c.ds == ds) & (c.case == case)], gg)
            if s1 is None: log(f'  {ds}/{case}: no accepted group in {a.setting}'); continue
            E = SB.expert(ds, case, tuple(s1['shape']))
            if E is None: log(f'  {ds}/{case}: no expert tumour / grid mismatch'); continue
            truth = gg[gg['mode'] == a.setting].set_index('group').truth.to_dict()
            allw = BW.windows(s1, fits[site], E, SB, truth)
        except Exception as e:                                                  # one scan must not stop the overnight run
            log(f'  {ds}/{case}: error {type(e).__name__}: {e}'); continue
        skipped = [w['meta']['n'] for w in allw if w['meta']['n'] > a.max_vox]
        if skipped: log(f'  {ds}/{case}: windows above --max-vox skipped: {skipped}')
        ws = [w for w in allw if w['meta']['n'] <= a.max_vox]
        for w in ws:
            w['Z0'] = BW.init_labels(w, w['t']); w['site'] = site; w['scan'] = f'{ds}/{case}'
        log(f'  {ds}/{case}: {len(ws)} windows, voxels {[w["meta"]["n"] for w in ws]}, expert tumour {[int(w["t"].sum()) for w in ws]}')
        wins += ws; s1 = None
    if not wins: log('no training windows'); return
    sites = sorted({w['site'] for w in wins})
    for w in wins:
        n_sc = len({x['scan'] for x in wins if x['site'] == w['site']}); n_w = sum(1 for x in wins if x['scan'] == w['scan'])
        w['weight'] = 1.0 / len(sites) / n_sc / n_w
    hat, trace = mcem(wins, THETA0, a.iters, sweeps=a.sweeps, burn=a.burn, log=log)
    log('Theta-hat ' + json.dumps({k: round(v, 3) for k, v in hat.items()}))
    json.dump(dict(mode='real', route=a.route, setting=a.setting, scans=[f'{d}/{c_}' for d, c_ in picks], n_windows=len(wins),
                   theta0=THETA0, theta_hat=hat, trace=trace), open(os.path.join(O, f'mcem_real_{a.route}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
