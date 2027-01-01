"""Stage-2 stage A (plan v3): simulated recovery of (b, sigma_e) with the hybrid sampler and the centred gradients (no patient data).
Windows drawn from the stage-A model itself (30 x 30 x 12 voxels at 1 x 1 x 2.5 mm; left half background 'air-like', right half
'parenchyma-like'; tumour components 2.0 / 2.4 / 2.8 / 3.2, sd 0.45; true b = 1, sigma_e = 0.5; coarse expert field).
Usage: python s2b_simfit.py [--n-win 8] [--off 0] [--b0 0.3] [--se0 1.5] [--max-iters 3000] [--tag A]
Output: <out>/bfield/simfit_<tag>.json (trace, report, Theta-hat) and .log"""
import os, sys, json, time, argparse
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from pancia_kb.stage2 import fieldA as FA, vb, paths                                   # noqa: E402
from scipy.special import ndtri                                                         # noqa: E402

TRUE = dict(b=1.0, sigma_e=0.5); SP = (1.0, 1.0, 2.5); SHAPE = (30, 30, 12); K = 4
TUM = np.array([2.0, 2.4, 2.8, 3.2]); RHO = np.array([0.4, 0.3, 0.3, 0.0]); BG = np.array([-3.0, 1.4]); SD = 0.45


def simulate(seed, b=TRUE['b'], se=TRUE['sigma_e']):
    rng = np.random.default_rng(seed); ROI = np.ones(SHAPE, bool); coords = np.argwhere(ROI); n = len(coords)
    edges = FA.phys_edges(ROI, SP); E = FA.Edges(edges, n)
    xm = coords * np.array(SP); c0 = np.array(SHAPE) * np.array(SP) / 2 + rng.normal(0, 1.5, 3); R = rng.uniform(6, 9)
    r = np.sqrt(((xm - c0) ** 2).sum(1)) - R; pi = np.clip(1 / (1 + np.exp(r / 2.5)), 1e-4, 1 - 1e-4)
    P = FA.XPrior(E, n, b, seed=seed + 7)
    for _ in range(120): P.sweep()
    c, _ = FA.ctable(b, SP)
    a = ndtri(pi) + c * P.x + FA.TAU * rng.standard_normal(n); S = a > 0
    comp = rng.choice(K, n, p=RHO); side = (coords[:, 0] >= SHAPE[0] // 2).astype(int)
    Cl = np.where(S, comp, K + side); means = np.concatenate([TUM, BG]); Y = (means[Cl] + SD * rng.standard_normal(n))[:, None]
    CE = FA.CoarseEps(coords, SP); eps = CE.P @ CE.draw(rng)
    t = a + se * eps + FA.TAU * rng.standard_normal(n) > 0
    types = side.copy(); allowed = np.array([[True, False], [False, True]])
    tp = vb.NW([2.6], 0.01, [[1.0]], 3.0); bps = [vb.NW([-3.0], 0.01, [[1.0]], 3.0), vb.NW([1.4], 0.01, [[1.0]], 3.0)]
    return dict(Y=Y, pi=pi, coords=coords, types=types, allowed=allowed, tp=tp, bps=bps, edges=edges, nu=np.full(K + 2, 50.0), K=K,
                alpha0=0.25, t=t, sp=SP)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n-win', type=int, default=8); ap.add_argument('--off', type=int, default=0)
    ap.add_argument('--b0', type=float, default=0.3); ap.add_argument('--se0', type=float, default=1.5)
    ap.add_argument('--max-iters', type=int, default=3000); ap.add_argument('--tag', default='A')
    a = ap.parse_args(); O = paths.out_dir('bfield'); logf = open(os.path.join(O, f'simfit_{a.tag}.log'), 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    t0 = time.time(); wins = [simulate(a.off + s) for s in range(a.n_win)]
    for w in wins: w['weight'] = 1.0 / len(wins)
    log(f'simfit {a.tag}: {len(wins)} windows (seeds {a.off}..), true {TRUE}, start b {a.b0}, sigma_e {a.se0}')
    F = FA.FitTheta(wins, b0=a.b0, se0=a.se0, max_iters=a.max_iters, log=log)
    log(f'init {time.time() - t0:.0f}s, curvature {np.round(F.Hraw, 1).tolist()}')
    while not F.done:
        F.step()
        if F.k % 25 == 0:
            log(f'it {F.k} {F.trace[-1]} report {F.report}')
            json.dump(dict(true=TRUE, trace=F.trace, report=F.report, hat=F.theta_hat()), open(os.path.join(O, f'simfit_{a.tag}.json'), 'w'))
    log(f'done {F.report} hat {F.theta_hat()} true {TRUE} ({time.time() - t0:.0f}s)')
    json.dump(dict(true=TRUE, trace=F.trace, report=F.report, hat=F.theta_hat()), open(os.path.join(O, f'simfit_{a.tag}.json'), 'w'))


if __name__ == '__main__':
    main()
