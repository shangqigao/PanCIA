"""F1 unit tests of the label-field model (pancia_kb/stage2/field.py) on synthetic volumes. No patient data.
  T1 CG vs direct sparse solve        T2 sigma_g -> 0 limit (delta ~ 0)        T3 F monotone (nu fixed)
  T4 phantom recovery (rim + necrotic core)                                    T5 masked-voxel criterion computable, h vs no h"""
import sys, time, numpy as np, scipy.sparse as sps, scipy.sparse.linalg as spl
sys.path.insert(0, __file__.rsplit('/scripts/', 1)[0])
from pancia_kb.stage2 import vb, field as FM

rng = np.random.default_rng(0); out = []
def rep(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)

# ---------------- T1
M = np.ones((14, 12, 8), bool); sp = (0.8, 0.8, 3.0); E = vb.build_edges(M, sp); n = M.sum(); G = FM.Grid(E, n)
w = rng.gamma(2.0, 1.0, n); dd = rng.uniform(0.1, 1.0, n); b = rng.normal(size=n)
we = G.S * w[G.I]; A = sps.coo_matrix((np.r_[we, we, -we, -we], (np.r_[G.I, G.J, G.I, G.J], np.r_[G.I, G.J, G.J, G.I])), (n, n)).tocsr() + sps.diags(dd)
x_dir = spl.spsolve(A.tocsc(), b)
x_cg, it, rel = FM.cg(lambda x: dd * x + G.lap(x, w), b, 1.0 / (dd + G.lap_diag(w)), tol=1e-10, maxit=2000)
rep('T1 lap matches sparse matrix:', np.allclose(A @ b, dd * b + G.lap(b, w)), '| CG vs direct: max rel err', f'{np.abs(x_cg - x_dir).max() / np.abs(x_dir).max():.1e}', f'({it} it)')
x4, it4, rel4 = FM.cg(lambda x: dd * x + G.lap(x, w), b, 1.0 / (dd + G.lap_diag(w)), tol=1e-4, maxit=100)
rep('   at the run tolerance 1e-4:', f'{np.abs(x4 - x_dir).max() / np.abs(x_dir).max():.1e}', f'({it4} it)')
Bm = rng.normal(size=(n, 3)); Xb, _, _ = FM.cg(lambda X: dd[:, None] * X + G.lap(X, w), Bm, 1.0 / (dd + G.lap_diag(w)), tol=1e-10, maxit=2000)
rep('   block CG (K=3) vs direct:', f'{max(np.abs(Xb[:, k] - spl.spsolve(A.tocsc(), Bm[:, k])).max() for k in range(3)):.1e}')
Lo = G.L(w); rep('   LapOp (cached pattern) equals matrix:', np.allclose(Lo @ b, A @ b - dd * b), np.allclose(Lo @ Bm if False else Lo @ np.c_[b, 2 * b], (A @ np.c_[b, 2 * b]) - dd[:, None] * np.c_[b, 2 * b]), np.allclose(Lo.diagonal(), A.diagonal() - dd))
sq = G.sq_diff(b); ref = np.zeros(n); np.add.at(ref, G.I, G.S * (b[G.I] - b[G.J]) ** 2); rep('   sq_diff ok:', np.allclose(sq, ref))

# ---------------- phantom
sh = (36, 36, 14); sp = (0.8, 0.8, 2.4)
zz, yy, xx = np.meshgrid(*[np.arange(s) for s in sh], indexing='ij') if False else np.meshgrid(*[np.arange(s) for s in sh], indexing='ij')
c = np.array([18, 18, 7]); d = np.sqrt(((np.stack([zz, yy, xx], -1) - c) * np.array(sp)) ** 2 @ np.ones(3) if False else (((zz - c[0]) * sp[0]) ** 2 + ((yy - c[1]) * sp[1]) ** 2 + ((xx - c[2]) * sp[2]) ** 2))
R_t = 10.0; tum = d <= R_t; core = d <= 5.0; rim = tum & ~core
fat = (zz < 5)                                                    # a second background class in a slab
mu = np.where(core, -1.6, np.where(rim, 1.6, np.where(fat, 3.5, 0.0)))
Yv = mu + rng.normal(0, 0.55, sh)
ROI = np.ones(sh, bool); E = vb.build_edges(ROI, sp)
pi = np.clip(0.04 + 0.86 / (1 + np.exp((d - (R_t + 1.5)) / 1.5)), 1e-3, 1 - 1e-3)   # outline-like prior, slightly too wide
Y = Yv[ROI][:, None]; lpi = np.log(pi[ROI] / (1 - pi[ROI]))
types = np.zeros(Y.shape[0], int); allowed = np.ones((1, 2), bool)
tp = vb.NW([0.0], 0.01, [[1.0]], 3.0); bp = [vb.NW([0.0], 0.01, [[1.0]], 3.0), vb.NW([3.0], 0.01, [[1.0]], 3.0)]

def make(**kw):
    a = dict(K=3, alpha0=0.25, nu=8.0, sigma_g=2.0, a_g=1.0, b_g=0.3, sigma_h=3.0, a_h=1.0, b_h=0.3)
    a.update(kw)
    m = FM.FieldModel(Y, lpi, types, allowed, tp, bp, E, **a); m.init(pi[ROI]); return m

def dF_of(m):
    """F differences between successive evaluations within the same phase (trace_F: (iteration, phase, F))"""
    t = m.trace_F; return np.array([b[2] - a[2] for a, b in zip(t, t[1:]) if a[1] == b[1]] or [0.0]), t[-1][2]

def dice(a, b):
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)

# ---------------- T3 (and T4 on the same run)
t0 = time.time(); m = make(cg_tol=1e-4, cg_maxit=100); m.run(max_iter=150)
dF, F1 = dF_of(m)
rep(f'T3 F monotone (nu fixed): min dF = {dF.min():.3e} (F ~ {F1:.1f}); decreases > 1e-6|F|: {(dF < -1e-6 * abs(F1)).sum()} of {len(dF)}; '
    f'iters {m.iters} (phases {m.phase_iters}), converged {m.converged}, {time.time() - t0:.0f}s')
p = m.p().astype(float); P = np.zeros(sh); P[ROI] = p
rep(f'T4 tumour Dice p>=.5 vs truth: {dice(P >= 0.5, tum):.3f} (prior pi>=.5: {dice(pi >= 0.5, tum):.3f}); '
    f'mean p rim {P[rim].mean():.3f} core {P[core].mean():.3f}, ring outside (10-13mm) {P[(d > 10) & (d <= 13)].mean():.3f} (pi there {pi[(d > 10) & (d <= 13)].mean():.3f})')
cf = m.comp_field(); rho = np.exp(m.log_rho); live = np.flatnonzero(rho > 0)
means = np.array([m.post[k].m[0] for k in range(m.K)])
kr, kc = live[np.argmax(means[live])], live[np.argmin(means[live])]
CF = np.zeros(sh + (m.K,)); CF[ROI] = cf
rep(f'   rho {np.round(rho, 3)}, component means {np.round(means, 2)}; component field: share of "core" comp in core {CF[core][:, kc].mean():.2f}, '
    f'in rim {CF[rim][:, kc].mean():.2f}; "rim" comp in rim {CF[rim][:, kr].mean():.2f}')
rep(f'   delta range [{m.delta.min():.2f}, {m.delta.max():.2f}], mean w^g {m.wg().mean():.2f}, h range [{m.h.min():.2f}, {m.h.max():.2f}]')

m5 = make(cg_tol=1e-3, cg_maxit=5); m5.run(max_iter=150); dF5 = dF_of(m5)[0]
P5 = np.zeros(sh); P5[ROI] = m5.p()
rep(f'T3b truncated CG (5 it, tol 1e-3): min dF {dF5.min():.3e}, iters {m5.iters}, converged {m5.converged}; max|p - p(exact CG)| {np.abs(P5 - P).max():.3f}')

# ---------------- T2 sigma_g -> 0
m0 = make(sigma_g=1e-3); m0.run(max_iter=150)
# independent-voxel reference: same model with delta frozen at 0 (sigma_g tiny) -> tumour prior is pi
rep(f'T2 sigma_g=1e-3: max|delta| = {np.abs(m0.delta).max():.2e}; '
    f'P(t=1) prior equals pi: {np.allclose(1 / (1 + np.exp(-m0.g)), pi[ROI].clip(1e-6, 1 - 1e-6), atol=1e-3)}; '
    f'Dice p>=.5 {dice(np.where(ROI, 0, 0).astype(bool) | (np.zeros(sh) + 0 > 1), tum) if False else dice((lambda q: (lambda Z: (Z.__setitem__(ROI, q), Z)[1])(np.zeros(sh)))(m0.p().astype(float)) >= 0.5, tum):.3f}')
m0h = make(sigma_h=1e-3, use_h=True); m0h.run(max_iter=150)
rep(f'   sigma_h=1e-3: max|h| = {np.abs(m0h.h).max():.2e} (component prior = rho everywhere)')

# ---------------- T5 masked-voxel criterion
hid = rng.random(Y.shape[0]) < 0.10; idx = np.flatnonzero(hid)
res = {}
for nm, kw in [('h', {}), ('no h', dict(use_h=False))]:
    mm = make(hidden=hid, **kw); mm.run(max_iter=150); res[nm] = mm.predictive_logpdf(idx)
    rep(f'T5 {nm:5s}: mean log p(y_v) of hidden voxels {res[nm].mean():.4f} (finite {np.isfinite(res[nm]).all()}); '
        f'in tumour {res[nm][tum[ROI][idx]].mean():.4f}; F monotone min dF {dF_of(mm)[0].min():.2e}; iters {mm.iters}')
open(__file__.rsplit('/', 1)[0] + '/s2f_unit_tests_report.txt', 'w').write('\n'.join(out) + '\n')
