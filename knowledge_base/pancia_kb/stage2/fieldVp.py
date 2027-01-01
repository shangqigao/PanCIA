"""Stage 2, graph v18 (c), step 3 (26 Dec 2026): posterior of the voxel tumour field given expert labels on a subset of voxels, and the
held-out (block) predictive score used to learn the shared amplitude sigma_zeta and correlation length ell.

    zeta = sigma * u,  u ~ N(0, C),  C = D A^-3 D (fieldV.VoxField, D = 1 / sd),     b_v = z_v + sigma u_v + eps_v,   t_v = 1[b_v > 0],
    z = Phi^-1(pi),   eps_v ~ N(0, s_n^2),   s_n^2 = (1 - sigma^2) + sigma_e^2 + tau_e^2.
Simplification (stated to the user): the expert perturbation e (a smooth field of SD sigma_e in v17) enters as per-voxel noise; the marginal
P(t_v = 1) = Phi(z_v / sqrt(1 + sigma_e^2 + tau_e^2)) is the same.
Exact sampler (data augmentation, Albert & Chib): (1) b_v | u, t_v truncated normal on the visible voxels; (2) u | b Gaussian, drawn in one
block by perturbation: (P + g M) u = P u0 + (sigma / s_n^2) M (b - z + eta), u0 ~ N(0, C), eta ~ N(0, s_n^2), P = D^-1 A^3 D^-1, g = sigma^2 / s_n^2,
M the visible mask; conjugate gradients. Hidden voxels: P(t_v = 1 | u) = Phi((z_v + sigma u_v) / s_n), averaged over the sweeps."""
import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import cg, LinearOperator
from scipy.special import ndtr, ndtri, log_ndtr
from scipy.stats import truncnorm
SIGMA_E = 0.25; TAU_E = 0.3


def blocks(coords, sp, size=8.0, phase=0):
    """checkerboard of cubes of `size` mm: True = visible"""
    q = np.floor(np.asarray(coords) * np.asarray(sp)[None, :] / size).astype(int); return (q.sum(1) + phase) % 2 == 0


class Post:
    def __init__(self, F, pi, t, vis, sigma, sigma_e=SIGMA_E, tau_e=TAU_E, seed=0, kappa=1.0):
        # kappa (31 Dec, graph v20): z = kappa Phi^-1(pi); with kappa = sqrt(1 + sigma_e^2 + tau_e^2) the marginal P(t_v = 1) is pi itself
        # (pi is fitted to expert labels: the expert perturbation is counted once). kappa = 1 is the convention of the 27 Dec fit.
        self.F, self.n = F, F.n; self.z = float(kappa) * ndtri(np.clip(np.asarray(pi, float), 1e-6, 1 - 1e-6)); self.t = np.asarray(t, bool); self.vis = np.asarray(vis, bool)
        self.sigma = float(sigma); self.sn = float(np.sqrt(max(1 - sigma ** 2, 0) + sigma_e ** 2 + tau_e ** 2)); self.g = self.sigma ** 2 / self.sn ** 2
        self.rng = np.random.default_rng(seed); self.u = np.zeros(self.n); self.m = self.vis.astype(float); sd = F.sd; Q = F.Q
        self.Pm = lambda x: sd * (Q @ (Q @ (Q @ (sd * x))))
        self.K = LinearOperator((self.n, self.n), matvec=lambda x: self.Pm(x) + self.g * self.m * x)
        dg = sd ** 2 * Q.diagonal() ** 3 + self.g * self.m; self.Mi = sps.diags(1.0 / dg); self.its = []; self.fail = 0
        self.lo = np.where(self.t, 0.0, -np.inf)[self.vis]; self.hi = np.where(self.t, np.inf, 0.0)[self.vis]

    def sweep(self):
        v = self.vis; mu = self.z[v] + self.sigma * self.u[v]
        b = truncnorm.rvs((self.lo - mu) / self.sn, (self.hi - mu) / self.sn, loc=mu, scale=self.sn, random_state=self.rng)
        b = np.where(np.isfinite(b), b, np.where(self.t[v], 1e-3, -1e-3))          # guard: a failed far-tail draw sits at the boundary
        r = np.zeros(self.n); r[v] = (self.sigma / self.sn ** 2) * (b - self.z[v] + self.sn * self.rng.standard_normal(int(v.sum())))
        u0 = self.F.draw(1)[0]; k = [0]
        self.u, info = cg(self.K, self.Pm(u0) + r, x0=u0, M=self.Mi, rtol=1e-4, maxiter=8000, callback=lambda _: k.__setitem__(0, k[0] + 1)); self.its.append(k[0]); self.fail += int(info != 0)

    def p_hidden(self):
        return ndtr((self.z + self.sigma * self.u) / self.sn)


def heldout(F, pi, t, vis, sigma, sweeps=60, burn=20, seed=0, **kw):
    """mean log predictive probability of the hidden labels, and the number of hidden voxels"""
    G = Post(F, pi, t, vis, sigma, seed=seed, **kw); p = np.zeros(F.n)
    for i in range(sweeps):
        G.sweep()
        if i >= burn: p += G.p_hidden()
    p = np.clip(p / (sweeps - burn), 1e-6, 1 - 1e-6); h = ~G.vis; tt = G.t[h]
    return float(np.where(tt, np.log(p[h]), np.log1p(-p[h])).mean()), int(h.sum()), float(np.mean(G.its)), G.fail


def prior_score(pi, t, hid, sigma_e=SIGMA_E, tau_e=TAU_E, kappa=1.0):
    z = float(kappa) * ndtri(np.clip(np.asarray(pi, float), 1e-6, 1 - 1e-6)) / np.sqrt(1 + sigma_e ** 2 + tau_e ** 2); t = np.asarray(t, bool)
    return float(np.where(t, log_ndtr(z), log_ndtr(-z))[hid].mean())
