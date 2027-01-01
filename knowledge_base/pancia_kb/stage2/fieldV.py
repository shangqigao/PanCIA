"""Stage 2, graph v18 (c) (26 Dec 2026): the tumour field on the voxel graph, with a correlation structure that follows the image structure.

    zeta ~ N(0, sigma_zeta^2 C),   C = (kappa0 I + L)^-order scaled to unit diagonal   (order = 3),
    a_v = Phi^-1(pi_v) + zeta_v + n_v,  n_v ~ N(0, tau^2),  sigma_zeta^2 + tau^2 = 1,   S_v = 1[a_v > 0]      (so P(S_v = 1) = pi_v)
L = Laplacian of the 6-neighbour graph of the region voxels; conductance of the edge (v, w) along axis d
    c_vw = w_d / (1 + w_d (x_v - x_w)^2 / (2 b_ups)),   w_d = (min spacing / spacing_d)^2,
x, b_ups from the image decomposition (imgdec.decompose, first differences, small kappa): about w_d inside a homogeneous image region,
small across an edge of the structure. With x = None the conductances are w_d (isotropic field: the voxel form of the v17 field).
kappa0 = (min spacing / ell)^2, A = kappa0 I + L.
Order and ell (26 Dec): a first-order field (A^-1) is rough at the voxel scale in 3-D (correlation 0.36 between in-plane neighbours at
1.5 mm, noted on 11 Dec). Order 3 with ell = 2.5 mm reproduces the correlation function of the v17 field (control points about 5 mm apart,
trilinear interpolation) on a 1.5 x 1.5 x 3 mm grid: v17 0.91 / 0.60 / 0.22 / 0.06 / 0.02 at 1.5 / 3 / 6 / 9 / 15 mm, here 0.85 / 0.63 /
0.28 / 0.11 / 0.02. So with constant conductances this is the v17 field in voxel form, and the image enters through the conductances only.
Prior draws need no chain: y = A^-1 (sqrt(kappa0) e0 + B' sqrt(c) e1) ~ N(0, A^-1) (B the edge incidence matrix), z = A^-1 y ~ N(0, A^-3):
two sparse solves (conjugate gradients) per draw; order 2: z = A^-1 e; order 1: z = y. The marginal variances (diagonal of Q^-1) are estimated from n_var draws; the relative error
of the standard deviation is about 1 / sqrt(2 n_var) per voxel and only affects how exactly the draws have P(S_v = 1) = pi_v."""
ORDER = 3; ELL = 2.5
import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import cg
from scipy.special import ndtri


def graph(coords, sp):
    """edges of the voxel graph: index arrays I, J (into the region voxels), axis of every edge, and the physical weights w_d"""
    cs = np.asarray(coords); lo = cs.min(0); shp = tuple(cs.max(0) - lo + 1); idx = -np.ones(shp, np.int64); idx[tuple((cs - lo).T)] = np.arange(len(cs))
    sp = np.asarray(sp, float); wd = (sp.min() / sp) ** 2; E = []
    for a in range(3):
        if shp[a] < 2: continue
        s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[a] = slice(0, -1); s1[a] = slice(1, None)
        i = idx[tuple(s0)].ravel(); j = idx[tuple(s1)].ravel(); ok = (i >= 0) & (j >= 0); E.append((i[ok], j[ok], np.full(int(ok.sum()), a)))
    return np.concatenate([e[0] for e in E]), np.concatenate([e[1] for e in E]), np.concatenate([e[2] for e in E]), wd


def conductances(I, J, AX, wd, x=None, b_ups=None):
    c = wd[AX].astype(np.float64)
    return c if x is None else c / (1.0 + c * (x[J] - x[I]) ** 2 / (2.0 * b_ups))


class VoxField:
    def __init__(self, coords, sp, x=None, b_ups=None, ell=ELL, seed=0, n_var=100, order=ORDER):
        self.cs = np.asarray(coords); self.n = len(self.cs); self.sp = np.asarray(sp, float); self.I, self.J, self.AX, self.wd = graph(self.cs, self.sp)
        self.c = conductances(self.I, self.J, self.AX, self.wd, x, b_ups); self.k0 = float((self.sp.min() / ell) ** 2); m = len(self.I)
        self.B = sps.coo_matrix((np.concatenate([np.ones(m), -np.ones(m)]), (np.concatenate([np.arange(m)] * 2), np.concatenate([self.I, self.J]))), shape=(m, self.n)).tocsr()
        self.order = int(order); assert self.order in (1, 2, 3)
        self.BT = self.B.T.tocsr(); self.Q = (self.k0 * sps.identity(self.n, format='csr') + self.BT @ sps.diags(self.c) @ self.B).tocsr()      # = A
        self.Mi = sps.diags(1.0 / self.Q.diagonal()); self.rng = np.random.default_rng(seed); self.sc = np.sqrt(self.c)
        Z = self.raw(n_var); self.sd = np.sqrt((Z ** 2).mean(0)); self.n_var = n_var

    def raw(self, k=1):
        """k draws of z ~ N(0, A^-order), shape (k, n)"""
        out = np.empty((k, self.n)); solve = lambda b: cg(self.Q, b, M=self.Mi, rtol=1e-6, maxiter=3000)[0]
        for i in range(k):
            if self.order == 2: out[i] = solve(self.rng.standard_normal(self.n)); continue
            y = solve(np.sqrt(self.k0) * self.rng.standard_normal(self.n) + self.BT @ (self.sc * self.rng.standard_normal(len(self.c))))
            out[i] = y if self.order == 1 else solve(y)
        return out

    def draw(self, k=1):
        """k draws of the unit-variance field C^1/2 e (up to the error of the estimated standard deviations)"""
        return self.raw(k) / self.sd[None, :]

    def draw_S(self, pi, sigma_zeta, k=1):
        """k draws of the tumour extent S (bool, shape (k, n)) and of the field zeta"""
        z = ndtri(np.clip(np.asarray(pi, np.float64), 1e-9, 1 - 1e-9)); tau = float(np.sqrt(max(1.0 - sigma_zeta ** 2, 0.0))); ze = sigma_zeta * self.draw(k)
        return z[None, :] + ze + tau * self.rng.standard_normal((k, self.n)) > 0, ze

    def correlation(self, v, k=200):
        """Monte Carlo correlation of the field at voxel v with every voxel (diagnostic)"""
        Z = self.draw(k); return (Z * Z[:, [v]]).mean(0)
