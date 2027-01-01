"""Stage-2 Bayesian field model, mean-field variational inference (method A; plan v2, 9 Dec 2026; graphical model stage2_pgm_v6).
Same model as gibbs.py (threshold links with nuggets tau, tau_h; delta, h Gaussian MRFs with sparse edge weights; Student-t classes,
nu fixed). Variational family, fully factorised over voxels:
  q = prod_v q(Z_v, a_v, delta_v, b_v., h_v.) q(omega_v) q(omega^h_v) * prod_j q(mu_j, Lambda_j) * prod_tau q(lambda_tau),  eta point (MAP)
The per-voxel block q(Z_v, a_v, delta_v, b_v., h_v.) is the optimum given the other voxels (as the joint draw of step A of the Gibbs
sampler, with the neighbours replaced by their means and the edge weights by E[omega]):
  q(T_v = 1) ∝ Phi((mu_v + m_v) / sqrt(tau^2 + 1/p_v)) ..., stick k: Phi((eta_k + m^h_vk) / sqrt(tau_h^2 + 1/p^h_vk)), times
  exp(E[log Student-t]) (u collapsed as in vb.Model); delta_v | T_v and h_vk | stick outcome are the Gaussian / truncated-normal
  conditionals; their first two moments enter the neighbours and the edge weights.
Updates are checkerboard (each colour in parallel). Convergence: < conv_frac of voxels change q(T_v) by > tol, and the mean change
< tol / 10. This is the comparison method: one deterministic fixed point per initialisation (expected to under-state uncertainty)."""
import numpy as np
from scipy.special import digamma, gammaln, log_ndtr
from scipy.optimize import minimize_scalar
from . import vb
from .gibbs import Edges, checkerboard

LOG2PI = np.log(2 * np.pi)


def tn_moments(mean, sd, positive):
    """mean and variance of N(mean, sd^2) truncated to (0, inf) where positive else (-inf, 0)"""
    al = -mean / sd
    s = np.where(positive, 1.0, -1.0)
    # standardised bound on the kept side: x >= l with l = -s * mean / sd after flipping the sign
    l = s * al
    lr = np.exp(-0.5 * l * l - 0.5 * np.log(2 * np.pi) - log_ndtr(-l))        # phi(l) / (1 - Phi(l)) (inverse Mills ratio)
    m_std = lr; v_std = 1 + l * lr - lr * lr
    return mean + s * sd * m_std, sd * sd * np.maximum(v_std, 1e-12)


class VBField:
    def __init__(self, Y, pi, coords, types, allowed, tum_prior, bg_priors, edges, nu, theta, K=4, alpha0=0.25, tau=0.1, tau_h=0.1,
                 t=None):
        self.Y = np.asarray(Y, np.float64); self.n, self.D = self.Y.shape
        self.th = dict(theta); self.tau = float(tau); self.tau_h = float(tau_h)
        pi = np.clip(np.asarray(pi, np.float64), 1e-9, 1 - 1e-9)
        from scipy.special import ndtri
        self.mu0 = ndtri(pi) * np.sqrt(self.th['sigma_g'] ** 2 + self.tau ** 2)
        self.s_h = np.sqrt(self.th['sigma_h'] ** 2 + self.tau_h ** 2)
        self.colour = checkerboard(coords)
        self.types = np.asarray(types, np.int64); self.allowed = np.asarray(allowed, bool); self.C = self.allowed.shape[1]
        self.K = int(K); self.J = self.K + self.C; self.alpha0 = float(alpha0)
        self.priors = [tum_prior] * self.K + list(bg_priors)
        self.nu = np.asarray(nu, np.float64); self.E = Edges(edges, self.n)
        self.t = None if t is None else np.asarray(t, bool)
        self.mask_bg = self.allowed[self.types]

    # ------------------------------------------------------------------ state
    def init(self, Z0):
        Z0 = np.asarray(Z0, np.int64); n, K = self.n, self.K
        self.R = np.zeros((n, self.J)); self.R[np.arange(n), Z0] = 1.0
        if self.t is not None:
            self.R[self.t, K:] = 0; self.R[~self.t, :K] = 0
            bad = self.R.sum(1) == 0
            self.R[bad & self.t, 0] = 1.0
            bb = bad & ~self.t
            if bb.any(): self.R[np.flatnonzero(bb), K + np.argmax(self.mask_bg[bb], 1)] = 1.0
        T = self.R[:, :K].sum(1)
        self.Ed = np.where(T > 0.5, np.maximum(0.5, -self.mu0 + 0.5), np.minimum(-0.5, -self.mu0 - 0.5)); self.Vd = np.full(n, 0.01)
        self.Eh = np.zeros((n, K - 1)); self.Vh = np.full((n, K - 1), 0.01)
        from scipy.special import ndtri
        self.eta = self.s_h * ndtri(np.array([1.0 / (K - k) for k in range(K - 1)]))
        self.Ew = np.full(n, self.th['a_g'] / self.th['b_g']); self.Ewh = np.full(n, self.th['a_h'] / self.th['b_h'])
        self.Eb = self.eta[None, :] + self.Eh
        self.Eu = np.ones((n, self.J))
        self._m_step()
        return self

    # ------------------------------------------------------------------ global factors
    def _m_step(self):
        self.post = []
        for j in range(self.J):
            w = self.R[:, j] * self.Eu[:, j]
            self.post.append(vb.NW.posterior(self.priors[j], self.Y, w, float(self.R[:, j].sum())))
        T_ = self.allowed.shape[0]; self.Elam = np.full((T_, self.C), -np.inf)
        for tau in range(T_):
            al = self.allowed[tau]
            if not al.any(): continue
            cnt = self.R[self.types == tau][:, self.K:].sum(0)
            a = 1.0 + cnt[al]; self.Elam[tau, al] = digamma(a) - digamma(a.sum())
        # expected log Student-t likelihood (u collapsed, as vb.Model._ell) and E[u]
        D = self.D; self.L = np.empty((self.n, self.J))
        for j, post in enumerate(self.post):
            Wn = post.W * post.nu; d = self.Y - post.m
            Delta = D / post.beta + np.einsum('ij,jk,ik->i', d, Wn, d); nu = self.nu[j]; au = (nu + D) / 2.0; bu = (nu + Delta) / 2.0
            self.L[:, j] = (0.5 * post.e_logdet() - 0.5 * D * LOG2PI + 0.5 * nu * np.log(nu / 2.0) - gammaln(nu / 2.0) + gammaln(au)
                            - au * np.log(bu))
            self.Eu[:, j] = au / bu

    def _eta_step(self):
        for k in range(self.K - 1):
            r = self.Eb[:, k] - self.Eh[:, k]; a_ = self.alpha0; bb = (self.K - 1 - k) * self.alpha0; sh = self.s_h

            def negf(e):
                z = e / sh
                return 0.5 * float(((r - e) ** 2).sum()) / self.tau_h ** 2 - (a_ - 1) * log_ndtr(z) - (bb - 1) * log_ndtr(-z) + 0.5 * z * z
            self.eta[k] = float(minimize_scalar(negf, bounds=(-8 * sh, 8 * sh), method='bounded').x)

    # ------------------------------------------------------------------ per-voxel block update (one colour)
    def _neigh(self, Ex, Ew, sigma):
        s, wsum = self.E.neighbour_sum(Ex, Ew)
        p = 1.0 / sigma ** 2 + wsum
        return s / p, p

    def _update_colour(self, col):
        idx = np.flatnonzero(self.colour == col); K = self.K
        m, p = self._neigh(self.Ed, self.Ew, self.th['sigma_g']); m, p = m[idx], p[idx]
        mh = np.empty((len(idx), K - 1)); ph = np.empty_like(mh)
        for k in range(K - 1):
            a_, b_ = self._neigh(self.Eh[:, k], self.Ewh, self.th['sigma_h']); mh[:, k] = a_[idx]; ph[:, k] = b_[idx]
        st = np.sqrt(self.tau ** 2 + 1.0 / p); zt = (self.mu0[idx] + m) / st
        lT, lB = log_ndtr(zt), log_ndtr(-zt)
        sk = np.sqrt(self.tau_h ** 2 + 1.0 / ph); zk = (self.eta[None, :] + mh) / sk
        lp = np.full((len(idx), self.J), -np.inf); rest = np.zeros(len(idx))
        for k in range(K - 1):
            lp[:, k] = lT + rest + log_ndtr(zk[:, k]); rest = rest + log_ndtr(-zk[:, k])
        lp[:, K - 1] = lT + rest
        lp[:, K:] = lB[:, None] + self.Elam[self.types[idx]]
        lp[:, K:][~self.mask_bg[idx]] = -np.inf
        lp += self.L[idx]
        if self.t is not None:
            tt = self.t[idx]; lp[tt, K:] = -np.inf; lp[~tt, :K] = -np.inf
        lp -= lp.max(1, keepdims=True); R = np.exp(lp); R /= R.sum(1, keepdims=True)
        dT = np.abs(R[:, :K].sum(1) - self.R[idx, :K].sum(1))
        self.R[idx] = R
        qT = R[:, :K].sum(1)
        # delta_v moments: mixture over T of delta | a with a truncated
        pp = p + 1.0 / self.tau ** 2; A1 = (1.0 / self.tau ** 2) / pp; A0 = (p * m - self.mu0[idx] / self.tau ** 2) / pp
        Ea1, Va1 = tn_moments(self.mu0[idx] + m, st, np.ones(len(idx), bool)); Ea0, Va0 = tn_moments(self.mu0[idx] + m, st, np.zeros(len(idx), bool))
        E1 = A0 + A1 * Ea1; E0 = A0 + A1 * Ea0; V1 = 1.0 / pp + A1 ** 2 * Va1; V0 = 1.0 / pp + A1 ** 2 * Va0
        Ed = qT * E1 + (1 - qT) * E0
        self.Vd[idx] = qT * (V1 + E1 ** 2) + (1 - qT) * (V0 + E0 ** 2) - Ed ** 2; self.Ed[idx] = Ed
        self.Ea = getattr(self, 'Ea', np.zeros(self.n)); self.Ea[idx] = qT * Ea1 + (1 - qT) * Ea0
        # sticks: P(Z = k) -> b_k > 0; P(Z > k, tumour) -> b_k < 0; otherwise free
        for k in range(K - 1):
            pk_pos = R[:, k]; pk_neg = R[:, k + 1:K].sum(1); pk_free = 1.0 - pk_pos - pk_neg
            mk = self.eta[k] + mh[:, k]
            Ep, Vp = tn_moments(mk, sk[:, k], np.ones(len(idx), bool)); En, Vn = tn_moments(mk, sk[:, k], np.zeros(len(idx), bool))
            Ef, Vf = mk, sk[:, k] ** 2
            Eb = pk_pos * Ep + pk_neg * En + pk_free * Ef
            Eb2 = pk_pos * (Vp + Ep ** 2) + pk_neg * (Vn + En ** 2) + pk_free * (Vf + Ef ** 2)
            pq = ph[:, k] + 1.0 / self.tau_h ** 2; B1 = (1.0 / self.tau_h ** 2) / pq; B0 = (ph[:, k] * mh[:, k] - self.eta[k] / self.tau_h ** 2) / pq
            Eh = B0 + B1 * Eb; Vh = 1.0 / pq + B1 ** 2 * np.maximum(Eb2 - Eb ** 2, 0.0)
            self.Eh[idx, k] = Eh; self.Vh[idx, k] = Vh; self.Eb[idx, k] = Eb
        return dT

    def _omega_step(self):
        I, J, w = self.E.I, self.E.J, self.E.w
        e2 = (self.Ed[I] - self.Ed[J]) ** 2 + self.Vd[I] + self.Vd[J]
        self.Ew = (self.th['a_g'] + self.E.nfwd / 2.0) / (self.th['b_g'] + 0.5 * np.bincount(I, w * e2, self.n))
        sh = np.zeros(self.n)
        for k in range(self.K - 1):
            e2 = (self.Eh[I, k] - self.Eh[J, k]) ** 2 + self.Vh[I, k] + self.Vh[J, k]; sh += np.bincount(I, w * e2, self.n)
        self.Ewh = (self.th['a_h'] + (self.K - 1) * self.E.nfwd / 2.0) / (self.th['b_h'] + 0.5 * sh)

    # ------------------------------------------------------------------ run
    def run(self, max_iter=300, tol=1e-3, conv_frac=1e-3, min_iter=5):
        self.trace = []; self.converged = False
        for it in range(1, max_iter + 1):
            dT = np.concatenate([self._update_colour(0), self._update_colour(1)])
            self._omega_step(); self._eta_step(); self._m_step()
            frac = float((dT > tol).mean()); self.trace.append((float(dT.max()), frac, float(dT.mean())))
            if it >= min_iter and frac < conv_frac and dT.mean() < tol / 10:
                self.converged = True; break
        self.iters = it
        return self

    def p(self):
        return self.R[:, :self.K].sum(1)
