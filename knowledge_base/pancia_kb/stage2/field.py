"""Stage-2 label-field model (claude/stage2_field_model_plan_2026-12-06.md; user decisions 6 Dec): the Potts term on discrete labels
is replaced by two continuous fields that generate the label prior (a spatially varying mixture).

  P(t_v = 1)                 = sigma(g_v),  g_v = logit pi_v + delta_v
  P(Z_v = k | t_v = 1)       = softmax(h_v + log rho)_k          (tumour components k = 1..K)
  P(Z_v = c | t_v = 0)       = lambda_{type(v), c}               (background classes, as vb.Model)
  p(delta | w^g) ∝ exp(-sum_v delta_v^2 / 2 sigma_g^2 - 1/2 sum_v w^g_v sum_{d fwd} s_d (delta_v - delta_{v+e_d})^2),  w^g_v ~ Gamma(a_g, b_g)
  p(h | w^h)     ∝ exp(-sum_v |h_v|^2 / 2 sigma_h^2 - 1/2 sum_v w^h_v sum_d s_d |h_v - h_{v+e_d}|^2),                w^h_v ~ Gamma(a_h, b_h)
Appearance (Student-t classes, within-scan Normal-Wishart priors, nu MAP under the cell prior): vb.Model, unchanged.

Inference: variational EM. q(Z), q(u), q(mu, Lambda), q(lambda), q(w) as distributions; delta, h, rho, nu as points.
One outer iteration: theta / lambda / nu (vb.Model._m_step / _ell) -> rho (MAP, multiplicative step, ascent-checked) -> q(Z) (closed
form, voxels independent) -> delta (one Newton step, Jacobi-preconditioned CG, backtracking) -> q(w^g) -> h (one Bohning
minorise-maximise step, CG with one matrix for all K) -> q(w^h). The first 5 iterations take up to 3 field steps each.
Forward differences only between two voxels of the region (edges of vb.build_edges: I = v, J = v + e_d, S = s_d); the weight of an
edge is that of its first voxel. hidden: voxels whose features are hidden (masked-voxel criterion of the h level): their likelihood is
dropped and they do not enter the class statistics; their q(Z) comes from the fields."""
import numpy as np
import scipy.sparse as sps
from scipy.special import digamma, gammaln, expit
from . import vb

LOG2PI = np.log(2 * np.pi)


def _lse(A, axis=1):
    m = np.max(A, axis=axis, keepdims=True); m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.sum(np.exp(A - m), axis=axis, keepdims=True))).squeeze(axis)


def log_softmax(H):
    return H - _lse(H)[:, None]


class LapOp:
    """L x = off x + diag * x"""

    def __init__(self, off, diag):
        self.off, self.d = off, diag

    def __matmul__(self, x):
        return self.off @ x + (self.d * x if x.ndim == 1 else self.d[:, None] * x)

    def diagonal(self):
        return self.d


class Grid:
    """forward-difference graph of a region: edges (I, J, S) and per-edge weight from the first voxel's w"""

    def __init__(self, edges, n):
        self.I, self.J, self.S = (np.asarray(edges[0], np.int64), np.asarray(edges[1], np.int64), np.asarray(edges[2], np.float64))
        self.n = n; self.nfwd = np.bincount(self.I, minlength=n).astype(np.float64)

    def L(self, w):
        """L = sum_d D_d' diag(s_d w_v) D_d as an operator: off-diagonal CSR (sparsity pattern built once, only its values change
        with w) plus the diagonal"""
        we = self.S * w[self.I]
        if not hasattr(self, '_off'):
            m = len(self.I); r = np.concatenate([self.I, self.J]); c = np.concatenate([self.J, self.I])
            A = sps.csr_matrix((np.arange(1, 2 * m + 1, dtype=np.float64), (r, c)), shape=(self.n, self.n))
            self._off = A; self._src = (A.data.astype(np.int64) - 1)          # CSR slot -> entry of [we, we]
        off = self._off.copy(); off.data = -np.concatenate([we, we])[self._src]
        return LapOp(off, np.bincount(self.I, we, self.n) + np.bincount(self.J, we, self.n))

    def lap(self, x, w):
        """L x (matrix-free reference, used by the tests)"""
        we = self.S * w[self.I]
        d = x[self.I] - x[self.J]
        if d.ndim == 1:
            return np.bincount(self.I, we * d, self.n) - np.bincount(self.J, we * d, self.n)
        out = np.empty_like(x)
        for k in range(x.shape[1]):
            out[:, k] = np.bincount(self.I, we * d[:, k], self.n) - np.bincount(self.J, we * d[:, k], self.n)
        return out

    def lap_diag(self, w):
        we = self.S * w[self.I]
        return np.bincount(self.I, we, self.n) + np.bincount(self.J, we, self.n)

    def sq_diff(self, x):
        """per voxel v: sum_{d fwd} s_d |x_v - x_{v+e_d}|^2 (vector x: squared norm)"""
        d = x[self.I] - x[self.J]
        q = d * d if d.ndim == 1 else (d * d).sum(1)
        return np.bincount(self.I, self.S * q, self.n)


def cg(Aop, b, dinv, x0=None, tol=1e-4, maxit=100):
    """Jacobi-preconditioned conjugate gradients, column-wise for b (n,) or (n, K); returns (x, iterations, relative residual)"""
    one = b.ndim == 1
    B = b[:, None] if one else b
    X = np.zeros_like(B) if x0 is None else (x0[:, None] if one else x0).astype(np.float64).copy()
    Dinv = dinv[:, None]
    A = (lambda X_: Aop(X_[:, 0])[:, None]) if one else Aop
    R = B - A(X); Z = Dinv * R; P = Z.copy(); rz = (R * Z).sum(0); bn = np.sqrt((B * B).sum(0)) + 1e-30
    it = 0; rel = np.sqrt((R * R).sum(0)) / bn
    while it < maxit and np.any(rel > tol):
        AP = A(P); den = (P * AP).sum(0); alpha = np.where(den > 0, rz / np.where(den > 0, den, 1.0), 0.0)
        X += alpha * P; R -= alpha * AP; rel = np.sqrt((R * R).sum(0)) / bn
        Z = Dinv * R; rz_new = (R * Z).sum(0); beta = np.where(rz > 0, rz_new / np.where(rz > 0, rz, 1.0), 0.0)
        P = Z + beta * P; rz = rz_new; it += 1
    return (X[:, 0] if one else X), it, float(np.max(rel))


class FieldModel(vb.Model):
    def __init__(self, Y, logit_pi, types, allowed, tum_prior, bg_priors, edges, K=4, alpha0=0.25, nu=5.0, nu_prior=None,
                 sigma_g=1.0, a_g=1.0, b_g=1.0, sigma_h=1.0, a_h=1.0, b_h=1.0, use_h=True, hidden=None, cg_tol=1e-3, cg_maxit=10,
                 fix_nu=True, h_support=0.01, h_max_iter=50, check_every=5, conv_frac=1e-3):
        lpi = np.clip(np.asarray(logit_pi, np.float64), -13.8, 13.8)
        super().__init__(Y, expit(lpi), types, allowed, tum_prior, bg_priors, K=K, alpha0=alpha0, nu=nu, edges=None, tumour=True,
                         nu_prior=nu_prior)
        self.lpi = lpi; self.G = Grid(edges, self.n)
        self.sg, self.ag, self.bg = float(sigma_g), float(a_g), float(b_g)
        self.sh, self.ah, self.bh = float(sigma_h), float(a_h), float(b_h)
        self.use_h = bool(use_h); self.cg_tol, self.cg_maxit = cg_tol, cg_maxit
        self.delta = np.zeros(self.n); self.h = np.zeros((self.n, K)); self.log_rho = np.full(K, -np.log(K))
        self.Ag = self.ag + self.G.nfwd / 2.0; self.Bg = np.full(self.n, self.bg)
        # h (6 Dec, user decision D): inferred in a second phase, after the model without h has converged, and only on the tumour
        # support S = {p >= h_support} of that solution (h = 0 outside S: component prior rho there); its differences only within S
        self.h_support, self.h_max_iter = float(h_support), int(h_max_iter); self.h_on = False
        self.hidx = np.zeros(0, np.int64); self.Gh = None; self.Ah = self.Bh = np.zeros(0)
        # nu (6 Dec, user decision A): fixed at the cell-prior mean (vb.Model.__init__ sets it from nu_prior); fix_nu=False: per-scan MAP
        self.fix_nu = bool(fix_nu)
        self.check_every, self.conv_frac = int(check_every), float(conv_frac)
        self.obs = np.ones(self.n, bool) if hidden is None else ~np.asarray(hidden, bool)
        self.trace_F = []

    # ------------------------------------------------------------------ helpers
    @property
    def g(self):
        return self.lpi + self.delta

    def wg(self):
        return self.Ag / self.Bg

    def wh(self):
        return self.Ah / self.Bh

    def _log_comp(self):
        """log softmax(h_v + log rho), -inf for pruned components"""
        if not (self.use_h and self.h_on):
            lr = self.log_rho - _lse(self.log_rho[None, :])[0]
            return np.broadcast_to(lr, (self.n, self.K))
        return log_softmax(self.h + self.log_rho[None, :])

    def label_logprior(self):
        K = self.K; g = self.g
        lg = np.full((self.n, K + self.C), -np.inf)
        lg[:, :K] = -np.logaddexp(0.0, -g)[:, None] + self._log_comp()
        lb = self.Ellam[self.types]
        lg[:, K:] = -np.logaddexp(0.0, g)[:, None] + lb
        return lg

    def _with_obs(self, fn, *a, **k):
        """run a vb.Model method with the hidden voxels' responsibilities set to 0 (their features are unseen)"""
        if self.obs.all():
            return fn(*a, **k)
        R0 = self.R; self.R = (R0 * self.obs[:, None]).astype(R0.dtype)
        try:
            return fn(*a, **k)
        finally:
            self.R = R0

    # ------------------------------------------------------------------ blocks
    def _rho_step(self):
        """MAP rho under Dir(alpha0): multiplicative fixed-point step rho_k ∝ rho_k (N_k + alpha0 - 1)_+ / sum_v p_v s_vk, kept only if
        the objective sum_vk R_vk log s_vk + (alpha0 - 1) sum_k log rho_k increases (with h = 0 this is the exact MAP)"""
        K = self.K; Rk = np.asarray(self.R[:, :K], np.float64); N = Rk.sum(0); p = Rk.sum(1)
        if not (self.use_h and self.h_on):                              # h = 0: exact MAP
            num = np.maximum(N + self.alpha0 - 1.0, 0.0)
            if num.sum() > 0:
                with np.errstate(divide='ignore'):
                    self.log_rho = np.log(num / num.sum())
            return

        def obj(lr):
            H = (self.h if self.use_h else 0.0) + lr[None, :]
            ls = log_softmax(H); live = np.isfinite(lr)
            return float((Rk[:, live] * ls[:, live]).sum()) + (self.alpha0 - 1.0) * float(lr[live].sum())
        S = np.exp(self._log_comp()); den = (p[:, None] * S).sum(0)
        num = np.maximum(N + self.alpha0 - 1.0, 0.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            new = np.where(num > 0, np.exp(self.log_rho) * num / np.maximum(den, 1e-300), 0.0)
        if new.sum() <= 0:
            return
        new = new / new.sum()
        with np.errstate(divide='ignore'):
            lr = np.log(new)
        if obj(lr) >= obj(self.log_rho) - 1e-9 * abs(obj(self.log_rho)):
            self.log_rho = lr

    def _e_step(self, L):
        lg = self.label_logprior() + np.where(self.obs[:, None], L, 0.0)
        lg = lg - _lse(lg)[:, None]
        self.R = np.exp(lg).astype(vb.DT)

    def _Jg(self, delta, p, Lm):
        g = self.lpi + delta
        return float((p * -np.logaddexp(0.0, -g) + (1 - p) * -np.logaddexp(0.0, g)).sum() - (delta ** 2).sum() / (2 * self.sg ** 2)
                     - 0.5 * float(delta @ (Lm @ delta)))

    def _delta_step(self):
        p = self.p().astype(np.float64); w = self.wg(); g = self.g; sg = expit(g); Lm = self.G.L(w)
        grad = (p - sg) - self.delta / self.sg ** 2 - Lm @ self.delta
        dd = sg * (1 - sg) + 1.0 / self.sg ** 2
        Aop = lambda x: dd * x + Lm @ x
        step, _, _ = cg(Aop, grad, 1.0 / (dd + Lm.diagonal()), tol=self.cg_tol, maxit=self.cg_maxit)
        J0 = self._Jg(self.delta, p, Lm); t = 1.0
        for _ in range(30):
            if self._Jg(self.delta + t * step, p, Lm) >= J0:
                self.delta = self.delta + t * step; break
            t *= 0.5
        self.Bg = self.bg + 0.5 * self.G.sq_diff(self.delta)

    def _setup_h(self):
        """support S = {p >= h_support} and its forward-difference graph (edges with both voxels in S)"""
        S = self.p().astype(np.float64) >= self.h_support; idx = np.flatnonzero(S)
        pos = -np.ones(self.n, np.int64); pos[idx] = np.arange(len(idx))
        keep = S[self.G.I] & S[self.G.J]
        self.hidx = idx; self.Gh = Grid((pos[self.G.I[keep]], pos[self.G.J[keep]], self.G.S[keep]), len(idx))
        self.Ah = self.ah + self.K * self.Gh.nfwd / 2.0; self.Bh = np.full(len(idx), self.bh); self.h_on = True

    def _h_step(self):
        if not (self.use_h and self.h_on) or not len(self.hidx):
            return
        K = self.K; ix = self.hidx; Rk = np.asarray(self.R[ix, :K], np.float64); p = Rk.sum(1); w = self.wh(); Lm = self.Gh.L(w)
        H = self.h[ix]; S = np.exp(log_softmax(H + self.log_rho[None, :])); live = np.isfinite(self.log_rho)
        grad = Rk - p[:, None] * S - H / self.sh ** 2 - Lm @ H
        grad[:, ~live] = 0.0
        dd = 0.5 * p + 1.0 / self.sh ** 2
        Bop = lambda X: dd[:, None] * X + Lm @ X
        step, _, _ = cg(Bop, grad, 1.0 / (dd + Lm.diagonal()), tol=self.cg_tol, maxit=self.cg_maxit)
        self.h[ix] = H + step
        self.Bh = self.bh + 0.5 * self.Gh.sq_diff(self.h[ix])

    # ------------------------------------------------------------------ objective
    def lower_bound(self, L):
        """F: voxel term with the field label prior, the class / lambda / nu terms of vb.Model, log p(rho), the field priors and the
        Gamma terms of w (each difference factor normalised; constants that do not depend on the variables are kept)"""
        R = np.asarray(self.R, np.float64); lg = self.label_logprior() + np.where(self.obs[:, None], L, 0.0)
        with np.errstate(invalid='ignore', divide='ignore'):
            e = float(np.where(R > 0, R * (lg - np.log(np.maximum(R, 1e-300))), 0.0).sum())
        for j, post in enumerate(self.post):
            e += post.kl_term(self.tp if j < self.K else self.bp[j - self.K])
        if self.nu_prior is not None:
            e += sum(vb.log_mix(float(np.log(1.0 / v)), mx) for v, mx in zip(self.nu_k, self.nu_prior))
        for t_ in range(self.allowed.shape[0]):
            al = self.allowed[t_]
            if al.any() and (self.types == t_).any():
                e += vb._dir_kl_term(self.a_lam[t_, al], np.ones(int(al.sum())))
        live = np.isfinite(self.log_rho); e += (self.alpha0 - 1.0) * float(self.log_rho[live].sum())
        e += self._field_terms(self.G, self.delta[:, None], self.sg, self.ag, self.bg, self.Ag, self.Bg)
        if self.use_h and self.h_on and len(self.hidx):
            e += self._field_terms(self.Gh, self.h[self.hidx], self.sh, self.ah, self.bh, self.Ah, self.Bh)
        return e

    def _field_terms(self, G, X, s, a, b, A, B):
        Elw = digamma(A) - np.log(B); w = A / B
        e = float(-(X ** 2).sum() / (2 * s ** 2) - 0.5 * X.size * np.log(2 * np.pi * s ** 2))
        d = X.shape[1]; q = G.sq_diff(X if d > 1 else X[:, 0])
        e += float((0.5 * d * G.nfwd * Elw - 0.5 * w * q).sum()) + 0.5 * d * float(np.log(G.S).sum() - len(G.S) * LOG2PI)
        e += float((a * np.log(b) - gammaln(a) + (a - 1) * Elw - b * w).sum())          # E log p(w)
        e -= float((A * np.log(B) - gammaln(A) + (A - 1) * Elw - B * w).sum())          # E log q(w)
        return e

    # ------------------------------------------------------------------ run
    def run(self, max_iter=300, tol=1e-3, tol_F=1e-6, min_iter=5, verbose=False, parity=None):
        """outer iterations (6 Dec, user decisions A-D): nu fixed (one likelihood pass per iteration); F evaluated every check_every
        iterations; converged when the relative change of F per iteration < tol_F and fewer than conv_frac of the voxels changed p by
        more than tol. Phase 0 without h; on convergence, phase 1 adds h on the support (at most h_max_iter iterations).
        trace_F: (iteration, phase, F)."""
        p_old = self.p().astype(np.float64); self.converged = False; self.trace = []; self.trace_F = []
        F_old = None; it_F_old = 0; phase = 0; start = 0; self.phase_iters = []
        for it in range(1, max_iter + 1):
            k = it - start
            self._with_obs(self._m_step)
            if self.fix_nu:
                L, self.Eu = self._with_obs(self._ell, update_nu=False)
            else:
                self._with_obs(self._ell)
                L, self.Eu = self._with_obs(self._ell, update_nu=False)
            L = np.asarray(L, np.float64)
            self._rho_step()
            if it == 1:
                self._e_step(L)
            for _ in range(3 if k <= 5 else 1):
                self._delta_step(); self._h_step()
            self._e_step(L)
            p = self.p().astype(np.float64); ad = np.abs(p - p_old); dp = float(ad.max()); frac = float((ad > tol).mean())
            self.trace.append(dp); p_old = p
            ok_p = k >= min_iter and frac < self.conv_frac
            if k % self.check_every == 0 or ok_p:
                F = self.lower_bound(L); self.trace_F.append((it, phase, F))
                relF = abs(F - F_old) / max(abs(F), 1.0) / max(it - it_F_old, 1) if F_old is not None else np.inf
                F_old, it_F_old = F, it
                if verbose:
                    print(it, phase, round(F, 3), round(dp, 5), round(frac, 6), flush=True)
                done = (ok_p and relF < tol_F) or (phase == 1 and k >= self.h_max_iter)
                if done:
                    self.phase_iters.append(k)
                    if phase == 0 and self.use_h:
                        self._setup_h(); phase = 1; start = it; F_old = None
                        continue
                    self.converged = ok_p and relF < tol_F; break
        else:
            self.phase_iters.append(it - start)
        self.iters = it
        self._with_obs(self._m_step); L, self.Eu = self._with_obs(self._ell, update_nu=False)
        self.elbo = self.lower_bound(np.asarray(L, np.float64))
        self.Ew = None
        return self

    # ------------------------------------------------------------------ outputs
    def components(self):
        Rt = np.asarray(self.R[:, :self.K], np.float64); s = Rt.sum(1, keepdims=True)
        return Rt / np.maximum(s, 1e-12), np.exp(self.log_rho)

    def comp_field(self):
        """softmax(h + log rho): the smooth component proportions (the heterogeneity map)"""
        return np.exp(self._log_comp())

    def predictive_logpdf(self, idx):
        """log p(y_v) for voxels idx under the label prior of the fields and the class Student-t predictives at the posterior
        parameters (masked-voxel criterion)"""
        lp = self.label_logprior()[idx]; out = np.full((len(idx), self.K + self.C), -np.inf)
        Y = self.Y[idx]
        for j, post in enumerate(self.post):
            nu = float(self.nu_k[j]); D = self.D
            Sigma = np.linalg.inv(post.W * post.nu)                     # E[Lambda]^-1 (plug-in scale)
            d = Y - post.m; Si = np.linalg.inv(Sigma); m2 = np.einsum('ij,jk,ik->i', d, Si, d)
            out[:, j] = (gammaln((nu + D) / 2) - gammaln(nu / 2) - 0.5 * D * np.log(nu * np.pi) - 0.5 * np.linalg.slogdet(Sigma)[1]
                         - 0.5 * (nu + D) * np.log1p(m2 / nu))
        return _lse(lp + out)
