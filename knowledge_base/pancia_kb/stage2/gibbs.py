"""Stage-2 Bayesian field model, blocked Gibbs sampler (method C; claude/stage2_bayesian_field_model_plan_2026-12-08.md, graphical
model stage2_pgm_v6: threshold links, decided 9 Dec). One scan (one solve window), hyperparameters Theta fixed.

Model (threshold links with a small fixed nugget tau instead of independent logistic noise):
  tumour       T_v = 1[a_v > 0],     a_v = mu_v + delta_v + n_v,       n_v ~ N(0, tau^2),  mu_v = Phi^-1(pi_v) sqrt(sigma_g^2 + tau^2)
  component    Z_v = min{k : b_vk > 0} (else K - 1),  b_vk = eta_k + h_vk + n_vk,  n_vk ~ N(0, tau_h^2)   (stick order; T_v = 1)
  background   Z_v = K + c, c ~ lambda_type(v)                                                            (T_v = 0)
  fields       delta, h_k: Gaussian MRF with per-voxel sparse edge weights omega, omega^h (product of separately normalised factors)
  appearance   y_v | Z_v = j ~ Student-t(nu_j) (u integrated), nu_j fixed; (mu_j, Lambda_j) Normal-Wishart within scan
Node <-> step (one sweep):
  A  for each colour of the 6-neighbour checkerboard (voxels of one colour are conditionally independent): joint draw of
     (Z_v, a_v, delta_v, b_v., h_v.) given the neighbours: the neighbours give delta_v ~ N(m_v, 1/p_v), h_vk ~ N(m^h_vk, 1/p^h_vk);
     integrating delta_v and h_v, P(T_v = 1) = Phi((mu_v + m_v) / sqrt(tau^2 + 1/p_v)), stick k: Phi((eta_k + m^h_vk) /
     sqrt(tau_h^2 + 1/p^h_vk)); Z_v drawn from these times the Student-t likelihood (all voxels of the colour in parallel); then
     a_v (truncated normal on the side of T_v), delta_v | a_v (normal); for the sticks the voxel reaches: b_vk truncated, h_vk | b_vk;
     for the other sticks h_vk from its neighbour conditional
  B  block moves of the whole fields: delta | a, omega and h_k | b_k, omega^h (Gaussian; perturbation-optimisation with CG)
  C  omega_v ~ Gamma(a_g + n_v/2, b_g + 1/2 sum_e w_e (delta_v - delta_v')^2); omega^h likewise over the K - 1 stick fields
  D  stick baselines eta_k (rho): Metropolis with the Dir(alpha0) stick prior Beta(alpha0, (K-1-k) alpha0) on Phi(eta_k / s_h)
  E  u_v | Z_v ~ Gamma((nu + D)/2, (nu + Delta)/2); (mu_j, Lambda_j) | Z, u, y ~ Normal-Wishart; lambda_tau | Z ~ Dirichlet
Training (clamp): Z restricted by the expert label t (t = 1 -> tumour components, 0 -> background classes)."""
import numpy as np
import scipy.sparse as sps
from scipy.special import gammaln, ndtr, ndtri, log_ndtr
from scipy.stats import wishart
from . import vb


# ---------------------------------------------------------------------------------------------------------------------- helpers
def trunc_normal(mean, sd, positive, rng):
    """draws of N(mean, sd^2) truncated to (0, inf) where positive else (-inf, 0); tail-safe inverse CDF"""
    mean = np.asarray(mean, np.float64); sd = np.asarray(sd, np.float64); pos = np.asarray(positive, bool)
    l = np.where(pos, -mean / sd, mean / sd)                                 # standardised bound of the half-line, as x >= l
    q = ndtr(-l); u = rng.random(l.shape)
    x = -ndtri(np.clip(u * q, 1e-300, 1.0))
    x = np.maximum(x, l)
    return np.where(pos, mean + sd * x, mean - sd * x)


class Edges:
    """forward-difference edges of the region (vb.build_edges: I = v, J = v + e_d, w); the factor of an edge uses omega of I"""

    def __init__(self, edges, n):
        self.I = np.asarray(edges[0], np.int64); self.J = np.asarray(edges[1], np.int64); self.w = np.asarray(edges[2], np.float64)
        self.n = n; self.nfwd = np.bincount(self.I, minlength=n).astype(np.float64)
        m = len(self.I); r = np.concatenate([self.I, self.J]); c = np.concatenate([self.J, self.I])
        P = sps.csr_matrix((np.arange(1, 2 * m + 1, dtype=np.float64), (r, c)), shape=(n, n))
        self._off = P; self._src = P.data.astype(np.int64) - 1

    def laplacian(self, omega):
        we = self.w * omega[self.I]
        off = self._off.copy(); off.data = -np.concatenate([we, we])[self._src]
        return off, np.bincount(self.I, we, self.n) + np.bincount(self.J, we, self.n)

    def neighbour_sum(self, x, omega):
        """(sum_e w_e omega_I x_other over the edges at v, sum_e w_e omega_I at v) for every voxel v"""
        we = self.w * omega[self.I]
        s = np.bincount(self.I, we * x[self.J], self.n) + np.bincount(self.J, we * x[self.I], self.n)
        return s, np.bincount(self.I, we, self.n) + np.bincount(self.J, we, self.n)

    def sq_diff(self, x):
        d = x[self.I] - x[self.J]
        return np.bincount(self.I, self.w * d * d, self.n)

    def edge_noise(self, omega, rng):
        z = rng.standard_normal(len(self.I)) * np.sqrt(self.w * omega[self.I])
        return np.bincount(self.I, z, self.n) - np.bincount(self.J, z, self.n)


def pcg(matvec, b, dinv, x0=None, tol=1e-8, maxit=2000):
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b - matvec(x); z = dinv * r; p = z.copy(); rz = float(r @ z); bn = float(np.sqrt(b @ b)) + 1e-300; it = 0
    for it in range(maxit):
        if np.sqrt(float(r @ r)) / bn < tol: break
        Ap = matvec(p); alpha = rz / float(p @ Ap)
        x += alpha * p; r -= alpha * Ap; z = dinv * r; rz_new = float(r @ z); p = z + (rz_new / rz) * p; rz = rz_new
    return x, it


def sample_gmrf(E, omega, dprec, b, rng, x0=None, tol=1e-8):
    """one exact draw from N(A^-1 b, A^-1), A = diag(dprec) + L(omega) (perturbation-optimisation)"""
    off, dL = E.laplacian(omega)
    diag = dprec + dL
    eta = np.sqrt(dprec) * rng.standard_normal(E.n) + E.edge_noise(omega, rng)
    x, it = pcg(lambda x_: diag * x_ + off @ x_, b + eta, 1.0 / diag, x0=x0, tol=tol)
    return x, it


def checkerboard(M_shape_idx):
    """colour (0/1) of every voxel from its integer coordinates (n, 3): 6-neighbours have different colours"""
    return (np.asarray(M_shape_idx).sum(1) % 2).astype(np.int8)


# ---------------------------------------------------------------------------------------------------------------------- sampler
class GibbsField:
    """Y (n, D); pi (n); coords (n, 3) integer voxel coordinates (for the checkerboard); types / allowed as vb.Model; tum_prior /
    bg_priors vb.NW; edges = vb.build_edges(ROI, sp); nu (K + C) fixed; theta = dict(sigma_g, a_g, b_g, sigma_h, a_h, b_h);
    tau, tau_h: nuggets; t: expert labels (clamp) or None"""

    def __init__(self, Y, pi, coords, types, allowed, tum_prior, bg_priors, edges, nu, theta, K=4, alpha0=0.25, tau=0.1, tau_h=0.1,
                 t=None, seed=0):
        """mu_v and s_h depend on Theta: build a new sampler (or call set_theta) when Theta changes (MC-EM)"""
        self.Y = np.asarray(Y, np.float64); self.n, self.D = self.Y.shape
        self.th = dict(theta); self.tau = float(tau); self.tau_h = float(tau_h)
        pi = np.clip(np.asarray(pi, np.float64), 1e-9, 1 - 1e-9)
        self.mu0 = ndtri(pi) * np.sqrt(self.th['sigma_g'] ** 2 + self.tau ** 2)      # baseline: P(T = 1) = pi when delta ~ N(0, sigma_g^2)
        self.colour = checkerboard(coords)                                     # coords: integer grid coordinates in the order of Y
        # scale of a stick utility at h = 0 marginally (h_vk ~ N(0, sigma_h^2)): the Dir(alpha0) stick prior acts on Phi(eta_k / s_h),
        # as mu_v acts on Phi(mu_v / sqrt(sigma_g^2 + tau^2)) for the tumour (marginal sd of the fields taken as sigma; with the edge
        # weights the marginal sd is smaller -- an approximation, documented)
        self.s_h = np.sqrt(self.th['sigma_h'] ** 2 + self.tau_h ** 2)
        self.types = np.asarray(types, np.int64); self.allowed = np.asarray(allowed, bool); self.C = self.allowed.shape[1]
        self.K = int(K); self.J = self.K + self.C; self.alpha0 = float(alpha0)
        self.priors = [tum_prior] * self.K + list(bg_priors)
        self.nu = np.asarray(nu, np.float64); assert len(self.nu) == self.J
        self.E = Edges(edges, self.n)
        self.t = None if t is None else np.asarray(t, bool)
        self.rng = np.random.default_rng(seed)
        self.mask_bg = self.allowed[self.types]

    def set_theta(self, theta, pi):
        """new hyperparameters (MC-EM): baselines recomputed, state kept"""
        self.th = dict(theta); pi = np.clip(np.asarray(pi, np.float64), 1e-9, 1 - 1e-9)
        self.mu0 = ndtri(pi) * np.sqrt(self.th['sigma_g'] ** 2 + self.tau ** 2); self.s_h = np.sqrt(self.th['sigma_h'] ** 2 + self.tau_h ** 2)

    # ------------------------------------------------------------------ state
    def init(self, Z0, delta0=None, h0=None):
        self.Z = np.asarray(Z0, np.int64).copy()
        if self.t is not None: self._clamp(self.Z)
        T = self.Z < self.K
        self.delta = np.where(T, 0.5, -0.5) if delta0 is None else np.asarray(delta0, np.float64).copy()
        self.delta = np.where(T, np.maximum(self.delta, -self.mu0 + 0.1), np.minimum(self.delta, -self.mu0 - 0.1))  # consistent with T
        self.a = self.mu0 + self.delta
        self.omega = np.full(self.n, self.th['a_g'] / self.th['b_g'])
        self.h = np.zeros((self.n, self.K - 1)) if h0 is None else np.asarray(h0, np.float64).copy()
        self.eta = self.s_h * ndtri(np.array([1.0 / (self.K - k) for k in range(self.K - 1)]))   # equal stick shares
        self.b = self.eta[None, :] + self.h
        self.omega_h = np.full(self.n, self.th['a_h'] / self.th['b_h'])
        self.lam = np.where(self.allowed, 1.0, 0.0); self.lam /= np.maximum(self.lam.sum(1, keepdims=True), 1e-12)
        self.u = np.ones(self.n)
        self._sample_theta()
        return self

    def _clamp(self, Z):
        tum = Z < self.K
        Z[self.t & ~tum] = 0
        bad = ~self.t & tum
        if bad.any(): Z[bad] = self.K + np.argmax(self.mask_bg[bad], 1)

    # ------------------------------------------------------------------ likelihood
    def log_lik_t(self, idx=None):
        Y = self.Y if idx is None else self.Y[idx]; D = self.D; out = np.empty((len(Y), self.J))
        for j in range(self.J):
            d = Y - self.mu[j]; Delta = np.einsum('ij,jk,ik->i', d, self.Lam[j], d); nu = self.nu[j]
            out[:, j] = (gammaln((nu + D) / 2) - gammaln(nu / 2) - 0.5 * D * np.log(nu * np.pi) + 0.5 * np.linalg.slogdet(self.Lam[j])[1]
                         - 0.5 * (nu + D) * np.log1p(Delta / nu))
        return out

    # ------------------------------------------------------------------ step A: checkerboard joint update of labels and fields
    def _neighbour_conditional(self, x, omega, sigma):
        s, wsum = self.E.neighbour_sum(x, omega)
        p = 1.0 / sigma ** 2 + wsum
        return s / p, p                                                          # mean, precision of x_v given its neighbours

    def _step_A(self):
        for col in (0, 1):
            idx = np.flatnonzero(self.colour == col)
            m, p = self._neighbour_conditional(self.delta, self.omega, self.th['sigma_g']); m, p = m[idx], p[idx]
            mh, ph = [], []
            for k in range(self.K - 1):
                a_, b_ = self._neighbour_conditional(self.h[:, k], self.omega_h, self.th['sigma_h']); mh.append(a_[idx]); ph.append(b_[idx])
            mh = np.stack(mh, 1); ph = np.stack(ph, 1)
            # class log probabilities with delta_v and h_v integrated (probit marginals)
            st = np.sqrt(self.tau ** 2 + 1.0 / p)
            lT = log_ndtr((self.mu0[idx] + m) / st); lB = log_ndtr(-(self.mu0[idx] + m) / st)
            sk = np.sqrt(self.tau_h ** 2 + 1.0 / ph); zk = (self.eta[None, :] + mh) / sk
            lp = np.full((len(idx), self.J), -np.inf); rest = np.zeros(len(idx))
            for k in range(self.K - 1):
                lp[:, k] = lT + rest + log_ndtr(zk[:, k]); rest = rest + log_ndtr(-zk[:, k])
            lp[:, self.K - 1] = lT + rest
            with np.errstate(divide='ignore'):
                lp[:, self.K:] = lB[:, None] + np.log(self.lam[self.types[idx]])
            lp[:, self.K:][~self.mask_bg[idx]] = -np.inf
            lp += self.log_lik_t(idx)
            if self.t is not None:
                tt = self.t[idx]; lp[tt, self.K:] = -np.inf; lp[~tt, :self.K] = -np.inf
            Z = np.argmax(lp + self.rng.gumbel(size=lp.shape), 1); self.Z[idx] = Z
            T = Z < self.K
            # a_v | T (marginal over delta_v: N(mu0 + m, tau^2 + 1/p), truncated), then delta_v | a_v
            a = trunc_normal(self.mu0[idx] + m, st, T, self.rng)
            pp = p + 1.0 / self.tau ** 2
            self.delta[idx] = (p * m + (a - self.mu0[idx]) / self.tau ** 2) / pp + self.rng.standard_normal(len(idx)) / np.sqrt(pp)
            self.a[idx] = a
            # sticks: reached sticks truncated (b_k > 0 if Z = k, < 0 if Z > k); others unconstrained
            for k in range(self.K - 1):
                reach = T & (Z >= k); pos = Z == k
                mk = self.eta[k] + mh[:, k]
                bk = np.where(reach, trunc_normal(mk, sk[:, k], pos, self.rng), mk + sk[:, k] * self.rng.standard_normal(len(idx)))
                pk = ph[:, k] + 1.0 / self.tau_h ** 2
                self.h[idx, k] = (ph[:, k] * mh[:, k] + (bk - self.eta[k]) / self.tau_h ** 2) / pk + self.rng.standard_normal(len(idx)) / np.sqrt(pk)
                self.b[idx, k] = bk

    # ------------------------------------------------------------------ step B: whole-field moves
    def _step_B(self):
        self.delta, self.cg_it = sample_gmrf(self.E, self.omega, np.full(self.n, 1.0 / self.th['sigma_g'] ** 2 + 1.0 / self.tau ** 2),
                                             (self.a - self.mu0) / self.tau ** 2, self.rng, x0=self.delta)
        for k in range(self.K - 1):
            self.h[:, k], _ = sample_gmrf(self.E, self.omega_h, np.full(self.n, 1.0 / self.th['sigma_h'] ** 2 + 1.0 / self.tau_h ** 2),
                                          (self.b[:, k] - self.eta[k]) / self.tau_h ** 2, self.rng, x0=self.h[:, k])

    # ------------------------------------------------------------------ step C: edge weights
    def _step_C(self):
        self.omega = self.rng.gamma(self.th['a_g'] + self.E.nfwd / 2.0, 1.0 / (self.th['b_g'] + 0.5 * self.E.sq_diff(self.delta)))
        dsum = sum(self.E.sq_diff(self.h[:, k]) for k in range(self.K - 1))
        self.omega_h = self.rng.gamma(self.th['a_h'] + (self.K - 1) * self.E.nfwd / 2.0, 1.0 / (self.th['b_h'] + 0.5 * dsum))

    # ------------------------------------------------------------------ step D: stick baselines (rho)
    def _step_D(self, step=0.2, n_mh=5):
        for k in range(self.K - 1):
            a_ = self.alpha0; bb = (self.K - 1 - k) * self.alpha0
            r = self.b[:, k] - self.h[:, k]                                       # b_k - h_k ~ N(eta_k, tau_h^2) over all voxels
            sh = self.s_h

            def logp(e):                                                         # likelihood of the augmented b + Beta(a, bb) prior on Phi(e / s_h)
                z = e / sh
                return float(-0.5 * ((r - e) ** 2).sum() / self.tau_h ** 2) + (a_ - 1) * log_ndtr(z) + (bb - 1) * log_ndtr(-z) - 0.5 * z * z
            cur = logp(self.eta[k])
            for _ in range(n_mh):
                prop = self.eta[k] + step * self.tau_h / np.sqrt(len(r)) * 10 * self.rng.standard_normal()
                lp = logp(prop)
                if np.log(self.rng.random()) < lp - cur: self.eta[k], cur = prop, lp

    # ------------------------------------------------------------------ step E: scales, class parameters, proportions
    def _step_E(self):
        d = self.Y - self.mu[self.Z]; Delta = np.einsum('ij,ijk,ik->i', d, self.Lam[self.Z], d); nu = self.nu[self.Z]
        self.u = self.rng.gamma((nu + self.D) / 2.0, 2.0 / (nu + Delta))
        self._sample_theta()
        bg = self.Z >= self.K
        for tau in range(self.allowed.shape[0]):
            al = self.allowed[tau]; sel = bg & (self.types == tau)
            cnt = np.bincount(self.Z[sel] - self.K, minlength=self.C).astype(np.float64)
            lam = np.zeros(self.C); lam[al] = self.rng.dirichlet(1.0 + cnt[al]); self.lam[tau] = lam

    def _sample_theta(self):
        self.mu = np.empty((self.J, self.D)); self.Lam = np.empty((self.J, self.D, self.D))
        for j in range(self.J):
            sel = self.Z == j
            post = vb.NW.posterior(self.priors[j], self.Y[sel], self.u[sel], float(sel.sum())) if sel.any() else self.priors[j]
            L = np.atleast_2d(wishart.rvs(df=post.nu, scale=0.5 * (post.W + post.W.T), random_state=self.rng))
            self.Lam[j] = L; self.mu[j] = self.rng.multivariate_normal(post.m, np.linalg.inv(post.beta * L))

    # ------------------------------------------------------------------ run
    def sweep(self):
        self._step_A(); self._step_B(); self._step_C(); self._step_D(); self._step_E()

    def run(self, n_burn=100, n_keep=100, keep_samples=0, callback=None):
        acc = dict(p=np.zeros(self.n), delta=np.zeros(self.n), inv_omega=np.zeros(self.n))
        vol, comp, cgs, samples = [], [], [], []
        for it in range(n_burn + n_keep):
            self.sweep(); cgs.append(self.cg_it)
            if callback: callback(self, it)
            if it >= n_burn:
                T = self.Z < self.K
                acc['p'] += T; acc['delta'] += self.delta; acc['inv_omega'] += 1.0 / self.omega
                vol.append(int(T.sum())); comp.append(np.bincount(self.Z[T], minlength=self.K)[:self.K])
                if len(samples) < keep_samples: samples.append(self.Z.copy())
        for k in acc: acc[k] /= max(n_keep, 1)
        return dict(p=acc['p'], delta_mean=acc['delta'], inv_omega_mean=acc['inv_omega'], vol=np.array(vol), comp=np.array(comp),
                    cg=np.array(cgs), samples=samples)


# ---------------------------------------------------------------------------------------------------------------------- Theta (MC-EM)
# 9 Dec: the joint prior of (delta, omega) is a product of separately normalised factors, so its normaliser Z(Theta) depends on Theta.
# The gradient of log p(y, t | Theta) is therefore  E_{latents | y, t, Theta}[grad log f] - E_{fields ~ prior(Theta)}[grad log f]
# (f = the unnormalised field prior; the label link and the image likelihood are normalised). The second expectation comes from a
# persistent chain of the fields WITHOUT data (PriorChain). In the difference the per-factor constants cancel:
#   d/d log sigma_g : (sum delta^2 [posterior] - sum delta^2 [prior]) / sigma_g^2  + link term (mu_v depends on sigma_g)
#   d/d b_g         : sum omega [prior] - sum omega [posterior]
#   d/d a_g         : sum log omega [posterior] - sum log omega [prior]
# and the same for (sigma_h, a_h, b_h) with the K - 1 stick fields and omega^h.
class PriorChain:
    """persistent Gibbs chain of the field prior (delta, omega, h, omega^h) without data, on the same region"""

    def __init__(self, edges, n, K, theta, seed=0):
        self.E = edges if isinstance(edges, Edges) else Edges(edges, n); self.n = n; self.K = K; self.th = dict(theta)
        self.rng = np.random.default_rng(seed)
        self.delta = np.zeros(n); self.omega = np.full(n, self.th['a_g'] / self.th['b_g'])
        self.h = np.zeros((n, K - 1)); self.omega_h = np.full(n, self.th['a_h'] / self.th['b_h'])

    def sweep(self):
        th = self.th; z = np.zeros(self.n)
        self.delta, _ = sample_gmrf(self.E, self.omega, np.full(self.n, 1.0 / th['sigma_g'] ** 2), z, self.rng, x0=self.delta, tol=1e-6)
        self.omega = self.rng.gamma(th['a_g'] + self.E.nfwd / 2.0, 1.0 / (th['b_g'] + 0.5 * self.E.sq_diff(self.delta)))
        dsum = np.zeros(self.n)
        for k in range(self.K - 1):
            self.h[:, k], _ = sample_gmrf(self.E, self.omega_h, np.full(self.n, 1.0 / th['sigma_h'] ** 2), z, self.rng, x0=self.h[:, k], tol=1e-6)
            dsum += self.E.sq_diff(self.h[:, k])
        self.omega_h = self.rng.gamma(th['a_h'] + (self.K - 1) * self.E.nfwd / 2.0, 1.0 / (th['b_h'] + 0.5 * dsum))


def field_stats(obj):
    """sufficient statistics of the field prior at the current state of a GibbsField or PriorChain"""
    return dict(d2=float((obj.delta ** 2).sum()), w=float(obj.omega.sum()), lw=float(np.log(obj.omega).sum()),
                h2=float((obj.h ** 2).sum()), wh=float(obj.omega_h.sum()), lwh=float(np.log(obj.omega_h).sum()))


def link_stat(G):
    """d log P(T | delta, sigma_g) / d log sigma_g through mu_v = Phi^-1(pi_v) sqrt(sigma_g^2 + tau^2) (posterior chain only).
    Rao-Blackwellised over the utility a: d/d mu log Phi(s (mu + delta) / tau) = s phi(z) / (tau Phi(s z)), z = (mu + delta) / tau,
    s = +1 for tumour, -1 otherwise (the per-voxel a-based version had a variance two orders larger)."""
    s = G.th['sigma_g']; dmu = G.mu0 * s ** 2 / (s ** 2 + G.tau ** 2)                       # d mu / d log sigma
    sg = np.where(G.Z < G.K, 1.0, -1.0); z = (G.mu0 + G.delta) / G.tau
    lr = np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi) - log_ndtr(sg * z))                   # phi(z) / Phi(s z)
    return float((sg * lr / G.tau * dmu).sum())


HYPER = dict(sig=(1.0, 1.0), b=(1.0, 1.0), a=(2.0, 1.0))      # sigma^2 ~ InvGamma(1, 1); b ~ Gamma(1, 1); a ~ Gamma(2, 1)


def theta_gradient(post_stats, prior_stats, link, theta, n_scale=1.0):
    """gradient of log p(Theta | data) w.r.t. (log sigma_g, log a_g, log b_g, log sigma_h, log a_h, log b_h) from accumulated statistics
    (sums over windows, already weighted); n_scale multiplies the data part (hyperprior unscaled)"""
    th = theta; P, Q = post_stats, prior_stats
    sg, ag, bg, sh, ah, bh = th['sigma_g'], th['a_g'], th['b_g'], th['sigma_h'], th['a_h'], th['b_h']
    al, be = HYPER['sig']; ab, bb = HYPER['b']; aa, ba = HYPER['a']
    g = np.zeros(6)
    g[0] = n_scale * ((P['d2'] - Q['d2']) / sg ** 2 + link) + (-2 * (al + 1) + 2 * be / sg ** 2)
    g[1] = n_scale * ag * (P['lw'] - Q['lw']) + ((aa - 1) - ba * ag)
    g[2] = n_scale * bg * (Q['w'] - P['w']) + ((ab - 1) - bb * bg)
    g[3] = n_scale * (P['h2'] - Q['h2']) / sh ** 2 + (-2 * (al + 1) + 2 * be / sh ** 2)
    g[4] = n_scale * ah * (P['lwh'] - Q['lwh']) + ((aa - 1) - ba * ah)
    g[5] = n_scale * bh * (Q['wh'] - P['wh']) + ((ab - 1) - bb * bh)
    return g


THETA_KEYS = ('sigma_g', 'a_g', 'b_g', 'sigma_h', 'a_h', 'b_h')
