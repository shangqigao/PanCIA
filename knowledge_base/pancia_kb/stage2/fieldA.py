"""Stage-2 Bayesian field model, stage A (plan v3 + 9-11 Dec changes; graph stage2_pgm_v9).

One scan (one solve window). Nodes:
  x, omega   structure field (sigma_x = 1, omega_v ~ Gamma(2, b)), product of separately normalised factors, physical edge weights
             w = (1 mm / h)^2; b is FIXED (chosen on a grid by the expert predictive score, 11 Dec), not learned
  c(b)       amplitude by the convention c^2 Var_prior(x_v) + tau^2 = 1 (standard cube of the spacing, amp_c)
  a          tumour utility a_v = Phi^-1(pi_v) + c x_v + n_v,  n_v ~ N(0, tau^2);  S_v = 1[a_v > 0]
  C          class: S_v = 1 -> tumour component ~ rho (stage A: independent per voxel); S_v = 0 -> background class ~ lambda_type(v)
  u, y       Student-t appearance as a scale mixture (nu_j fixed), (mu_j, Lambda_j) within-scan Normal-Wishart
  eta, e     expert perturbation e = sigma_e P eta on a coarse control grid (~5 mm, trilinear P), eta a GMRF scaled to unit mean voxel
             variance (training only; integrated out at inference)
  t          expert label t_v = 1[a_v + e_v + m_v > 0], m_v ~ N(0, tau_t^2), tau_t = 0.3 (voxel-level annotation jitter; training only)
Kernel: A checkerboard joint (C_v, a_v, x_v), x_v integrated given its neighbours (training: bivariate orthant of (S, t));
H elliptical slice moves of x and (x, eta) with C summed out and a integrated, then C, a; Langevin (infinity-MALA) moves of eta;
C omega; D rho; E u, (mu, Lambda), lambda.  Hybrid scheme (freeze_hybrid): after a pilot the per-scan global parameters are
plugged in at their pilot means and only the uncertainty band is sampled every sweep (the rest every bulk_every sweeps)."""
import numpy as np
from scipy.special import ndtri, log_ndtr, owens_t, ndtr
from scipy.stats import wishart
from . import vb
from .gibbs import Edges, sample_gmrf, checkerboard

TAU = 0.1; TAU_T = 0.3; SHAPE = 2.0; ELL_EPS = 5.0            # TAU_T: expert-link nugget (12 Dec: larger than TAU, S keeps TAU)


# ---------------------------------------------------------------------------------------------------------------------- helpers
def phys_edges(ROI, sp):
    """6-neighbour edges with physical weights w = (1 mm / h)^2"""
    I, J, s = vb.build_edges(ROI, sp); sp = np.asarray(sp, float)
    w = (s / sp.min()) ** 2                                 # s = min(sp) / h  ->  1 / h^2 (h in mm)
    return I, J, w.astype(np.float64)


def tn_interval(mean, sd, lo, hi, rng):
    """N(mean, sd^2) truncated to (lo, hi) (bounds may be +-inf), vectorised, tail-safe (sampling on the side away from the tail)"""
    mean = np.asarray(mean, float); sd = np.broadcast_to(np.asarray(sd, float), mean.shape)
    l = (np.broadcast_to(lo, mean.shape) - mean) / sd; u = (np.broadcast_to(hi, mean.shape) - mean) / sd
    flip = l > 0                                                   # work in the lower tail: x -> -x
    l2 = np.where(flip, -u, l); u2 = np.where(flip, -l, u)        # now l2 <= 0 or (both <= ...) with l2 < u2, u2 may be > 0
    lpl, lpu = log_ndtr(l2), log_ndtr(u2)
    r = rng.random(mean.shape)
    # log of Phi(l2) + r (Phi(u2) - Phi(l2)), computed relative to Phi(u2)
    with np.errstate(divide='ignore', invalid='ignore'):
        lp = lpu + np.log1p(-(1 - r) * (1 - np.exp(np.minimum(lpl - lpu, 0.0))))
    x = ndtri(np.clip(np.exp(lp), 1e-300, 1 - 1e-16))
    x = np.clip(x, l2, u2)
    x = np.where(flip, -x, x)
    return mean + sd * x


def tn_mean(m, sd, positive):
    """mean of N(m, sd^2) truncated to (0, inf) where positive else (-inf, 0)"""
    sg = np.where(positive, 1.0, -1.0); z = m / sd
    return m + sg * sd * np.exp(-0.5 * z * z - 0.5 * np.log(2 * np.pi) - log_ndtr(sg * z))


def log_phi2(h, k, r):
    """log P(X < h, Y < k), standard bivariate normal with correlation r. Fast paths when one bound is far in the upper tail
    (P(X < h) ~ 1 -> log Phi(k), and vice versa); Owen's T on the rest; a grid integral in the far lower tail."""
    h = np.asarray(h, float); k = np.asarray(k, float); r = np.broadcast_to(np.asarray(r, float), h.shape)
    out = np.empty(h.shape)
    fh = h > 8.0; fk = (k > 8.0) & ~fh
    out[fh] = log_ndtr(k[fh]); out[fk] = log_ndtr(h[fk])
    rest = ~(fh | fk)
    if np.any(rest):
        hh = h[rest]; kk = k[rest]; rr = r[rest]
        hh = np.where(np.abs(hh) < 1e-10, 1e-10, hh); kk = np.where(np.abs(kk) < 1e-10, 1e-10, kk); s = np.sqrt(1 - rr * rr)
        p = 0.5 * ndtr(hh) + 0.5 * ndtr(kk) - owens_t(hh, (kk - rr * hh) / (hh * s)) - owens_t(kk, (hh - rr * kk) / (kk * s)) \
            - np.where(hh * kk < 0, 0.5, 0.0)
        lp = np.log(np.clip(p, 1e-300, 1.0))
        bad = p < 1e-10                                              # far tail: log int_{-inf}^{h} phi(x) Phi((k - r x)/s) dx
        if np.any(bad):
            hb, kb, rb = hh[bad], kk[bad], rr[bad]; sb = np.sqrt(1 - rb * rb)
            top = np.minimum(hb, 8.0); G = 96; W = 12.0; q = (np.arange(G) + 0.5) / G
            xs = top[:, None] - W * q[None, :] ** 2; dx = 2 * W * q / G                  # nodes dense near the upper limit
            lt = -0.5 * xs ** 2 - 0.5 * np.log(2 * np.pi) + log_ndtr((kb[:, None] - rb[:, None] * xs) / sb[:, None]) + np.log(dx)[None, :]
            mx = lt.max(1); lp[bad] = mx + np.log(np.exp(lt - mx[:, None]).sum(1))
        out[rest] = lp
    return out

def dlogphi2_dk(h, k, r, lp):
    """d/dk log P(X < h, Y < k) = phi(k) Phi((h - r k)/sqrt(1 - r^2)) / P, with lp = log P (log-space, vectorised)"""
    s = np.sqrt(1 - r * r)
    z = -0.5 * k * k - 0.5 * np.log(2 * np.pi) + log_ndtr((h - r * k) / s) - lp
    return np.exp(np.minimum(np.nan_to_num(z, nan=0.0, neginf=-700.0, posinf=50.0), 50.0))   # guarded: such states are rejected anyway


def ess(x, prior_draw, loglik, rng, max_shrink=200):
    """one elliptical slice sampling move (Murray, Adams & MacKay 2010): x ~ N(0, Sigma) prior, likelihood exp(loglik)"""
    nu = prior_draw(); ly = loglik(x) + np.log(rng.random())
    th = rng.uniform(0, 2 * np.pi); lo, hi = th - 2 * np.pi, th
    for i in range(max_shrink):
        xp = x * np.cos(th) + nu * np.sin(th)
        if loglik(xp) > ly: return xp, i + 1
        if th < 0: lo = th
        else: hi = th
        th = rng.uniform(lo, hi)
    return x, max_shrink


class GMRFBlock:
    """conditional prior of a GMRF block: x_B | x_out ~ N(mu_B, Q_BB^-1), Q = diag(dprec) + L(omega) (Edges weights w omega_I).
    Draws of N(0, Q_BB^-1) by perturbation-optimisation on the block (internal edges + external edges onto the block diagonal)."""

    def __init__(self, E, B, omega, dprec, scale=1.0):
        import scipy.sparse as sps
        self.B = np.flatnonzero(B); nb = len(self.B); self.scale = scale
        pos = -np.ones(E.n, np.int64); pos[self.B] = np.arange(nb)
        we = E.w * omega[E.I]; iI, iJ = pos[E.I], pos[E.J]
        internal = (iI >= 0) & (iJ >= 0); extI = (iI >= 0) & (iJ < 0); extJ = (iI < 0) & (iJ >= 0)
        self.iI, self.iJ, self.wi = iI[internal], iJ[internal], we[internal]
        self.ext_b = np.concatenate([iI[extI], iJ[extJ]]); self.ext_o = np.concatenate([E.J[extI], E.I[extJ]])
        self.we_ext = np.concatenate([we[extI], we[extJ]])
        dg = dprec[self.B] + np.bincount(self.iI, self.wi, nb) + np.bincount(self.iJ, self.wi, nb) + np.bincount(self.ext_b, self.we_ext, nb)
        self.dprec_B = dprec[self.B]; self.diag = dg * scale
        self.off = sps.csr_matrix((np.concatenate([-self.wi, -self.wi]) * scale, (np.concatenate([self.iI, self.iJ]), np.concatenate([self.iJ, self.iI]))),
                                  shape=(nb, nb))
        self.nb = nb

    def solve(self, b, x0=None, tol=1e-8):
        from .gibbs import pcg
        x, _ = pcg(lambda v: self.diag * v + self.off @ v, b, 1.0 / self.diag, x0=x0, tol=tol); return x

    def cond_mean(self, x_full):
        r = np.bincount(self.ext_b, self.we_ext * x_full[self.ext_o], self.nb) * self.scale      # -Q_B,out x_out
        return self.solve(r)

    def draw(self, rng, tol=1e-6):
        nb = self.nb; sc = np.sqrt(self.scale)
        z = np.sqrt(self.dprec_B) * rng.standard_normal(nb)
        ze = rng.standard_normal(len(self.wi)) * np.sqrt(self.wi)
        z = z + np.bincount(self.iI, ze, nb) - np.bincount(self.iJ, ze, nb)
        z = z + np.bincount(self.ext_b, rng.standard_normal(len(self.we_ext)) * np.sqrt(self.we_ext), nb)
        return self.solve(sc * z, tol=tol)


def dilate(E, mask, steps=1):
    m = mask.copy()
    for _ in range(steps):
        nb = np.bincount(E.I, m[E.J].astype(float), E.n) + np.bincount(E.J, m[E.I].astype(float), E.n)
        m = m | (nb > 0)
    return m


class CoarseEps:
    """expert perturbation field on a coarse control grid (agreed 11 Dec): eps = P eta, control spacing ~ell mm per axis (integer
    multiples of the voxel spacing), trilinear interpolation P (n x m); eta ~ GMRF with precision s (kappa I + L) on the control grid
    (physical weights (1 mm / H)^2, kappa = 1 / ell^2), s chosen so that the mean voxel variance of P eta is 1."""

    def __init__(self, coords, sp, ell=ELL_EPS, seed=0, n_cal=1000):
        import scipy.sparse as sps
        coords = np.asarray(coords, float); sp = np.asarray(sp, float)
        st = np.maximum(1, np.round(ell / sp)).astype(int); H = st * sp
        lo = coords.min(0); q = (coords - lo) / st; ng = np.floor(q.max(0)).astype(int) + 2
        i0 = np.minimum(np.floor(q).astype(int), ng - 2); f = q - i0
        rows, cols, vals = [], [], []; n = len(coords)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                    idx = np.ravel_multi_index((i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz), tuple(ng))
                    rows.append(np.arange(n)); cols.append(idx); vals.append(w)
        mf = int(np.prod(ng)); Pf = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, mf))
        used = np.flatnonzero(np.asarray(abs(Pf).sum(0)).ravel() > 0)              # 14 Dec: only control points that touch a voxel
        pos = -np.ones(mf, np.int64); pos[used] = np.arange(len(used)); m = len(used)
        self.m, self.n, self.H, self.m_box = m, n, H, mf
        self.P = Pf[:, used].tocsr()
        I, J, w = phys_edges(np.ones(tuple(ng), bool), tuple(H)); keep = (pos[I] >= 0) & (pos[J] >= 0)
        self.Ec = Edges((pos[I[keep]], pos[J[keep]], w[keep]), m); self.kap = 1.0 / ell ** 2; self.ones = np.ones(m)
        rng = np.random.default_rng(12345)                          # fixed: the normaliser is part of the model, not a random quantity
        V = np.mean([np.mean((self.P @ self._draw1(rng)) ** 2) for _ in range(n_cal)])
        self.s = float(V)                                            # Q = s (kappa I + L): Var(P eta) = V / s = 1

    def _draw1(self, rng):
        z, _ = sample_gmrf(self.Ec, self.ones, np.full(self.m, self.kap), np.zeros(self.m), rng, tol=1e-8); return z

    def draw(self, rng):
        return self._draw1(rng) / np.sqrt(self.s)

    def voxel_var(self, n_draw=400, seed=4321):
        """per-voxel prior variance of eps = P eta (Monte Carlo, fixed seed; mean over voxels is 1 by construction)"""
        rng = np.random.default_rng(seed); return np.mean([(self.P @ self.draw(rng)) ** 2 for _ in range(n_draw)], 0)

    def exact_voxel_var(self, batch=64):
        """exact per-voxel prior variance of P eta: diag(P Q^-1 P^T). Only the entries of Q^-1 between control points that share a voxel
        are needed (the pattern of P^T P); they are read from sparse-LU solves, a batch of unit vectors at a time."""
        import scipy.sparse as sps
        from scipy.sparse.linalg import splu
        off, dL = self.Ec.laplacian(self.ones); Q = (self.s * (sps.diags(self.kap + dL) + off)).tocsc(); lu = splu(Q)
        G = (self.P.T @ self.P).tocsc(); G.data[:] = 1.0; rows, cols, vals = [], [], []
        for a0 in range(0, self.m, batch):
            idx = np.arange(a0, min(a0 + batch, self.m)); E = np.zeros((self.m, len(idx))); E[idx, np.arange(len(idx))] = 1.0; X = lu.solve(E)
            for c_, j in enumerate(idx):
                r = G.indices[G.indptr[j]:G.indptr[j + 1]]; rows.append(r); cols.append(np.full(len(r), j)); vals.append(X[r, c_])
        Cs = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.m, self.m))
        return np.asarray((self.P @ Cs).multiply(self.P).sum(1)).ravel()

    def unit_P(self):
        """interpolation matrix with rows scaled so that every voxel of P eta has prior variance exactly 1 (20 Dec: the plain trilinear
        P gives per-voxel variances of about 0.5 to 2 around a mean of 1, so P(S_v = 1) = pi_v held only on average)"""
        if getattr(self, 'Pn', None) is None:
            import scipy.sparse as sps
            self.vv_exact = self.exact_voxel_var(); self.Pn = (sps.diags(1.0 / np.sqrt(self.vv_exact)) @ self.P).tocsr()
        return self.Pn

    def quad(self, eta):
        """eta^T Q eta (its prior expectation is m)"""
        return float(self.s * (self.kap * (eta ** 2).sum() + self.Ec.sq_diff(eta).sum()))


# ---------------------------------------------------------------------------------------------------------------------- tables
_CT = {}


def var_x(b, sp, n_side=32, sweeps=150, burn=30, seed=0):
    """prior variance of x_v (interior of a standard cube of the given spacing), Monte Carlo over the prior chain"""
    ROI = np.ones((n_side,) * 3, bool); n = ROI.sum(); E = Edges(phys_edges(ROI, sp), n)
    rng = np.random.default_rng(seed); x = np.zeros(n); om = np.full(n, SHAPE / b)
    inner = np.zeros(ROI.shape, bool); m = n_side // 5; inner[m:-m, m:-m, m:-m] = True; inner = inner.ravel(); acc = []
    for i in range(burn + sweeps):
        x, _ = sample_gmrf(E, om, np.ones(n), np.zeros(n), rng, x0=x, tol=1e-6)
        om = rng.gamma(SHAPE + E.nfwd / 2.0, 1.0 / (b + 0.5 * E.sq_diff(x)))
        if i >= burn: acc.append(float(np.mean(x[inner] ** 2)))
    return float(np.mean(acc))


def amp_c(b, sp, tau=TAU):
    """amplitude c(b) by the convention c^2 Var_prior(x_v) + tau^2 = 1 (cached per (b, spacing); b is fixed, so one value per run)"""
    key = (round(float(b), 6), tuple(np.round(np.asarray(sp, float), 3)))
    if key not in _CT: _CT[key] = float(np.sqrt((1 - tau ** 2) / var_x(b, sp)))
    return _CT[key]


# ---------------------------------------------------------------------------------------------------------------------- prior chain of x
class XPrior:
    """prior chain of (x, omega) at b (used only to simulate windows from the model)"""
    def __init__(self, E, n, b, seed=0):
        self.E, self.n, self.b = E, n, b; self.rng = np.random.default_rng(seed)
        self.x = np.zeros(n); self.omega = np.full(n, SHAPE / b)

    def sweep(self):
        self.x, _ = sample_gmrf(self.E, self.omega, np.ones(self.n), np.zeros(self.n), self.rng, x0=self.x, tol=1e-6)
        self.omega = self.rng.gamma(SHAPE + self.E.nfwd / 2.0, 1.0 / (self.b + 0.5 * self.E.sq_diff(self.x)))


# ---------------------------------------------------------------------------------------------------------------------- sampler
def v5kw(w):
    """design-v5 options carried by a window dict: evidence weight, fixed background / tumour classes and mixing weights"""
    return dict(w=w.get('ew', 1.0), bg_fixed=w.get('bg_fixed'), lam_fixed=w.get('lam_fixed'), tum_fixed=w.get('tum_fixed'), rho_fixed=w.get('rho_fixed'))


class StageA:
    """Y (n, D); pi (n); coords (n, 3) grid coordinates; types / allowed as vb.Model; tum_prior / bg_priors vb.NW; edges = phys_edges;
    nu (K + C) fixed; b, c (fixed); t (expert labels), sigma_e and eps_sp (spacing for the coarse expert grid) for training, else None."""

    def __init__(self, Y, pi, coords, types, allowed, tum_prior, bg_priors, edges, nu, b, c, K=4, alpha0=0.25, tau=TAU, tau_t=TAU_T,
                 t=None, sigma_e=None, eps_scale=None, seed=0, eps_sp=None, w=1.0, bg_fixed=None, lam_fixed=None, tum_fixed=None, rho_fixed=None):
        self.Y = np.asarray(Y, np.float64); self.n, self.D = self.Y.shape
        self.mu0 = ndtri(np.clip(np.asarray(pi, np.float64), 1e-9, 1 - 1e-9)); self.colour = checkerboard(coords)
        self.types = np.asarray(types, np.int64); self.allowed = np.asarray(allowed, bool); self.C = self.allowed.shape[1]
        self.K = int(K); self.J = self.K + self.C; self.alpha0 = float(alpha0); self.tau = float(tau); self.tau_t = float(tau_t)
        self.st = float(np.hypot(tau, tau_t))                                     # sd of n + m (given x, e)
        self.eta_steps = 5                                                           # Langevin steps of eta per sweep (training only)
        # 18 Dec (design v5): w = weight of the tumour-vs-background appearance evidence (level 1; the class given S stays at full
        # weight); bg_fixed = [(m_j, Lambda_j)] fixed background classes (anchored outside the solve region, never sampled)
        self.w = float(w); self.bg_fixed = None if bg_fixed is None else [(np.asarray(m, np.float64), np.asarray(L, np.float64)) for m, L in bg_fixed]
        if self.bg_fixed is not None: assert len(self.bg_fixed) == self.C; bg_priors = [None] * self.C
        # lam_fixed: fixed background mixing weights (one row per type); None = sampled (Dirichlet(1 + counts))
        self.lam_fixed = None if lam_fixed is None else np.atleast_2d(np.asarray(lam_fixed, np.float64))
        # tum_fixed / rho_fixed (18 Dec, direction 2): tumour components anchored on the outline core (fitted once, never sampled)
        self.tum_fixed = None if tum_fixed is None else [(np.asarray(m, np.float64), np.asarray(L, np.float64)) for m, L in tum_fixed]
        self.rho_fixed = None if rho_fixed is None else np.asarray(rho_fixed, np.float64)
        if self.tum_fixed is not None: assert len(self.tum_fixed) == self.K and self.rho_fixed is not None
        self.all_fixed = self.tum_fixed is not None and self.bg_fixed is not None and self.lam_fixed is not None
        self._lc = None
        self.priors = [tum_prior] * self.K + list(bg_priors); self.nu = np.asarray(nu, np.float64)
        self.E = Edges(edges, self.n); self.mask_bg = self.allowed[self.types]
        self.b, self.c = float(b), float(c); self.rng = np.random.default_rng(seed)
        self.t = None if t is None else np.asarray(t, bool); self.sigma_e = sigma_e
        self.CE = None
        if self.t is not None:
            assert eps_sp is not None, 'training needs eps_sp (the coarse expert field)'
            self.CE = CoarseEps(coords, eps_sp, seed=seed + 99)

    def __getstate__(self):
        """copy / pickle without the SuperLU factor (not picklable); it is rebuilt from the stored sparse A on restore (identical)"""
        st = dict(self.__dict__); st.pop('pc_lu', None); st.pop('_ll', None); st['_lc'] = None; return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        if st.get('pc_A') is not None:
            from scipy.sparse.linalg import splu
            self.pc_lu = splu(self.pc_A)

    STATE_KEYS = ('x', 'omega', 'a', 'Cl', 'u', 'rho', 'lam', 'mu', 'Lam', 'eta', 'eps', 'band', 'band_frac0', 'hybrid', 'bulk_every', '_hk',
                  'pc_A', 'pc_W', 'pc_se', 'pc_delta', 'mala_delta', 'adapt_mala', 'adapt_gain', 'sigma_e', 'b', 'c')

    def chain_state(self):
        """everything that changes during sampling (for a compact checkpoint; the data are rebuilt from the scan on resume)"""
        st = {k: getattr(self, k) for k in self.STATE_KEYS if hasattr(self, k)}
        st['rng'] = self.rng.bit_generator.state; return st

    def load_chain_state(self, st):
        st = dict(st); self.rng.bit_generator.state = st.pop('rng')
        for k, v in st.items(): setattr(self, k, v)
        self._ll = None
        if getattr(self, 'pc_A', None) is not None:
            from scipy.sparse.linalg import splu
            self.pc_lu = splu(self.pc_A)
        return self

    def set_hyper(self, b, c, sigma_e=None):
        self.b, self.c = float(b), float(c)
        if sigma_e is not None: self.sigma_e = float(sigma_e)

    # ------------------------------------------------------------------ state
    def init(self, S0):
        S0 = np.asarray(S0, bool)
        self.a = np.where(S0, np.maximum(self.mu0, 0.1), np.minimum(self.mu0, -0.1))
        self.x = (self.a - self.mu0) / self.c; self.omega = np.full(self.n, SHAPE / self.b)
        self.rho = np.full(self.K, 1.0 / self.K) if self.rho_fixed is None else self.rho_fixed.copy()
        self.lam = np.where(self.allowed, 1.0, 0.0); self.lam /= np.maximum(self.lam.sum(1, keepdims=True), 1e-12)
        if self.lam_fixed is not None: self.lam = self.lam_fixed.copy()
        self.Cl = np.where(S0, 0, self.K + np.argmax(self.mask_bg, 1)); self.u = np.ones(self.n)
        if self.t is not None:
            self.eta = self.CE.draw(self.rng); self.eps = self.CE.P @ self.eta      # start at a prior draw (eta = 0 is atypical: score -m)
        self._sample_theta()
        return self

    @property
    def S(self):
        return self.Cl < self.K

    def log_lik_t(self, idx):
        """per-voxel Student-t log-likelihood of every class; cached for all voxels until (mu, Lambda) change (15 Dec)"""
        if getattr(self, '_ll', None) is None: self._ll = self._log_lik_t(np.arange(self.n))
        return self._ll[idx]

    def _log_lik_t(self, idx):
        Y = self.Y[idx]; D = self.D; out = np.empty((len(Y), self.J))
        from scipy.special import gammaln
        for j in range(self.J):
            d = Y - self.mu[j]; Delta = np.einsum('ij,jk,ik->i', d, self.Lam[j], d); nu = self.nu[j]
            out[:, j] = (gammaln((nu + D) / 2) - gammaln(nu / 2) - 0.5 * D * np.log(nu * np.pi) + 0.5 * np.linalg.slogdet(self.Lam[j])[1]
                         - 0.5 * (nu + D) * np.log1p(Delta / nu))
        return out

    def _ltlb(self, idx=None):
        """per-voxel class log-weights with the two-level evidence (design v5): columns lt_k = log rho_k + log p_k(y) + (w - 1) L_T,
        lb_j = log lambda_j + log p_j(y) + (w - 1) L_B, with L_T = log sum_k rho_k p_k(y), L_B = log sum_j lambda_j p_j(y). Then
        logsumexp(lt) = w L_T, logsumexp(lb) = w L_B (the tempered tumour-vs-background evidence), and the class given S is drawn at
        full weight. w = 1 is the untempered model."""
        if getattr(self, 'all_fixed', False):                                   # everything fixed: one evidence map for the whole run
            if getattr(self, '_lc', None) is None or self._lc[0] != self.w:
                self._lc = None; self.all_fixed = False; lt, lb = self._ltlb(); self.all_fixed = True; self._lc = (self.w, lt, lb)
            return (self._lc[1], self._lc[2]) if idx is None else (self._lc[1][idx], self._lc[2][idx])
        if idx is None: idx = np.arange(self.n)
        ll = self.log_lik_t(idx)
        with np.errstate(divide='ignore'):
            lt = ll[:, :self.K] + np.log(self.rho)[None, :]
            lb = ll[:, self.K:] + np.log(self.lam[self.types[idx]]); lb[~self.mask_bg[idx]] = -np.inf
        if self.w != 1.0:
            lt = lt + (self.w - 1.0) * np.logaddexp.reduce(lt, 1)[:, None]; lb = lb + (self.w - 1.0) * np.logaddexp.reduce(lb, 1)[:, None]
        return lt, lb

    # ------------------------------------------------------------------ A: checkerboard joint (C, a, x)
    def _step_A(self, mask=None):
        """checkerboard joint draw of (C_v, a_v, x_v) given the neighbours; x_v integrated for (C_v, a_v); in training the expert
        latent is integrated as well: P(S_v, t_v) is a bivariate orthant of (a_v, a_v + e_v + m_v), m_v ~ N(0, tau_t^2).
        mask: restrict to these voxels (hybrid scheme: the band)"""
        c, tau = self.c, self.tau
        for col in (0, 1):
            idx = np.flatnonzero((self.colour == col) if mask is None else ((self.colour == col) & mask))
            if len(idx) == 0: continue
            s, wsum = self.E.neighbour_sum(self.x, self.omega); p = 1.0 + wsum[idx]; m = s[idx] / p
            ma = self.mu0[idx] + c * m; va = tau ** 2 + c * c / p                     # a_v | neighbours (x_v integrated)
            sa = np.sqrt(va)
            if self.t is None:
                lT = log_ndtr(ma / sa); lB = log_ndtr(-ma / sa)
            else:
                e = self.sigma_e * self.eps[idx]; sT = np.where(self.t[idx], 1.0, -1.0)
                sb = np.sqrt(va + self.tau_t ** 2); r = np.sqrt(va) / sb
                lT = log_phi2(ma / sa, sT * (ma + e) / sb, sT * r)
                lB = log_phi2(-ma / sa, sT * (ma + e) / sb, -sT * r)
            lt, lb = self._ltlb(idx)
            lp = np.concatenate([lt + lT[:, None], lb + lB[:, None]], 1)
            Cl = np.argmax(lp + self.rng.gumbel(size=lp.shape), 1); self.Cl[idx] = Cl; T = Cl < self.K
            if self.t is None:
                a = tn_interval(ma, sa, np.where(T, 0.0, -np.inf), np.where(T, np.inf, 0.0), self.rng)
            else:
                a = self._draw_a(ma, sa, T, sT, e)
            pp = p + c * c / tau ** 2
            self.x[idx] = (p * m + c * (a - self.mu0[idx]) / tau ** 2) / pp + self.rng.standard_normal(len(idx)) / np.sqrt(pp)
            self.a[idx] = a

    def _draw_a(self, m, sd, S, sT, e):
        """a ~ N(m, sd^2) 1[a on the S side] Phi(s_T (a + e) / tau_t): rejection (20 rounds), then inverse CDF on a grid"""
        tau = self.tau_t; out = np.empty(len(m)); todo = np.arange(len(m))
        for _ in range(20):
            aa = tn_interval(m[todo], sd[todo], np.where(S[todo], 0.0, -np.inf), np.where(S[todo], np.inf, 0.0), self.rng)
            acc = np.log(self.rng.random(len(todo))) < log_ndtr(sT[todo] * (aa + e[todo]) / tau)
            out[todo[acc]] = aa[acc]; todo = todo[~acc]
            if len(todo) == 0: break
        self.n_grid = len(todo)
        if len(todo):
            mm, ss, SS, st, ee = m[todo], sd[todo], S[todo], sT[todo], e[todo]; G = 600
            thr = -ee
            centre = np.where(SS, np.maximum(0.0, np.minimum(thr, mm)), np.minimum(0.0, np.maximum(thr, mm)))
            w8 = 8 * np.maximum(ss, tau)
            lo = np.where(SS, np.maximum(0.0, centre - w8), centre - w8); hi = np.where(SS, centre + w8, np.minimum(0.0, centre + w8))
            q = (np.arange(G) + 0.5) / G; grid = lo[:, None] + (hi - lo)[:, None] * q[None, :]
            lw = -0.5 * ((grid - mm[:, None]) / ss[:, None]) ** 2 + log_ndtr(st[:, None] * (grid + ee[:, None]) / tau)
            w = np.exp(lw - lw.max(1, keepdims=True)); cdf = np.cumsum(w, 1); cdf /= cdf[:, -1:]
            r = self.rng.random(len(todo)); j = (cdf < r[:, None]).sum(1)
            out[todo] = lo + (hi - lo) * (j + self.rng.random(len(todo))) / G
        return out

    # ------------------------------------------------------------------ C: edge weights
    def _step_C(self):
        self.omega = self.rng.gamma(SHAPE + self.E.nfwd / 2.0, 1.0 / (self.b + 0.5 * self.E.sq_diff(self.x)))

    # ------------------------------------------------------------------ D, E
    def _step_D(self):
        if self.rho_fixed is not None: return
        cnt = np.bincount(self.Cl[self.S], minlength=self.K)[:self.K]
        self.rho = np.maximum(self.rng.dirichlet(self.alpha0 + cnt), 1e-300)

    def _sample_theta(self):
        if getattr(self, 'all_fixed', False) and getattr(self, 'mu', None) is not None: return
        self._ll = None                                                                  # appearance changes: invalidate the cache
        self.mu = np.empty((self.J, self.D)); self.Lam = np.empty((self.J, self.D, self.D))
        for j in range(self.J):
            if self.bg_fixed is not None and j >= self.K:
                self.mu[j], self.Lam[j] = self.bg_fixed[j - self.K]; continue
            if self.tum_fixed is not None and j < self.K:
                self.mu[j], self.Lam[j] = self.tum_fixed[j]; continue
            sel = self.Cl == j
            post = vb.NW.posterior(self.priors[j], self.Y[sel], self.u[sel], float(sel.sum())) if sel.any() else self.priors[j]
            L = np.atleast_2d(wishart.rvs(df=post.nu, scale=0.5 * (post.W + post.W.T), random_state=self.rng))
            self.Lam[j] = L; self.mu[j] = self.rng.multivariate_normal(post.m, np.linalg.inv(post.beta * L))

    def _step_E(self):
        if getattr(self, 'all_fixed', False): return                              # nothing to update (u only feeds the NW posteriors)
        d = self.Y - self.mu[self.Cl]; Delta = np.einsum('ij,ijk,ik->i', d, self.Lam[self.Cl], d); nu = self.nu[self.Cl]
        self.u = self.rng.gamma((nu + self.D) / 2.0, 2.0 / (nu + Delta))
        self._sample_theta()
        bg = ~self.S
        for ty in range(self.allowed.shape[0] if self.lam_fixed is None else 0):
            al = self.allowed[ty]; sel = bg & (self.types == ty)
            cnt = np.bincount(self.Cl[sel] - self.K, minlength=self.C).astype(np.float64)
            lam = np.zeros(self.C); lam[al] = self.rng.dirichlet(1.0 + cnt[al]); self.lam[ty] = lam

    def _prior_x(self):
        z, _ = sample_gmrf(self.E, self.omega, np.ones(self.n), np.zeros(self.n), self.rng, tol=1e-6); return z

    # ------------------------------------------------------------------ H: slice moves with the classes summed out
    def _lp_S(self, x, e=None):
        """per-voxel log P(S_v = 1, t_v | x_v, e_v) and log P(S_v = 0, t_v | x_v, e_v) (utilities integrated)"""
        u = self.mu0 + self.c * x
        if self.t is None: return log_ndtr(u / self.tau), log_ndtr(-u / self.tau)
        sT = np.where(self.t, 1.0, -1.0); k = sT * (u + e) / self.st; r = sT * self.tau / self.st
        return log_phi2(u / self.tau, k, r), log_phi2(-u / self.tau, k, -r)

    def _ll_grad_e(self, x, e, LT, LB):
        """summed log-likelihood with C summed out and a integrated, and its gradient with respect to the voxel expert field e"""
        u = self.mu0 + self.c * x; tau = self.tau; sT = np.where(self.t, 1.0, -1.0)
        st = self.st; h = u / tau; k = sT * (u + e) / st; r = sT * tau / st
        l1 = log_phi2(h, k, r); l0 = log_phi2(-h, k, -r)
        A1 = LT + l1; A0 = LB + l0; L = np.logaddexp(A1, A0)
        w1 = np.exp(A1 - L); w0 = 1.0 - w1
        g = (w1 * dlogphi2_dk(h, k, r, l1) + w0 * dlogphi2_dk(-h, k, -r, l0)) * sT / st
        return float(L.sum()), g

    def _eta_mala(self, LT, LB, steps=5):
        """preconditioned Crank-Nicolson Langevin moves of the coarse expert field (infinity-MALA, Cotter et al. 2013), prior covariance
        C = Q^-1 as preconditioner; potential Phi(eta) = -l(eta); step delta adapted towards acceptance 0.55"""
        CE, se = self.CE, self.sigma_e
        def solveQ(v):
            from .gibbs import pcg
            off, dL = CE.Ec.laplacian(CE.ones); diag = CE.s * (CE.kap + dL)
            z, _ = pcg(lambda q: diag * q + CE.s * (off @ q), v, 1.0 / diag, tol=1e-8); return z
        def phi_grad(eta):
            l, ge = self._ll_grad_e(self.x, se * (CE.P @ eta), LT, LB)
            return -l, -se * (CE.P.T @ ge)                                      # Phi and D Phi
        d = getattr(self, 'mala_delta', 0.05); acc = 0
        u = self.eta; Pu, Du = phi_grad(u); CDu = solveQ(Du)
        for _ in range(steps):
            xi = CE.draw(self.rng)
            v = ((2 - d) * u - 2 * d * CDu + np.sqrt(8 * d) * xi) / (2 + d)
            Pv, Dv = phi_grad(v); CDv = solveQ(Dv)
            def rho(a, b, Pa, Da, CDa):
                return Pa + 0.5 * (b - a) @ Da + 0.25 * d * (a + b) @ Da + 0.25 * d * (Da @ CDa)
            la = rho(u, v, Pu, Du, CDu) - rho(v, u, Pv, Dv, CDv)
            if np.isfinite(Pv) and np.all(np.isfinite(Dv)) and np.isfinite(la) and np.log(self.rng.random()) < la:
                u, Pu, Du, CDu = v, Pv, Dv, CDv; acc += 1
        self.eta = u; self.eps = CE.P @ u
        rate = acc / steps; self.mala_acc = rate
        if getattr(self, 'adapt_mala', True): self.mala_delta = float(np.clip(d * np.exp(0.5 * (rate - 0.55)), 1e-5, 1.0))

    def LTLB_all(self):
        """per-voxel log appearance evidence of tumour (sum_k rho_k p(y|k)) and of background (sum_j lambda_j p(y|j)), all voxels"""
        lt, lb = self._ltlb()
        return np.logaddexp.reduce(lt, 1), np.logaddexp.reduce(lb, 1)

    def eta_precond(self, LT, LB, h=0.02):
        """fixed Newton (Laplace) preconditioner for the eta moves: A = Q + sigma_e^2 P^T W P, W_v the curvature of minus the per-voxel
        log-likelihood in e_v at the current state (central differences of the analytic gradient, clipped at 0). Sparse LU (14 Dec;
        the control grid has up to ~1e4 points on real windows). Computed only at fixed times (end of the pilot, curvature refreshes);
        between them the kernel is a fixed preconditioned MALA (exactly pi-invariant)."""
        import scipy.sparse as sps
        from scipy.sparse.linalg import splu
        CE, se = self.CE, self.sigma_e; e = se * self.eps
        _, gp = self._ll_grad_e(self.x, e + h, LT, LB); _, gm = self._ll_grad_e(self.x, e - h, LT, LB)
        W = np.clip(-(gp - gm) / (2 * h), 0.0, 1e6); self.pc_W = W
        off, dL = CE.Ec.laplacian(CE.ones)
        Q = CE.s * (sps.diags(CE.kap + dL) + off)
        Pd = sps.diags(np.sqrt(W)) @ CE.P
        self.pc_A = (Q + se * se * (Pd.T @ Pd)).tocsc(); self.pc_lu = splu(self.pc_A); self.pc_se = se
        self.pc_delta = getattr(self, 'pc_delta', 0.5)
        return float(np.mean(W))

    def _pc_draw(self):
        """z ~ N(0, A^-1) by perturbation: A = s kap I + s L + sigma_e^2 P^T W P is a sum of local terms"""
        CE, se, rng = self.CE, self.pc_se, self.rng
        z = np.sqrt(CE.s * CE.kap) * rng.standard_normal(CE.m) + np.sqrt(CE.s) * CE.Ec.edge_noise(CE.ones, rng) \
            + se * (CE.P.T @ (np.sqrt(self.pc_W) * rng.standard_normal(CE.n)))
        return self.pc_lu.solve(z)

    def _eta_pmala(self, LT, LB, steps=5):
        """preconditioned MALA of eta with the fixed preconditioner M = A^-1 (eta_precond): eta' = eta + delta/2 M grad + sqrt(delta) M^1/2 z;
        target log pi(eta) = -1/2 eta^T Q eta + l(sigma_e P eta); Metropolis-Hastings with the same M both ways"""
        CE, se, A, lu = self.CE, self.sigma_e, self.pc_A, self.pc_lu; d = self.pc_delta
        def logp_grad(eta):
            l, ge = self._ll_grad_e(self.x, se * (CE.P @ eta), LT, LB)
            return l - 0.5 * CE.quad(eta), se * (CE.P.T @ ge) - CE.s * (CE.kap * eta + self._lap_eta(eta))
        def logq(to, frm, gfrm):                                    # log N(to; frm + d/2 M g, d M) up to a constant (M = A^-1)
            r = to - frm - 0.5 * d * lu.solve(gfrm); return -0.5 / d * float(r @ (A @ r))
        u = self.eta; lu_, gu = logp_grad(u); acc = 0
        for _ in range(steps):
            v = u + 0.5 * d * lu.solve(gu) + np.sqrt(d) * self._pc_draw()
            lv, gv = logp_grad(v)
            la = lv - lu_ + logq(u, v, gv) - logq(v, u, gu)
            if np.isfinite(lv) and np.all(np.isfinite(gv)) and np.isfinite(la) and np.log(self.rng.random()) < la:
                u, lu_, gu = v, lv, gv; acc += 1
        self.eta = u; self.eps = CE.P @ u; rate = acc / steps; self.mala_acc = rate
        if getattr(self, 'adapt_mala', True):                                                 # gain 0.5, or a diminishing gain set by
            g = float(getattr(self, 'adapt_gain', 0.5))                                         # the fit (15 Dec: frozen step sizes let
            self.pc_delta = float(np.clip(d * np.exp(g * (rate - 0.574)), 1e-5, 4.0))           # eta stall when sigma_e moved)

    def _lap_eta(self, eta):
        off, dL = self.CE.Ec.laplacian(self.CE.ones); return dL * eta + off @ eta

    def _eta_moves(self, tot):
        """slice moves of the coarse expert field: joint (x, eta), then eta alone; tot(x, e) is the summed log-likelihood"""
        se, n, CE = self.sigma_e, self.n, self.CE
        z0 = np.concatenate([self.x, self.eta])
        z, self.ess_xe = ess(z0, lambda: np.concatenate([self._prior_x(), CE.draw(self.rng)]),
                             lambda v: tot(v[:n], se * (CE.P @ v[n:])), self.rng)
        self.x, self.eta = z[:n].copy(), z[n:].copy()
        self.eta, self.ess_e = ess(self.eta, lambda: CE.draw(self.rng), lambda v: tot(self.x, se * (CE.P @ v)), self.rng)
        self.eps = CE.P @ self.eta
        if getattr(self, '_LTLB', None) is not None:
            if getattr(self, 'pc_lu', None) is not None: self._eta_pmala(*self._LTLB, steps=self.eta_steps)
            elif getattr(self, 'use_mala', True): self._eta_mala(*self._LTLB)

    def _step_H(self):
        """elliptical slice moves of x (then eps) with the class C_v (hence S_v) summed out:
        p(y_v, t_v | x_v, e_v) = L_T P(S=1, t | x, e) + L_B P(S=0, t | x, e),  L_T = sum_k rho_k p(y|k),  L_B = sum_j lambda_j p(y|j);
        then C | x, e, y, t exactly, then a | x, e, S, t. Lets the boundary move with the field instead of voxel by voxel."""
        lt, lb = self._ltlb()
        LT = np.logaddexp.reduce(lt, 1); LB = np.logaddexp.reduce(lb, 1); self._LTLB = (LT, LB)
        def tot(x, e=None):
            l1, l0 = self._lp_S(x, e); return float(np.logaddexp(LT + l1, LB + l0).sum())
        se = self.sigma_e if self.t is not None else 0.0
        e = se * self.eps if self.t is not None else None
        self.x, self.ess_x = ess(self.x, self._prior_x, lambda v: tot(v, e), self.rng)
        if self.t is not None:
            # joint slice move of (x, eps): the expert label constrains c x + sigma_e eps, a ridge that separate moves cross slowly
            self._eta_moves(lambda xv, ev: tot(xv, ev)); e = se * self.eps
        l1, l0 = self._lp_S(self.x, e)
        lp = np.concatenate([lt + l1[:, None], lb + l0[:, None]], 1)
        self.Cl = np.argmax(lp + self.rng.gumbel(size=lp.shape), 1)
        u = self.mu0 + self.c * self.x
        if self.t is None:
            self.a = tn_interval(u, self.tau, np.where(self.S, 0.0, -np.inf), np.where(self.S, np.inf, 0.0), self.rng)
        else:
            self.a = self._draw_a(u, np.full(self.n, self.tau), self.S, np.where(self.t, 1.0, -1.0), e)

    # ------------------------------------------------------------------ Hb: slice moves restricted to the uncertainty band
    def _step_Hb(self, B):
        idx = np.flatnonzero(B)
        if len(idx) == 0: return
        lt, lb = self._ltlb(idx)
        LT = np.logaddexp.reduce(lt, 1); LB = np.logaddexp.reduce(lb, 1)
        mu0 = self.mu0[idx]; c, tau = self.c, self.tau
        tB = None if self.t is None else self.t[idx]
        def lpS(xb, eb):
            u = mu0 + c * xb
            if tB is None: return log_ndtr(u / tau), log_ndtr(-u / tau)
            sT = np.where(tB, 1.0, -1.0); k = sT * (u + eb) / self.st; r = sT * tau / self.st
            return log_phi2(u / tau, k, r), log_phi2(-u / tau, k, -r)
        def tot(xb, eb):
            l1, l0 = lpS(xb, eb); return float(np.logaddexp(LT + l1, LB + l0).sum())
        import time as _t; prof = getattr(self, 'prof', None); t0 = _t.time()
        Gx = GMRFBlock(self.E, B, self.omega, np.ones(self.n)); mx = Gx.cond_mean(self.x)
        se = self.sigma_e if self.t is not None else 0.0
        eb = se * self.eps[idx] if self.t is not None else None
        xi, self.ess_x = ess(self.x[idx] - mx, lambda: Gx.draw(self.rng), lambda v: tot(mx + v, eb), self.rng)
        self.x[idx] = mx + xi
        if prof is not None: t1 = _t.time(); prof['band_x_slice'] = prof.get('band_x_slice', 0) + t1 - t0; t0 = t1
        if self.t is not None:
            # coarse expert field: global eta move (cheap prior draws), likelihood over all voxels (x fixed outside the band)
            ltA, lbA = self.LTLB_all()
            def totA(xv, ev):
                l1, l0 = self._lp_S(xv, ev); return float(np.logaddexp(ltA + l1, lbA + l0).sum())
            CE = self.CE
            if getattr(self, 'eta_slice', False):
                self.eta, self.ess_e = ess(self.eta, lambda: CE.draw(self.rng), lambda v: totA(self.x, se * (CE.P @ v)), self.rng)
                self.eps = CE.P @ self.eta
            if getattr(self, 'pc_lu', None) is not None: self._eta_pmala(ltA, lbA, steps=self.eta_steps)
            elif getattr(self, 'use_mala', True): self._eta_mala(ltA, lbA)
            eb = se * self.eps[idx]
            if prof is not None: t1 = _t.time(); prof['eta_moves'] = prof.get('eta_moves', 0) + t1 - t0; t0 = t1
        if self.t is not None and not (getattr(self, 'hybrid', False) and self.bulk_every == 1):
            # (C, a) were integrated in the eta move: redraw them on every voxel from their full conditionals. Skipped (15 Dec) when
            # the voxels outside the band are redrawn jointly (C, a, x) by step A right after this step in the same sweep: every (C, a)
            # is then redrawn after the collapsed eta move before any step conditions on it (partially collapsed Gibbs order)
            eA = se * self.eps; l1, l0 = self._lp_S(self.x, eA)
            ltm, lbm = self._ltlb()
            lpA = np.concatenate([ltm + l1[:, None], lbm + l0[:, None]], 1)
            self.Cl = np.argmax(lpA + self.rng.gumbel(size=lpA.shape), 1)
            self.a = self._draw_a(self.mu0 + self.c * self.x, np.full(self.n, tau), self.S, np.where(self.t, 1.0, -1.0), eA)
        if prof is not None: t1 = _t.time(); prof['global_redraw'] = prof.get('global_redraw', 0) + t1 - t0; t0 = t1
        l1, l0 = lpS(self.x[idx], eb)
        lp = np.concatenate([lt + l1[:, None], lb + l0[:, None]], 1)
        self.Cl[idx] = np.argmax(lp + self.rng.gumbel(size=lp.shape), 1)
        S = self.Cl[idx] < self.K; u = mu0 + c * self.x[idx]
        if self.t is None:
            self.a[idx] = tn_interval(u, tau, np.where(S, 0.0, -np.inf), np.where(S, np.inf, 0.0), self.rng)
        else:
            self.a[idx] = self._draw_a(u, np.full(len(idx), tau), S, np.where(tB, 1.0, -1.0), eb)
        if prof is not None: prof['band_redraw'] = prof.get('band_redraw', 0) + _t.time() - t0; prof['n'] = prof.get('n', 0) + 1
        self.band_frac = len(idx) / self.n

    def freeze_hybrid(self, pilot=20, near_z=3.0):
        """hybrid scheme (agreed 11 Dec): a pilot of full sweeps; then the per-scan global parameters (mu_j, Lambda_j, rho, lambda) are
        fixed at their pilot posterior means (plug-in, the role of VI for the global part), the voxels outside the band are fixed at
        the last pilot state (conditioned on), and only the band is sampled (step A on the band, band slice moves, omega).
        Band = voxels whose S varied or disagreed with t during the second half of the pilot, or near either threshold now."""
        h = max(1, pilot // 2); sS = np.zeros(self.n); sM = np.zeros(self.n)
        acc = dict(mu=0.0, Lam=0.0, rho=0.0, lam=0.0); m = 0
        for i in range(pilot):
            if getattr(self, 'light', True): self.light_sweep()
            else: self._step_A(); self._step_H(); self._step_C(); self._step_D(); self._step_E()
            if i >= pilot - h:
                sS += self.S; m += 1
                if self.t is not None: sM += (self.S != self.t)
                acc['mu'] = acc['mu'] + self.mu; acc['Lam'] = acc['Lam'] + self.Lam; acc['rho'] = acc['rho'] + self.rho; acc['lam'] = acc['lam'] + self.lam
        self.mu = acc['mu'] / m; self.Lam = acc['Lam'] / m; self.rho = acc['rho'] / m; self.lam = acc['lam'] / m; self._ll = None
        if self.lam_fixed is not None: self.lam = self.lam_fixed.copy()
        pS = sS / m; u = self.mu0 + self.c * self.x
        near = np.abs(u) / self.tau < near_z
        if self.t is not None: near |= np.abs(u + self.sigma_e * self.eps) / self.st < near_z
        self.band = ((pS > 0) & (pS < 1)) | (sM > 0) | near
        self.band_frac0 = float(self.band.mean())                                    # before dilation (reported)
        dil = int(getattr(self, 'band_dilate', 0))                                  # 14 Dec: no dilation (on real windows +2 voxels
                                                                                        # inflated the band 8% -> 49%); calibration comes
                                                                                        # from refreshing the rest every sweep instead
        if dil: self.band = dilate(self.E, self.band, dil)
        self.hybrid = True; self.bulk_every = int(getattr(self, 'bulk_every_set', 1))   # 14 Dec: every sweep (matches the full kernel
                                                                                        # in simulation; step A outside the band is cheap)
        return float(self.band.mean())

    def light_sweep(self):
        """burn-in / pilot sweep without the whole-field slice moves (15 Dec): eta Langevin moves (collapsed over C, a), then step A on
        every voxel (redraws each (C_v, a_v, x_v) jointly, so no step conditions on a stale (C, a)), then omega, rho, u / NW / lambda"""
        if self.t is not None:
            LT, LB = self.LTLB_all(); self._LTLB = (LT, LB)
            if getattr(self, 'pc_lu', None) is not None: self._eta_pmala(LT, LB, steps=self.eta_steps)
            else: self._eta_mala(LT, LB, steps=self.eta_steps)
        self._step_A(); self._step_C(); self._step_D(); self._step_E()

    def sweep(self):
        if getattr(self, 'hybrid', False):
            self._hk = getattr(self, '_hk', 0) + 1
            self._step_A(self.band); self._step_Hb(self.band)
            if self._hk % self.bulk_every == 0:
                self._step_A(~self.band)                                               # refresh the rest: per-voxel joint (C, a, x) moves
                if getattr(self, 'resample_globals', True):                            # (14 Dec) and the per-scan globals rho, u, (mu, Lambda),
                    self._step_D(); self._step_E()                                     # lambda from their full conditionals: plugging them in
                                                                                        # made the volume posterior too narrow and biased low
            self._step_C()
            return
        if getattr(self, 'light', True): self.light_sweep(); return                         # default before the hybrid phase (15 Dec)
        self._step_A(); self._step_H()                                                     # full kernel (light = False; reference)
        self._step_C(); self._step_D(); self._step_E()

    # ------------------------------------------------------------------ statistics
    def stat_se(self):
        """centred statistic for sigma_e (the expert field e = sigma_e P eta is the latent; its prior is the only factor that depends on
        sigma_e): d/d log sigma_e log p(e | sigma_e) = eta^T Q eta - m; Fisher identity: score = E_post[eta^T Q eta] - m"""
        return self.CE.quad(self.eta) - self.CE.m

    def p_expert(self, sigma_e, vv):
        """inference chain (no t): P(t_v = 1 | x, S, y) for every voxel. Expert link t = 1[a + e + m > 0] with the expert field integrated
        at its prior marginal (e_v ~ N(0, sigma_e^2 vv_v)), m ~ N(0, tau_t^2), a | x, S ~ N(u, tau^2) truncated to the S side (y enters
        only through S): bivariate orthant P(a on the S side, a + e + m > 0) / P(a on the S side)"""
        tau = self.tau; u = self.mu0 + self.c * self.x; sS = np.where(self.S, 1.0, -1.0)
        sg = np.sqrt(tau ** 2 + self.tau_t ** 2 + sigma_e ** 2 * vv)
        lj = log_phi2(sS * u / tau, u / sg, sS * tau / sg)
        return np.exp(np.minimum(lj - log_ndtr(sS * u / tau), 0.0))


# ---------------------------------------------------------------------------------------------------------------------- training-window cap
def cap_window(w, sp, mm=40.0):
    """training only (15 Dec): restrict a solve window to the voxels within `mm` of (pi >= 1/2) or of the expert tumour (t); sigma_e is
    informed only near boundaries, and whole-organ windows would otherwise dominate the cost. Returns a new window dict (same keys) and
    the kept fraction. The appearance priors (tp, bps) and classes stay those of the full window."""
    from scipy.ndimage import distance_transform_edt
    ROI = np.asarray(w['ROI'], bool); seed = np.zeros(ROI.shape, bool)
    core = (np.asarray(w['pi']) >= 0.5) | (np.asarray(w['t'], bool) if w.get('t') is not None else False)
    seed[ROI] = core
    if not seed.any(): return w, 1.0
    d = distance_transform_edt(~seed, sampling=sp)
    keep_box = ROI & (d <= mm); keep = keep_box[ROI]
    out = dict(w); out['ROI'] = keep_box; out['coords'] = np.argwhere(keep_box)
    for k in ('Y', 'pi', 'q', 'types', 't'):
        if w.get(k) is not None: out[k] = np.asarray(w[k])[keep]
    out['edges'] = vb.build_edges(keep_box, sp); out['meta'] = dict(w['meta'], n=int(keep.sum()), n_full=int(ROI.sum()), cap_mm=mm)
    return out, float(keep.mean())


# ---------------------------------------------------------------------------------------------------------------------- expert predictive score
def predictive_score(w, b, sigma_e, sweeps=200, burn=60, pilot=20, seed=0):
    """(design v5: the window may carry 'ew' = evidence weight w and 'bg_fixed' = fixed background classes; defaults 1 and None)
    per-voxel expert predictive log score of one held-out window at (b, sigma_e): an inference chain (no t; hybrid scheme) gives
    p_v = E[P(t_v = 1 | x, S) | y]; score = mean_v [t_v log p_v + (1 - t_v) log(1 - p_v)] (a proper score of the marginals).
    Returns dict(score, brier, band_score, n)."""
    sp = tuple(w['sp']); c = amp_c(b, sp)
    G = StageA(w['Y'], w['pi'], w['coords'], w['types'], w['allowed'], w['tp'], w['bps'], w['edges'], w['nu'], b, c,
               K=w['K'], alpha0=w['alpha0'], seed=seed, **v5kw(w)).init(np.asarray(w['pi']) > 0.5)
    vv = CoarseEps(w['coords'], sp).voxel_var()
    for _ in range(burn): G.sweep()
    G.freeze_hybrid(pilot)
    P = np.zeros(G.n)
    for _ in range(sweeps):
        G.sweep(); P += G.p_expert(sigma_e, vv)
    P = np.clip(P / sweeps, 1e-6, 1 - 1e-6); t = np.asarray(w['t'], bool)
    ls = np.where(t, np.log(P), np.log1p(-P)); band = (P > 0.02) & (P < 0.98) | (t != (P > 0.5))
    return dict(score=float(ls.mean()), brier=float(((P - t) ** 2).mean()), band_score=float(ls[band].sum() / G.n), n=G.n,
                band_frac=float(band.mean()))


# ---------------------------------------------------------------------------------------------------------------------- learning sigma_e at fixed b
HYPER_SE2 = (1.0, 1.0)                                   # sigma_e^2 ~ InvGamma(1, 1)


class FitSigmaE:
    """MAP of sigma_e at a FIXED b (11 Dec: b is chosen on a grid by the expert predictive score). Per training window a persistent
    posterior chain in the hybrid scheme; centred score g = sum_w f_w (E_post[eta^T Q eta] - m) + d/d log sigma_e log p(sigma_e^2),
    f_w = weight_w N / n_w (sites equal). Curvature: finite difference with common random numbers at the start and at k0.
    Steps: damped Newton (clip0) for k <= k0, then (k - k0)^-0.7. Estimate: average of the second half of the iterates after k0.
    Stop when (>= min_avg averaged iterates) the batch-means Monte Carlo SE < tol, the mean step ~ 0 (|z| < 2) and the drift < tol
    (log sigma_e); 'flat' when the curvature says the data do not determine sigma_e (posterior sd of log sigma_e > flat_sd);
    else max_iters. init_from: a previous FitSigmaE (warm start of the chains at another b)."""

    def __init__(self, wins, b, se0=0.5, sweeps=2, burn=60, pilot=20, k0=40, min_avg=100, tol=0.03, max_iters=1500, clip0=0.1,
                 clip=0.3, fd_sweeps=40, fd_h=0.2, flat_sd=1.0, seed=0, log=print, init_from=None, pc_every=20, se_range=(0.02, 20.0)):
        import copy
        self.b = float(b); self.u = float(np.log(se0)); self.sweeps, self.k0, self.min_avg, self.tol, self.max_iters = sweeps, k0, min_avg, tol, max_iters
        self.clip0, self.clip, self.fd_sweeps, self.fd_h, self.flat_sd = clip0, clip, fd_sweeps, fd_h, flat_sd
        self.pc_every, self.se_range = pc_every, se_range
        self.W = []; self.us = []; self.steps = []
        for i, w in enumerate(wins):
            sp = tuple(w['sp']); c = amp_c(self.b, sp)
            if init_from is not None:
                G = copy.deepcopy(init_from.W[i]['G']); G.hybrid = False; G.set_hyper(self.b, c, se0); G.adapt_mala = True
            else:
                G = StageA(w['Y'], w['pi'], w['coords'], w['types'], w['allowed'], w['tp'], w['bps'], w['edges'], w['nu'], self.b, c,
                           K=w['K'], alpha0=w['alpha0'], t=w['t'], sigma_e=se0, seed=seed + i, eps_sp=sp, **v5kw(w)).init(w['t'])
            for i_ in range(burn):
                G.sweep()                                                                  # light sweeps (15 Dec)
                if i_ == burn // 2: G.eta_precond(*G.LTLB_all()); G.adapt_mala = True     # fixed time: preconditioner for the rest of the burn
            bf = G.freeze_hybrid(pilot); G.eta_precond(*G.LTLB_all()); G.adapt_mala = True    # preconditioner fixed until k0
            self.W.append(dict(G=G, n=G.n, wt=w['weight']))
            log(f'  window {i}: n {G.n}, band {bf:.3f}, control {G.CE.m}, c {c:.3f}')
        self.N = sum(x['n'] for x in self.W); self.k = 0; self.navg = 0; self.ubar = None; self.trace = []
        self.done = False; self.report = {}; self.fd_curv()

    def sigma_e(self):
        return float(np.exp(self.u))

    def _grad(self, W, u, sweeps):
        se = float(np.exp(u)); g = 0.0
        for x in W:
            G = x['G']; G.sigma_e = se; acc = 0.0
            for _ in range(sweeps):
                G.sweep(); acc += G.stat_se()
            g += x['wt'] * self.N / x['n'] * acc / sweeps
        a, bb = HYPER_SE2
        return g - 2 * (a + 1) + 2 * bb / se ** 2

    def fd_curv(self):
        """d g / d log sigma_e by central differences with common random numbers (copies of the chains, same seeds on both sides).
        One window is copied at a time (15 Dec: copying all windows at once doubled the memory)."""
        import copy
        gs = [0.0, 0.0]; a, bb = HYPER_SE2
        for i, x in enumerate(self.W):
            for j, sgn in enumerate((1, -1)):
                xc = dict(x, G=copy.deepcopy(x['G'])); xc['G'].rng = np.random.default_rng(777 + i); xc['G'].adapt_mala = False
                uu = self.u + sgn * self.fd_h; self._grad([xc], uu, 10)
                gs[j] += self._grad([xc], uu, self.fd_sweeps) - (-2 * (a + 1) + 2 * bb / np.exp(uu) ** 2)   # data part of each window
                del xc
        for j, sgn in enumerate((1, -1)):
            uu = self.u + sgn * self.fd_h; gs[j] += -2 * (a + 1) + 2 * bb / np.exp(uu) ** 2                  # hyperprior once
        H = (gs[0] - gs[1]) / (2 * self.fd_h); self.Hraw = float(H)
        self.H = float(min(H, -1e-3 * abs(H) - 1e-6))                 # concave direction only
        self.post_sd = float(1.0 / np.sqrt(-self.H))
        return self.H

    def step(self):
        import time
        t0 = time.time(); self.k += 1; k = self.k
        if k % self.pc_every == 0:                                                     # fixed schedule (15 Dec): the eta preconditioner
            for x in self.W: x['G'].eta_precond(*x['G'].LTLB_all())                   # follows sigma_e; step sizes keep adapting with a
        for x in self.W: x['G'].adapt_gain = 0.5 * min(1.0, (max(k - self.k0, 1)) ** -0.5)   # diminishing gain (never frozen)
        if k == self.k0:
            for _ in range(10):
                for x in self.W: x['G'].sweep()
            self.fd_curv()
            if self.post_sd > self.flat_sd:
                self.done = True; self.report = dict(stop='flat', post_sd=round(self.post_sd, 3), it=k); return self
        g = self._grad(self.W, self.u, self.sweeps); d = g / -self.H
        if k <= self.k0: self.u += float(np.clip(d, -self.clip0, self.clip0))
        else:
            self.u += float(np.clip((k - self.k0) ** -0.7 * d, -self.clip, self.clip))
            self.steps.append(d); self.us.append(self.u); self.ubar = float(np.mean(self.us[len(self.us) // 2:])); self.navg = len(self.us)
        self.trace.append(dict(it=k, sigma_e=round(self.sigma_e(), 5), g=round(float(g), 3), sec=round(time.time() - t0, 2)))
        nb = 10; L = (self.navg - self.navg // 2) // nb
        if self.navg >= self.min_avg and L >= 2:
            St = np.array(self.steps[len(self.steps) // 2:]); Us = np.array(self.us[len(self.us) // 2:])
            B = St[-nb * L:].reshape(nb, L).mean(1); Bu = Us[-nb * L:].reshape(nb, L).mean(1)
            se_mc = float(Bu.std(ddof=1) / np.sqrt(nb)); zbar = float(abs(B.mean()) / max(B.std(ddof=1) / np.sqrt(nb), 1e-12))
            tt = np.arange(nb) - (nb - 1) / 2; drift = float(abs((tt * Bu).sum() / (tt ** 2).sum()) * (nb - 1))
            self.report = dict(it=k, n_tail=len(St), mc_se=round(se_mc, 4), z_mean_step=round(zbar, 2), drift=round(drift, 4),
                               post_sd=round(self.post_sd, 4), sigma_e_hat=round(self.sigma_e_hat(), 4))
            if se_mc < self.tol and zbar < 2.0 and drift < self.tol: self.done = True; self.report['stop'] = 'tolerance'
        if not (self.se_range[0] < self.sigma_e() < self.se_range[1]):
            self.done = True; self.report = dict(self.report, stop='diverged', it=k, sigma_e=round(self.sigma_e(), 4))
        if k >= self.max_iters and not self.done: self.done = True; self.report['stop'] = 'max_iters'
        return self

    def sigma_e_hat(self):
        return float(np.exp(self.ubar if self.ubar is not None else self.u))

    FIT_KEYS = ('b', 'u', 'k', 'navg', 'ubar', 'trace', 'done', 'report', 'H', 'Hraw', 'post_sd', 'us', 'steps', 'N', 'sweeps', 'k0', 'min_avg',
                'tol', 'max_iters', 'clip0', 'clip', 'fd_sweeps', 'fd_h', 'flat_sd', 'pc_every', 'se_range')

    def state(self):
        """compact checkpoint: the fit's scalars and every window's chain state (no data)"""
        return dict(fit={k: getattr(self, k) for k in self.FIT_KEYS}, windows=[dict(n=x['n'], wt=x['wt'], chain=x['G'].chain_state()) for x in self.W])

    @classmethod
    def from_state(cls, wins, state, seed=0, log=print):
        """rebuild the windows' samplers from the data (same construction as __init__) and load the saved chain states: exact resume"""
        self = cls.__new__(cls)
        for k, v in state['fit'].items(): setattr(self, k, v)
        assert len(wins) == len(state['windows']), 'the windows do not match the checkpoint'
        self.W = []
        for i, (w, ws) in enumerate(zip(wins, state['windows'])):
            sp = tuple(w['sp'])
            G = StageA(w['Y'], w['pi'], w['coords'], w['types'], w['allowed'], w['tp'], w['bps'], w['edges'], w['nu'], self.b, amp_c(self.b, sp),
                       K=w['K'], alpha0=w['alpha0'], t=w['t'], sigma_e=float(np.exp(self.u)), seed=seed + i, eps_sp=sp, **v5kw(w))
            assert G.n == ws['n'], f'window {i}: {G.n} voxels, checkpoint {ws["n"]}'
            G.load_chain_state(ws['chain']); self.W.append(dict(G=G, n=G.n, wt=ws['wt']))
        log(f'resumed at iteration {self.k} (sigma_e {np.exp(self.u):.4f})')
        return self
