"""Learned prior of the tumour field delta (claude/stage2_learned_delta_prior_plan_2026-12-06.md; decisions of 7 Dec 2026).

delta lives on a physical control grid (spacing HC = 5 mm) and is trilinearly interpolated to the voxels: delta = P c.
  prior       c ~ N(m, Q^-1),  Q = diag(1 / s_c^2) + kappa L        (L: graph Laplacian of the 6-neighbour control grid; the grid is
              physical (HC mm) for every stride, so s and kappa have the same meaning at any resolution; s ~ the marginal prior sd of
              delta when kappa is small, kappa = smoothing strength per control spacing)
              log s_c = B_s(c) beta,  m_c = B_m(c) alpha (0 inside the band, P1c),  kappa = exp(log_kappa)
  labels      expert tumour t_v as a noisy observation of the tumour indicator:
              P(t_v = 1 | g_v) = (1 - 2 eps_v) sigma(g_v) + eps_v,  g_v = logit pi_v + (P c)_v,  eps_v = 0.5 sigma(B_e(v) gamma)
  features    r (signed distance to the nearest outline, mm) through linear B-splines with knots KNOTS (constant beyond the ends);
              territory (credible host | other organ | outside) as two offsets on log s (host = baseline). Control-point features are
              the P-weighted means of the voxel features. No sex, stage, mutations or outcome.
Objective per window (Laplace approximation of log p(t | theta); Fisher weights W instead of the Hessian, the noisy-label likelihood is
not log-concave):  J = ll(c*) - 1/2 (c* - m)' Q (c* - m) + 1/2 log|Q| - 1/2 log|H|,  H = Q + P' diag(W(c*)) P,
c* = argmax ll(c) - 1/2 (c - m)' Q (c - m) (Fisher scoring with backtracking; sparse LU of the SPD matrices).
Gradient: explicit terms, traces by exact inverse (n <= EXACT_N) or Hutchinson probes with exact solves, plus the implicit term through
c*(theta) (one extra solve). Inference uses Q, m with the window's control grid (eps is a property of the expert labels only)."""
import zlib
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spl
from scipy.special import expit

HC = 5.0
KNOTS = np.array([-15.0, -5.0, 0.0, 5.0, 15.0, 30.0])
N_TERR = 3                     # 0 credible host (baseline), 1 other organ, 2 outside organs
EXACT_N = 2500                 # exact dense inverse for the traces below this size
N_PROBE = 16


# ---------------------------------------------------------------------------------------------------------------------- features
def hat_basis(r, knots=KNOTS):
    """linear B-splines (hat functions) on the knots, constant beyond the end knots; rows sum to 1"""
    r = np.clip(np.asarray(r, np.float64), knots[0], knots[-1])
    B = np.zeros((r.size, len(knots)))
    k = np.clip(np.searchsorted(knots, r, side='right') - 1, 0, len(knots) - 2)
    w = (r - knots[k]) / (knots[k + 1] - knots[k])
    B[np.arange(r.size), k] = 1 - w; B[np.arange(r.size), k + 1] += w
    return B


def terr_basis(terr):
    T = np.zeros((len(terr), N_TERR - 1)); idx = np.asarray(terr, int)
    for j in range(1, N_TERR):
        T[idx == j, j - 1] = 1.0
    return T


class Params:
    """theta = [beta (log s: r-spline, territory offsets) | gamma (eps: r-spline) | log_kappa | alpha (m: r-spline outside the band)]"""

    def __init__(self, n_knots=len(KNOTS), use_m=False):
        self.nk = n_knots; self.use_m = use_m
        self.n_beta = n_knots + N_TERR - 1; self.n_gamma = n_knots; self.n_alpha = n_knots if use_m else 0
        self.n = self.n_beta + self.n_gamma + 1 + self.n_alpha

    def split(self, th):
        a = self.n_beta; b = a + self.n_gamma
        return th[:a], th[a:b], th[b], th[b + 1:]

    # 8 Dec: structural constraint (optional, constrained=True): s(r) unimodal with its maximum at the outline (r = 0) -- freedom of
    # delta does not grow away from the outline, inwards or outwards -- and territory offsets <= 0 (outside the credible host delta has
    # at most the host's freedom). On simulated windows the far-field s is weakly identified by expert labels (pi ~ 0 and t = 0 there).
    # raw parameters u: log s(0) free; log s(k) = log s(k -+ 1) - softplus(u_k) moving away from r = 0; offsets = -softplus(u).
    def to_model(self, u):
        th = np.array(u, np.float64); J = np.eye(self.n)
        k0 = int(np.argmin(np.abs(KNOTS)))
        sp_ = lambda x: np.logaddexp(0.0, x); dsp = lambda x: 1 / (1 + np.exp(-x))
        order = [(k, k - 1) for k in range(k0 + 1, self.nk)] + [(k, k + 1) for k in range(k0 - 1, -1, -1)]
        for k, prev in order:                                         # th_k = th_prev - softplus(u_k)
            th[k] = th[prev] - sp_(u[k]); J[k, :] = J[prev, :]; J[k, k] -= dsp(u[k])
        for j in range(self.nk, self.n_beta):
            th[j] = -sp_(u[j]); J[j, :] = 0.0; J[j, j] = -dsp(u[j])
        return th, J

    def from_model(self, th):
        u = np.array(th, np.float64); k0 = int(np.argmin(np.abs(KNOTS)))
        isp = lambda y: np.log(np.expm1(np.maximum(y, 1e-6)))
        for k in range(k0 + 1, self.nk): u[k] = isp(th[k - 1] - th[k])
        for k in range(k0 - 1, -1, -1): u[k] = isp(th[k + 1] - th[k])
        for j in range(self.nk, self.n_beta): u[j] = isp(-th[j])
        return u

    def init(self, s0=1.0, eps0=0.05, kappa0=1.0):
        th = np.zeros(self.n); a = self.n_beta; k0 = int(np.argmin(np.abs(KNOTS)))
        # start: s0 at the outline, decreasing by exp(-0.5) per knot away from it, territory offsets -0.5 (strictly inside the
        # constraint set, so that the constrained parameterisation has finite raw values and non-vanishing gradients)
        th[:self.nk] = np.log(s0) - 0.5 * np.abs(np.arange(self.nk) - k0); th[self.nk:a] = -0.5
        th[a:a + self.n_gamma] = np.log(eps0 / (0.5 - eps0)); th[a + self.n_gamma] = np.log(kappa0)
        return th


# ---------------------------------------------------------------------------------------------------------------------- window
class Window:
    """one solve window: voxels of the ROI (pi, r, territory, expert label t), control grid, interpolation P, control features"""

    def __init__(self, pi, r, terr, t, idx, sp, band=None, hc=HC, weight=1.0, key=''):
        self.key = key; self.weight = float(weight); self.hc = hc
        self.lpi = np.log(np.clip(pi, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(pi, 1e-6, 1 - 1e-6))
        self.t = np.asarray(t, np.float64); self.n = len(self.t)
        x = np.asarray(idx, np.float64) * np.asarray(sp, np.float64)[None, :] / hc       # control-grid coordinates
        i0 = np.floor(x).astype(np.int64); f = x - i0
        dims = i0.max(0) + 2
        rows, cols, vals = [], [], []
        for c in range(8):
            o = np.array([(c >> 2) & 1, (c >> 1) & 1, c & 1])
            w = np.prod(np.where(o[None, :] == 1, f, 1 - f), 1)
            flat = np.ravel_multi_index((i0 + o).T, dims)
            rows.append(np.arange(self.n)); cols.append(flat); vals.append(w)
        rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
        keep = vals > 0
        act, cols_a = np.unique(cols[keep], return_inverse=True)
        self.nc = len(act)
        self.P = sps.csr_matrix((vals[keep], (rows[keep], cols_a)), shape=(self.n, self.nc))
        full = np.zeros(len(cols), np.int64); full[keep] = cols_a                  # (n, 8) corner indices / weights (0 weight -> index 0)
        self.Pidx = full.reshape(8, self.n).T; self.Pval = np.where(keep, vals, 0.0).reshape(8, self.n).T
        # control-grid edges (6-neighbour, both points active)
        pos = -np.ones(int(np.prod(dims)), np.int64); pos[act] = np.arange(self.nc)
        coords = np.array(np.unravel_index(act, dims)).T; self.coords = coords
        I, J = [], []
        for d in range(3):
            nb = coords.copy(); nb[:, d] += 1; ok = nb[:, d] < dims[d]
            j = -np.ones(self.nc, np.int64); j[ok] = pos[np.ravel_multi_index(nb[ok].T, dims)]
            sel = j >= 0; I.append(np.flatnonzero(sel)); J.append(j[sel])
        I = np.concatenate(I); J = np.concatenate(J); e = np.ones(len(I))
        A = sps.coo_matrix((e, (I, J)), shape=(self.nc, self.nc)); A = (A + A.T).tocsr()
        self.L = (sps.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
        # features: voxel bases for eps; control bases for s and m (P-weighted means)
        Br = hat_basis(r); Bt = terr_basis(terr)
        self.Be = Br
        wsum = np.asarray(self.P.sum(0)).ravel()
        PT = self.P.T.tocsr()
        self.Bs = np.hstack([PT @ Br, PT @ Bt]) / wsum[:, None]
        if band is not None:                                            # m = 0 inside the band (P1c): outside-band share per control point
            out = (~np.asarray(band, bool)).astype(np.float64)
            self.Bm = (PT @ (Br * out[:, None])) / wsum[:, None]
        else:
            self.Bm = PT @ Br / wsum[:, None]
        self.c = np.zeros(self.nc)                                      # warm start of c* (Laplace) / mu (variational)
        self.lam = np.zeros(self.n)                                     # warm start of the variational site precisions
        self.rng_seed = zlib.crc32(str(key).encode())


# ---------------------------------------------------------------------------------------------------------------------- likelihood
def _mu(g, eps):
    s = expit(g); return (1 - 2 * eps) * s + eps


def ll_terms(g, eps, t):
    """per voxel: log-likelihood, d/dg, Fisher weight W"""
    s = expit(g); a = (1 - 2 * eps) * s * (1 - s); mu = (1 - 2 * eps) * s + eps
    mu = np.clip(mu, 1e-12, 1 - 1e-12)
    ll = t * np.log(mu) + (1 - t) * np.log1p(-mu)
    dg = (t - mu) / (mu * (1 - mu)) * a
    W = a * a / (mu * (1 - mu))
    return ll, dg, W


def _fd(fun, x, h=1e-6):
    return (fun(x + h) - fun(x - h)) / (2 * h)


# ---------------------------------------------------------------------------------------------------------------------- linear algebra
class Fact:
    """sparse LU of an SPD matrix: solve, log det"""

    def __init__(self, A):
        self.A = A.tocsc(); self.n = A.shape[0]
        self.lu = spl.splu(self.A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        d = self.lu.U.diagonal()
        self.pd = bool(np.all(d > 0))                                   # symmetric mode, no pivoting: positive pivots <=> SPD
        self.logdet = float(np.log(np.abs(d)).sum())

    def solve(self, b):
        return self.lu.solve(np.asarray(b, np.float64))


def trace_tools(F, n, seed):
    """returns (diag(A^-1), function M -> tr(A^-1 M)) exactly for small n, else by Hutchinson with N_PROBE Rademacher probes"""
    if n <= EXACT_N:
        Ainv = F.solve(np.eye(n))
        Ainv = 0.5 * (Ainv + Ainv.T)
        return np.diag(Ainv).copy(), (lambda M: float((Ainv * M.toarray()).sum()) if sps.issparse(M) else float(np.trace(Ainv @ M))), Ainv
    rng = np.random.default_rng(seed); Z = rng.choice([-1.0, 1.0], size=(n, N_PROBE)); Y = F.solve(Z)
    return (Y * Z).mean(1), (lambda M: float((Y * (M @ Z)).sum() / N_PROBE)), (Y, Z)


def diag_PAinvPt(w, Ainv_info):
    """diag(P A^-1 P') at the voxels (exact: sum over the 8 x 8 corner pairs; else Hutchinson)"""
    if isinstance(Ainv_info, np.ndarray):
        out = np.zeros(w.n)
        for a in range(8):
            for b in range(8):
                out += w.Pval[:, a] * w.Pval[:, b] * Ainv_info[w.Pidx[:, a], w.Pidx[:, b]]
        return out
    Y, Z = Ainv_info
    return ((w.P @ Y) * (w.P @ Z)).mean(1)


# ---------------------------------------------------------------------------------------------------------------------- objective
def window_objective(w, th, par, grad=True, newton_max=30, tol=1e-6):
    """J (per window, not normalised) and dJ/dtheta"""
    beta, gamma, lkap, alpha = par.split(th)
    kap = np.exp(lkap)
    log_s = w.Bs @ beta; is2 = np.exp(-2 * log_s)
    Q = (sps.diags(is2) + kap * w.L).tocsr()
    m = (w.Bm @ alpha) if par.use_m else np.zeros(w.nc)
    eps = 0.5 * expit(w.Be @ gamma)
    c = w.c.copy()

    def phi(c_):
        g = w.lpi + w.P @ c_; ll, dg, W = ll_terms(g, eps, w.t); d = c_ - m
        return float(ll.sum() - 0.5 * d @ (Q @ d)), ll, dg, W
    f, ll, dg, W = phi(c)
    for it in range(newton_max):
        gr = w.P.T @ dg - Q @ (c - m)
        H = (Q + w.P.T @ sps.diags(W) @ w.P).tocsr()
        step = Fact(H).solve(gr); t_ = 1.0
        for _ in range(40):
            fn, lln, dgn, Wn = phi(c + t_ * step)
            if fn >= f - 1e-12 * abs(f): break
            t_ *= 0.5
        c_new = c + t_ * step; df = fn - f
        c, f, ll, dg, W = c_new, fn, lln, dgn, Wn
        if abs(df) <= tol * max(1.0, abs(f)) and np.abs(t_ * step).max() < 1e-4:
            break
    w.c = c
    H = (Q + w.P.T @ sps.diags(W) @ w.P).tocsr()
    FQ, FH = Fact(Q), Fact(H)
    d = c - m
    J = float(ll.sum() - 0.5 * d @ (Q @ d) + 0.5 * FQ.logdet - 0.5 * FH.logdet)
    if not grad:
        return J, None
    seed = w.rng_seed
    dQi, trQ, _ = trace_tools(FQ, w.nc, seed)
    dHi, trH, Hinfo = trace_tools(FH, w.nc, seed + 1)
    G = np.zeros(par.n)
    # voxel-level quantities for eps and the implicit term
    g = w.lpi + w.P @ c
    vpost = diag_PAinvPt(w, Hinfo)                                     # diag(P H^-1 P')
    dW_dg = _fd(lambda x: ll_terms(x, eps, w.t)[2], g)
    # implicit: u = d(-1/2 log|H|)/dc ; v = H^-1 u ; dJ/dtheta_impl = v' d(grad Phi)/dtheta
    u = -0.5 * (w.P.T @ (dW_dg * vpost)); v = FH.solve(u)
    # beta (log s): dQ/dbeta_j = diag(-2 is2 Bs_j)
    q = is2
    for j in range(par.n_beta):
        dq = -2.0 * q * w.Bs[:, j]
        G[j] = -0.5 * float((dq * d * d).sum()) + 0.5 * float((dQi * dq).sum()) - 0.5 * float((dHi * dq).sum()) + float(v @ (-(dq * d)))
    # log kappa: dQ = kap L
    dQk = kap * w.L
    ik = par.n_beta + par.n_gamma
    G[ik] = -0.5 * float(d @ (dQk @ d)) + 0.5 * trQ(dQk) - 0.5 * trH(dQk) + float(v @ (-(dQk @ d)))
    # gamma (eps): direct ll, W, and implicit through d(dg)/deps
    deps = eps * (1 - 2 * eps)                                           # d eps / d(linear predictor)
    dll_de = _fd(lambda e: ll_terms(g, e, w.t)[0], eps)
    dW_de = _fd(lambda e: ll_terms(g, e, w.t)[2], eps)
    ddg_de = _fd(lambda e: ll_terms(g, e, w.t)[1], eps)
    Pv = w.P @ v
    for j in range(par.n_gamma):
        b = deps * w.Be[:, j]
        G[par.n_beta + j] = float((dll_de * b).sum()) - 0.5 * float((dW_de * b * vpost).sum()) + float((Pv * ddg_de * b).sum())
    # alpha (m): dJ/dm = Q d (explicit) ; d(grad Phi)/dm = Q
    if par.use_m:
        Qd = Q @ d; Qv = Q @ v
        for j in range(par.n_alpha):
            bm = w.Bm[:, j]
            G[ik + 1 + j] = float(Qd @ bm) + float(Qv @ bm)
    return J, G


# ---------------------------------------------------------------------------------------------------------------------- inference side
def prior_for(w_or_feats, th, par):
    """(Q, m) of the control grid of a window for inference"""
    beta, gamma, lkap, alpha = par.split(th)
    w = w_or_feats
    is2 = np.exp(-2 * (w.Bs @ beta))
    Q = (sps.diags(is2) + np.exp(lkap) * w.L).tocsr()
    m = (w.Bm @ alpha) if par.use_m else np.zeros(w.nc)
    return Q, m


# ---------------------------------------------------------------------------------------------------------------------- variational
# 8 Dec: the Laplace evidence is flat in s where the labels are all 0 and the likelihood saturates (far from the outline: delta* ~ 0,
# W ~ 0, so the evidence does not see that a wide prior would produce tumour labels there); on simulated windows it over-estimated the
# far-field s 10-25x. The Gaussian variational bound uses E_q[log p(t | g)] under the posterior variance and penalises a wide prior there.
# q(c) = N(mu, S), S^-1 = Q + P' diag(lam) P (contains the optimum), fitted by natural-gradient (Newton-type) steps;
# ELBO = sum_v E_q[ll_v] - KL(q || prior);  dELBO/dtheta = explicit terms at the optimum (envelope).
# Marginal variances diag(P S P') and the traces come from PROBING (Tang & Saad): k^3 probe vectors, the indicators of the control
# points with coordinates = colour mod k; exact up to covariances between points >= k - 1 control spacings apart.
PROBE_K = 4
PROBE_REP = 1
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(16)
GH_W = GH_W / GH_W.sum()


def probes(w, k=None, n_rep=None):
    """probing vectors with random signs (unbiased; the colouring removes the large near-diagonal contamination): for each of n_rep
    sign draws (fixed per window, so the objective is a deterministic function of theta) and each colour (coordinates mod k), the
    colour indicator times +-1, divided by sqrt(n_rep)"""
    k = PROBE_K if k is None else k; n_rep = PROBE_REP if n_rep is None else n_rep
    col = (w.coords[:, 0] % k) * k * k + (w.coords[:, 1] % k) * k + (w.coords[:, 2] % k)
    used = np.unique(col); pos = np.searchsorted(used, col)
    rng = np.random.default_rng(w.rng_seed); out = []
    for _ in range(n_rep):
        Z = np.zeros((w.nc, len(used))); Z[np.arange(w.nc), pos] = rng.choice([-1.0, 1.0], size=w.nc); out.append(Z)
    return np.hstack(out) / np.sqrt(n_rep)


def ll_d2(g, eps, t):
    """per voxel: log-likelihood and its first and second derivatives in g (analytic)"""
    s = expit(g); a = 1 - 2 * eps; mu = np.clip(a * s + eps, 1e-12, 1 - 1e-12)
    m1 = a * s * (1 - s); m2 = m1 * (1 - 2 * s)
    r1 = t / mu - (1 - t) / (1 - mu); r2 = t / mu ** 2 + (1 - t) / (1 - mu) ** 2
    return t * np.log(mu) + (1 - t) * np.log1p(-mu), m1 * r1, m2 * r1 - m1 * m1 * r2


def gh_moments(gbar, v, eps, t):
    """E[ll], E[ll'], E[ll''] under g ~ N(gbar, v) (Gauss-Hermite)"""
    sd = np.sqrt(np.maximum(v, 0.0))
    G = gbar[:, None] + sd[:, None] * GH_X[None, :]
    l0, d1, d2 = ll_d2(G, eps[:, None], t[:, None])
    return l0 @ GH_W, d1 @ GH_W, d2 @ GH_W


def _post_var(w, F, Z):
    Y = F.solve(Z)
    return ((w.P @ Y) * (w.P @ Z)).sum(1), Y


def window_elbo(w, th, par, grad=True, iters=20, tol=1e-6):          # 8 Dec: at most 20 inner steps (warm starts)
    beta, gamma, lkap, alpha = par.split(th)
    kap = np.exp(lkap)
    is2 = np.exp(-2 * (w.Bs @ beta))
    Q = (sps.diags(is2) + kap * w.L).tocsr()
    m = (w.Bm @ alpha) if par.use_m else np.zeros(w.nc)
    eps = 0.5 * expit(w.Be @ gamma)
    Z = probes(w); FQ = Fact(Q)
    mu = w.c.copy(); lam = w.lam.copy()

    def elbo(mu_, F, v):
        d = mu_ - m; gbar = w.lpi + w.P @ mu_
        El, Ed, Edd = gh_moments(gbar, v, eps, w.t)
        trQS = w.nc - float((lam * v).sum())                      # tr(Q S) = tr(I - P' diag(lam) P S)
        kl = 0.5 * (trQS + float(d @ (Q @ d)) - w.nc + F.logdet - FQ.logdet)
        return float(El.sum()) - kl, El, Ed, Edd
    # fixed point (Opper & Archambeau): lam = -E[ll''] (the optimum of S given mu), then one Newton step on mu with S; stop when the
    # largest change of mu and of the marginal variances is small
    F = Fact((Q + w.P.T @ sps.diags(lam) @ w.P).tocsr()); v, _ = _post_var(w, F, Z)
    _, _, Ed, Edd = elbo(mu, F, v)
    for it in range(iters):
        lam_new = -Edd
        F_new = Fact((Q + w.P.T @ sps.diags(lam_new) @ w.P).tocsr())
        if not F_new.pd:                                              # keep S positive definite
            lam_new = np.maximum(-Edd, 0.0); F_new = Fact((Q + w.P.T @ sps.diags(lam_new) @ w.P).tocsr())
        lam, F = lam_new, F_new
        v_new, _ = _post_var(w, F, Z)
        _, _, Ed, Edd = elbo(mu, F, v_new)
        step = F.solve(w.P.T @ Ed - Q @ (mu - m))
        mu = mu + step
        _, _, Ed, Edd = elbo(mu, F, v_new)
        dv = float(np.abs(v_new - v).max()); v = v_new
        if np.abs(step).max() < tol and dv < tol: break
    f, _, Ed, Edd = elbo(mu, F, v)
    w.c, w.lam = mu, lam
    if not grad:
        return f, None
    G = np.zeros(par.n); d = mu - m
    Ys = F.solve(Z); Yq = FQ.solve(Z)
    dS = (Ys * Z).sum(1); dQi = (Yq * Z).sum(1)                       # diag(S), diag(Q^-1) by probing
    q = is2
    for j in range(par.n_beta):
        dq = -2.0 * q * w.Bs[:, j]
        G[j] = -0.5 * (float((dq * dS).sum()) + float((dq * d * d).sum()) - float((dq * dQi).sum()))
    dQk = kap * w.L; ik = par.n_beta + par.n_gamma
    G[ik] = -0.5 * (float((Ys * (dQk @ Z)).sum()) + float(d @ (dQk @ d)) - float((Yq * (dQk @ Z)).sum()))
    gbar = w.lpi + w.P @ mu
    dEl_de = _fd(lambda e: gh_moments(gbar, v, e, w.t)[0], eps, 1e-6)
    deps = eps * (1 - 2 * eps)
    for j in range(par.n_gamma):
        G[par.n_beta + j] = float((dEl_de * deps * w.Be[:, j]).sum())
    if par.use_m:
        Qd = Q @ d
        for j in range(par.n_alpha):
            G[ik + 1 + j] = float(Qd @ w.Bm[:, j])
    return f, G
