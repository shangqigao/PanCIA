"""Stage 2, graph v17 (22 Dec 2026): tumour layer and expert layer of one solve window (region R, pancia_kb/stage2/region.py).

Graph v17 name -> name in this file:  sigma_zeta -> s;  tau_zeta -> tau;  xi^zeta -> xi;  xi^e -> eta;  tau_e -> tau_t;  w_y -> w;
(alpha, beta) are kept as arguments and fixed at (0, 1): pi is the prior of a true tumour and is used as it is.
  zeta_v = s (P xi)_v;  a_v = Phi^-1(pi_v) + zeta_v + n_v,  n_v ~ N(0, tau^2),  s^2 + tau^2 = 1  (so P(S_v = 1) = pi_v)
  S_v = 1[a_v > 0];  image evidence exp(w L_T,v) for S_v = 1 and exp(w L_B,v) for S_v = 0 (fixed maps, see region.py)
  e_v = sigma_e (P eta)_v;  t_v = 1[a_v + e_v + m_v > 0],  m_v ~ N(0, tau_t^2)              (expert label, training only; t hangs on a_v)
xi, eta: independent Gaussian Markov random fields on the ~5 mm control grid (fieldA.CoarseEps: precision Q = s0 (kappa I + L),
correlation length 5 mm); P = trilinear interpolation with every row scaled so that (P xi)_v has prior variance exactly 1.
Shared: s (MAP, class FitS). Fixed: sigma_e, tau_t, the correlation length.

Sampler: a_v and S_v are integrated analytically (appearance: one tumour distribution, a fixed mixture of background classes; no C_v); the state is (xi, eta) on the control grid. Per voxel
  L_v = exp(w L_T) Phi2(u/tau, k, r) + exp(w L_B) Phi2(-u/tau, k, -r),  u = mu + s P xi, k = s_t (u + e)/sqrt(tau^2 + tau_t^2),
  r = s_t tau / sqrt(tau^2 + tau_t^2), s_t = +-1 (without t: L_v = exp(w L_T) Phi(u/tau) + exp(w L_B) Phi(-u/tau)).
  q_v = P(a_v > 0 | fields, y_v [, t_v]) = first term / L_v: t updates a_v, S_v is the side of a_v (no edge from t to S).
(The pairwise edge evidence d_vw of graphs v15 / v16 was removed on 22 Dec: weight 0 by the pre-set rule; the code of that
version is fieldS 26199de9 in PanCIA/_to_delete/2026-12-22/.)
Moves: Newton-preconditioned MALA on the stacked (xi, eta) with the preconditioner A = Q + J^T W J (sparse LU), W the per-voxel
2 x 2 curvature in (u, e) (clipped to positive semi-definite), recomputed at fixed times only."""
import numpy as np
from scipy.special import ndtri, log_ndtr
from .fieldA import CoarseEps, log_phi2, dlogphi2_dk, TAU_T

SIGMA_E = 0.25; S2_MAX = 0.99                      # tau >= 0.1
_LOG2PI = np.log(2 * np.pi)


def _lphi(x):
    return -0.5 * x * x - 0.5 * _LOG2PI


class StageS:
    def __init__(self, pi, coords, sp, LT, LB, alpha, beta, s, w=0.0, t=None, sigma_e=SIGMA_E, tau_t=TAU_T, seed=0, CE=None):
        self.z = ndtri(np.clip(np.asarray(pi, np.float64), 1e-9, 1 - 1e-9)); self.n = len(self.z)
        self.LT = np.asarray(LT, np.float64); self.LB = np.asarray(LB, np.float64); self.w = float(w)
        self.alpha, self.beta, self.s = float(alpha), float(beta), float(s)
        self.t = None if t is None else np.asarray(t, bool); self.sT = None if t is None else np.where(self.t, 1.0, -1.0)
        self.sigma_e, self.tau_t = float(sigma_e), float(tau_t)
        self.CE = CoarseEps(coords, sp, seed=seed + 99) if CE is None else CE; self.m = self.CE.m
        self.P = self.CE.unit_P(); self.PT = self.P.T.tocsr()        # rows scaled: Var((P xi)_v) = Var((P eta)_v) = 1 at every voxel (exact)
        self.rng = np.random.default_rng(seed); self.delta = 0.5; self.adapt = True; self.gain = 0.5; self.lu = None
        import scipy.sparse as sps
        off, dL = self.CE.Ec.laplacian(self.CE.ones); self.Q = (self.CE.s * (sps.diags(self.CE.kap + dL) + off)).tocsr()

    def __getstate__(self):
        st = dict(self.__dict__); st.pop('lu', None); return st

    def __setstate__(self, st):
        self.__dict__.update(st); self.lu = None
        if st.get('A') is not None:
            from scipy.sparse.linalg import splu
            self.lu = splu(self.A)

    STATE_KEYS = ('xi', 'eta', 'delta', 'adapt', 'gain', 'A', 'Wc', 'pc_s', 's', 'alpha', 'beta', 'acc')

    def chain_state(self):
        st = {k: getattr(self, k) for k in self.STATE_KEYS if hasattr(self, k)}; st['rng'] = self.rng.bit_generator.state; return st

    def load_chain_state(self, st):
        st = dict(st); self.rng.bit_generator.state = st.pop('rng')
        for k, v in st.items(): setattr(self, k, v)
        self.lu = None
        if getattr(self, 'A', None) is not None:
            from scipy.sparse.linalg import splu
            self.lu = splu(self.A)
        return self

    def init(self):
        self.xi = self.CE.draw(self.rng); self.eta = self.CE.draw(self.rng) if self.t is not None else None
        return self

    @property
    def tau(self):
        return float(np.sqrt(1.0 - self.s ** 2))

    # ------------------------------------------------------------------ collapsed per-voxel likelihood
    def vox(self, u, e=None, grad=True, s=None):
        """per-voxel log L_v, P(S_v = 1 | fields, y, t) and (if grad) d log L_v / du, d log L_v / de, at the voxel fields u (and e)"""
        tau = self.tau if s is None else float(np.sqrt(1.0 - s * s)); h = u / tau; wT, wB = self.w * self.LT, self.w * self.LB
        if self.t is None:
            lp, lm = log_ndtr(h), log_ndtr(-h); A1 = wT + lp; A0 = wB + lm; L = np.logaddexp(A1, A0); w1 = np.exp(A1 - L)
            if not grad: return L, w1, None, None
            lf = _lphi(h); return L, w1, (w1 * np.exp(lf - lp) - (1 - w1) * np.exp(lf - lm)) / tau, None
        sT = self.sT; st = float(np.hypot(tau, self.tau_t)); k = sT * (u + e) / st; r = sT * tau / st
        l1 = log_phi2(h, k, r); l0 = log_phi2(-h, k, -r); A1 = wT + l1; A0 = wB + l0; L = np.logaddexp(A1, A0); w1 = np.exp(A1 - L); w0 = 1.0 - w1
        if not grad: return L, w1, None, None
        Dk1 = dlogphi2_dk(h, k, r, l1); Dh1 = dlogphi2_dk(k, h, r, l1); Dk0 = dlogphi2_dk(-h, k, -r, l0); Dh0 = dlogphi2_dk(k, -h, -r, l0)
        ge = (w1 * Dk1 + w0 * Dk0) * sT / st
        return L, w1, w1 * Dh1 / tau - w0 * Dh0 / tau + ge, ge

    def fields(self, xi=None, eta=None, s=None):
        xi = self.xi if xi is None else xi; s = self.s if s is None else s
        u = self.alpha + self.beta * self.z + s * (self.P @ xi)
        if self.t is None: return u, None
        return u, self.sigma_e * (self.P @ (self.eta if eta is None else eta))

    def loglik(self, s=None):
        """summed collapsed log-likelihood at the current fields (optionally at another s: for the score of s)"""
        u, e = self.fields(s=s); return float(self.vox(u, e, grad=False, s=s)[0].sum())

    def pS(self):
        """Rao-Blackwellised P(S_v = 1 | fields, y, t)"""
        u, e = self.fields(); return self.vox(u, e, grad=False)[1]

    # ------------------------------------------------------------------ preconditioned MALA on (xi, eta)
    def _th(self):
        return self.xi if self.t is None else np.concatenate([self.xi, self.eta])

    def _logp_grad(self, th):
        m = self.m; xi = th[:m]; eta = th[m:] if self.t is not None else None
        u, e = self.fields(xi, eta); L, q, gu, ge = self.vox(u, e)
        Qx = self.Q @ xi; lp = float(L.sum()) - 0.5 * float(xi @ Qx)
        g = self.s * (self.PT @ gu) - Qx
        if self.t is None: return lp, g
        Qe = self.Q @ eta; return lp - 0.5 * float(eta @ Qe), np.concatenate([g, self.sigma_e * (self.PT @ ge) - Qe])

    def precond(self, d=0.02):
        """A = blockdiag(Q, Q) + J^T W J with W_v = minus the Hessian of log L_v in (u, e) (central differences of the analytic gradient,
        clipped to positive semi-definite). Call at fixed times only: between calls the kernel is a fixed preconditioned MALA."""
        import scipy.sparse as sps
        from scipy.sparse.linalg import splu
        u, e = self.fields(); P, s, se = self.P, self.s, self.sigma_e
        gp = self.vox(u + d, e); gm = self.vox(u - d, e); a = np.clip(-(gp[2] - gm[2]) / (2 * d), 0.0, 1e6)
        if self.t is None:
            self.Wc = (a, None, None); self.A = (self.Q + s * s * (P.T @ sps.diags(a) @ P)).tocsc()
        else:
            b = -(gp[3] - gm[3]) / (2 * d); hp = self.vox(u, e + d); hm = self.vox(u, e - d); c = np.clip(-(hp[3] - hm[3]) / (2 * d), 0.0, 1e6)
            lim = np.sqrt(a * c); b = np.clip(np.nan_to_num(b), -lim, lim); self.Wc = (a, b, c)
            Axx = self.Q + s * s * (P.T @ sps.diags(a) @ P); Axe = s * se * (P.T @ sps.diags(b) @ P); Aee = self.Q + se * se * (P.T @ sps.diags(c) @ P)
            self.A = sps.bmat([[Axx, Axe], [Axe.T, Aee]]).tocsc()
        self.lu = splu(self.A); self.pc_s = s; return self               # the noise of _pc_draw must use the s of A (the fit changes s between refreshes)

    def _pc_draw(self):
        """z ~ N(0, A^-1) by perturbation (A is a sum of local positive semi-definite terms)"""
        CE, rng = self.CE, self.rng; a, b, c = self.Wc
        def prior_noise():
            return np.sqrt(CE.s * CE.kap) * rng.standard_normal(CE.m) + np.sqrt(CE.s) * CE.Ec.edge_noise(CE.ones, rng)
        z1 = rng.standard_normal(self.n); l11 = np.sqrt(a); s = self.pc_s
        if self.t is None: return self.lu.solve(prior_noise() + s * (self.PT @ (l11 * z1)))
        l21 = np.where(l11 > 0, b / np.maximum(l11, 1e-300), 0.0); l22 = np.sqrt(np.maximum(c - l21 ** 2, 0.0)); z2 = rng.standard_normal(self.n)
        v = np.concatenate([prior_noise() + s * (self.PT @ (l11 * z1)), prior_noise() + self.sigma_e * (self.PT @ (l21 * z1 + l22 * z2))])
        return self.lu.solve(v)

    def sweep(self, steps=3):
        if self.lu is None: self.precond()
        A, lu, d = self.A, self.lu, self.delta
        def logq(to, frm, gfrm):
            r = to - frm - 0.5 * d * lu.solve(gfrm); return -0.5 / d * float(r @ (A @ r))
        th = self._th(); lp, g = self._logp_grad(th); acc = 0
        for _ in range(steps):
            v = th + 0.5 * d * lu.solve(g) + np.sqrt(d) * self._pc_draw(); lv, gv = self._logp_grad(v)
            la = lv - lp + logq(th, v, gv) - logq(v, th, g)
            if np.isfinite(lv) and np.all(np.isfinite(gv)) and np.isfinite(la) and np.log(self.rng.random()) < la: th, lp, g = v, lv, gv; acc += 1
        self.xi = th[:self.m].copy()
        if self.t is not None: self.eta = th[self.m:].copy()
        self.acc = acc / steps
        if self.adapt: self.delta = float(np.clip(d * np.exp(self.gain * (self.acc - 0.574)), 1e-5, 4.0))
        return self

    # ------------------------------------------------------------------ outputs
    def draw_S(self):
        return self.rng.random(self.n) < self.pS()

    def p_expert(self, vv):
        """inference chain: P(t_v = 1 | xi, y) with a, S, the expert field (prior marginal variance sigma_e^2 vv_v) and m integrated:
        sum over S of P(S | xi, y) P(a + e + m > 0 | a on the S side)"""
        u, _ = self.fields(); tau = self.tau; h = u / tau; sg = np.sqrt(tau ** 2 + self.tau_t ** 2 + self.sigma_e ** 2 * vv); w1 = self.pS()
        p1 = np.exp(np.minimum(log_phi2(h, u / sg, tau / sg) - log_ndtr(h), 0.0)); p0 = np.exp(np.minimum(log_phi2(-h, u / sg, -tau / sg) - log_ndtr(-h), 0.0))
        return w1 * p1 + (1 - w1) * p0

    def set_s(self, s):
        """change s keeping the smooth part zeta = s xi of a fixed (centred move: u, hence the fit to the labels, is unchanged)"""
        s = float(s)
        if s != self.s: self.xi = self.xi * (self.s / s); self.s = s
        return self

    def score_s_centred(self, dphi=0.05):
        """d/d phi (phi = logit s^2) of the complete-data log density in the centred parametrisation zeta = s xi ~ N(0, s^2 Q^-1):
        (1 - s^2)/2 [xi^T Q xi - m] from the prior of zeta, plus the derivative of the collapsed likelihood through tau(s) at fixed u.
        Same expectation as score_s (Fisher identity), but the persistent chains follow a changing s much better: the labels determine
        zeta, not xi (19 Dec: with score_s the fit overshot, s 0.96-0.98 for a true 0.9)."""
        s2 = self.s ** 2; phi = np.log(s2 / (1 - s2)); u, e = self.fields()
        sp_ = float(min(np.sqrt(1 / (1 + np.exp(-(phi + dphi)))), 0.99999)); sm_ = float(np.sqrt(1 / (1 + np.exp(-(phi - dphi)))))
        dl = (float(self.vox(u, e, grad=False, s=sp_)[0].sum()) - float(self.vox(u, e, grad=False, s=sm_)[0].sum())) / (2 * dphi)
        return 0.5 * (1 - s2) * (float(self.xi @ (self.Q @ self.xi)) - self.m) + dl

    def score_s(self, dphi=0.05):
        """d/d phi of the collapsed log-likelihood at the current fields, phi = logit(s^2) (central difference in phi; Fisher identity)"""
        phi = np.log(self.s ** 2 / (1 - self.s ** 2)); sp_ = np.sqrt(1 / (1 + np.exp(-(phi + dphi)))); sm_ = np.sqrt(1 / (1 + np.exp(-(phi - dphi))))
        return (self.loglik(s=float(min(sp_, 0.99999))) - self.loglik(s=float(sm_))) / (2 * dphi)


# ---------------------------------------------------------------------------------------------------------------------- calibration (alpha, beta)
def probit_calibration(wins, sigma_e=SIGMA_E, tau_t=TAU_T, iters=50):
    """alpha, beta of mu_v = alpha + beta Phi^-1(pi_v). With Var(a_v) = 1 the labels follow the marginal probit regression
    P(t_v = 1) = Phi((alpha + beta z_v) / sqrt(1 + sigma_e^2 + tau_t^2)) exactly; weighted maximum likelihood (weights: window weight / n,
    i.e. sites equal, scans equal within a site, per-voxel mean within a scan), Newton iterations. Returns alpha, beta, report."""
    Z = np.concatenate([ndtri(np.clip(w['pi'], 1e-9, 1 - 1e-9)) for w in wins]); T = np.concatenate([np.asarray(w['t'], float) for w in wins])
    Wt = np.concatenate([np.full(len(w['pi']), w['weight'] / len(w['pi'])) for w in wins]); X = np.stack([np.ones_like(Z), Z], 1); th = np.array([0.0, 1.0])
    def nll(th):
        q = X @ th; return -float((Wt * (T * log_ndtr(q) + (1 - T) * log_ndtr(-q))).sum())
    l0 = nll(th)
    for _ in range(iters):
        q = X @ th; lp, lm = log_ndtr(q), log_ndtr(-q); lf = _lphi(q)
        g1 = np.exp(lf - lp); g0 = np.exp(lf - lm); sc = Wt * (T * g1 - (1 - T) * g0)
        hh = Wt * (T * g1 * (q + g1) + (1 - T) * g0 * (g0 - q))
        step = np.linalg.solve((X * hh[:, None]).T @ X + 1e-12 * np.eye(2), X.T @ sc); th = th + step
        if np.max(np.abs(step)) < 1e-8: break
    k = float(np.sqrt(1 + sigma_e ** 2 + tau_t ** 2))
    return float(th[0] * k), float(th[1] * k), dict(alpha_marginal=float(th[0]), beta_marginal=float(th[1]), logloss_pi=l0, logloss_calibrated=nll(th))


# ---------------------------------------------------------------------------------------------------------------------- learning s
class FitS:
    """MAP of the smooth share s^2 (phi = logit s^2; prior uniform on s^2) at fixed alpha, beta, sigma_e, w: the root of the score
        g(phi) = sum_w f_w E_post[score_s_centred] + (1 - 2 s^2),   f_w = weight_w N / n_w,
    found by bracketing and the Illinois (safeguarded secant) method on EQUILIBRIUM scores: every evaluation re-equilibrates the persistent
    chains at a fixed phi (burn sweeps, then `sweeps` averaged). 19 Dec: stochastic approximation with Newton steps on the observed
    curvature overshoots here (s 0.96-0.995 for a true 0.9, both score forms): the score responds to a change of s at once and with the
    wrong sign, the equilibrium response comes only after tens of sweeps (the same lag as the sigma_e fits). Fixed-phi scores are unbiased.
    Stop when the bracket is narrower than tol (in phi), or the score at a bound keeps its sign ('bound')."""

    def __init__(self, wins, alpha, beta, s0=0.9, w=0.0, sigma_e=SIGMA_E, sweeps=120, burn=60, burn0=100, tol=0.15, step0=0.8, max_evals=12, seed=0, log=print,
                 s2_min=0.05):
        self.alpha, self.beta, self.w, self.sigma_e = float(alpha), float(beta), float(w), float(sigma_e)
        self.sweeps, self.burn, self.tol, self.step0, self.max_evals = sweeps, burn, tol, step0, max_evals
        self.lo = float(np.log(s2_min / (1 - s2_min))); self.hi = float(np.log(S2_MAX / (1 - S2_MAX)))
        self.phi0 = float(np.clip(np.log(s0 ** 2 / (1 - s0 ** 2)), self.lo, self.hi)); self.W = []; self.evals = []; self.done = False; self.report = {}
        for i, x in enumerate(wins):
            G = make(x, alpha, beta, self.s_of(self.phi0), w=w, sigma_e=sigma_e, seed=seed + i, train=True)
            for j in range(burn0):
                if j % 25 == 0: G.precond()
                G.sweep()
            self.W.append(dict(G=G, n=G.n, wt=x['weight'])); log(f'  window {i}: n {G.n}, control {G.m}, acceptance {G.acc:.2f}, step {G.delta:.3f}')
        self.N = sum(x['n'] for x in self.W)

    @staticmethod
    def s_of(phi):
        return float(np.sqrt(1 / (1 + np.exp(-phi))))

    def evaluate(self, phi):
        """equilibrium score at phi and its Monte Carlo standard error (batch means over the sweeps, windows summed per sweep)"""
        import time
        t0 = time.time(); s = self.s_of(phi); tot = np.zeros(self.sweeps); acc = []
        for x in self.W:
            G = x['G']; G.set_s(s); f = x['wt'] * self.N / x['n']
            for j in range(self.burn):
                if j % 30 == 0: G.precond()
                G.sweep()
            G.precond()
            for j in range(self.sweeps): G.sweep(); tot[j] += f * G.score_s_centred(); acc.append(G.acc)
        nb = 8; L = self.sweeps // nb; B = tot[:nb * L].reshape(nb, L).mean(1)
        g = float(tot.mean() + (1 - 2 * s * s)); se = float(B.std(ddof=1) / np.sqrt(nb))
        self.evals.append(dict(phi=round(float(phi), 4), s=round(s, 4), g=round(g, 2), se=round(se, 2), acc=round(float(np.mean(acc)), 2), sec=round(time.time() - t0)))
        return self.evals[-1]['g'], self.evals[-1]['se']            # the rounded values, so that a resumed run repeats the same path

    def run(self, log=print, save=None):
        """bracket the root, then Illinois; `save` is called after every evaluation (checkpoint)"""
        def ev(phi):
            for e in self.evals:
                if abs(e['phi'] - phi) < 1e-3: return e['g'], e['se']
            r = self.evaluate(phi); log(f'  eval {len(self.evals)}: {self.evals[-1]}')
            if save is not None: save()
            return r
        a = self.phi0; ga, sa = ev(a); d = self.step0 if ga > 0 else -self.step0; b = a; gb = ga
        while gb * ga > 0:                                             # march until the sign changes or a bound is reached
            if (d > 0 and b >= self.hi - 1e-9) or (d < 0 and b <= self.lo + 1e-9):
                self.phi_hat = b; self.done = True; self.report = dict(stop='bound', s_hat=round(self.s_of(b), 4), g=round(gb, 2), evals=len(self.evals)); return self
            a, ga = b, gb; b = float(np.clip(b + d, self.lo, self.hi)); gb, sb = ev(b)
        side = 0
        while abs(b - a) > self.tol and len(self.evals) < self.max_evals:
            c = (a * gb - b * ga) / (gb - ga); c = float(np.clip(c, min(a, b) + 0.1 * abs(b - a), max(a, b) - 0.1 * abs(b - a))); gc, sc = ev(c)
            if gc * gb < 0: a, ga = b, gb; side = 0 if side != -1 else side
            else:
                if side == -1: ga *= 0.5                               # Illinois: avoid the stalled end point
                side = -1
            b, gb = c, gc
        E = sorted(self.evals, key=lambda e: e['phi']); H = None
        self.phi_hat = float((a * gb - b * ga) / (gb - ga)) if gb != ga else float(0.5 * (a + b))
        near = sorted(E, key=lambda e: abs(e['phi'] - self.phi_hat))[:3]
        if len(near) >= 2:
            X = np.array([e['phi'] for e in near]); Y = np.array([e['g'] for e in near]); H = float(np.polyfit(X, Y, 1)[0])
        se_g = float(np.mean([e['se'] for e in near])); self.done = True
        self.report = dict(stop='tolerance' if abs(b - a) <= self.tol else 'max_evals', s_hat=round(self.s_of(self.phi_hat), 4), bracket_s=[round(self.s_of(min(a, b)), 4), round(self.s_of(max(a, b)), 4)],
                           slope=None if H is None else round(H, 1), post_sd_phi=None if H is None or H >= 0 else round(float(1 / np.sqrt(-H)), 3),
                           mc_se_phi=None if H is None or H == 0 else round(se_g / abs(H), 3), evals=len(self.evals))
        return self

    def s_hat(self):
        return self.s_of(self.phi_hat)

    FIT_KEYS = ('alpha', 'beta', 'w', 'sigma_e', 'sweeps', 'burn', 'tol', 'step0', 'max_evals', 'lo', 'hi', 'phi0', 'evals', 'done', 'report', 'N')

    def state(self):
        return dict(fit={k: getattr(self, k) for k in self.FIT_KEYS}, windows=[dict(n=x['n'], wt=x['wt'], chain=x['G'].chain_state()) for x in self.W])

    @classmethod
    def from_state(cls, wins, state, seed=0, log=print):
        """resume: the evaluations made so far are reused (run() repeats the same path and skips them); chains continue from the checkpoint"""
        self = cls.__new__(cls)
        for k, v in state['fit'].items(): setattr(self, k, v)
        assert len(wins) == len(state['windows']); self.W = []
        for i, (x, ws) in enumerate(zip(wins, state['windows'])):
            G = make(x, self.alpha, self.beta, ws['chain']['s'], w=self.w, sigma_e=self.sigma_e, seed=seed + i, train=True, init=False)
            assert G.n == ws['n']; G.load_chain_state(ws['chain']); self.W.append(dict(G=G, n=G.n, wt=ws['wt']))
        log(f'resumed after {len(self.evals)} evaluations'); return self


def make(x, alpha, beta, s, w=0.0, sigma_e=SIGMA_E, seed=0, train=False, init=True):
    """sampler of one window dict (keys pi, coords, sp, LT, LB, t; optionally CE = a shared CoarseEps of the window)"""
    G = StageS(x['pi'], x['coords'], x['sp'], x['LT'], x['LB'], alpha, beta, s, w=w, t=x['t'] if train else None, sigma_e=sigma_e, seed=seed, CE=x.get('CE'))
    return G.init() if init else G


# ---------------------------------------------------------------------------------------------------------------------- scoring
def predictive(x, alpha, beta, s, w=0.0, sigma_e=SIGMA_E, sweeps=150, burn=60, seed=0, n_samples=20, edges=None):
    """held-out window, inference chain (no t). Returns the per-voxel expert-predictive log score and Brier score (marginals), and
    structure summaries of predictive label samples against the expert label: volume PIT and the share of discordant neighbour pairs."""
    G = make(x, alpha, beta, s, w=w, sigma_e=sigma_e, seed=seed); t = np.asarray(x['t'], bool); vv = np.ones(G.n)     # unit variance by construction
    for j in range(burn):
        if j % 20 == 0: G.precond()
        G.sweep()
    G.precond(); G.adapt = False; P = np.zeros(G.n); PS = np.zeros(G.n); vols = []; disc = []; discS = []; volS = []; every = max(1, sweeps // n_samples); rng = np.random.default_rng(seed + 5)
    for j in range(sweeps):
        G.sweep(); P += G.p_expert(vv); PS += G.pS()
        if j % every == 0:                                           # one joint predictive sample of the expert label
            u, _ = G.fields(); S = rng.random(G.n) < G.pS(); tau = G.tau
            from .fieldA import tn_interval
            a = tn_interval(u, tau, np.where(S, 0.0, -np.inf), np.where(S, np.inf, 0.0), rng)
            ts = a + G.sigma_e * (G.P @ G.CE.draw(rng)) + G.tau_t * rng.standard_normal(G.n) > 0; vols.append(int(ts.sum()))
            volS.append(int(S.sum()))
            if edges is not None: disc.append(float(np.mean(ts[edges[0]] != ts[edges[1]]))); discS.append(float(np.mean(S[edges[0]] != S[edges[1]])))
    P = np.clip(P / sweeps, 1e-6, 1 - 1e-6); ls = np.where(t, np.log(P), np.log1p(-P)); vols = np.array(vols)
    out = dict(score=float(ls.mean()), brier=float(((P - t) ** 2).mean()), n=int(G.n), vol_expert=int(t.sum()), vol_pred_mean=float(vols.mean()),
               vol_pit=float((np.sum(vols < t.sum()) + 0.5 * np.sum(vols == t.sum())) / len(vols)), E_S=float(PS.sum() / sweeps))
    out.update(volS_mean=float(np.mean(volS)), volS_sd=float(np.std(volS)), vol_pred_sd=float(vols.std()))
    if edges is not None: out.update(disc_expert=float(np.mean(t[edges[0]] != t[edges[1]])), disc_pred=float(np.mean(disc)), disc_S=float(np.mean(discS)))
    return out
