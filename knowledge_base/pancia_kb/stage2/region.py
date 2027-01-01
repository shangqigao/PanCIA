"""Stage 2, graph v16 (21 Dec 2026): solve region and fixed appearance of one solve window (the solve unit: a cluster of nearby accepted lesions).

Region R = {pi >= PI_MIN}; outside R the voxel is not tumour by definition. Background classes are anchored outside R: the anchor pool
of a territory type (set of segmented organs containing the voxel) is its voxels RING mm from the accepted outline and outside R,
nearest first. A type gets its own class if its pool has >= N_MIN voxels and it covers >= SHARE_MIN of R; the pools of the other types
present in R are merged into one 'other tissue' class (dropped below N_MIN). Class parameters = Student-t maximum likelihood (fixed nu)
on the pool, all features; they are inputs of the sampler (never sampled). Inside R a non-tumour voxel may take any background class
(the territory label only builds the classes): y_v | S_v = 0 ~ sum_j lambda_j t(m_j, Sigma_j), lambda = composition of R.
Accepted tumour: ONE Student-t fitted once on the outline core (>= CORE_MM deep; the whole outline if the core is small):
y_v | S_v = 1 ~ t(mu_T, Lambda_T). No discrete components and no component field (user, 21 Dec: with the evidence counted in correlated
units a second component is supported in 2 of 26 windows; `stage2_substructure_step4_first_measurements_2026-12-21`). build(..., K_tumour=None)
keeps the rule before 21 Dec (mixture, start at K_max, drop components below 2 %) for reproducing v5-v8 only.
The tumour-vs-background evidence is a fixed map and cannot reinforce itself (18 Dec). Label-free: the expert labels are carried along
(restricted to R) but never used here.
Outputs (outputs(); descriptive, not part of the model): intra-tumoural heterogeneity is reported by continuous per-voxel quantities,
  gamma_B  typicality with respect to background = max_j p_vj, p_vj = tail probability of the Mahalanobis distance of y_v under background
           class j (delta / D ~ F(D, nu_j))
  gamma_T  typicality with respect to the accepted tumour = the same tail probability under t(mu_T, Lambda_T)
and per window the share of outline voxels with gamma >= GAMMA_MIN."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from . import fieldA as FA

PI_MIN = 0.02; RING = (5.0, 35.0); N_MIN = 200; SHARE_MIN = 0.01; N_GENERIC = 3; CORE_MM = 2.0; GAMMA_MIN = 0.1


def t_fit(Y, nu, iters=60, tol=1e-6):
    """maximum-likelihood location m and scale matrix Sigma of a multivariate Student-t with fixed nu (EM); returns m, Lambda = Sigma^-1"""
    Y = np.asarray(Y, np.float64); n, D = Y.shape
    m = np.median(Y, 0); s = 1.4826 * np.median(np.abs(Y - m), 0); s = np.maximum(s, 1e-6 + 1e-3 * (np.abs(Y).mean(0) + 1e-12))
    S = np.diag(s * s)
    for _ in range(iters):
        d = Y - m; L = np.linalg.inv(S); delta = np.einsum('ij,jk,ik->i', d, L, d)
        u = (nu + D) / (nu + delta)
        m2 = (u[:, None] * Y).sum(0) / u.sum(); d = Y - m2
        S2 = (u[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0) / n + 1e-10 * np.eye(D)
        done = np.max(np.abs(m2 - m) / np.sqrt(np.diag(S))) < tol and np.max(np.abs(S2 - S) / np.abs(S).max()) < tol
        m, S = m2, S2
        if done: break
    return m, np.linalg.inv(S)


def _tlogp(Y, m, L, nu):
    from scipy.special import gammaln
    D = Y.shape[1]; d = Y - m; delta = np.einsum('ij,jk,ik->i', d, L, d)
    return gammaln((nu + D) / 2) - gammaln(nu / 2) - 0.5 * D * np.log(nu * np.pi) + 0.5 * np.linalg.slogdet(L)[1] - 0.5 * (nu + D) * np.log1p(delta / nu), delta


def tmix_fit(Y, nu, K, iters=200, tol=1e-5, w_min=0.02):
    """maximum-likelihood mixture of K multivariate Student-t (fixed nu) by EM; deterministic start (quantile groups of the first
    feature); components lighter than w_min are dropped and the rest refitted. Returns weights rho (k,), [(m_k, Lambda_k)]"""
    Y = np.asarray(Y, np.float64); n, D = Y.shape; K = int(max(1, min(K, n // 100)))
    S0 = np.cov(Y.T).reshape(D, D) + 1e-10 * np.eye(D)
    while True:
        if K == 1:
            m, L = t_fit(Y, nu); return np.ones(1), [(m, L)]
        g = np.minimum(np.digitize(Y[:, 0], np.quantile(Y[:, 0], np.arange(1, K) / K)), K - 1)
        R = np.zeros((n, K)); R[np.arange(n), g] = 1.0; rho = R.mean(0); ms = [None] * K; Ls = [None] * K; U = np.ones((n, K)); last = -np.inf
        for it in range(iters):
            for k in range(K):
                ru = R[:, k] * U[:, k]; m = (ru[:, None] * Y).sum(0) / max(ru.sum(), 1e-300); d = Y - m
                S = (ru[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0) / max(R[:, k].sum(), 1e-300) + 1e-6 * S0
                ms[k] = m; Ls[k] = np.linalg.inv(S)
            rho = np.maximum(R.mean(0), 1e-300); lp = np.empty((n, K))
            for k in range(K):
                l, delta = _tlogp(Y, ms[k], Ls[k], nu); lp[:, k] = np.log(rho[k]) + l; U[:, k] = (nu + D) / (nu + delta)
            tot = np.logaddexp.reduce(lp, 1); R = np.exp(lp - tot[:, None]); ll = float(tot.mean())
            if abs(ll - last) < tol: break
            last = ll
        if rho.min() >= w_min: break
        K -= 1
    o = np.argsort(-rho); return rho[o] / rho.sum(), [(ms[k], Ls[k]) for k in o]


def typicality(Y, classes, nus):
    """typicality probabilities of every row of Y under each (m, Lambda) of `classes` (multivariate Student-t: Mahalanobis distance
    delta / D ~ F(D, nu)): P (n, J) = P(distance >= observed)"""
    from scipy.stats import f as fdist
    Y = np.asarray(Y, np.float64); D = Y.shape[1]
    return np.stack([fdist.sf(_tlogp(Y, m, L, nu)[1] / D, D, nu) for (m, L), nu in zip(classes, nus)], 1)


def anchor_tumour(Y, core, nu, K):
    """tumour components anchored on the outline core (label-free, fitted once): (rho, [(m_k, Lambda_k)])"""
    return tmix_fit(np.asarray(Y)[core], nu, K)


def build(w, pi_min=PI_MIN, ring=RING, n_min=N_MIN, share_min=SHARE_MIN, real=None, K_tumour=1):
    """w: a window of bwin.windows. Returns the window restricted to R with fixed background classes (keys as StageA needs them:
    Y, pi, coords, types, allowed, tp, bg_fixed, edges, nu, K, alpha0, t, ROI, meta), or None if no background class can be anchored."""
    sp = np.asarray(w['meta']['sp'], float); ROI = np.asarray(w['ROI'], bool); cs = np.asarray(w['coords'])
    pi = np.asarray(w['pi'], np.float64); q = np.asarray(w['q']); Y = np.asarray(w['Y'], np.float64); ty = np.asarray(w['types'])
    K = int(w['K']); nu_w = np.asarray(w['nu'], np.float64); allowed = np.asarray(w['allowed'], bool); n_org = allowed.shape[1] - N_GENERIC
    A = q > 0; reg = pi >= pi_min; hidden = np.zeros(len(pi), bool); pi_all = pi
    if real is not None:
        # training / scoring conditional on the real accepted groups (20 Dec; pi is the prior of a TRUE tumour, 1 Nov): the prior and the
        # outline are those of the real lesions of the cluster; the range {pi_L >= pi_min} of every other accepted group is hidden
        # (not in R, not in the anchor pools, not in the core). real: one bool per lesion, in the order of meta['groups'].
        real = [bool(v) for v in real]; assert len(real) == len(w['piL'])
        if not any(real): return None
        om = np.ones(len(pi)); oq = np.ones(len(pi))
        for ok, pL, qL in zip(real, w['piL'], w['qL']):
            if ok: om *= 1.0 - np.asarray(pL, np.float64); oq *= 1.0 - np.asarray(qL, np.float64)
            else: hidden |= np.asarray(pL) >= pi_min
        pi = 1.0 - om; q = 1.0 - oq; A = (q > 0) & ~hidden; reg = (pi >= pi_min) & ~hidden
    if not A.any() or not reg.any(): return None
    M = np.zeros(ROI.shape, bool); M[tuple(cs[A].T)] = True
    d = distance_transform_edt(~M, sampling=sp)[tuple(cs.T)]
    pool = (d > ring[0]) & (d <= ring[1]) & ~(pi_all >= pi_min) & ~hidden; cap = max(int(A.sum()), n_min)
    def nearest(sel):
        idx = np.flatnonzero(sel); return idx[np.argsort(d[idx], kind='stable')][:cap]
    def nu_of(k):
        org = np.flatnonzero(allowed[k, :n_org]) if n_org > 0 else []
        return float(nu_w[K + org[0]]) if len(org) == 1 else float(nu_w[K + n_org])
    classes = []; rest = np.zeros(len(pi), bool); nreg = int(reg.sum())
    kk, cnt = np.unique(ty[reg], return_counts=True)
    for k, c_ in sorted(zip(kk.tolist(), cnt.tolist()), key=lambda z: -z[1]):
        pk = pool & (ty == k)
        if pk.sum() >= n_min and c_ / nreg >= share_min:
            idx = nearest(pk); m, L = t_fit(Y[idx], nu_of(k))
            classes.append(dict(name=f'type{k}', type=int(k), in_region=int(c_), pool=int(pk.sum()), used=int(len(idx)), nu=nu_of(k), m=m, Lam=L))
        else: rest |= pk
    other_in = nreg - sum(c['in_region'] for c in classes)
    if rest.sum() >= n_min:
        idx = nearest(rest); nu_o = float(nu_w[K + n_org]); m, L = t_fit(Y[idx], nu_o)
        classes.append(dict(name='other', type=-1, in_region=int(other_in), pool=int(rest.sum()), used=int(len(idx)), nu=nu_o, m=m, Lam=L))
    if not classes:
        if pool.sum() < n_min: return None
        idx = nearest(pool); nu_o = float(nu_w[K + n_org]); m, L = t_fit(Y[idx], nu_o)                # fallback: one class, all types
        classes.append(dict(name='all', type=-2, in_region=nreg, pool=int(pool.sum()), used=int(len(idx)), nu=nu_o, m=m, Lam=L))
    J = len(classes); Rm = np.zeros(ROI.shape, bool); Rm[tuple(cs[reg].T)] = True
    # background mixing weights fixed at the composition of R (labels give proportions, not per-voxel constraints)
    lam = np.array([c['in_region'] for c in classes], np.float64); lam = np.maximum(lam, 0.5); lam /= lam.sum()
    # tumour components anchored on the outline core (>= CORE_MM deep; the whole outline if the core is small)
    depth = distance_transform_edt(M, sampling=sp)[tuple(cs.T)]; core = A & (depth >= CORE_MM)
    if core.sum() < 200: core = A
    rho, tum = anchor_tumour(Y, core, float(nu_w[0]), K if K_tumour is None else K_tumour); K = len(rho)      # graph v16: one distribution (K_tumour = 1)
    t = None if w.get('t') is None else np.asarray(w['t'], bool)
    meta = dict(w['meta'], conditional=real is not None, n_real=None if real is None else int(sum(real)), hidden=int(hidden.sum()), core=int(core.sum()), K_fit=int(K), rho=np.round(rho, 3).tolist(), lam=np.round(lam, 3).tolist(), tum_m=[np.round(m, 3).tolist() for m, _ in tum], n=nreg, n_window=int(len(pi)), outline=int(A.sum()), outline_in_region=int((A & reg).sum()), pi_min=pi_min,
                classes=[{k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) and v.ndim == 1 else v) for k, v in c.items() if k != 'Lam'} for c in classes],
                uncovered_share=round(float(other_in / nreg) if classes[-1]['name'] != 'other' and classes[-1]['name'] != 'all' else 0.0, 4),
                expert_in_region=None if t is None else int((t & reg).sum()), expert_outside_region=None if t is None else int((t & ~reg).sum()))
    # outlines of the single lesions of the window inside R (the real ones when conditional); diagnostics only: the solve unit is the window
    outL = [np.asarray(qL)[reg] > 0 for i, qL in enumerate(w['qL']) if real is None or real[i]] if w.get('qL') is not None else None
    return dict(outL=outL, Y=Y[reg], pi=np.clip(pi[reg], 0.0, 1.0), q=q[reg], coords=cs[reg], types=np.zeros(nreg, np.int64), allowed=np.ones((1, J), bool), tp=w['tp'], bps=None,
                bg_fixed=[(c['m'], c['Lam']) for c in classes], lam_fixed=lam[None, :], tum_fixed=tum, rho_fixed=rho, edges=FA.phys_edges(Rm, sp),
                nu=np.concatenate([np.full(K, nu_w[0]), [c['nu'] for c in classes]]),
                K=K, alpha0=w['alpha0'], t=None if t is None else t[reg], ROI=Rm, sp=sp, meta=meta)


def outputs(r):
    """descriptive per-voxel outputs on the region voxels (module docstring): gamma_B, gamma_T, and the shares of outline voxels (q > 0)
    and of the other region voxels with gamma >= GAMMA_MIN"""
    Y = r['Y']; K = r['K']; nu = r['nu']; gB = typicality(Y, r['bg_fixed'], nu[K:]).max(1)
    gT = (typicality(Y, r['tum_fixed'], nu[:K]) * np.asarray(r['rho_fixed'])[None, :]).sum(1) if K > 1 else typicality(Y, r['tum_fixed'], nu[:K])[:, 0]
    A = np.asarray(r['q']) > 0; sh = lambda g, m: float((g[m] >= GAMMA_MIN).mean()) if m.any() else float('nan')
    return dict(gamma_B=gB, gamma_T=gT, tumour_typ_B=sh(gB, A), outside_typ_B=sh(gB, ~A), tumour_typ_T=sh(gT, A), outside_typ_T=sh(gT, ~A))


def evidence(r):
    """fixed per-voxel appearance evidence of a built region (untempered): L_T = log sum_k rho_k p_k(y), L_B = log sum_j lambda_j p_j(y)"""
    Y = r['Y']; K = r['K']; nu = r['nu']; rho = r['rho_fixed']; lam = r['lam_fixed'][0]
    lt = np.stack([np.log(rho[k]) + _tlogp(Y, m, L, nu[k])[0] for k, (m, L) in enumerate(r['tum_fixed'])], 1)
    lb = np.stack([np.log(lam[j]) + _tlogp(Y, m, L, nu[K + j])[0] for j, (m, L) in enumerate(r['bg_fixed'])], 1)
    return np.logaddexp.reduce(lt, 1), np.logaddexp.reduce(lb, 1)


def sampler(r, b, w, sigma_e=None, seed=0, train=False):
    """StageA on a built region (inference unless train)"""
    c = FA.amp_c(b, r['sp'])
    kw = dict(t=r['t'], sigma_e=sigma_e, eps_sp=r['sp']) if train else {}
    return FA.StageA(r['Y'], r['pi'], r['coords'], r['types'], r['allowed'], r['tp'], None, r['edges'], r['nu'], b, c, K=r['K'], alpha0=r['alpha0'],
                     seed=seed, w=w, bg_fixed=r['bg_fixed'], lam_fixed=r['lam_fixed'], tum_fixed=r['tum_fixed'], rho_fixed=r['rho_fixed'], **kw)
