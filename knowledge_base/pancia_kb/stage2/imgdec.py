"""Stage 2: image-level decomposition of a window (25 Dec 2026; step 1 of the image model, agreed with the user; after BayeSeg's image
level, Gao et al. 2022, without labels and without a network).

Model (window grid, y = normalised intensity; no labels, no outline, no tumour field):
    y_v = x_v + n_v
    appearance   n_v | m, rho_v ~ N(m, 1 / rho_v),            rho_v ~ Gamma(a, b_rho)
    structure    (D x)_v | ups_v ~ N(0, 1 / ups_v),           ups_v ~ Gamma(a, b_ups)
    (D x)_v = x_v - sum_u B_vu x_u, B = weights of the 6 neighbours proportional to (min spacing / spacing of the axis)^2, rows sum to 1
    (neighbours outside the window dropped, row renormalised). ups_v is the image-level edge weight ("line" variable): large = flat,
    small = an edge of the structure.
Scales tied to the noise level of the window itself (label-free):
    sigma_n = robust SD of D y / sqrt(1 + sum_u B_vu^2);   b_rho = a sigma_n^2;   b_ups = a (kappa sigma_n)^2;   a = 2.
    kappa is the only knob (sparsity of the edges; BayeSeg's ratio of the two rates corresponds to kappa = 0.1).
    An affine change of the image, y -> alpha y + beta, leaves the normalised edge map e_v = (D x)_v^2 / (2 b_ups) unchanged.
Fit: EM for (x, m) with rho, ups latent (= MAP of x under Student-t residuals and Student-t (D x); iteratively reweighted least squares)
    E:  ups_v = (a + 1/2) / (b_ups + (D x)_v^2 / 2),   rho_v = (a + 1/2) / (b_rho + (y_v - m - x_v)^2 / 2)
    M:  (diag(rho) + D' diag(ups) D) x = diag(rho) (y - m)   (conjugate gradients, warm start; an inexact solve still lowers J),
        m = sum rho (y - x) / sum rho;  x is kept at rho-weighted mean 0 (the level belongs to m).
    J(x, m) = (a + 1/2) [ sum log(b_rho + r_v^2 / 2) + sum log(b_ups + (D x)_v^2 / 2) ] does not increase.
Point estimate: the posterior variance of x is not carried into the update of ups (edges come out slightly sharp). J is not convex:
the result depends on the start (x = y - median).
order = 1 (comparison, not the agreed form): instead of D, the three forward differences G_d x (scaled by the square root of the physical
weight) share the edge weight of the voxel, (G x)_v ~ N(0, I / ups_v); e_v = |G x|_v^2 / (2 b_ups).
Synthetic check of 25 Dec (piecewise constant plus a ramp, noise 10, steps of 20-50): order 2 blurs every step over about six voxels
at any kappa (the model prefers it: J is lower than at the true image; a curvature penalty leaves gradual transitions cheap); order 1
keeps the steps at their place (flat false edges 0.01-0.02 %), flattens the ramp into pieces and shrinks the contrast."""
import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import cg, LinearOperator

A_SHAPE = 2.0


def build_D(shape, sp):
    """D = I - B (CSR) on a grid of the given shape and spacing; and sum_u B_vu^2 per voxel"""
    shape = tuple(int(s) for s in shape); N = int(np.prod(shape)); sp = np.asarray(sp, float); wd = (sp.min() / sp) ** 2
    idx = np.arange(N).reshape(shape); rows, cols, vals = [], [], []
    for a in range(3):
        if shape[a] < 2: continue
        lo = [slice(None)] * 3; hi = [slice(None)] * 3; lo[a] = slice(0, -1); hi[a] = slice(1, None)
        i = idx[tuple(lo)].ravel(); j = idx[tuple(hi)].ravel(); w = np.full(len(i), wd[a])
        rows += [i, j]; cols += [j, i]; vals += [w, w]
    W = sps.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsr()
    B = sps.diags(1.0 / np.asarray(W.sum(1)).ravel()) @ W
    return (sps.identity(N, format='csr') - B).tocsr(), np.asarray(B.multiply(B).sum(1)).ravel()


def build_G(shape, sp):
    """first-order variant: forward differences along the three axes, scaled by sqrt of the physical weight (min spacing / spacing)^2;
    the last voxel along an axis has a zero row"""
    shape = tuple(int(s) for s in shape); N = int(np.prod(shape)); sp = np.asarray(sp, float); wd = (sp.min() / sp) ** 2
    idx = np.arange(N).reshape(shape); out = []
    for a in range(3):
        lo = [slice(None)] * 3; hi = [slice(None)] * 3; lo[a] = slice(0, -1); hi[a] = slice(1, None)
        i = idx[tuple(lo)].ravel(); j = idx[tuple(hi)].ravel(); w = np.full(len(i), np.sqrt(wd[a]))
        out.append(sps.coo_matrix((np.concatenate([w, -w]), (np.concatenate([i, i]), np.concatenate([j, i]))), shape=(N, N)).tocsr())
    return out


def noise_sd(y, D, b2):
    """label-free noise level: robust SD of D y, divided by the factor D applies to white noise"""
    r = D @ y; return float(1.4826 * np.median(np.abs(r - np.median(r))) / np.sqrt(np.median(1.0 + b2)))


def decompose(Y, sp, kappa=0.1, iters=30, tol=1e-3, cg_iters=60, sigma_n=None, log=None, order=2):
    """Y: 3-D array (window). Returns dict: x, ups, rho (arrays of Y's shape), m, sigma_n, b_ups, b_rho, e (normalised edge map
    (D x)^2 / (2 b_ups)), J (trace), iters."""
    Y = np.asarray(Y, np.float64); shape = Y.shape; y = Y.ravel(); D, b2 = build_D(shape, sp); a = A_SHAPE
    # order 2 (agreed form, BayeSeg 2022): one operator D = I - B.  order 1 (comparison): the three forward differences share ups_v,
    # (G x)_v ~ N(0, I / ups_v), so the Gamma update has shape a + 3/2
    ops = [D] if order == 2 else build_G(shape, sp); opsT = [o.T.tocsr() for o in ops]; ah = a + 0.5 * len(ops)
    def q_of(x): return sum((o @ x) ** 2 for o in ops)
    sn = noise_sd(y, D, b2) if sigma_n is None else float(sigma_n); sn = max(sn, 1e-12)
    b_rho = a * sn ** 2; b_ups = a * (kappa * sn) ** 2; m = float(np.median(y)); x = y - m; Js = []
    def J(x, m):
        return float((a + 0.5) * np.log(b_rho + 0.5 * (y - m - x) ** 2).sum() + ah * np.log(b_ups + 0.5 * q_of(x)).sum())
    Js.append(J(x, m)); it = 0
    for it in range(1, iters + 1):
        ups = ah / (b_ups + 0.5 * q_of(x)); rho = (a + 0.5) / (b_rho + 0.5 * (y - m - x) ** 2)
        A = LinearOperator((len(y), len(y)), matvec=lambda v: rho * v + sum(oT @ (ups * (o @ v)) for o, oT in zip(ops, opsT)), dtype=np.float64)
        dg = rho + sum(np.asarray(oT.multiply(oT).dot(ups)).ravel() for oT in opsT)   # diagonal of A (Jacobi preconditioner)
        M = LinearOperator((len(y), len(y)), matvec=lambda v: v / dg, dtype=np.float64)
        xn, _ = cg(A, rho * (y - m), x0=x, maxiter=cg_iters, M=M, rtol=1e-6)
        mn = float((rho * (y - xn)).sum() / rho.sum()); c = float((rho * xn).sum() / rho.sum()); xn = xn - c; mn = m if not np.isfinite(mn) else mn
        # (x + c, m) and (x, m) differ in J only through the residual: put the level into m, then re-estimate m
        mn = float((rho * (y - xn)).sum() / rho.sum())
        ch = float(np.linalg.norm(xn - x) / max(np.linalg.norm(xn), 1e-12)); x, m = xn, mn; Js.append(J(x, m))
        if log is not None: log(f'  iter {it}: J {Js[-1]:.1f}, change {ch:.2e}')
        if ch < tol: break
    q = q_of(x); ups = ah / (b_ups + 0.5 * q); rho = (a + 0.5) / (b_rho + 0.5 * (y - m - x) ** 2)
    return dict(x=x.reshape(shape), ups=ups.reshape(shape), rho=rho.reshape(shape), e=(q / (2 * b_ups)).reshape(shape), m=m, sigma_n=sn,
                b_ups=b_ups, b_rho=b_rho, kappa=kappa, J=Js, iters=it, order=order)
