"""Inputs of the Bayesian field model (gibbs.py / vbfield.py) for the solve windows of one scan, built exactly as run.solve_cluster
builds them (stride rule, lesion regions with r, padding, window_prior, territories, within-scan Normal-Wishart priors, cell tail
weights), without region growth (it depends on a posterior). Optionally the expert tumour labels on the window (D1: every expert
tumour voxel of the window is tumour). Used by scripts/stage2/s2b_*.py."""
import os
import numpy as np
from . import run as RN, interface as IF, interface_g as IG, host_g as HG, prior as PR, features as F, nuprior as NP, vb, paths, expert as EX

TESTBED = ('Kidney_Tumor_00', 'Liver_Tumor_00', 'Pancreas_Tumor_00', 'Lung_Tumor_01', 'Cervix_Tumor_00')
LED = lambda: os.path.join(paths.ledger_dir(), 'decision_s1')
RUNS = dict(ID='clf_decide_lesion_noproto_nohost_noloc_cvscan__design4_wa', OOD='clf_decide_lesion_noproto_nohost_noloc__design4_wa')


def nu_centres(mixes, nu_default, J):
    """cell-prior centre of every class: exp(E_prior[log nu]) clipped to [2, 100] (vb.Model's start value)"""
    if mixes is None:
        return np.full(J, float(nu_default))
    out = []
    for mx in mixes:
        out.append(float(np.clip(np.exp(-sum(w * m for w, m, _ in mx) / sum(w for w, _, _ in mx)), *vb.NU_RANGE)))
    return np.array(out)


def expert_on(E, Ws, fac, SB):
    Wf = tuple(slice(s.start * q, (s.stop - 1) * q + 1, q) for s, q in zip(Ws, fac))
    A = SB.on_box(E, tuple(slice(s.start, s.stop) for s in Wf))
    return A[tuple(slice(None, None, s.step) for s in Wf)]


def load_stage1(kb, ds, case, setting, route, cands, groups):
    site = EX.SITE_OF[ds]
    curve = IG.load_curve(route, site); beta = HG.load_beta(held_out=ds) if ds in TESTBED else HG.load_beta()
    S1 = IG.Stage1G(kb, cands, groups, curve, beta, setting, 'det')
    if S1.c.empty: return None
    s1 = S1.series(ds, case, load_image=True)
    return s1 if s1['lesions'] else None


def windows(s1, fit, E=None, SB=None, truth=None):
    """list of dicts, one per cluster: Y, pi, q, coords, types, allowed, tp, bps, edges, nu, K, alpha0, t (or None), meta"""
    r = float(fit['r_mm']); SP = PR.SpatialPrior(fit['eta']); PRI = (float(fit['nw_beta0']), float(fit['nw_nu0']))
    K = int(fit['K_max']); alpha0 = float(fit['alpha0']); mod = s1['mod']
    CP = NP.ClassPriors(fit['nu_prior'], mod) if fit.get('nu_prior') else None
    cl, _ = IF.clusters(s1['lesions'], s1['organs'], s1['body'], r, s1['shape'], s1['sp'])
    out = []
    for j, idx in enumerate(cl):
        Ls = [s1['lesions'][i] for i in idx]
        g_ = IF.stride_cluster(s1, Ls); sp = np.asarray(g_['sp'], float); fac = tuple(int(x) for x in g_['fac'])
        regs = [RN.lesion_region(L, g_['organs'], g_['body'], r, g_['shape'], sp) for L in g_['lesions']]
        W = RN.box_union([x.sl for x in regs], g_['shape']); Wp = F.pad_box(W, sp, max(30.0, r), g_['shape'])
        ROI = np.zeros(tuple(s.stop - s.start for s in Wp), bool)
        for x in regs: ROI |= RN.win(x, Wp)
        Xn = g_['img'](Wp); Y4 = F.image_features(Xn, sp, g_['thick'], g_['ax'])
        wp = RN.window_prior(g_['lesions'], g_['organs'], SP, sp, g_['ax'], Wp, ROI)
        theta_w, seg = wp['theta_w'], wp['seg']
        organs_in = [k for k in seg if (theta_w[k] & ROI).sum() >= 20]
        types, allowed = RN._types(organs_in, ROI, theta_w)
        Y = Y4[:, ROI].T.astype(np.float64); q = wp['q_c'][ROI]
        tp, bps = RN._priors(Y, q, allowed, types, PRI)
        J = K + allowed.shape[1]
        nu = nu_centres(RN.cluster_nu_prior(CP, g_['lesions'], organs_in, K), fit['nu'], J)
        t = None
        if E is not None:
            lab = expert_on(E, Wp, fac, SB); t = (lab[ROI] > 0)
        # 20 Dec: per-lesion prior and outline (order of meta['groups']), so that training can be conditional on the true groups
        piL = [np.asarray(L['_pi_w'], np.float64)[ROI] for L in g_['lesions']]; qL = [np.asarray(RN.win(L['q'], Wp, np.float32))[ROI] for L in g_['lesions']]
        out.append(dict(Y=Y, pi=wp['pi_c'][ROI], q=q, piL=piL, qL=qL, coords=np.argwhere(ROI), types=types, allowed=allowed, tp=tp, bps=bps,
                        edges=vb.build_edges(ROI, sp), nu=nu, K=K, alpha0=alpha0, t=t, ROI=ROI, Wp=Wp,
                        meta=dict(cluster=j, n=int(ROI.sum()), sp=sp.tolist(), stride=list(fac), mod=mod, organs=organs_in,
                                  groups=[str(L['group']) for L in Ls],
                                  truth=[(truth or {}).get(str(L['group']), '?') for L in Ls])))
    return out


def init_labels(w, mask):
    """initial labels from a tumour mask (one of the stage-1 outlines, or pi >= 1/2): tumour components by intensity terciles of the
    first feature inside the mask, background by the nearest generic / organ class mean of the priors"""
    K = w['K']; Y = w['Y']; T = np.asarray(mask, bool)
    Z = np.zeros(len(Y), np.int64)
    if T.any():
        qs = np.quantile(Y[T, 0], [1 / 3, 2 / 3]) if T.sum() > 3 else [0, 0]
        Z[T] = np.minimum(np.digitize(Y[T, 0], qs), K - 1)
    means = np.array([p.m for p in w['bps']])
    d = ((Y[~T, None, :] - means[None, :, :]) ** 2).sum(2)
    d[~w['allowed'][w['types'][~T]]] = np.inf
    Z[~T] = K + np.argmin(d, 1)
    return Z
