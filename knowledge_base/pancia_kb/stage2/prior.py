"""Spatial tumour prior (main.tex Eq. spatial_prior): pi^L_v = sum_{h in S_L} P(h|L) sigma(eta . psi_v(h)).

psi_v(h) is a fixed basis of four inputs:
  q      stage-1 extent marginal q^L_v (1 on the anchors, 0 outside the union of candidate extents)
  sd     signed distance (mm) to the chosen extent xi_L (negative inside)
  terr   territory of v relative to host h: in h / in another organ / in no segmented organ; kb = h is a knowledge-base region
  depth  depth (mm) of v below the surface of the organ it lies in
Knots (design values, disclosed): q hinges at 0.25, 0.5, 0.75 (25 Oct: q and q^2 alone under-predicted the mid-range in-sample);
sd hinges at -10, -5, 0, 5, 10, 20, 40 mm (sd clipped to [-30, 60]); depth hinges at 5, 15 mm (depth clipped to [0, 30]). eta is fitted on expert data only (fit.py); with eta = None the prior is undefined (no fallback)."""
import numpy as np

Q_KNOTS = (0.25, 0.5, 0.75)
SD_KNOTS = (-10.0, -5.0, 0.0, 5.0, 10.0, 20.0, 40.0)
DEP_KNOTS = (5.0, 15.0)
NAMES = (['1', 'q', 'q2'] + [f'q>{k:g}' for k in Q_KNOTS] + ['sd'] + [f'sd>{k:g}' for k in SD_KNOTS] + ['in_h', 'in_o', 'in_h_kb']
         + ['dep_h'] + [f'dep_h>{k:g}' for k in DEP_KNOTS] + ['dep_o'] + [f'dep_o>{k:g}' for k in DEP_KNOTS]
         + ['in_h*sdpos', 'in_o*sdpos', 'in_h_kb*sdpos'])
P = len(NAMES)
# through-plane distance (29 Oct): dtp = |offset along the acquisition (thick-slice) axis| from a voxel outside xi to its nearest
# xi voxel (mm; 0 inside xi; clipped to [0, 60]) with hinges at 5, 10, 20 mm. With sd (the full distance) the prior can differ
# between a voxel beside the extent in plane and one on the next slices. Used when eta has P_TP entries (fits on real-agent
# outlines); a fit with P entries uses the original basis.
TP_KNOTS = (5.0, 10.0, 20.0)
NAMES_TP = NAMES + ['dtp'] + [f'dtp>{k:g}' for k in TP_KNOTS]
P_TP = len(NAMES_TP)
# anchor support (29 Oct; user: keep, generalised): u = 1 - k / n, the share of the tumour agents that do NOT agree on the lesion's
# best-supported anchor (k agents agree, n tumour agents in the system; two agents: agreement u = 0, one agent u = 0.5). It counts
# agreeing agents and never names one; with more agents it stays defined. With its interaction with q, the fit learns how far a
# claim with less agreement is trusted. Used when eta has
# P_TPS entries (requires dtp as well).
NAMES_TPS = NAMES_TP + ['unagreed', 'unagreed*q']
P_TPS = len(NAMES_TPS)
# in an outline beyond xi (1 Nov, user): 1[q > 0] x 1[sd > 0], a voxel inside at least one candidate outline of the lesion but outside
# its chosen extent xi. It asks only whether ANY outline contains the voxel (never which agent's, nor how many). Without it the band
# U \ xi was priced as an ordinary low-q voxel (held-out, true lesions: prior 0.19 vs tumour 0.41 at 8 of 9 sites) while xi was
# over-predicted. Used when eta has P_TPO entries (requires dtp and unagreed as well).
NAMES_TPO = NAMES_TPS + ['outline_beyond_xi']
P_TPO = len(NAMES_TPO)
Q_EPS = 1e-6
# interface g (S6, user 5-6 Dec): stage-1 groups accepted by S0+ give xi = the group outline and q = normalised calibrated member
# scores; no knowledge-base regions, no agent agreement, and q > 0 only inside xi. The basis drops in_h_kb, in_h_kb*sdpos, unagreed,
# unagreed*q and outline_beyond_xi and keeps the through-plane distance. Used when eta has P_G entries.
NAMES_G = ([n for n in NAMES if n not in ('in_h_kb', 'in_h_kb*sdpos')] + ['dtp'] + [f'dtp>{k:g}' for k in TP_KNOTS])
P_G = len(NAMES_G)
# relative thickness (20 Dec, user): thin = 1 - local thickness / the largest local thickness of the voxel's connected component of
# the lesion's outline xi (thick.py); 0 in the thickest part and outside xi, towards 1 in parts that are thin relative to the lesion's
# core. Geometry of the outline only: no intensity, no agent identity. Used when eta has P_G2 entries (interface g otherwise).
NAMES_G2 = NAMES_G + ['thin']
P_G2 = len(NAMES_G2)


def basis(q, sd, in_h, in_o, kb_h, dep_h, dep_o, dtp=None, unagreed=None, beyond=False, g=False, thin=None):
    """all inputs are 1-D arrays of equal length (kb_h a scalar or array). Returns (n, P) float32 design matrix; (n, P_TP) when the
    through-plane distance dtp is given; (n, P_G) with g=True (interface g: needs dtp; kb_h, unagreed and beyond are ignored)."""
    if g:
        return basis_g(q, sd, in_h, in_o, dep_h, dep_o, dtp, thin=thin)
    q = np.asarray(q, np.float32); n = q.size
    sd = np.clip(np.asarray(sd, np.float32), -30.0, 60.0)
    in_h = np.asarray(in_h, np.float32); in_o = np.asarray(in_o, np.float32) * (1.0 - in_h)
    kb = np.broadcast_to(np.asarray(kb_h, np.float32), (n,))
    dh = np.clip(np.asarray(dep_h, np.float32), 0.0, 30.0) * in_h
    do = np.clip(np.asarray(dep_o, np.float32), 0.0, 30.0) * in_o
    sd_raw = np.asarray(sd, np.float32)
    sdp = np.clip(sd, 0.0, 60.0)
    cols = [np.ones(n, np.float32), q, q * q] + [np.maximum(q - k, 0.0) for k in Q_KNOTS] + [sd] + [np.maximum(sd - k, 0.0) for k in SD_KNOTS]
    cols += [in_h, in_o, in_h * kb, dh] + [np.maximum(dh - k, 0.0) * in_h for k in DEP_KNOTS]
    cols += [do] + [np.maximum(do - k, 0.0) * in_o for k in DEP_KNOTS]
    cols += [in_h * sdp * (1.0 - kb), in_o * sdp, in_h * kb * sdp]
    if dtp is not None:
        dt = np.clip(np.asarray(dtp, np.float32), 0.0, 60.0)
        cols += [dt] + [np.maximum(dt - k, 0.0) for k in TP_KNOTS]
        if unagreed is not None:
            sg = np.broadcast_to(np.asarray(unagreed, np.float32), (n,))
            cols += [sg, sg * q]
            if beyond:
                cols += [((q > Q_EPS) & (sd_raw > 0)).astype(np.float32)]
    X = np.stack(cols, 1).astype(np.float32)
    assert X.shape[1] == (P if dtp is None else (P_TP if unagreed is None else (P_TPO if beyond else P_TPS)))
    return X


def basis_g(q, sd, in_h, in_o, dep_h, dep_o, dtp, thin=None):
    """interface-g design matrix (n, P_G), column order NAMES_G; identical to basis(...) with kb_h = 0 minus the dropped columns.
    With thin (relative thickness input, thick.thin_map) the matrix is (n, P_G2), column order NAMES_G2"""
    assert dtp is not None, 'the interface-g basis needs the through-plane distance'
    q = np.asarray(q, np.float32); n = q.size
    sd = np.clip(np.asarray(sd, np.float32), -30.0, 60.0)
    in_h = np.asarray(in_h, np.float32); in_o = np.asarray(in_o, np.float32) * (1.0 - in_h)
    dh = np.clip(np.asarray(dep_h, np.float32), 0.0, 30.0) * in_h
    do = np.clip(np.asarray(dep_o, np.float32), 0.0, 30.0) * in_o
    sdp = np.clip(sd, 0.0, 60.0); dt = np.clip(np.asarray(dtp, np.float32), 0.0, 60.0)
    cols = [np.ones(n, np.float32), q, q * q] + [np.maximum(q - k, 0.0) for k in Q_KNOTS] + [sd] + [np.maximum(sd - k, 0.0) for k in SD_KNOTS]
    cols += [in_h, in_o, dh] + [np.maximum(dh - k, 0.0) * in_h for k in DEP_KNOTS]
    cols += [do] + [np.maximum(do - k, 0.0) * in_o for k in DEP_KNOTS]
    cols += [in_h * sdp, in_o * sdp]
    cols += [dt] + [np.maximum(dt - k, 0.0) for k in TP_KNOTS]
    if thin is not None:
        cols += [np.clip(np.asarray(thin, np.float32), 0.0, 1.0)]
    X = np.stack(cols, 1).astype(np.float32)
    assert X.shape[1] == (P_G if thin is None else P_G2)
    return X


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SpatialPrior:
    def __init__(self, eta):
        self.eta = np.asarray(eta, np.float64)
        assert self.eta.size in (P, P_TP, P_TPS, P_TPO, P_G, P_G2), (self.eta.size, P, P_TP, P_TPS, P_TPO, P_G, P_G2)
        self.g2 = self.eta.size == P_G2                     # interface g + relative thickness (20 Dec): NAMES_G2
        self.g = self.eta.size in (P_G, P_G2)               # interface g (S6, 6 Dec): NAMES_G
        self.tp = self.eta.size in (P_TP, P_TPS, P_TPO, P_G, P_G2)     # the basis includes the through-plane distance
        self.sup = self.eta.size in (P_TPS, P_TPO)          # ... and the lesion's anchor support
        self.ob = self.eta.size == P_TPO                    # ... and 'in an outline beyond xi' (1 Nov)

    def prob(self, Xb):
        return sigmoid(Xb.astype(np.float64) @ self.eta)


def host_inputs(theta, kb, organs, depth, h, shape):
    """per-voxel territory inputs for host h on a window.
    theta: dict key -> bool array (territory; for an unsegmented host its knowledge-base region); kb: dict key -> bool;
    organs: list of keys of SEGMENTED organs (territories that count as 'another organ'); depth: dict key -> float array
    (inner depth in mm, segmented organs only). Returns in_h, in_o, kb_h, dep_h, dep_o (arrays of the window shape)."""
    th = theta.get(h)
    in_h = th if th is not None else np.zeros(shape, bool)
    in_o = np.zeros(shape, bool); dep_o = np.zeros(shape, np.float32)
    for o in organs:
        if o == h or theta.get(o) is None:
            continue
        in_o |= theta[o]
        dep_o = np.maximum(dep_o, depth[o])
    dep_h = depth[h] if (h in depth and not kb.get(h, False)) else np.zeros(shape, np.float32)
    return in_h, in_o & ~in_h, float(bool(kb.get(h, False))), dep_h, dep_o


def lesion_prior(SP, q, sd, PhL, theta, kb, organs, depth, M=None, dtp=None, unagreed=0.0, thin=None):
    """pi^L on a window (mixture over the credible hosts). PhL: dict host -> probability, renormalised over the credible set by the
    caller. M: optional bool mask where pi is needed (elsewhere 0). Hosts with no territory in the window still contribute (in_h = 0)."""
    shape = q.shape; M = np.ones(shape, bool) if M is None else M
    out = np.zeros(int(M.sum()), np.float64)
    if not PhL:   # host unknown: the prior has no host term; treated as a host with no territory in the window
        PhL = {None: 1.0}
    for h, w in PhL.items():
        in_h, in_o, kb_h, dep_h, dep_o = host_inputs(theta, kb, organs, depth, h, shape)
        Xb = basis(q[M], sd[M], in_h[M], in_o[M], kb_h, dep_h[M], dep_o[M], dtp=dtp[M] if SP.tp else None,
                   unagreed=float(unagreed) if SP.sup else None, beyond=SP.ob, g=getattr(SP, 'g', False),
                   thin=thin[M] if getattr(SP, 'g2', False) else None)
        out += w * SP.prob(Xb)
    pi = np.zeros(shape, np.float32); pi[M] = out
    return pi
