"""Degraded outlines for the experiment that fixes the weight w_y of the appearance evidence (graph v17; plan of 21 Dec 2026).
An accepted lesion of stage 1 is given a deliberately wrong outline; everything stage 2 derives from the outline is then recomputed exactly
as at inference (host set, spatial prior with the FIXED coefficients, region, anchor pools, tumour distribution).
The stage-1 acceptance and the member scores are kept (stage 1 is not rerun). Kinds (amounts in mm, or volume share for 'trunc'):
  shift   the whole outline moved by `amount` mm along a random in-plane direction
  grow    dilated by `amount` mm            shrink  eroded by `amount` mm (not applicable if fewer than MIN_VOX voxels remain)
  trunc   the share `amount` of the volume cut off by a plane with a random in-plane normal
Random directions are fixed by (scan, group, kind, amount). Not simulated: an outline drawn along a wrong image edge."""
import zlib
import numpy as np
from scipy import ndimage
from . import run as RN, features as F, host_g as HG, interface_g as IG, nuprior as NP

VERSIONS = [('orig', 0.0), ('shift', 3.0), ('shift', 6.0), ('grow', 3.0), ('grow', 6.0), ('shrink', 2.0), ('shrink', 4.0), ('trunc', 0.2), ('trunc', 0.4)]
MIN_VOX = 10


def _dir(key, ax):
    """unit vector in the acquisition plane (through-plane axis ax), fixed by key"""
    th = np.random.default_rng(zlib.crc32(key.encode())).uniform(0, 2 * np.pi); ip = [a for a in range(3) if a != ax]
    v = np.zeros(3); v[ip[0]] = np.cos(th); v[ip[1]] = np.sin(th); return v


def transform(M, Q, sp, ax, kind, amount, key):
    """M (bool), Q (float32) on a box with enough margin; returns M', Q' on the same box, or None if not applicable"""
    sp = np.asarray(sp, float)
    if kind == 'orig': return M, Q
    if kind == 'shift':
        off = np.round(amount * _dir(key, ax) / sp).astype(int)
        if not off.any(): off[int(np.argmax(np.abs(_dir(key, ax))))] = 1
        M2 = np.zeros_like(M); Q2 = np.zeros_like(Q); src = []; dst = []
        for o, n in zip(off, M.shape):
            src.append(slice(max(0, -o), min(n, n - o))); dst.append(slice(max(0, o), min(n, n + o)))
        M2[tuple(dst)] = M[tuple(src)]; Q2[tuple(dst)] = Q[tuple(src)]; return M2, Q2
    if kind == 'grow':
        d, idx = ndimage.distance_transform_edt(~M, sampling=sp, return_indices=True); M2 = d <= amount
        return M2, np.where(M2, Q[tuple(idx)], 0).astype(Q.dtype)
    if kind == 'shrink':
        M2 = ndimage.distance_transform_edt(M, sampling=sp) > amount
        return (M2, np.where(M2, Q, 0).astype(Q.dtype)) if M2.sum() >= MIN_VOX else None
    if kind == 'trunc':
        c = np.argwhere(M); pr = (c * sp) @ _dir(key, ax); keep = pr <= np.quantile(pr, 1.0 - amount)
        if keep.sum() < MIN_VOX: return None
        M2 = np.zeros_like(M); M2[tuple(c[keep].T)] = True
        return M2, np.where(M2, Q, 0).astype(Q.dtype)
    raise ValueError(kind)


def relesion(L, kind, amount, key, organs_raw, orgs, sp, ax, shape, beta):
    """the lesion dict of stage 2 for the degraded outline (see module docstring); orgs (the scan's organ dict of stage 2) gets the
    composite host territories the new host set needs. Returns the new lesion, or None if the version is not applicable."""
    if kind == 'orig': return L
    pad = (amount if kind in ('shift', 'grow') else 0.0) + 2.0 * float(np.max(sp))
    W = F.pad_box(L['xi'].sl, sp, pad, shape); M = RN.win(L['xi'], W); Q = RN.win(L['q'], W, np.float32)
    r = transform(M, Q, sp, ax, kind, amount, key)
    if r is None or not r[0].any(): return None
    M2, Q2 = r; b = F.bbox(M2); sl = tuple(slice(w.start + s.start, w.start + s.stop) for w, s in zip(W, b))
    xi = RN.Patch(sl, M2[b].copy()); q = RN.Patch(sl, Q2[b].copy())
    h = HG.host_set(xi, organs_raw, sp, shape, beta); mapk = h['map']; prior = {}
    for k, w in h['PS'].items():                                      # as interface_g.group_lesion (option 4 of 5 Dec)
        kk = max(h['comp'][k], key=lambda x: HG.score(h['phi'][x], beta)) if k in h['comp'] else k
        prior[kk] = prior.get(kk, 0.0) + w
    for ck, (a, b_) in h['comp'].items():
        if ck in h['S'] and ck not in orgs:
            orgs[ck] = dict(theta=IG._union_patch([organs_raw[a]['theta'], organs_raw[b_]['theta']], shape), kb=False, bg=False, name=ck,
                            mu=min(organs_raw[a]['mu'], organs_raw[b_]['mu']), cls=None)
    out = dict(L, anchors=[xi], q=q, xi=xi, PhL=prior, S=list(h['S']), S_names=list(h['S']), S_P=dict(h['PS']), h_map=mapk or 'unknown', host_P=h['P'],
               tum_cls=NP.tissue_of(mapk.split('+')[0]) if mapk else None)
    out.pop('_pi_w', None); return out


def assd(A, B, coords, sp):
    """average symmetric surface distance (mm) between two masks given on the same voxels (coords); None if one is empty"""
    A = np.asarray(A, bool); B = np.asarray(B, bool)
    if not A.any() or not B.any(): return None
    cs = np.asarray(coords); lo = cs.min(0) - 1; shp = tuple(cs.max(0) - lo + 2); ic = tuple((cs - lo).T)
    def surf(m):
        X = np.zeros(shp, bool); X[ic] = m; return X & ~ndimage.binary_erosion(X)
    SA, SB = surf(A), surf(B); dA = ndimage.distance_transform_edt(~SA, sampling=sp); dB = ndimage.distance_transform_edt(~SB, sampling=sp)
    return float((dB[SA].sum() + dA[SB].sum()) / (SA.sum() + SB.sum()))
