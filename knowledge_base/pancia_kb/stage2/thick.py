"""Relative thickness of an outline (20 Dec 2026): a geometry input of the spatial prior, computed from the outline only.

local thickness LT(v)   diameter (mm) of the largest ball that lies inside the outline and covers voxel v (the ball need not be centred
                        at v). Per 26-connected component of the outline, with D = distance (mm) from a voxel to the nearest voxel
                        outside and Dmax its largest value in the component: LT(v) = max(2 D(v), 2 r_j for the largest r_j such that v
                        is within r_j of a voxel with D >= r_j), radii r_j = Dmax / 1.2^j down to the smallest voxel spacing. The
                        largest ball of the component is in the grid, so its voxels have LT = 2 Dmax exactly.
thin(v)                 1 - LT(v) / (largest LT of v's 26-connected component of the outline); 0 in the thickest part of every
                        component, towards 1 in parts that are thin relative to it (tendrils, shells, bridges); 0 outside the outline.
No intensity and no agent identity enter."""
import numpy as np
from scipy import ndimage

RATIO = 1.2
STRUCT26 = np.ones((3, 3, 3), bool)


def _component(m, sp):
    """LT (float32) on the array of ONE connected component m (bool, with background all around)"""
    D = ndimage.distance_transform_edt(m, sampling=sp).astype(np.float32)
    LT = 2.0 * D; dmax = float(D.max()); rmin = float(np.min(sp)); radii = []; r = dmax
    while r >= rmin and len(radii) < 40:
        radii.append(r); r /= RATIO
    for r in radii[::-1]:
        core = D >= r * (1.0 - 1e-6)
        cov = (ndimage.distance_transform_edt(~core, sampling=sp) < r) & m
        np.maximum(LT, np.float32(2.0 * r), out=LT, where=cov)
    return LT, 2.0 * dmax


def _both(M, sp):
    M = np.asarray(M, bool); LT = np.zeros(M.shape, np.float32); TH = np.zeros(M.shape, np.float32)
    if not M.any(): return LT, TH
    sp = np.asarray(sp, float); lab, n = ndimage.label(M, structure=STRUCT26)
    for i, bb in enumerate(ndimage.find_objects(lab)):
        m = np.pad(lab[bb] == i + 1, 1)                             # background all around the component
        lt, cmax = _component(m, sp); c = (slice(1, -1),) * 3; mi = m[c]
        LT[bb][mi] = lt[c][mi]; TH[bb][mi] = np.clip(1.0 - lt[c][mi] / max(cmax, 1e-6), 0.0, 1.0)
    return LT, TH


def local_thickness(M, sp):
    """LT (mm, float32) on the array of bool mask M (0 outside M); sp = voxel spacing (mm)"""
    return _both(M, sp)[0]


def thin_map(M, sp):
    """thin (float32, in [0, 1)) on the array of bool mask M; 0 outside M"""
    return _both(M, sp)[1]
