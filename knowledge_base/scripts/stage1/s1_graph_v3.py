"""Graph pruning v3 (27 Nov 2026). Rule and gate: claude/graph_pruning_v3_gate_2026-11-27.md (user-approved before any v3 run);
plan and checklist: claude/graph_pruning_v3_plan_2026-11-27.md; workflow: claude/stage1_workflow.md.

Workflow steps consumed: 1a (raw BiomedParse / VoxTell tumour masks -> candidates), 2g g2 (anatomy files
PanCIA_outputs/anatomy/r2seg/<coll>/<stem>.{npz,json}; no raw TS / VT organ file), the image (HU, CT, for the wall clause), and 0
(expert labels, cohort tumour-free file; EVALUATION ONLY: truth and the scope = primary TS organ + 10 mm as in the evidence screen).
Replaces steps 4-6 for pruning only. No sex metadata, no cancer type in any rule quantity, no TS / VT preference, no agreement.

Graph per scan and mode (BP, VT, BP+VT; candidates = 26-connected components >= 0.05 ml of the mode's raw mask, built identically):
  organs  = step-2g organs with mu > 0, no 'small' / 'spatial' / 'not_between' flag (set-aside masks are absent from g2), merged into
            WHOLE organs (an entity's KB has_part ancestors; side kept): core = union of member cores, territory = union of members'
            territories. Sub-structures never explain on their own (user decision 1).
  regions = whole-organ cores; contested regions (U_a & U_b of the step-2g pairs) by the KB relation of the two entities:
            supply_drain / vessel_vessel / same_entity (-> counted as that organ's core) / adjacent / vessel_organ / organ_organ /
            other_edge; excluded organ cores; outside every organ territory.
Member labels (in order): U-size (not RECIST-measurable, see below; was < 1 ml before 29 Nov); U-region (dominant region outside / excluded / organ_organ / other_edge); V, W or R
explanation; else unexplained.
  V vessel: >= 50% of the candidate in vessel whole cores (KB vessel_artery / vessel_vein) or supply_drain / vessel_vessel contested
    regions; clause: candidate thickness (2 x max EDT, mm) <= q90 of the same vessel's thickness (2 x EDT inside its core) outside the
    candidate box +- 10 mm (>= 50 reference voxels).
  W wall (CT only): >= 50% in one hollow-organ whole core (KB hollow_organ); clause: candidate soft-tissue (-20..150 HU) thickness <= q90
    of the same organ's soft-tissue wall thickness outside the candidate box +- 10 mm (>= 50 reference voxels). As v2 E2.
  R rim: >= 50% of the candidate within max(2 mm, voxel diagonal) of a usable whole-organ territory boundary, or >= 50% in adjacent /
    vessel_organ contested regions; clause: thickness <= 2 x largest spacing AND protrusion beyond the host whole organ's territory
    <= largest spacing (host = the whole organ holding most of the candidate's territory overlap). As v2 E3.
    Design fix 1 (27 Nov, design set only, before the gate): R is not applied when the host is a hollow organ (walls only via W).
    Design fix 1 (27 Nov, design set only, before the gate): R is not applied when the host is a hollow organ; a hollow-organ wall is
    explained only by W, which carries the organ-relative wall-thickness protection (a colon tumour 7.7 ml, 15 mm thick, was pruned
    by R on FLARE23_0142 at 7.5 mm slices, where 'thickness <= 2 x largest spacing' allows 15 mm).
Step-2g g3 node (28 Nov, user-approved plan claude/elongation_and_pelvic_fix_plan_2026-11-28.md, B2): an unresolved sex-class dispute
is kept by 2g as one neutral node 'pelvic_reproductive_unresolved' (npz u0_core). Here it is a usable whole organ for LOCATION only
(host_cat 'unresolved'): it can host candidates (core region, member 'unexplained' unless V applies), it never gives an R explanation
(its boundary is not one organ's boundary; nor W). Node yields (G-j fix, user 28 Nov, option 1): the node is an uncertainty region whose
members passed only single-mask checks, so wherever it overlaps the territory of a usable whole organ (which passed the full joint
checks) those voxels belong to that organ alone: node core = node territory = node minus every other usable territory; other organs'
cores and territories are untouched and no contested region is created with the node. Scans without the node are unchanged.
RECIST alignment (29 Nov, user; claude/o1_bordering_plan_2026-11-29.md): a candidate is measurable (RECIST 1.1) when its longest
diameter in the acquisition plane is >= max(10 mm, 2 x slice thickness); otherwise it is a non-measurable small lesion (member
'U-size'). Acquisition plane = slices along the largest-spacing axis (isotropic grids: the axis closest to patient S-I). Longest
diameter = maximum over slices of the Feret diameter of the slice's voxels (voxel corners, so a single voxel has its pixel diagonal).
O1 features (29 Nov): for outside-dominant measurable candidates, per usable whole organ (not the g3 node) near it: enclosure = share
of the candidate inside that organ's territory after slice-wise hole filling (scipy binary_fill_holes on each slice of the slice
axis), contact = share of the candidate's surface voxels within max(2 mm, voxel diagonal) of that territory. Columns bord_encl /
bord_encl_org (best enclosure) and bord_cont / bord_cont_org (best contact). Graph facts only; their use is decided in 6g.
Fragment groups: candidates within tau = max(5 mm, largest spacing) sharing the dominant whole organ (or both outside organs).
Group decision: pruned if every member is V/W/R; uncertain if any member is U-* or members are partly explained; kept otherwise.

Output: PanCIA_outputs/ledger/graph_v3/<tag>.csv (one row per candidate x mode; resumable). --jobs is REQUIRED: design-set files
(jobs.csv, jobs_v2.csv) for debugging; jobs_v3.csv only after the gate is approved.
Usage: python s1_graph_v3.py --jobs jobs.csv --tag design_debug [--only ds/case,...] [--budget 1e9]"""
import os, sys, json, re, time, argparse, csv
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import paths, expert as EX     # noqa: E402
from pancia_kb import KnowledgeBase                    # noqa: E402
import s1_evidence_screen as SC                        # noqa: E402  (PRIMARY, MIN_ML: evaluation scope and candidate floor only)

R = paths.root('R2Seg'); S = paths.root('R2Seg_Seg')
ANAT = os.path.join(paths.root('outputs'), 'anatomy', 'r2seg')
OUTD = os.path.join(paths.ledger_dir(), 'graph_v3')
KBD = os.path.abspath(os.path.join(HERE, '..', '..'))
EXCL_FLAGS = ('small', 'spatial', 'not_between')
VES = ('vessel_artery', 'vessel_vein'); HOLLOW = ('hollow_organ',)
# --wa (30 Nov 2026, claude/stage1_final_feature_round_plan_2026-11-30.md; off by default = identical to f0efc9fe):
#   W stays CT-only (W1 on MR rejected 30 Nov: neither the HU window nor an MR Otsu split finds the wall; the CT rule is a hollow-organ
#   content / soft-tissue rule; otsu_wall kept for the diagnostic s1_wall_diag.py only); continuous explanation quantities v_ratio,
#   r_protr, r_rim (w_ratio / w_ref_mm / w_thick_mm still written on CT for the record, not classifier features); A appearance relative to the host's normal ring in the
#   same scan (unitless; ring excludes only the SAME mode's candidates; expert labels never used); ring statistics exported.
WA = False
A_COLS = ['a_dloc_I', 'a_dlogs_I', 'a_dlogs_D1', 'a_dlogs_LoG', 'a_dlognu_I', 'a_dlognu_D1', 'a_dlognu_LoG', 'a_lognu_ring_I',
          'a_lognu_ring_D1', 'a_dloc_shell_I', 'a_dlogs_shell_I', 'a_core_rim_I']
WA_COLS = ['w_ref_mm', 'w_thick_mm', 'w_ratio', 'v_ratio', 'r_protr', 'r_rim'] + A_COLS + ['n_int', 'ring_n', 'ring_med_I', 'ring_mad_I', 'nu_c_I', 'nu_r_I', 'a_note']
RECIST_MIN_MM = 10.0                                                 # RECIST 1.1 measurable lesion: >= 10 mm (or 2 x slice thickness)
U_REGIONS = ('outside', 'excl', 'c_organ_organ', 'c_other_edge')
COLS = ['ds', 'case', 'site', 'tumour_free', 'mod', 'mode', 'cid', 'ml', 'lab', 'in_scope', 'in_frac', 'dice_t', 'dom', 'dom_share',
        'host', 'host_cat', 'thick_mm', 'member', 'V', 'W', 'R', 'group', 'group_n', 'decision', 'set_aside', 'note',
        'ld_mm', 'measurable', 'bord_encl', 'bord_encl_org', 'bord_cont', 'bord_cont_org']


def category(kb, a, b):
    if a == b: return 'same_entity'
    r = {t['type'] for t in kb.out_edges.get(a, []) if t['dst'] == b} | {t['type'] for t in kb.out_edges.get(b, []) if t['dst'] == a}
    va = kb.entities.get(a, {}).get('category') in VES; vb = kb.entities.get(b, {}).get('category') in VES
    if r & {'supplied_by', 'drained_by', 'drains_into', 'supplies', 'drains'}: return 'supply_drain'
    if 'adjacent_to' in r: return 'adjacent'
    if r: return 'other_edge'
    if va and vb: return 'vessel_vessel'
    if va or vb: return 'vessel_organ'
    return 'organ_organ'


def whole_of(kb, e, _c={}):
    """top KB has_part ancestor of entity e (e itself if none)"""
    if e in _c: return _c[e]
    cur, seen = e, set()
    while True:
        par = [r['src'] for r in kb.in_edges.get(cur, []) if r['type'] == 'has_part']
        if not par or par[0] in seen: break
        seen.add(cur); cur = par[0]
    _c[e] = cur
    return cur


def box_of(z, key, off):
    if key + '_sl' not in z: return None
    return [(int(a) + o, int(b) + o) for (a, b), o in zip(z[key + '_sl'], off)]


class Bx:
    """mask stored on its own bounding box inside the crop (memory: whole-body CT has ~100 organs; full-crop arrays exceed RAM)"""
    def __init__(self, sl, m, shp):
        self.sl, self.m, self.shp = sl, m, shp

    @staticmethod
    def of(full, shp):
        if full is None or not full.any(): return None
        ob = ndimage.find_objects(full.astype(np.uint8))[0]
        return Bx(ob, full[ob].copy(), shp)

    def win(self, w):
        """this mask on window w (tuple of slices in crop coordinates)"""
        out = np.zeros(tuple(s.stop - s.start for s in w), bool)
        lo = [max(a.start, b.start) for a, b in zip(self.sl, w)]; hi = [min(a.stop, b.stop) for a, b in zip(self.sl, w)]
        if all(l < h for l, h in zip(lo, hi)):
            out[tuple(slice(l - b.start, h - b.start) for l, h, b in zip(lo, hi, w))] = \
                self.m[tuple(slice(l - a.start, h - a.start) for l, h, a in zip(lo, hi, self.sl))]
        return out

    def full(self):
        out = np.zeros(self.shp, bool); out[self.sl] = self.m; return out

    def __or__(self, o):
        if o is None: return self
        lo = [min(a.start, b.start) for a, b in zip(self.sl, o.sl)]; hi = [max(a.stop, b.stop) for a, b in zip(self.sl, o.sl)]
        w = tuple(slice(l, h) for l, h in zip(lo, hi))
        return Bx(w, self.win(w) | o.win(w), self.shp)


def unpack_bx(z, key, off, crop):
    """step-2g mask `key` as a Bx in crop coordinates (None if absent / disjoint), without a full-crop array"""
    if key not in z: return None
    sl = box_of(z, key, off); shp_ = tuple(int(x) for x in z[key + '_shape'])
    lo = [max(a, c.start) for (a, _), c in zip(sl, crop)]; hi = [min(b, c.stop) for (_, b), c in zip(sl, crop)]
    if any(l >= h for l, h in zip(lo, hi)): return None
    m = np.unpackbits(z[key])[:int(np.prod(shp_))].reshape(shp_).astype(bool)
    sub = m[tuple(slice(l - a, h - a) for l, h, (a, _) in zip(lo, hi, sl))]
    if not sub.any(): return None
    return Bx(tuple(slice(l - c.start, h - c.start) for l, h, c in zip(lo, hi, crop)), sub, tuple(c.stop - c.start for c in crop))


def unpack(z, key, off, crop):
    if key not in z: return None
    sl = box_of(z, key, off); shp = tuple(int(x) for x in z[key + '_shape'])
    lo = [max(a, c.start) for (a, _), c in zip(sl, crop)]; hi = [min(b, c.stop) for (_, b), c in zip(sl, crop)]
    if any(l >= h for l, h in zip(lo, hi)): return None
    m = np.unpackbits(z[key])[:int(np.prod(shp))].reshape(shp).astype(bool)
    out = np.zeros(tuple(c.stop - c.start for c in crop), bool)
    out[tuple(slice(l - c.start, h - c.start) for l, h, c in zip(lo, hi, crop))] = m[tuple(slice(l - a, h - a) for l, h, (a, _) in zip(lo, hi, sl))]
    return out if out.any() else None


def slice_axis(aff, sp):
    """acquisition-plane normal: the largest-spacing axis; isotropic grid: the voxel axis closest to patient S-I"""
    if max(sp) > 1.01 * min(sp): return int(np.argmax(sp))
    d = np.abs(np.asarray(aff)[:3, :3]) / np.linalg.norm(np.asarray(aff)[:3, :3], axis=0)
    return int(np.argmax(d[2]))


def longest_diameter(m, sp, ax):
    """RECIST longest diameter (mm): max over slices along ax of the in-plane Feret diameter of the voxels (corners)"""
    from scipy.spatial import ConvexHull
    ip = [k for k in range(3) if k != ax]; s2 = np.array([sp[k] for k in ip]); best = 0.0
    off = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    for z in np.flatnonzero(m.any(axis=tuple(ip))):
        pts = np.argwhere(np.take(m, z, axis=ax))
        if len(pts) > 4000: pts = pts[ConvexHull(pts.astype(float)).vertices] if len(np.unique(pts[:, 0])) > 1 and len(np.unique(pts[:, 1])) > 1 else pts
        c = ((pts[:, None, :] + off[None]) * s2).reshape(-1, 2)
        try:
            c = c[ConvexHull(c).vertices]
        except Exception:
            pass
        dd = np.sqrt(((c[:, None, :] - c[None]) ** 2).sum(-1)).max()
        best = max(best, float(dd))
    return best


def thick(m, sp):
    return float(2 * ndimage.distance_transform_edt(np.pad(m, 1), sampling=sp).max()) if m.any() else 0.0


def ref_q90(mask, sp, excl_box, hu=None):
    """q90 of 2 x EDT inside `mask` (optionally restricted to soft tissue `hu`), outside excl_box; None if < 50 reference voxels"""
    m = mask if hu is None else (mask & hu)
    ob = ndimage.find_objects(m.astype(np.uint8))
    if not ob or ob[0] is None: return None
    ob = ob[0]; t = 2 * ndimage.distance_transform_edt(m[ob], sampling=sp)
    keep = m[ob].copy()
    lo = [max(e.start - o.start, 0) for e, o in zip(excl_box, ob)]; hi = [min(e.stop - o.start, o.stop - o.start) for e, o in zip(excl_box, ob)]
    if all(l < h for l, h in zip(lo, hi)):
        keep[tuple(slice(l, h) for l, h in zip(lo, hi))] = False
    v = t[keep]
    return float(np.percentile(v, 90)) if v.size >= 50 else None


def otsu(v, bins=256):
    h, e = np.histogram(v, bins=bins); c = (e[:-1] + e[1:]) / 2; w = np.cumsum(h); w2 = w[-1] - w
    m1 = np.cumsum(h * c) / np.maximum(w, 1); m2 = ((h * c).sum() - np.cumsum(h * c)) / np.maximum(w2, 1)
    return float(c[np.argmax(w * w2 * (m1 - m2) ** 2)])


def otsu_wall(I, core, sp):
    """W1: wall tissue of a hollow organ on MR = the Otsu class (on the core's own intensities, 1st-99th percentile) whose voxels lie
    nearer the core boundary; returned as a crop mask by intensity (the same rule then classifies the candidate's voxels)"""
    if core is None: return None
    v = I[core.sl][core.m].astype(np.float64)
    if v.size < 200: return None
    lo, hi = np.percentile(v, [1, 99]); vv = np.clip(v, lo, hi); t = otsu(vv)
    d = ndimage.distance_transform_edt(np.pad(core.m, 1), sampling=sp)[1:-1, 1:-1, 1:-1][core.m]
    low = vv <= t
    if low.sum() < 50 or (~low).sum() < 50: return None
    return (I <= t) if np.median(d[low]) < np.median(d[~low]) else (I > t)


def _tnu(y, seed=0):
    """Student-t tail weight nu of a 1-D sample (stage-2 VB, as the tail study); None if < 50 points; at most 4000 points"""
    from pancia_kb.stage2 import tails as TL
    y = np.asarray(y, np.float64)
    if len(y) < 50: return None
    if len(y) > 4000: y = np.random.default_rng(seed).choice(y, 4000, replace=False)
    sd = y.std()
    if not np.isfinite(sd) or sd <= 0: return None
    m, _, _ = TL._one(((y - np.median(y)) / sd)[:, None], True)
    return float(m.nu_k[0])


def _robust(v):
    if len(v) < 20: return None, None
    med = float(np.median(v)); mad = float(1.4826 * np.median(np.abs(v - med)))
    return med, mad


def appearance(I, lb, j, ob, sp, sax, hc, ht):
    """A features of candidate j (label map lb of its mode) relative to its host's normal ring in the same scan. Ring: host-core voxels
    > 5 mm from every candidate of the mode, >= 3 mm inside host u candidate, nearest first up to the interior's voxel count (>= 50),
    within 35 mm. Shell: 0-5 mm outside the candidate inside the host territory, no candidate. Statistics in-plane: I, D1 (forward
    differences, both in-plane axes), LoG (sigma 1 mm); clearance inside the candidate: I none, D1 one in-plane voxel, LoG 2 mm.
    Location / scale: median / MAD at native resolution; nu: Student-t on the 3 mm grid (>= 50 points). All outputs unitless."""
    out = {k: np.nan for k in A_COLS}
    if hc is None: return out
    k_ = [int(np.ceil(40 / s)) for s in sp]
    win = tuple(slice(max(0, o.start - k), min(n, o.stop + k)) for o, k, n in zip(ob, k_, lb.shape))
    L = lb[win]; c = L == j; allc = L > 0
    H = hc.win(win); T = ht.win(win) if ht is not None else H
    X = I[win].astype(np.float32); ip = [a for a in range(3) if a != sax]
    D1 = []
    for a in ip:
        d_ = np.full(X.shape, np.nan, np.float32); lo = [slice(None)] * 3; hi = [slice(None)] * 3; lo[a] = slice(0, -1); hi[a] = slice(1, None)
        d_[tuple(lo)] = X[tuple(hi)] - X[tuple(lo)]; D1.append(d_)
    sig = [1.0 / sp[a] if a != sax else 0.0 for a in range(3)]; LoG = np.zeros(X.shape, np.float32)
    for a in ip:
        o = [0, 0, 0]; o[a] = 2; LoG += ndimage.gaussian_filter(X, sig, order=o)
    dco = ndimage.distance_transform_edt(~c, sampling=sp); dall = ndimage.distance_transform_edt(~allc, sampling=sp)
    dci = ndimage.distance_transform_edt(np.pad(c, 1), sampling=sp)[1:-1, 1:-1, 1:-1]
    dh = ndimage.distance_transform_edt(np.pad(H | c, 1), sampling=sp)[1:-1, 1:-1, 1:-1]
    n_int = int(c.sum()); el = H & (dall > 5) & (dh >= 3) & (dco <= 35)
    out.update(n_int=n_int, ring_n=0)
    if el.sum() < 50: return out
    fi = np.flatnonzero(el.ravel()); fi = fi[np.argsort(dco.ravel()[fi], kind='stable')][:max(n_int, 50)]
    ring = np.zeros(X.shape, bool); ring.ravel()[fi] = True
    grid = np.zeros(X.shape, bool); st = [max(1, int(round(3.0 / s))) for s in sp]; grid[::st[0], ::st[1], ::st[2]] = True
    dmin = min(sp[a] for a in ip)
    regs = {'I': (c, ring), 'D1': (c & (dci >= dmin), ring), 'LoG': (c & (dci >= 2.0), ring)}
    def vals(stat, R):
        if stat == 'I': return X[R]
        if stat == 'LoG': return LoG[R]
        v = np.concatenate([d_[R] for d_ in D1]); return v[np.isfinite(v)]
    res = {}
    for stat, (Rc, Rr) in regs.items():
        mc, sc = _robust(vals(stat, Rc)); mr, sr = _robust(vals(stat, Rr))
        nc_ = _tnu(vals(stat, Rc & grid)); nr_ = _tnu(vals(stat, Rr & grid))
        res[stat] = (mc, sc, mr, sr, nc_, nr_)
    mc, sc, mr, sr, nc_, nr_ = res['I']
    out.update(ring_n=int(ring.sum()), ring_med_I=mr, ring_mad_I=sr, nu_c_I=nc_, nu_r_I=nr_)
    if mr is None or not sr: return out
    if mc is not None: out['a_dloc_I'] = (mc - mr) / sr
    for stat in ('I', 'D1', 'LoG'):
        mc, sc, mr_, sr_, nc_, nr_ = res[stat]
        if sc and sr_: out[f'a_dlogs_{stat}'] = float(np.log(sc / sr_))
        if nc_ and nr_: out[f'a_dlognu_{stat}'] = float(np.log(nc_) - np.log(nr_))
    if res['I'][5]: out['a_lognu_ring_I'] = float(np.log(res['I'][5]))
    if res['D1'][5]: out['a_lognu_ring_D1'] = float(np.log(res['D1'][5]))
    sh = (dco > 0) & (dco <= 5) & T & ~allc
    ms, ss = _robust(X[sh])
    if ms is not None: out['a_dloc_shell_I'] = (ms - mr) / sr
    if ss: out['a_dlogs_shell_I'] = float(np.log(ss / sr))
    mcore, _ = _robust(X[c & (dci > 2.0)]); mrim, _ = _robust(X[c & (dci <= 2.0)])
    if mcore is not None and mrim is not None: out['a_core_rim_I'] = (mcore - mrim) / sr
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) and np.isfinite(v) else v) for k, v in out.items()}


def one(kb, ds, case, tf):
    site = EX.SITE_ENTITY.get(ds, ''); base = dict(ds=ds, case=case, site=site, tumour_free=tf)
    img = f'{ds}/{case}'; js = os.path.join(ANAT, img + '.json')
    if not os.path.exists(js): return [dict(base, note='no anatomy file')]
    meta = json.load(open(js)); z = np.load(os.path.join(ANAT, img + '.npz')); off = meta.get('offset') or [0, 0, 0]
    mod = meta.get('modality') or EX.APP_MOD.get(ds, 'CT'); base['mod'] = mod
    base['set_aside'] = '|'.join((meta.get('consistency') or {}).get('dropped_classes') or [])
    bp = os.path.join(S, 'BiomedParse', ds, case + '_tumor.nii.gz'); vp = os.path.join(S, 'VoxTell', ds, case + '_tumor.nii.gz')
    tp = os.path.join(S, 'TotalSegmentator', ds, case + '_organ.nii.gz'); lp = os.path.join(R, ds, 'labels', case + '_seg.nii.gz')
    ip = os.path.join(R, ds, 'images', case + '.nii.gz')
    bimg = nib.load(bp); sp = tuple(float(x) for x in bimg.header.get_zooms()[:3]); vml = np.prod(sp) / 1000
    sax = slice_axis(bimg.affine, sp); min_ld = max(RECIST_MIN_MM, 2 * sp[sax])
    B = np.asanyarray(bimg.dataobj) > 0; V = np.asanyarray(nib.load(vp).dataobj) > 0
    if not (B.shape == V.shape == tuple(meta['shape'])): return [dict(base, note='grid mismatch')]
    U = B | V
    if not U.any(): return [dict(base, note='no candidates')]
    bb = ndimage.find_objects(U.astype(np.uint8))[0]; del U
    mg = [int(np.ceil(15 / s)) for s in sp]
    c0 = [(max(0, b.start - k), min(n, b.stop + k)) for b, k, n in zip(bb, mg, B.shape)]
    # usable organs -> whole organs; crop = candidate box U boxes of usable organs that intersect it (references need the whole organ)
    usable, excluded = [], []
    for o in meta['organs']:
        if o['mu'] <= 0: continue
        bad = any(f.split(':')[0].split(' ')[0] in EXCL_FLAGS for f in o['flags'])
        (excluded if bad else usable).append(o)
    lo, hi = [a for a, _ in c0], [b for _, b in c0]
    for o in usable:
        bx = box_of(z, f"o{o['i']}_terr", off)
        if bx and all(a < h and b > l for (a, b), l, h in zip(bx, [x for x, _ in c0], [y for _, y in c0])):
            lo = [min(l, a) for l, (a, _) in zip(lo, bx)]; hi = [max(h, b) for h, (_, b) in zip(hi, bx)]
    NODE = 'pelvic_reproductive_unresolved'
    nbx = box_of(z, 'u0_core', off)                                   # g3 node (absent in g2 files and undisputed scans)
    if nbx and all(a < h and b > l for (a, b), l, h in zip(nbx, [x for x, _ in c0], [y for _, y in c0])):
        lo = [min(l, a) for l, (a, _) in zip(lo, nbx)]; hi = [max(h, b) for h, (_, b) in zip(hi, nbx)]
    crop = tuple(slice(max(0, l - 2), min(n, h + 2)) for l, h, n in zip(lo, hi, B.shape))
    B, V = B[crop], V[crop]
    T = (np.isin(EX._read_labels(lp), EX.APPEARANCE[ds]['tumour']) if os.path.exists(lp) else np.zeros(meta['shape'], bool))[crop]
    I = None
    if (mod == 'CT' or WA) and os.path.exists(ip):
        Xf = np.asanyarray(nib.load(ip).dataobj); Xf = Xf[..., 0] if Xf.ndim == 4 else Xf
        I = np.asarray(Xf[crop], dtype=np.float32); del Xf
    names = json.load(open(tp.replace('_organ.nii.gz', '_organ_labels.json')))['labels']   # evaluation scope only
    pid = [int(k) for k, v in names.items() if v in SC.PRIMARY.get(site, [])]
    P = None
    if pid:
        org = np.asanyarray(nib.load(tp).dataobj)[crop]; P0 = np.isin(org, pid); del org
        if P0.any(): P = ndimage.distance_transform_edt(~P0, sampling=sp) <= 10
    shp = B.shape
    # whole organs (Bx boxes, not full-crop arrays)
    W_core, W_terr, W_cat, W_ent = {}, {}, {}, {}
    hk = {}
    for o in usable:
        wk = whole_of(kb, o['entity']) + ('_' + o['side'] if o['side'] else '')
        hk[o['entity'] + ('_' + o['side'] if o['side'] else '')] = (o, wk)
        c = unpack_bx(z, f"o{o['i']}_core", off, crop); t = unpack_bx(z, f"o{o['i']}_terr", off, crop)
        if c is not None: W_core[wk] = (W_core[wk] | c) if wk in W_core else c
        if t is not None: W_terr[wk] = (W_terr[wk] | t) if wk in W_terr else t
        W_cat[wk] = kb.entities.get(whole_of(kb, o['entity']), {}).get('category'); W_ent[wk] = whole_of(kb, o['entity'])
    node = unpack_bx(z, 'u0_core', off, crop)
    if node is not None:                                               # g3 node yields to every usable organ territory (G-j)
        nm_ = node.m.copy()
        for t in W_terr.values(): nm_ &= ~t.win(node.sl)
        node = Bx(node.sl, nm_, shp) if nm_.any() else None
    if node is not None:
        W_terr[NODE] = node; W_cat[NODE] = 'unresolved'
    EXc = np.zeros(shp, bool); anyterr = np.zeros(shp, bool)
    for o in excluded:
        c = unpack_bx(z, f"o{o['i']}_core", off, crop); t = unpack_bx(z, f"o{o['i']}_terr", off, crop)
        if c is not None: EXc[c.sl] |= c.m
        if t is not None: anyterr[t.sl] |= t.m
    for t in W_terr.values(): anyterr[t.sl] |= t.m
    # contested regions by category (pairs among usable organs); same_entity / same whole organ -> that whole organ's core
    C = {k: np.zeros(shp, bool) for k in ('supply_drain', 'vessel_vessel', 'adjacent', 'vessel_organ', 'organ_organ', 'other_edge')}
    Cves = {}                                                         # vessel whole organ -> its supply / vessel-vessel contested voxels (Bx)
    tcache = {}
    def terr_of(name):
        if name not in tcache:
            o = hk[name][0]; tcache[name] = unpack_bx(z, f"o{o['i']}_terr", off, crop)
        return tcache[name]
    for p in meta['pairs']:
        if p['a'] not in hk or p['b'] not in hk: continue
        ta, tb = terr_of(p['a']), terr_of(p['b'])
        if ta is None or tb is None: continue
        lo_ = [max(a.start, b.start) for a, b in zip(ta.sl, tb.sl)]; hi_ = [min(a.stop, b.stop) for a, b in zip(ta.sl, tb.sl)]
        if any(l >= h for l, h in zip(lo_, hi_)): continue
        w_ = tuple(slice(l, h) for l, h in zip(lo_, hi_)); mm = ta.win(w_) & tb.win(w_)
        if not mm.any(): continue
        m = Bx(w_, mm, shp)
        (oa, wa), (ob_, wb) = hk[p['a']], hk[p['b']]
        cat = category(kb, oa['entity'], ob_['entity'])
        if cat == 'same_entity' or wa == wb:
            W_core[wa] = (W_core[wa] | m) if wa in W_core else m; continue
        C[cat][w_] |= mm
        if cat in ('supply_drain', 'vessel_vessel'):
            for w in (wa, wb):
                if W_cat.get(w) in VES: Cves[w] = (Cves[w] | m) if w in Cves else m
    if node is not None:                                               # g3 node core = its yielded territory
        W_core[NODE] = node
    core_any = np.zeros(shp, bool)
    for c in W_core.values(): core_any[c.sl] |= c.m
    maxsp = max(sp); tau = max(5.0, maxsp); edge_mm = max(2.0, float(np.sqrt(sum(s * s for s in sp))))
    softt = (I >= -20) & (I <= 150) if (I is not None and mod == 'CT') else None
    mrw = {}
    def mr_wall(w):                                                    # W1 (--wa, MR): the organ's wall class in this scan
        if w not in mrw:
            mrw[w] = otsu_wall(I, W_core[w], sp)
        return mrw[w]
    lbT, nT = ndimage.label(T, structure=EX.STRUCT26); tsz = np.bincount(lbT.ravel(), minlength=nT + 1)
    rows = []
    for mode, M in (('BP', B), ('VT', V), ('BP+VT', B | V)):
        lb, n = ndimage.label(M, structure=EX.STRUCT26)
        cands = []
        for j, ob in enumerate(ndimage.find_objects(lb), start=1):
            if ob is None: continue
            pad = tuple(slice(max(0, s.start - 15), min(sh, s.stop + 15)) for s, sh in zip(ob, shp)); cb = lb[pad] == j
            nc = int(cb.sum()); ml = nc * vml
            if ml < SC.MIN_ML: continue
            tr = bool(T[pad][cb].any()); ids = np.unique(lbT[pad][cb]); ids = ids[ids > 0]
            inter = int((T[pad] & cb).sum()); gs = int(tsz[ids].sum()) if len(ids) else 0
            in_frac = inter / nc; dice_t = (2 * inter / (nc + gs)) if gs else 0.0
            lab = 'F' if not tr else ('T' if (in_frac >= .5 or dice_t >= .1) else 'P')
            insc = tr or P is None or float(P[pad][cb].mean()) >= 0.5
            sh = {'core': float((core_any[pad] & cb).sum()) / nc, 'excl': float((EXc[pad] & cb & ~core_any[pad]).sum()) / nc,
                  'outside': float((~anyterr[pad] & cb).sum()) / nc}
            for k, m in C.items(): sh['c_' + k] = float((m[pad] & cb).sum()) / nc
            dom = max(sh, key=sh.get); dsh = sh[dom]
            ov = {w: float((t.win(pad) & cb).sum()) / nc for w, t in W_terr.items()}
            ov = {w: v for w, v in ov.items() if v > 0}
            host = max(ov, key=ov.get) if ov else ''
            th = thick(cb, sp)
            r = dict(base, mode=mode, cid=j, ml=round(ml, 4), lab=lab, in_scope=bool(insc), in_frac=round(in_frac, 3), dice_t=round(dice_t, 3),
                     dom=dom, dom_share=round(dsh, 3), host=host, host_cat=W_cat.get(host, ''), thick_mm=round(th, 2), V=False, W=False, R=False)
            exbox = tuple(slice(max(0, s.start - int(np.ceil(10 / q))), min(n_, s.stop + int(np.ceil(10 / q)))) for s, q, n_ in zip(ob, sp, shp))
            ld = longest_diameter(cb, sp, sax); r.update(ld_mm=round(ld, 1), measurable=bool(ld >= min_ld))
            if dom == 'outside' and r['measurable']:                     # O1 graph facts (used in 6g)
                surf = cb & ~ndimage.binary_erosion(cb); best_e, best_c = (0.0, ''), (0.0, '')
                for w, t in W_terr.items():
                    if w == NODE: continue
                    tp_ = t.win(pad)
                    if not tp_.any(): continue
                    dist = ndimage.distance_transform_edt(~tp_, sampling=sp)
                    cshare = float((dist[surf] <= edge_mm).mean()) if surf.any() else 0.0
                    # enclosure: territory filled slice-wise on the territory's in-plane extent, candidate's slices
                    wbox = tuple(t.sl[k] if k != sax else pad[k] for k in range(3))
                    tw = t.win(wbox); fl = np.zeros_like(tw)
                    for z in range(tw.shape[sax]):
                        sl_ = [slice(None)] * 3; sl_[sax] = z; sl_ = tuple(sl_)
                        if tw[sl_].any(): fl[sl_] = ndimage.binary_fill_holes(tw[sl_])
                    cw = np.zeros(tuple(b.stop - b.start for b in wbox), bool)
                    lo_ = [max(a.start, b.start) for a, b in zip(pad, wbox)]; hi_ = [min(a.stop, b.stop) for a, b in zip(pad, wbox)]
                    if all(l < h for l, h in zip(lo_, hi_)):
                        cw[tuple(slice(l - b.start, h - b.start) for l, h, b in zip(lo_, hi_, wbox))] = \
                            cb[tuple(slice(l - a.start, h - a.start) for l, h, a in zip(lo_, hi_, pad))]
                    eshare = float((fl & cw).sum()) / nc
                    if eshare > best_e[0]: best_e = (eshare, w)
                    if cshare > best_c[0]: best_c = (cshare, w)
                r.update(bord_encl=round(best_e[0], 3), bord_encl_org=best_e[1], bord_cont=round(best_c[0], 3), bord_cont_org=best_c[1])
            if not r['measurable']:
                r['member'] = 'U-size'
            elif dom in U_REGIONS:
                r['member'] = 'U-region'
            else:
                # V: vessel cores + supply / vessel-vessel contested
                def vwin(w):
                    a_ = W_core[w].win(pad) if w in W_core else np.zeros(cb.shape, bool)
                    return a_ | Cves[w].win(pad) if w in Cves else a_
                vm = {w: float((vwin(w) & cb).sum()) / nc for w in set(W_core) | set(Cves) if W_cat.get(w) in VES}
                vun = C['supply_drain'][pad] | C['vessel_vessel'][pad]
                for w in vm: vun = vun | vwin(w)
                if vm and float((vun & cb).sum()) / nc >= 0.5:
                    for w in sorted(vm, key=vm.get, reverse=True):
                        if vm[w] <= 0: break
                        vb = W_core[w] | Cves.get(w) if w in W_core else Cves[w]
                        q = ref_q90(vb.full(), sp, exbox)
                        if WA and q is not None and 'v_ratio' not in r and q > 0: r['v_ratio'] = round(th / q, 3)
                        if q is not None and th <= q: r['V'] = True; break
                # W: hollow whole core, CT
                if softt is not None:                              # W: CT only (30 Nov: W1 on MR rejected, claude/wall_definition_diagnostic_2026-11-30.md)
                    hm = {w: float((W_core[w].win(pad) & cb).sum()) / nc for w in W_core if W_cat.get(w) in HOLLOW}
                    if hm:
                        w = max(hm, key=hm.get)
                        if hm[w] >= 0.5:
                            sw = softt if softt is not None else mr_wall(w)
                            if sw is not None:
                                q = ref_q90(W_core[w].full(), sp, exbox, sw)
                                cs = cb & sw[pad]
                                if q is not None:
                                    tw = thick(cs, sp)
                                    if WA:
                                        r.update(w_ref_mm=round(q, 2), w_thick_mm=round(tw, 2))
                                        if q > 0: r['w_ratio'] = round(tw / q, 3)
                                    if tw <= q: r['W'] = True
                # R: rim at a whole-organ territory boundary, or adjacent / vessel_organ contested
                bnd = np.zeros(cb.shape, bool)
                for w, t in W_terr.items():
                    if w == NODE: continue                              # g3 node: no rim explanation from its boundary
                    tp_ = t.win(pad)
                    if not tp_.any(): continue
                    bnd |= tp_ & ~ndimage.binary_erosion(tp_, border_value=1)
                near = (ndimage.distance_transform_edt(~bnd, sampling=sp)[cb] <= edge_mm).mean() if bnd.any() else 0.0
                if WA:
                    r['r_rim'] = round(float(near), 3)
                    if host and host != NODE:
                        ht_ = W_terr[host].win(pad); o_ = cb & ~ht_
                        r['r_protr'] = round((float(ndimage.distance_transform_edt(~ht_, sampling=sp)[o_].max()) if o_.any() else 0.0) / maxsp, 3)
                rel = near >= 0.5 or (float(((C['adjacent'][pad] | C['vessel_organ'][pad]) & cb).sum()) / nc) >= 0.5
                if rel and th <= 2 * maxsp and W_cat.get(host) not in HOLLOW and host != NODE:   # design fix 1: hollow-organ walls only via W
                    prot = 0.0
                    if host:
                        ht = W_terr[host].win(pad); out = cb & ~ht
                        if out.any(): prot = float(ndimage.distance_transform_edt(~ht, sampling=sp)[out].max())
                    r['R'] = prot <= maxsp
                r['member'] = 'explained' if (r['V'] or r['W'] or r['R']) else 'unexplained'
            if WA and I is not None:                                   # a failure here must never drop the scan's graph rows
                try:
                    r.update(appearance(I, lb, j, ob, sp, sax, W_core.get(host), W_terr.get(host)))
                except Exception as e_:
                    r['a_note'] = 'appearance error ' + repr(e_)[:80]
            cands.append((r, pad, cb, 'outside' if (dom == 'outside' or not host) else host))
        # fragment groups: tau, same dominant whole organ (host) or both outside
        k = len(cands); parent = list(range(k))
        def f(i):
            while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
            return i
        it = [int(np.ceil(tau / s_)) + 1 for s_ in sp]
        for a in range(k):
            ra, pa, ca, ha = cands[a]
            box = tuple(slice(max(0, p_.start - t_), min(n_, p_.stop + t_)) for p_, t_, n_ in zip(pa, it, shp))
            A = np.zeros(tuple(b_.stop - b_.start for b_ in box), bool)
            A[tuple(slice(p_.start - b_.start, p_.stop - b_.start) for p_, b_ in zip(pa, box))] = ca
            Ad = ndimage.distance_transform_edt(~A, sampling=sp) <= tau
            for b in range(a + 1, k):
                rb, pb, cbb, hb = cands[b]
                if hb != ha: continue
                lo_ = [max(p_.start, b_.start) for p_, b_ in zip(pb, box)]; hi_ = [min(p_.stop, b_.stop) for p_, b_ in zip(pb, box)]
                if any(l_ >= h_ for l_, h_ in zip(lo_, hi_)): continue
                sb = cbb[tuple(slice(l_ - p_.start, h_ - p_.start) for l_, h_, p_ in zip(lo_, hi_, pb))]
                sa = Ad[tuple(slice(l_ - b_.start, h_ - b_.start) for l_, h_, b_ in zip(lo_, hi_, box))]
                if (sb & sa).any(): parent[f(b)] = f(a)
        groups = {}
        for i in range(k): groups.setdefault(f(i), []).append(cands[i][0]['member'])
        for i in range(k):
            ms = groups[f(i)]
            if all(m == 'explained' for m in ms): dec = 'pruned'
            elif any(m.startswith('U-') for m in ms) or any(m == 'explained' for m in ms): dec = 'uncertain'
            else: dec = 'kept'
            r = cands[i][0]; r.update(group=f(i), group_n=len(ms), decision=dec); rows.append(r)
    return rows or [dict(base, note='no candidates >= 0.05 ml')]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', required=True); ap.add_argument('--tag', required=True)
    ap.add_argument('--only', default=''); ap.add_argument('--budget', type=float, default=1e9)
    ap.add_argument('--wa', action='store_true', help='W on MR + W2 + appearance features (30 Nov plan)')
    a = ap.parse_args()
    global WA; WA = a.wa; cols = COLS + WA_COLS if WA else COLS
    J = pd.concat([pd.read_csv(f if os.path.isabs(f) else os.path.join(paths.ledger_dir(), 'evidence_screen', f)) for f in a.jobs.split(',')])
    J = J.drop_duplicates(['ds', 'case']); J['case'] = J.case.astype(str)
    if a.only: J = J[(J.ds + '/' + J.case).isin(a.only.split(','))]
    os.makedirs(OUTD, exist_ok=True); out = os.path.join(OUTD, a.tag + '.csv')
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out, usecols=['ds', 'case']); done = set(zip(d.ds, d.case.astype(str)))
    kb = KnowledgeBase.load(f'{KBD}/knowledge_base')
    t0, n = time.time(), 0
    for ds, case, tf in J[['ds', 'case', 'tumour_free']].itertuples(index=False):
        if (ds, case) in done: continue
        if time.time() - t0 > a.budget: break
        try:
            rows = one(kb, ds, case, bool(tf))
        except Exception as e:
            import traceback
            rows = [dict(ds=ds, case=case, note='error ' + repr(e)[:120] + ' ' + traceback.format_exc().splitlines()[-2][:80])]
        new = not os.path.exists(out)
        with open(out, 'a', newline='') as fh:
            w = csv.DictWriter(fh, cols, extrasaction='ignore'); new and w.writeheader()
            for r in rows: w.writerow({k: r.get(k, '') for k in cols})
        n += 1
    left = sum((d, c) not in done for d, c in zip(J.ds, J.case)) - n
    print(f'processed {n}; remaining {left}; {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
