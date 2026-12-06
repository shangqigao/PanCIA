"""S2 of claude/stage2_interface_g_plan_2026-12-05.md, revised by the user 5 Dec 2026 (option B, enlarged): host testbed for interface g
on REAL AGENT OUTLINES (option D: expert labels give the truth and the anatomy, agent outlines give the feature values).
  lesion  the largest expert tumour component whose 3 mm ring touches an expert-labelled organ (true host defined; self-check 5 Dec)
  cases   the scans of the 838-scan training set (decision_s1/lesions_d4) in the five collections with expert organ labels
          (Kidney_Tumor_00, Liver_Tumor_00 / Pancreas_Tumor_00 [FLARE23 organ labels; cases without them are skipped], Lung_Tumor_01,
          Cervix_Tumor_00); the largest expert tumour component G and its true host (3 mm ring contact; H5) as before
  unit    per agent setting (BP, VT, BP+VT = union): 26-connected components >= 0.05 ml of the setting's raw mask (on the testbed crop);
          the components touching G, chained with every component within tau = max(5 mm, largest spacing) (distance only: no 2g, no organ
          criterion); unit = their union (the 'core' column holds the setting). A setting with no component touching G is skipped.
  rest    as s2g_tb_build7: organ-mask scenarios on the expert organ labels, no KB regions, symmetric KB-adjacency composites;
          rel_in is not computed (0; not used).
Output ledger/v8/testbed_host8 (env TB8_OUT overrides).
--- s2g_tb_build7 docstring ---
S2 of claude/stage2_interface_g_plan_2026-12-05.md (5 Dec 2026): host testbed for interface g = tb_build6 with
  (1) no KB regions: scenario 'missing' leaves the true host out of the candidates (evaluation only); no 'kb:<neighbour>' candidates;
  (2) composites from anatomy only (H3): for every pair of candidates within 3 mm of the lesion whose KB entities are related by
      adjacent_to (either direction), a symmetric candidate '<a>+<b>' (names sorted): core / territory = union, mu = min, features as a
      single organ, d = the smaller distance; comp = 1 (never fitted), y = 1 if the true host is one of the two.
  The cancer type is not used (the old '<p>><n>' composite used the true host as primary and the KB spread hosts of the cancer type).
  Output ledger/v8/testbed_host7 (env TB7_OUT overrides). Same cases, cores and scenarios as tb_build6 (same seeds).
--- tb_build6 docstring ---
v8.1 host testbed, fix 13 (20 Oct 2026): as tb_build5.py but the kb:<neighbour> candidates (neighbour as if unsegmented, KB
region) are kept at ANY distance (no overlap requirement), matching ledger_v81 after fix 13. Output ledger/v8/testbed_host6.
--- tb_build5 docstring ---
v8.1 host testbed, steps 3-4 (20 Oct 2026): as tb_build4.py plus
  step 3  feature rel_in = share of the anchor inside the candidate's LOCATION region (KB relational region from the other expert organs,
          inside the organ's slab; slab when no relation applies), and scenario 'swallow': the neighbour with the largest contact with
          the tumour has a mask that includes it (both agents), the true host excludes it (the X44 pattern)
  step 4  scenario 'invade': lesion = core + 8 mm band into the nearest neighbour within 10 mm (synthetic invasion, as tb_invasion.py);
          composite candidates '<p>><n>' (local-invasion relation, KB spread_hosts of the primary p = true host's organ for the
          collection's cancer type) when the lesion touches both (<= 3 mm): features on the union of the two organs' zones, rel_in on the
          union of their location regions; rows comp=1 (never used to fit beta), y2 = invaded organ in 'invade'
Output ledger/v8/testbed_host5. --- tb_build4 docstring ---
v8.1 host testbed, step 2 (20 Oct 2026): as tb_build3.py but unsegmented-organ regions (scenario 'missing' and the kb:<neighbour>
negatives) are the KB relational region (pancia_kb.kb_relational; landmarks = the other expert organ labels in the crop; midline proxy
= aorta, else esophagus, centroid x) inside the slab, falling back to the slab when no constraint is available. Output
ledger/v8/testbed_host4. --- tb_build3 docstring ---
v8.1 host testbed (host step 1, 20 Oct 2026): copy of tb_build.py (v7, unchanged) in host-only mode with NO candidacy gate:
every labelled organ is a candidate at any distance (organs outside the 60 mm analysis window get distance = D_CAP and no overlap);
features host_v81.features (g1 features + ldist). Output ledger/v8/testbed_host3/host_rows*.csv.
--- original docstring ---
v7 expert testbed (18 Oct 2026; framework plan B4-B5, main.tex v7 Sec. 3.4). Expert data only: R2Seg collections with expert organ
and tumour labels (Kidney_Tumor_00, Liver_Tumor_00 + Pancreas_Tumor_00 [FLARE23 files, cases with a labelled tumour], Lung_Tumor_01,
Cervix_Tumor_00). Agents are NOT run; agent-like candidates are simulated from the expert masks. OV04 is never read.

Per case (largest expert tumour component G, its true host h*):
  cores a (agreement-like): partial (deepest 50%), sub (random compact 30-70%), cut2d (3 acquisition slices)
  outlines (agent-like claims): exact G, dil4 (G + 4 mm any tissue), host10 (G + host parenchyma within 10 mm), nb15 (G + labelled
     neighbour within 15 mm, contiguous), organ (host organ + G, organ-sized), lobe (G + a 6-9 mm ball 15-30 mm away joined by a 1.5 mm
     tube), part80 (deepest 80% of G)
  -> lobes split (grounding_g1.split_lobes); extents X_a = {a, outlines, U, U - non-host organs}; per extent: Dice to G, closest flag,
     flags (leak, organ), pibar, log volume ratio, extent score S (sum log f_a/f_h over xi \\ a; Lam_ext = exp(S/nu)), growth into host,
     baseline G0 Lambda (old tree tables incl. S5, core 'partial' only)
  existence evidence of each core (g1 tables) -> exist rows
  host compatibility: scenarios of organ-agent masks for h* (excl: one agent includes the tumour; incl: both; leak: one leaks 6 mm into
     neighbours; partial: a 30% slab missing; missing: organ unsegmented, KB-like box region, mu 1/2), neighbours from expert labels;
     candidates = organs whose envelope (territory + 10 mm) touches the core; features phi (grounding_g1.compat_features); y = true host.
Usage: SHARD=i/n python3 tb_build.py N_per_dataset budget_s  -> ledger/v7/testbed/{extent,exist,host}_rows[_s<i>].csv  (resumable)."""
import os, sys, time, zlib, json, numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage
H_ = os.path.expanduser('~'); KBD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, KBD)   # portable (Mac / VM)
from pancia_kb.stage2 import paths as PTH
from pancia_kb.stage2 import agents as AG
from pancia_kb import grounding as GR, grounding_g1 as G1, grounding_g0 as G0, host_v81 as HV, kb_relational as KR, KnowledgeBase
R2 = PTH.root('R2Seg'); SEGR = PTH.root('R2Seg_Seg')
TAB1 = TAB0 = None   # host-only testbed: the existence tables are not needed
FLARE = {1: 'liver', 2: 'kidney_right', 3: 'spleen', 4: 'pancreas', 5: 'aorta', 6: 'inferior_vena_cava', 7: 'adrenal_gland_right',
         8: 'adrenal_gland_left', 9: 'gallbladder', 10: 'esophagus', 11: 'stomach', 12: 'duodenum', 13: 'kidney_left'}
CLS = {'liver': 'solid', 'kidney_right': 'solid', 'kidney_left': 'solid', 'kidney': 'solid', 'spleen': 'solid', 'pancreas': 'solid', 'lung': 'solid',
       'uterus': 'hollow', 'stomach': 'hollow', 'duodenum': 'hollow', 'esophagus': 'hollow', 'gallbladder': 'hollow', 'heart': 'solid'}
SETS = {'Kidney_Tumor_00': 'CT', 'Liver_Tumor_00': 'CT', 'Pancreas_Tumor_00': 'CT', 'Lung_Tumor_01': 'CT', 'Cervix_Tumor_00': 'MR'}
SH = os.environ.get('SHARD'); SI, SN = (int(x) for x in SH.split('/')) if SH else (0, 1); SUF = f'_s{SI}' if SH else ''
HOST_ONLY = True
O = os.environ.get('TB8_OUT', os.path.join(PTH.ledger_dir(), 'v8', 'testbed_host8'))
KB = KnowledgeBase.load(os.path.join(KBD, 'knowledge_base')); os.makedirs(O, exist_ok=True)
IP = os.path.join(O, f'inprogress{SUF}.txt')
import yaml as _yaml
ADJ = {frozenset((r['src'], r['dst'])) for r in _yaml.safe_load(open(os.path.join(KBD, 'knowledge_base', 'relations.yaml')))['relations']
       if r.get('type') == 'adjacent_to' and r['src'] != r['dst']}


ENT = {'kidney_right': ('kidney', 'right'), 'kidney_left': ('kidney', 'left'), 'adrenal_gland_right': ('adrenal', 'right'),
       'adrenal_gland_left': ('adrenal', 'left'), 'kidney_1': ('kidney', None), 'kidney_2': ('kidney', None), 'kidney_3': ('kidney', None)}


def rel_region(name, org, slab_m, aff, grid_mm=4.0):
    """KB relational region of organ `name` (treated as unsegmented) from the other expert organs; None if no constraint"""
    ent, side = ENT.get(name, (name, None))
    if ent not in KB.entities: return None, []
    sp = np.sqrt((np.asarray(aff)[:3, :3] ** 2).sum(0)); f = np.maximum(1, np.round(grid_mm / sp)).astype(int)
    st = tuple(slice(None, None, int(q)) for q in f)
    masks = {k: m[st] for k, m in org.items() if k != name and m.any()}
    if not masks: return None, []
    A = np.asarray(aff, float).copy(); A[:3, :3] = A[:3, :3] * f
    mid = None
    for lm in ('aorta', 'esophagus'):
        if lm in masks and masks[lm].any():
            c = np.argwhere(masks[lm]).mean(0); mid = float((A @ np.r_[c, 1.0])[0]); break
    R_, info = KR.region(KB, ent, side, masks, A, mid, -1.0, base=slab_m[st], lr_ok=True, return_info=True)
    if R_ is None: return None, info.get('used', [])
    up = R_
    for d, q in enumerate(f): up = np.repeat(up, int(q), axis=d)
    up = up[:slab_m.shape[0], :slab_m.shape[1], :slab_m.shape[2]]
    pad = [(0, max(0, n - u)) for n, u in zip(slab_m.shape, up.shape)]
    if any(p_[1] for p_ in pad): up = np.pad(up, pad, mode='edge')
    return up & slab_m, info.get('used', [])


CT_OF = {'Kidney_Tumor_00': 'KIRC', 'Liver_Tumor_00': 'LIHC', 'Pancreas_Tumor_00': 'PAAD', 'Lung_Tumor_01': 'LUAD', 'Cervix_Tumor_00': 'CESC'}
ent_of = lambda k: ENT.get(k, (k, None))[0]


def local_inv(ds, hs):
    try:
        return {q['entity'] for q in KB.spread_hosts(ent_of(hs), CT_OF[ds]) if q.get('cls') == 'local_invasion'}
    except Exception:
        return set()


def organs_of(ds, a):
    """dict name -> bool mask (expert organ labels), and the tumour mask"""
    if ds == 'Kidney_Tumor_00':
        T = a == 2; K = a == 1; lb, n = ndimage.label(K); org = {}
        for i in range(1, n + 1):
            m = lb == i
            if m.sum() > 1000: org[f'kidney_{i}'] = m
        return org, T
    if ds in ('Liver_Tumor_00', 'Pancreas_Tumor_00'):
        return {nm: a == v for v, nm in FLARE.items() if (a == v).any()}, a == 14
    if ds == 'Lung_Tumor_01':
        return {nm: a == v for v, nm in {1: 'lung', 2: 'heart', 3: 'esophagus'}.items() if (a == v).any()}, a == 5
    if ds == 'Cervix_Tumor_00':
        return {'uterus': a == 1}, a == 2
    raise ValueError(ds)


def true_host(G, org, sp):
    ring = G1.dil(G, sp, 3.0) & ~G
    cnt = {k: int((m & ring).sum()) for k, m in org.items()}
    k = max(cnt, key=cnt.get) if cnt else None
    return k if (k is not None and cnt[k] > 0) else None


def sub_region(G, sp, rng, frac):
    idx = np.argwhere(G); c = idx[rng.integers(len(idx))]; d = (((idx - c) * sp) ** 2).sum(1); n = max(int(frac * len(idx)), 20)
    keep = idx[np.argsort(d)[:n]]; M = np.zeros(G.shape, bool); M[tuple(keep.T)] = True; return M


def lobe_outline(G, sp, rng, allowed):
    """G + a ball (r 6-9 mm) centred 15-30 mm from G's surface inside 'allowed' tissue, joined by a 1.5 mm tube"""
    dG = G1.edt(~G, sp); cand = np.argwhere((dG >= 15) & (dG <= 30) & allowed)
    if len(cand) == 0:
        return None
    c = cand[rng.integers(len(cand))]; r = float(rng.uniform(6, 9))
    B = np.zeros(G.shape, bool); B[tuple(c)] = True
    gi = np.argwhere(G); p = gi[np.argmin((((gi - c) * sp) ** 2).sum(1))]
    L = np.zeros(G.shape, bool)
    for t in np.linspace(0, 1, 200):
        q = np.rint(p + t * (c - p)).astype(int); L[tuple(q)] = True
    bb = G1._bbox(B | L, sp, r + 3, G.shape)
    Bc = G1.dil(B[bb], sp, r); Lc = G1.dil(L[bb], sp, 1.5)
    out_ = G.copy(); out_[bb] |= Bc | Lc
    return out_


def work(ds, lf):
    case = os.path.basename(lf); rng = np.random.default_rng(zlib.crc32((ds + case + 'tb').encode())); mod = SETS[ds]
    lim = nib.load(lf)
    try:
        A = np.asarray(lim.dataobj.get_unscaled()); A = A.astype(np.uint8) if A.max() < 256 else np.rint(A).astype(np.int16)   # memory
    except Exception:
        A = np.rint(np.asanyarray(lim.dataobj)).astype(np.int16)
    img = nib.load(lf.replace('/labels/', '/images/').replace('_seg.nii.gz', '.nii.gz'))
    sp = np.array(img.header.get_zooms()[:3], float); si = [k for k, c in enumerate(nib.aff2axcodes(img.affine)) if c in 'SI'][0]
    TL = {'Kidney_Tumor_00': 2, 'Liver_Tumor_00': 14, 'Pancreas_Tumor_00': 14, 'Lung_Tumor_01': 5, 'Cervix_Tumor_00': 2}[ds]
    cnt_lab = np.zeros(max(16, int(A.max()) + 1), np.int64); lo_ = [None] * 3; hi_ = [None] * 3
    for z in range(A.shape[2]):                                                # chunked (memory): label counts and tumour bbox
        sl = A[:, :, z]; cnt_lab += np.bincount(sl.ravel(), minlength=len(cnt_lab))[:len(cnt_lab)]
    Tidx = [np.nonzero(np.any(A == TL, axis=tuple(k for k in range(3) if k != d)))[0] for d in range(3)]
    if len(Tidx[0]) == 0: return None
    pad = np.ceil(70 / sp).astype(int)
    W0 = tuple(slice(int(max(0, ix[0] - q)), int(min(n_, ix[-1] + 1 + q))) for ix, q, n_ in zip(Tidx, pad, A.shape))                          # crop first: whole-body FLARE volumes exhaust memory
    A = A[W0]
    org, T = organs_of(ds, A); del A
    lb, n = ndimage.label(T)
    if n == 0: return None
    sz = np.bincount(lb.ravel()); sz[0] = 0
    # 5 Dec (self-check): the largest component WHOSE HOST IS DEFINED (its 3 mm ring touches an expert-labelled organ). In Lung_Tumor_01
    # the largest component can be a mediastinal nodal mass that touches no labelled organ (e.g. LUNG1-003); the case was then skipped
    # although its primary is labelled. Components are tried in decreasing size, >= 0.5 ml.
    G = None
    for j in np.argsort(-sz):
        if j == 0 or sz[j] * np.prod(sp) / 1000 < 0.5: break
        Gj = lb == j; ring_j = G1.dil(Gj, sp, 3.0) & ~Gj
        if any((ring_j & m).any() for m in org.values()):
            G = Gj; break
    del lb
    if G is None: return None
    W1 = G1._bbox(G, sp, 60, G.shape)
    W = tuple(slice(a.start + b.start, a.start + b.stop) for a, b in zip(W0, W1))   # in full-volume coordinates (image read)
    ocount = {k: int(m.sum()) for k, m in org.items()}
    if ds in ('Liver_Tumor_00', 'Pancreas_Tumor_00'):
        ocount = {nm: int(cnt_lab[v]) for v, nm in FLARE.items()}
    elif ds == 'Lung_Tumor_01':
        ocount = {'lung': int(cnt_lab[1]), 'heart': int(cnt_lab[2]), 'esophagus': int(cnt_lab[3])}
    elif ds == 'Cervix_Tumor_00':
        ocount = {'uterus': int(cnt_lab[1])}
    G = G[W1]; org = {k: m[W1] for k, m in org.items() if m[W1].any()}
    far = [k for k, c in ocount.items() if c > 0 and k not in org]          # v8.1: in the scan, outside the window
    hs0 = true_host(G, org, sp)
    if hs0 is None: return None
    thick0 = sp.max() / sp.min() >= 1.5; ax0 = int(np.argmax(sp)) if thick0 else si
    hv_full = ocount[hs0] + int((G & (G1.fill2d(org[hs0] | G, ax0) | org[hs0]) & ~org[hs0]).sum())   # whole host incl. tumour (organ test)
    X = np.asarray(img.dataobj[W], np.float32); X = X[..., 0] if X.ndim == 4 else X
    Acrop = img.affine.copy(); Acrop[:3, 3] = (img.affine @ np.r_[[w.start for w in W], 1.0])[:3]
    nvox = G.size; STRIDE = [None]
    if nvox > 3e6:                                   # speed (testbed only): stride the crop to <= ~3M voxels, in-plane first
        thin = sp.max() / sp.min() < 1.5
        axes = [0, 1, 2] if thin else [k for k in range(3) if k != int(np.argmax(sp))]
        f = int(np.ceil((nvox / 3e6) ** (1.0 / len(axes))))
        st = tuple(slice(None, None, f) if k in axes else slice(None) for k in range(3))
        STRIDE[0] = st; G = G[st]; org = {k: m[st] for k, m in org.items()}; X = X[st]; Acrop[:3, :3] = Acrop[:3, :3] * np.array([sl_.step or 1 for sl_ in st]); hv_full = hv_full / f ** len(axes); sp = np.array([s * f if k in axes else s for k, s in enumerate(sp)])
    hs = hs0 if hs0 in org else None
    if hs is None: return None
    thick = sp.max() / sp.min() >= 1.5; ax = int(np.argmax(sp)) if thick else si
    Hf = G1.fill2d(org[hs] | G, ax) | org[hs]; Gin = G & Hf                     # tumour inside the organ's contour (as an organ agent sees it)
    host_incl = org[hs] | Gin
    others = np.zeros(G.shape, bool)
    for k, m in org.items():
        if k != hs: others |= m
    pos_o = float((G & G1.dil(Hf, sp, 2.0)).sum() / G.sum()); position = 'inside' if pos_o >= 0.9 else ('straddle' if pos_o >= 0.1 else 'exophytic')
    vG = G1.vol_ml(G, sp)
    base = dict(ds=ds, case=case, mod=mod, host=hs, cls=CLS.get(hs.split('_')[0] if hs.startswith('kidney') else hs, 'solid'), vol_G=vG, position=position)
    # units = real agent outlines (option B, user 5 Dec): per setting, components touching G chained within tau
    dG = G1.edt(G, sp); cores = {}
    stem = case.replace('_seg.nii.gz', '')
    am = {}
    for ag in ('BiomedParse', 'VoxTell'):
        pth = os.path.join(SEGR, ag, ds, f'{stem}_tumor.nii.gz')
        if not os.path.exists(pth): return None
        m_, _r = AG._on_grid(pth, img); m_ = m_[W]
        am[ag] = m_[STRIDE[0]] if STRIDE[0] is not None else m_
    tau = max(5.0, float(sp.max())); vml = float(np.prod(sp)) / 1000.0
    for setting, M in (('BP', am['BiomedParse']), ('VT', am['VoxTell']), ('BP+VT', am['BiomedParse'] | am['VoxTell'])):
        lbm, nm_ = ndimage.label(M, structure=np.ones((3, 3, 3), bool))
        if nm_ == 0: continue
        szm = np.bincount(lbm.ravel()); ok = np.nonzero(szm * vml >= 0.05)[0]; ok = set(ok[ok > 0].tolist())
        sel = set(np.unique(lbm[G]).tolist()) & ok
        if not sel: continue
        while True:
            U_ = np.isin(lbm, list(sel)); near_ = (G1.edt(~U_, sp) <= tau)
            new = (set(np.unique(lbm[near_]).tolist()) & ok) - sel
            if not new: break
            sel |= new
        cores[setting] = np.isin(lbm, list(sel))
    if not cores: return None
    # outlines (claims)
    outl = {'exact': G, 'dil4': G | (G1.edt(~G, sp) <= 4.0), 'host10': G | (host_incl & (G1.edt(~G, sp) <= 10.0)),
            'organ': host_incl | G, 'part80': G & (dG >= np.quantile(dG[G], 0.2))}
    nbc = others & (G1.edt(~G, sp) <= 15.0)
    if G1.vol_ml(nbc, sp) >= 0.5:
        l2, _ = ndimage.label(G | nbc); ids = np.unique(l2[G]); m = np.isin(l2, ids[ids > 0])
        if G1.vol_ml(m & ~G, sp) >= 0.5: outl['nb15'] = m
    lo = lobe_outline(G, sp, rng, host_incl | others | (X > -500))
    if lo is not None: outl['lobe'] = lo
    Xs = GR.smooth(X, sp, thick, ax)
    ext_rows, ex_rows, host_rows = [], [], []
    slab = slab_fn(si, sp)
    scen_rel_cache = {}                                                # relational regions do not depend on the core
    loc_cache = {}; inv_cache = {}
    for cn, a in cores.items():
        va = G1.vol_ml(a, sp)
        if not HOST_ONLY:   # host-only mode (fix 2, 18 Oct): skip extents and existence
            kept = {}; nlobes = 0
            for on, om in outl.items():
                k2, lobes = G1.split_lobes(om, a, sp); kept[on] = k2; nlobes += len(lobes)
            U = np.zeros(G.shape, bool)
            for m in kept.values(): U |= m
            U |= a
            Unh = U & ~others
            names = ['anchor'] + list(kept) + ['U', 'U-nh']; masks = [a] + list(kept.values()) + [U, Unh]
            ext = G1.merge_extents(names, masks)
            orgflag = {nm: GR.organ_tests is not None and G1.organ_test(m, host_incl, sp, ax, hv_full) in ('a', 'b') for nm, m in kept.items()}
            claims = a.copy()
            for nm, m in kept.items():
                if not orgflag[nm]: claims |= m
            N, nflag = G1.normal_tissue(org[hs], claims, a, a, sp)
            R = G1.dil(U, sp, G1.GP1['R_margin_mm'])
            dices = [G1.dice(m, G) for _, m in ext]; jbest = int(np.argmax(dices))
            qmap = np.where(a, 0.9, np.where(U, 0.5, 0.0)).astype(np.float32)
            for jj, (nm, m) in enumerate(ext):
                S, ne = G1.extent_score(Xs, a, m, N, R)
                ot = G1.organ_test(m, host_incl, sp, ax, hv_full)
                beyond = m & ~a
                leak = bool(beyond.sum() > 0 and (beyond & others).sum() >= 0.5 * beyond.sum())
                pib = float((0.9 * (m & a).sum() + 0.5 * (m & ~a).sum()) / m.sum())
                r = dict(base, core=cn, core_ml=va, vox_mm3=float(np.prod(sp)), name=nm, ml=G1.vol_ml(m, sp), logratio=float(np.log(m.sum() / a.sum())), dice=dices[jj],
                         best=int(jj == jbest), leak=int(leak), organ=int(ot in ('a', 'b')), nflags=int(leak) + int(ot in ('a', 'b')), pibar=pib,
                         S=S, n_ext=ne, ref=nflag or 'ok', grow_host=float((m & ~G & org[hs]).sum() / max((m & ~G).sum(), 1)),
                         n_lobes=nlobes, n_ext_cands=len(ext))
                if cn == 'partial':
                    try:
                        Wm = G1._bbox(m | a, sp, 55, m.shape)
                        r['lam_g0'] = G0.evidence(X[Wm], sp, si, m[Wm], dict(H=host_incl[Wm], cls=base['cls']), qmap[Wm], TAB0, mod)['lam']
                    except Exception as e:
                        r['lam_g0'] = np.nan; r['note'] = repr(e)[:80]
                ext_rows.append(r)
            try:
                Wa = G1._bbox(a, sp, 55, a.shape)
                ev = G1.existence_evidence(X[Wa], sp, si, a[Wa], host_incl[Wa], None if N is None else N[Wa], TAB1, mod, base['cls'])
                ex_rows.append(dict(base, core=cn, core_ml=va, tree=ev.get('tree'), lam=ev.get('lam'), appl=ev.get('appl'), zh=ev.get('zh'), ref=nflag or 'ok'))
            except Exception as e:
                ex_rows.append(dict(base, core=cn, note=repr(e)[:80]))
        if cn == 'cut2d':
            continue
        # host compatibility scenarios (v8.1 steps 3-4)
        da = G1.edt(~a, sp)
        for k in org:                                              # location regions (scenario independent)
            if k not in loc_cache:
                loc_cache[k] = org[k]                              # rel_in is not used by interface g (no KB regions)
        ring = G1.dil(G, sp, 3.0) & ~G
        cont = {k: int((ring & m).sum()) for k, m in org.items() if k != hs}
        nb = max(cont, key=cont.get) if cont and max(cont.values()) > 0 else None
        if inv_cache.get('d') is None:
            eG = G1.edt(~G, sp); inv_cache['d'] = {k: float(eG[m].min()) for k, m in org.items() if k != hs and m.any()}; del eG
        dG = inv_cache['d']
        inv_cache['d'] = dG
        inv = min(dG, key=dG.get) if dG and min(dG.values()) <= 10.0 else None
        # interface g: the cancer type (local_inv / CT_OF) is not used
        for scen in ('excl', 'incl', 'leak', 'partial', 'missing', 'swallow', 'invade'):
            aa = a; band = None
            masks = {}
            for k, m in org.items():
                if k != hs:
                    masks[k] = [(m, 1.0), (m, 1.0)]
            o = org[hs]
            if scen == 'excl': masks[hs] = [(o, 1.0), (o | Gin, 1.0)]
            elif scen == 'incl': masks[hs] = [(o | Gin, 1.0), (o | Gin, 1.0)]
            elif scen == 'leak': masks[hs] = [(o, 1.0), (o | Gin | (G1.dil(o, sp, 6.0) & others), 1.0)]
            elif scen == 'partial':
                zz = np.nonzero(o.any(axis=tuple(k for k in range(3) if k != si)))[0]
                if len(zz) < 4: continue
                L_ = len(zz); s0 = int(rng.integers(0, max(1, int(0.7 * L_)))); cut = np.zeros(o.shape[si], bool); cut[zz[s0]:zz[min(L_ - 1, s0 + int(0.3 * L_))] + 1] = True
                shp = [1, 1, 1]; shp[si] = -1; om = o & ~cut.reshape(shp); masks[hs] = [(om, 1.0), (om | (Gin & ~cut.reshape(shp)), 1.0)]
            elif scen == 'missing': masks[hs] = []
            elif scen == 'swallow':
                if nb is None: continue
                masks[hs] = [(o, 1.0), (o, 1.0)]; masks[nb] = [(org[nb] | G, 1.0), (org[nb] | G, 1.0)]
            elif scen == 'invade':
                if inv is None: continue
                band = G1.dil(G, sp, 8.0) & org[inv]
                if band.sum() < 20: continue
                aa = a | band; masks[hs] = [(o, 1.0), (o | Gin, 1.0)]
            daa = da if aa is a else G1.edt(~aa, sp); naa = max(int(aa.sum()), 1)
            zone = {}
            for k, ml in masks.items():
                core, uni, mu = G1.zones(ml)
                zone[k] = [core, uni, mu]
            # interface g (H1): no KB region; in 'missing' the true host is simply absent from the candidates
            ks = [k for k in zone if zone[k][1] is not None]
            for i1 in range(len(ks)):
                for i2 in range(i1 + 1, len(ks)):
                    c = zone[ks[i1]][1] & zone[ks[i2]][1]
                    if c.any():
                        zone[ks[i1]][0] = zone[ks[i1]][0] & ~c; zone[ks[i2]][0] = zone[ks[i2]][0] & ~c
            locR = {k: (zone[hs][1] if (scen == 'missing' and k == hs) else loc_cache[k]) for k in ks}
            dd = {}
            for k in ks:
                core, theta, mu = zone[k]
                phi = HV.features(aa, core, theta, mu, sp, da=daa, kb=(scen == 'missing' and k == hs))
                phi['rel_in'] = float((aa & locR[k]).sum() / naa); dd[k] = phi['dist_mm']
                host_rows.append(dict(base, core=cn, scen=scen, cand=k, y=int(k == hs), win=1, comp=0, y2=int(scen == 'invade' and k == inv), **phi))
            for k in far:
                host_rows.append(dict(base, core=cn, scen=scen, cand=k, y=0, win=0, comp=0, y2=0, **HV.far_features(), rel_in=0.0))
            for k, m in ([] if True else org.items()):              # interface g: no kb:<neighbour> candidates
                if k == hs: continue
                th = slab(m)
                if k not in scen_rel_cache: scen_rel_cache[k] = rel_region(k, org, th, Acrop)
                rr = scen_rel_cache[k][0]
                th = rr if (rr is not None and rr.any()) else th
                if not th.any(): continue                          # fix 13: no overlap requirement (distance decides)
                phi = HV.features(aa, np.zeros(o.shape, bool), th, 0.5, sp, da=daa, kb=True)
                phi['rel_in'] = float((aa & th).sum() / naa)
                host_rows.append(dict(base, core=cn, scen=scen, cand='kb:' + k, y=0, win=1, comp=0, y2=0, **phi))
            for i1 in range(len(ks)):                              # interface g (H3): symmetric composites from KB adjacency only
                for i2 in range(i1 + 1, len(ks)):
                    k1, k2 = sorted((ks[i1], ks[i2]))
                    if dd.get(k1, 99) > 3.0 or dd.get(k2, 99) > 3.0 or frozenset((ent_of(k1), ent_of(k2))) not in ADJ: continue
                    c1, t1, m1 = zone[k1]; c2, t2, m2 = zone[k2]
                    z0 = np.zeros(o.shape, bool)
                    cu = (c1 if c1 is not None else z0) | (c2 if c2 is not None else z0)
                    phi = HV.features(aa, cu, t1 | t2, min(m1, m2), sp, da=daa, kb=False)
                    phi['dist_mm'] = min(dd[k1], dd[k2]); phi['ldist'] = float(np.log1p(phi['dist_mm']))
                    phi['rel_in'] = 0.0
                    host_rows.append(dict(base, core=cn, scen=scen, cand=f'{k1}+{k2}', y=int(hs in (k1, k2)), win=1, comp=1,
                                          y2=int(scen == 'invade' and inv in (k1, k2)), **phi))
    return ext_rows, ex_rows, host_rows


def slab_fn(si, sp):
    def slab(m, margin=25.0):
        zz = np.nonzero(m.any(axis=tuple(k for k in range(3) if k != si)))[0]
        out = np.zeros(m.shape, bool)
        if len(zz) == 0: return out
        q = int(np.ceil(margin / sp[si])); lo, hi = max(0, zz[0] - q), min(m.shape[si], zz[-1] + 1 + q)
        sl = [slice(None)] * 3; sl[si] = slice(lo, hi); out[tuple(sl)] = True; return out
    return slab


def tasks(N):
    """the training-set scans (decision_s1/lesions_d4) of the five collections, sorted; N = max per collection (0 = all)"""
    les = pd.read_csv(os.path.join(PTH.ledger_dir(), 'decision_s1', 'lesions_d4', 'lesions.csv'), usecols=['ds', 'case'], low_memory=False)
    les['case'] = les.case.astype(str); t = []
    for ds in SETS:
        cs = sorted(les[les.ds == ds].case.unique())
        cs = cs[:N] if N else cs
        t += [(ds, f'{R2}/{ds}/labels/{c}_seg.nii.gz') for c in cs if os.path.exists(f'{R2}/{ds}/labels/{c}_seg.nii.gz')]
    return [x for i, x in enumerate(t) if i % SN == SI]


def out(name, rows):
    if not rows: return
    f = f'{O}/{name}{SUF}.csv'; df = pd.DataFrame(rows)
    if os.path.exists(f):
        cols = list(pd.read_csv(f, nrows=0).columns)
        if set(df.columns) - set(cols):
            pd.concat([pd.read_csv(f), df], ignore_index=True).to_csv(f, index=False); return
        df = df.reindex(columns=cols)
    df.to_csv(f, mode='a', header=not os.path.exists(f), index=False)


if __name__ == '__main__':
    N = int(sys.argv[1]); bud = float(sys.argv[2]) if len(sys.argv) > 2 else 120; t0 = time.time()
    import glob
    done = set()
    for f in glob.glob(f'{O}/done*.txt'): done |= set(open(f).read().split())
    for ds, lf in tasks(N):
        key = ds + '/' + os.path.basename(lf)
        if key in done: continue
        if time.time() - t0 > bud: break
        k = 0
        if os.path.exists(IP):
            r0, _, k0 = open(IP).read().strip().partition('|'); k = int(k0 or 1) if r0 == key else 0
        if k >= 2:
            open(f'{O}/done{SUF}.txt', 'a').write(key + ' \n'); out('notes', [dict(key=key, note='timeout')]); os.remove(IP); continue
        open(IP, 'w').write(f'{key}|{k + 1}')
        try:
            r = work(ds, lf)
            if r is None: out('notes', [dict(key=key, note='skip')])
            else: out('extent_rows', r[0]); out('exist_rows', r[1]); out('host_rows', r[2])
        except Exception:
            import traceback; out('notes', [dict(key=key, note=traceback.format_exc()[-300:].replace('\n', ' | '))])
        open(f'{O}/done{SUF}.txt', 'a').write(key + '\n'); os.remove(IP)
        print(ds, round(time.time() - t0), flush=True)
