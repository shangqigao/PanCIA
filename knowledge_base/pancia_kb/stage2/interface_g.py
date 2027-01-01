"""Stage 1 (frozen S0+, new design) -> stage-2 inputs, "interface g" (S4 of claude/stage2_interface_g_plan_2026-12-05.md; definitions in
claude/stage2_model_review_for_new_stage1_2026-12-03.md). Agent-agnostic, cancer-type-free; the v8.6 path (interface.py) is unchanged.

Per scan and agent setting (BP, VT, BP+VT = voxel union of the two raw masks):
  members   26-connected components >= 0.05 ml of the setting's raw mask, numbered as step 4g (cid = label index); a stage-1 decision
            table (cands: ds, case, mode, cid, group, p; groups: ds, case, mode, group, dec_det, dec_scr) says which fragment groups are
            accepted (mode 'det' or 'scr'); only accepted groups are passed (tumour-free scans too: deployment does not know)
  xi_L      the group outline = union of its members (the 'anchor' role: R_L = xi (+) r; Z_L = components of p >= 1/2 meeting it)
  q         q_v = p~_c / max_{c' in g} p~_c' on member c (p~ = the frozen calibration curve of the route, s2g_calibrate.py), 0 elsewhere
  host      pancia_kb.stage2.host_g on the outline: P(h | L) over origins, credible set at alpha 0.05 (composites '<a>+<b>' between the
            best origin and its KB-adjacent neighbours), renormalised over S. Option 4 (user 5 Dec): S (with composites) sets the region
            R_L and the report (S, S_P); PhL, used by the spatial prior pi and the tumour nu prior, maps each composite to its
            better-scoring single organ
  organs    whole organs of step 2g exactly as step 4g builds them (usable organs, has_part wholes, same-entity contested regions in the
            core; the g3 node yielding to every usable territory), plus every composite named by a credible set (territory = union;
            bg False: not a tissue class); kb False everywhere (no KB regions)
The output dicts have the keys of interface.Stage1.series, so run.solve_cluster / stride_cluster are reused."""
import os, sys, json
import numpy as np
import nibabel as nib
from scipy import ndimage
from . import paths, features as F, run as RN, host_g as HG, nuprior as NP
from .sequence import classify as classify_seq

_S1 = os.path.join(paths.kb_dir(), 'scripts', 'stage1')
if _S1 not in sys.path: sys.path.insert(0, _S1)
import s1_graph_v3 as G4          # noqa: E402  (whole_of, category, unpack_bx, box_of, slice_axis, EXCL_FLAGS: the same code as step 4g)

NODE = 'pelvic_reproductive_unresolved'
STRUCT26 = np.ones((3, 3, 3), bool)
SETTINGS = ('BP', 'VT', 'BP+VT')


def apply_curve(curve, p):
    return np.interp(np.asarray(p, float), curve['x'], curve['y'])


def load_curve(route, held_out_site=None):
    D = os.path.join(paths.ledger_dir(), 'decision_s1', 'frozen', 'calibration')
    if held_out_site:
        return json.load(open(os.path.join(D, f'{route}_loso.json')))[held_out_site]
    return json.load(open(os.path.join(D, f'{route}.json')))['curve']


def whole_organs(kb, ds, case, shape):
    """step-2g anatomy -> whole organs as step 4g (s1_graph_v3.one) builds them, on the full grid.
    Returns (organs {key: dict(core, theta, mu, ents)} with Patch masks, meta). The node core = territory = yielded node."""
    js = os.path.join(G4.ANAT, ds, case + '.json')
    meta = json.load(open(js)); z = np.load(os.path.join(G4.ANAT, ds, case + '.npz')); off = meta.get('offset') or [0, 0, 0]
    crop = tuple(slice(0, n) for n in shape)
    usable = [o for o in meta['organs'] if o['mu'] > 0 and not any(f.split(':')[0].split(' ')[0] in G4.EXCL_FLAGS for f in o['flags'])]
    W_core, W_terr, W_ent, W_mu, hk = {}, {}, {}, {}, {}
    for o in usable:
        wk = G4.whole_of(kb, o['entity']) + ('_' + o['side'] if o['side'] else '')
        hk[o['entity'] + ('_' + o['side'] if o['side'] else '')] = (o, wk)
        c = G4.unpack_bx(z, f"o{o['i']}_core", off, crop); t = G4.unpack_bx(z, f"o{o['i']}_terr", off, crop)
        if c is not None: W_core[wk] = (W_core[wk] | c) if wk in W_core else c
        if t is not None: W_terr[wk] = (W_terr[wk] | t) if wk in W_terr else t
        W_ent[wk] = G4.whole_of(kb, o['entity']); W_mu[wk] = max(W_mu.get(wk, 0.0), float(o['mu']))
    node = G4.unpack_bx(z, 'u0_core', off, crop)
    if node is not None:                                               # G-j: the node yields to every usable organ territory
        nm_ = node.m.copy()
        for t in W_terr.values(): nm_ &= ~t.win(node.sl)
        node = G4.Bx(node.sl, nm_, shape) if nm_.any() else None
    tc = {}
    def terr_of(name):
        if name not in tc:
            o = hk[name][0]; tc[name] = G4.unpack_bx(z, f"o{o['i']}_terr", off, crop)
        return tc[name]
    for p in meta['pairs']:                                            # same entity / same whole organ: contested voxels join its core
        if p['a'] not in hk or p['b'] not in hk: continue
        (oa, wa), (ob, wb) = hk[p['a']], hk[p['b']]
        if not (G4.category(kb, oa['entity'], ob['entity']) == 'same_entity' or wa == wb): continue
        ta, tb = terr_of(p['a']), terr_of(p['b'])
        if ta is None or tb is None: continue
        lo = [max(a.start, b.start) for a, b in zip(ta.sl, tb.sl)]; hi = [min(a.stop, b.stop) for a, b in zip(ta.sl, tb.sl)]
        if any(l >= h for l, h in zip(lo, hi)): continue
        w_ = tuple(slice(l, h) for l, h in zip(lo, hi)); mm = ta.win(w_) & tb.win(w_)
        if mm.any(): W_core[wa] = (W_core[wa] | G4.Bx(w_, mm, shape)) if wa in W_core else G4.Bx(w_, mm, shape)
    P_ = lambda b: RN.Patch(b.sl, b.m) if b is not None else None
    organs = {k: dict(core=P_(W_core.get(k)), theta=P_(t), mu=W_mu[k], ents=[W_ent[k]]) for k, t in W_terr.items()}
    if node is not None:
        un = meta.get('unresolved') or {}
        organs[NODE] = dict(core=P_(node), theta=P_(node), mu=1.0, ents=list(un.get('entities') or []))
    return organs, meta


def _union_patch(objs, shape):
    sl = RN.box_union([o.sl for o in objs], shape); out = np.zeros(tuple(s.stop - s.start for s in sl), bool)
    for o in objs: out |= RN.win(o, sl)
    return RN.Patch(sl, out)


def group_lesion(gid, gr, lb, obs, shape, sp, organs, curve, beta, vml, case=None):
    """one accepted group -> the stage-2 lesion dict (shared by Stage1G.series and the S6 fit builder s2g_build.py, so that the fit
    sees exactly the inference geometry). gr: the group's cands rows (cid, p); lb, obs: 26-connected labels of the setting's raw mask
    and their boxes. Returns (lesion or None, checks, host_set result)."""
    mem, checks = [], []
    for cid in gr.cid.astype(int):
        ob = obs[cid - 1] if 0 < cid <= len(obs) else None
        if ob is None: checks.append(dict(case=case, group=gid, cid=cid, note='cid not found')); continue
        m = lb[ob] == cid; mem.append(RN.Patch(ob, m))
        checks.append(dict(case=case, group=gid, cid=cid, ml=round(float(m.sum()) * vml, 4)))
    if not mem: return None, checks, None
    pc = apply_curve(curve, gr.p.to_numpy()); qn = pc / max(float(pc.max()), 1e-12)
    xi = _union_patch(mem, shape); qv = np.zeros(xi.crop.shape, np.float32)
    for m, v in zip(mem, qn): qv = np.maximum(qv, RN.win(m, xi.sl).astype(np.float32) * float(v))
    h = HG.host_set(xi, organs, sp, shape, beta)
    mapk = h['map']
    # option 4 (user 5 Dec): a composite widens the credible set and the region R_L (S keeps it), but the spatial prior and
    # the nu prior (PhL) use its better-scoring single organ only, so the prior does not grow into the neighbour
    prior = {}
    for k, w in h['PS'].items():
        kk = max(h['comp'][k], key=lambda x: HG.score(h['phi'][x], beta)) if k in h['comp'] else k
        prior[kk] = prior.get(kk, 0.0) + w
    L = dict(key=f'g{gid}', group=gid, members=[int(x) for x in gr.cid], anchors=mem, q=RN.Patch(xi.sl, qv), xi=xi,
             PhL=prior, S=list(h['S']), S_names=list(h['S']), S_P=dict(h['PS']), h_map=mapk or 'unknown', host_P=h['P'],
             tum_cls=NP.tissue_of(mapk.split('+')[0]) if mapk else None, p_raw=[float(x) for x in gr.p],
             p_cal=[float(x) for x in pc], q_member=[float(x) for x in qn])
    return L, checks, h


class Stage1G:
    def __init__(self, kb, cands, groups, curve, beta, setting, mode='det'):
        assert setting in SETTINGS and mode in ('det', 'scr')
        self.kb, self.curve, self.beta, self.setting, self.mode = kb, curve, beta, setting, mode
        c = cands[cands['mode'] == setting].copy(); g = groups[groups['mode'] == setting].copy()
        for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
        acc = g[g[f'dec_{mode}'] == 'accepted'][['ds', 'case', 'group']]
        self.c = c.merge(acc, on=['ds', 'case', 'group'])

    def series(self, ds, case, load_image=True):
        S = paths.root('R2Seg_Seg'); R = paths.root('R2Seg')
        bimg = nib.load(os.path.join(S, 'BiomedParse', ds, case + '_tumor.nii.gz')); shape = bimg.shape[:3]
        sp = np.array(bimg.header.get_zooms()[:3], float); vml = float(np.prod(sp)) / 1000.0
        B = np.asanyarray(bimg.dataobj) > 0; V = np.asanyarray(nib.load(os.path.join(S, 'VoxTell', ds, case + '_tumor.nii.gz')).dataobj) > 0
        M = {'BP': B, 'VT': V, 'BP+VT': B | V}[self.setting]; del B, V
        lb, n = ndimage.label(M, structure=STRUCT26); obs = ndimage.find_objects(lb)
        organs, meta = whole_organs(self.kb, ds, case, shape)
        rows = self.c[(self.c.ds == ds) & (self.c.case == str(case))]
        lesions, checks, comps = [], [], {}
        for gid, gr in rows.groupby('group'):
            L, ch, h = group_lesion(gid, gr, lb, obs, shape, sp, organs, self.curve, self.beta, vml, case)
            checks += ch
            if L is None: continue
            for ck, (a, b) in h['comp'].items():
                if ck in h['S'] and ck not in comps: comps[ck] = (a, b)
            lesions.append(L)
        orgs = {k: dict(theta=o['theta'], kb=False, bg=True, name=k, mu=o['mu'], cls=NP.tissue_of(k)) for k, o in organs.items()}
        for ck, (a, b) in comps.items():                               # composite hosts: union territory, not a tissue class
            orgs[ck] = dict(theta=_union_patch([organs[a]['theta'], organs[b]['theta']], shape), kb=False, bg=False, name=ck,
                            mu=min(organs[a]['mu'], organs[b]['mu']), cls=None)
        out = dict(rel=f'{ds}/{case}', kb=self.kb, led=None, cr=None, aff=bimg.affine, shape=shape, sp=sp, mod=meta.get('modality', 'CT'),
                   lesions=lesions, organs=orgs, checks=checks, insufficient=False, setting=self.setting, mode=self.mode)
        si = G4.slice_axis(bimg.affine, sp); out['si'] = si
        if load_image:
            img = nib.load(os.path.join(R, ds, 'images', case + '.nii.gz'))
            X = np.asanyarray(img.dataobj); X = np.asarray(X[..., 0] if X.ndim == 4 else X, np.float32)
            mod = out['mod']; thick, ax = F.acq_axis(sp, si)
            cen, scl = F.norm_params(X, mod, F.body_mask(X, mod, ax) if mod == 'MR' else None)
            seq, why = classify_seq({}, mod)
            out.update(X=X, cen=cen, scl=scl, thick=thick, ax=ax, body=RN.Patch.from_full(F.region_body(X, mod, ax)), seq=seq,
                       seq_reason=why, series_description=None)
        return out
