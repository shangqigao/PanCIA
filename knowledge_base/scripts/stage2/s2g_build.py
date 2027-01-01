"""S6 of claude/stage2_interface_g_S6_plan_2026-12-05.md (decided 6 Dec: D1 real accepted T groups, D3 real normalised q, D4 true-host
point mass with 'host unknown' when 2g has no candidate of the true entity): spatial-prior training samples for interface g.

Per training scan (the 838 of decision_s1/lesions_d4; v3 and the tumour-free reference are not used) and agent setting (BP, VT, BP+VT):
  lesions   the groups ACCEPTED in detection mode by S0+ (ID out-of-fold decision table) whose group truth is T (strict); each is built by
            interface_g.group_lesion, the function Stage1G.series uses at inference (members, xi = outline, q, host set), so the fit sees
            the inference geometry
  host      the TRUE host (training only; inference mixes over the credible set): the expert tumour components the outline overlaps; their
            true host entities as in H8 (s2g_host_validate: expert organ with the most 3 mm-ring contact for collections with organ labels,
            + uterus / cervix / node for Cervix and prostate / node for Prostate; the site organ for Breast, Bladder, Colon, Lung_00);
            mapped to the 2g key among the host module's alternatives whose entity is true (highest P breaks ties). None (no expert
            contact, or 2g has no candidate of the true entity) -> host unknown (in_h = 0), as at inference without a host
  window    one per scan x setting: the outlines and the overlapped expert components, + 61 mm, united with the true hosts' territory boxes;
            organs on the window exactly as run._solve_window (territories, tissue classes bg, inner depths)
  voxels    within 60 mm of a member or in a lesion's true-host territory: expert tumour <= 2000 and other <= 6000, weights count / sampled
  per voxel t (expert tumour, any component), d_anchor, in_h (any lesion), ns, n1 (coupling), w; per voxel x lesion: q (frozen ID curve),
            mL (member index, -1 outside; with meta pL the fit recomputes q under the LOSO curves), sd, dtp, in_h / in_o / dep_h / dep_o
            for the lesion's true host
  r_rows    per lesion: the farthest overlapped expert-tumour voxel from its members (mm)
            20 Dec: also thin (relative thickness of the lesion's outline, thick.thin_map; basis g2) per voxel x lesion and vox (the flat
            index of the sampled voxel in the window of meta). The sampling is unchanged (same seed, same draws), so every other
            column equals the 6 Dec build
Outputs: clinical/PanCIA_outputs/stage2/<G_SAMPLES, default g_samples>/{samples/<ds>__<case>__<setting>.npz, r_rows*.csv, hosts*.csv,
         notes*.csv, done*.txt}
Usage: [G_SAMPLES=g_samples2] [SHARD=i/n] python s2g_build.py [--only Kidney_Tumor_00] [--max N]   (resumable)"""
import os, sys, json, time, zlib, argparse, traceback
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb import KnowledgeBase, grounding_g1 as G1                                     # noqa: E402
from pancia_kb.stage2 import paths, expert as EX, features as F, run as RN, interface_g as IG, host_g as HG, thick as TH   # noqa: E402
import s2g_host_validate as HV                                                              # noqa: E402  (truth definitions of H8)

N_T, N_B, R_MAX = 2000, 6000, 60.0
RUN = HV.RUN
SETTINGS = IG.SETTINGS
COLS = ('t', 'd_anchor', 'in_h', 'ns', 'n1', 'w')
LCOLS = ('qL', 'mL', 'sdL', 'dtpL', 'ihL', 'ioL', 'dhL', 'doL', 'thinL')


def expert(ds, case, shape):
    """expert label map (as read) and tumour components on the tumour bounding box (+ pad) to keep memory low"""
    lab = EX._read_labels(os.path.join(paths.root('R2Seg'), ds, 'labels', case + '_seg.nii.gz'))
    if lab.shape != shape: return None
    ap = EX.APPEARANCE[ds]; T = np.isin(lab, ap['tumour'])
    if not T.any(): return None
    bb = tuple(slice(max(o.start - 8, 0), min(o.stop + 8, n)) for o, n in zip(ndimage.find_objects(T.view(np.uint8))[0], shape))
    lbT, n = ndimage.label(T[bb], structure=IG.STRUCT26)
    return dict(lab=lab, bb=bb, lbT=lbT, n=n, ap=ap)


def on_box(E, sl):
    """expert tumour component labels of E on box sl (zeros outside the tumour box)"""
    out = np.zeros(tuple(s.stop - s.start for s in sl), np.int32)
    lo = [max(a.start, b.start) for a, b in zip(sl, E['bb'])]; hi = [min(a.stop, b.stop) for a, b in zip(sl, E['bb'])]
    if all(l < h for l, h in zip(lo, hi)):
        out[tuple(slice(l - a.start, h - a.start) for l, h, a in zip(lo, hi, sl))] = \
            E['lbT'][tuple(slice(l - b.start, h - b.start) for l, h, b in zip(lo, hi, E['bb']))]
    return out


def truth_of(ds, E, xi, sp):
    """(truth entity set or None, overlapped component ids, their box) for one outline"""
    ids = np.unique(on_box(E, xi.sl)[xi.crop]); ids = [int(i) for i in ids if i > 0]
    if not ids: return None, [], None
    obs = ndimage.find_objects(E['lbT'])
    box = RN.box_union([tuple(slice(s.start + b.start, s.stop + b.start) for s, b in zip(obs[i - 1], E['bb'])) for i in ids], E['lab'].shape)
    orgs = E['ap']['organs']
    if not orgs: return set(HV.SITE_TRUTH[ds]), ids, box
    w = F.pad_box(box, sp, 4.0, E['lab'].shape); G = np.isin(on_box(E, w), ids)
    ring = G1.dil(G, sp, 3.0) & ~G; labw = E['lab'][w]
    cnt = {k: int((ring & np.isin(labw, v)).sum()) for k, v in orgs.items()}
    k = max(cnt, key=cnt.get)
    if cnt[k] == 0: return None, ids, box
    return set(HV.ORG_ENT.get(k, {k})) | HV.EXTRA.get(ds, set()), ids, box


def true_key(truth, h, organs):
    if not truth: return None
    cand = [(p, k) for k, p in h['P'].items() if k not in h['comp'] and HV._ent(k, organs) in truth]
    return max(cand)[1] if cand else None


def build(kb, ds, case, cands, groups, curve, beta, O, rng):
    S = paths.root('R2Seg_Seg'); bimg = nib.load(os.path.join(S, 'BiomedParse', ds, case + '_tumor.nii.gz')); shape = bimg.shape[:3]
    sp = np.array(bimg.header.get_zooms()[:3], float); vml = float(np.prod(sp)) / 1000.0
    E = expert(ds, case, shape)
    if E is None: return [], [], 'no expert tumour or grid mismatch'
    thick, ax = F.acq_axis(sp, IG.G4.slice_axis(bimg.affine, sp))
    B = np.asanyarray(bimg.dataobj) > 0; V = np.asanyarray(nib.load(os.path.join(S, 'VoxTell', ds, case + '_tumor.nii.gz')).dataobj) > 0
    organs, meta = IG.whole_organs(kb, ds, case, shape)
    rrows, hrows = [], []
    for setting in SETTINGS:
        acc = groups[(groups['mode'] == setting)]
        cs = cands[cands['mode'] == setting].merge(acc[['group']], on='group')
        if cs.empty: continue
        M = {'BP': B, 'VT': V, 'BP+VT': B | V}[setting]
        lb, n = ndimage.label(M, structure=IG.STRUCT26); obs = ndimage.find_objects(lb)
        Ls = []
        for gid, gr in cs.groupby('group'):
            L, _, h = IG.group_lesion(gid, gr, lb, obs, shape, sp, organs, curve, beta, vml, case)
            if L is None: continue
            truth, ids, box = truth_of(ds, E, L['xi'], sp)
            hk = true_key(truth, h, organs)
            note = 'no expert overlap' if not ids else ('no host contact' if truth is None else ('true host not a 2g candidate' if hk is None else ''))
            L.update(true_host=hk, comp_box=box, comp_ids=ids)
            hrows.append(dict(ds=ds, case=case, setting=setting, group=gid, n_members=len(L['members']), truth='|'.join(sorted(truth or [])),
                              true_key=hk or '', in_S=int(hk in L['S']) if hk else 0, h_map=L['h_map'], note=note))
            Ls.append(L)
        del lb, obs
        if Ls: build_window(ds, case, setting, Ls, organs, E, sp, ax, shape, O, rng, rrows)
    return rrows, hrows, None


def build_window(ds, case, setting, Ls, organs, E, sp, ax, shape, O, rng, rrows):
    boxes = [L['xi'].sl for L in Ls] + [L['comp_box'] for L in Ls if L['comp_box'] is not None]
    W = F.pad_box(RN.box_union(boxes, shape), sp, R_MAX + 1.0, shape)
    W = RN.box_union([W] + [organs[L['true_host']]['theta'].sl for L in Ls if L['true_host']], shape)
    sh = tuple(s.stop - s.start for s in W)
    # organ inputs as run._solve_window + prior.host_inputs (every 2g organ is a tissue class; no KB regions; no composites here), in a
    # memory-lean form: in_o = union of the other territories minus the host's, dep_o = the largest inner depth over all organs (equal to
    # the max over the other organs wherever in_o = 1, since the host's inner depth is 0 outside its territory; checked against
    # prior.host_inputs on liver and node windows, 6 Dec: identical basis)
    U = np.zeros(sh, bool); dmax = np.zeros(sh, np.float32); hosts = {L['true_host'] for L in Ls if L['true_host']}; th_h, dep_h = {}, {}
    for k, o in organs.items():
        th = RN.win(o['theta'], W)
        if not th.any(): continue
        U |= th; d = F.inner_depth(th, sp); np.maximum(dmax, d, out=dmax)
        if k in hosts: th_h[k] = th; dep_h[k] = d
    Tw = on_box(E, W) > 0
    # sampling first (members, true-host territories), then each lesion's inputs are read at the sampled voxels only (memory)
    A = np.zeros(sh, bool); inh = np.zeros(sh, bool)
    for L in Ls:
        for a in L['anchors']: A |= RN.win(a, W)
        if L['true_host'] in th_h: inh |= th_h[L['true_host']]
    da = F.edt(A, sp); R = (da <= R_MAX) | inh
    takes, ws, ts = [], [], []
    for lab_, nmax in ((True, N_T), (False, N_B)):
        idx = np.flatnonzero((R & (Tw == lab_)).ravel())
        if len(idx) == 0: continue
        take = idx if len(idx) <= nmax else rng.choice(idx, nmax, replace=False)
        takes.append(take); ws.append(np.full(len(take), len(idx) / len(take), np.float32)); ts.append(np.full(len(take), lab_, np.int8))
    if not takes: return
    tk = np.concatenate(takes); del R
    ns, n1 = EX.neighbour_sums(Tw, sp)
    arr = dict(t=np.concatenate(ts), w=np.concatenate(ws), d_anchor=da.ravel()[tk].astype(np.float32), in_h=inh.ravel()[tk].astype(np.float32),
               ns=ns.ravel()[tk], n1=n1.ravel()[tk], vox=tk.astype(np.int64))
    del ns, n1, da
    cols = {k: [] for k in LCOLS}; at = lambda x: np.asarray(x).ravel()[tk]
    for L in Ls:
        q = RN.win(L['q'], W, np.float32); xi = RN.win(L['xi'], W); mL = np.full(sh, -1, np.int8); Am = np.zeros(sh, bool)
        for i, a in enumerate(L['anchors']):
            m = RN.win(a, W); mL[m] = i; Am |= m
        hk = L['true_host'] if L['true_host'] in th_h else None
        ih = th_h[hk] if hk else np.zeros(sh, bool); io = U & ~ih
        dh = dep_h[hk] if hk else np.zeros(sh, np.float32)
        for k, v in (('qL', q), ('mL', mL), ('sdL', F.signed_distance(xi, sp)), ('dtpL', F.through_plane_distance(xi, sp, ax)), ('ihL', ih),
                     ('ioL', io), ('dhL', dh), ('doL', dmax), ('thinL', TH.thin_map(xi, sp))):
            cols[k].append(at(v))
        G = np.isin(on_box(E, W), L['comp_ids']) if L['comp_ids'] else np.zeros(sh, bool)
        if G.any():
            rrows.append(dict(ds=ds, case=f'{case}__{setting}', group=L['group'], far_mm=float(F.edt(Am, sp)[G].max()),
                              anchor_ml=float(Am.sum() * np.prod(sp) / 1000), G_ml=float(G.sum() * np.prod(sp) / 1000), n_anchors=len(L['anchors'])))
    J = len(Ls)
    for k in LCOLS:
        arr[k] = np.stack(cols[k], 1).astype(np.int8 if k == 'mL' else np.float32)
    meta = dict(ds=ds, case=case, setting=setting, basis='g', n_lesions=J, groups=[str(L['group']) for L in Ls], pL=[L['p_raw'] for L in Ls],
                true_host=[L['true_host'] for L in Ls], window=[[s.start, s.stop] for s in W], negative=False)
    np.savez_compressed(os.path.join(O, 'samples', f'{ds}__{case}__{setting}.npz'), meta=json.dumps(meta), **arr)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default=None); ap.add_argument('--max', type=int, default=0)
    a = ap.parse_args()
    SH = os.environ.get('SHARD'); SI, SN = (int(x) for x in SH.split('/')) if SH else (0, 1); SUF = f'_s{SI}' if SH else ''
    O = paths.out_dir(os.environ.get('G_SAMPLES', 'g_samples')); os.makedirs(os.path.join(O, 'samples'), exist_ok=True)
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base'))
    c = pd.read_csv(os.path.join(RUN, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(RUN, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    g = g[(g.tumour_free.astype(str) != 'True') & (g.dec_det == 'accepted') & (g.truth == 'T')]
    les = pd.read_csv(os.path.join(paths.ledger_dir(), 'decision_s1', 'lesions_d4', 'lesions.csv'), usecols=['ds', 'case'], low_memory=False)
    les['case'] = les.case.astype(str); scans = sorted(set(zip(les.ds, les.case)))
    if a.only: scans = [s for s in scans if s[0] in a.only.split(',')]
    scans = [s for i, s in enumerate(scans) if i % SN == SI]
    if a.max: scans = scans[:a.max]
    curve = IG.load_curve('ID'); beta = HG.load_beta()
    done = set()
    for f in os.listdir(O):
        if f.startswith('done'): done |= set(open(os.path.join(O, f)).read().split())
    t0 = time.time()
    for k, (ds, case) in enumerate(scans):
        key = f'{ds}/{case}'
        if key in done: continue
        gg = g[(g.ds == ds) & (g.case == case)]
        note = None
        try:
            if gg.empty: note = 'no accepted T group'
            else:
                rng = np.random.default_rng(zlib.crc32((ds + case + 's2g').encode()))
                rr, hr, note = build(kb, ds, case, c[(c.ds == ds) & (c.case == case)], gg, curve, beta, O, rng)
                for nm, rows in (('r_rows', rr), ('hosts', hr)):
                    if rows:
                        f = os.path.join(O, f'{nm}{SUF}.csv'); pd.DataFrame(rows).to_csv(f, mode='a', index=False, header=not os.path.exists(f))
        except Exception:
            note = 'error ' + traceback.format_exc()[-400:].replace('\n', ' | ')
        if note:
            f = os.path.join(O, f'notes{SUF}.csv'); pd.DataFrame([dict(key=key, note=note)]).to_csv(f, mode='a', index=False, header=not os.path.exists(f))
        open(os.path.join(O, f'done{SUF}.txt'), 'a').write(key + '\n')
        print(f'{k + 1}/{len(scans)} {key} {time.time() - t0:.0f}s {note or ""}', flush=True)


if __name__ == '__main__':
    main()
