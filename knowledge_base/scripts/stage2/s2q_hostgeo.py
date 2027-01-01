"""Stage 2, credibility of the outline (27 Dec 2026): geometry of every accepted group RELATIVE TO ITS CREDIBLE HOST SET, as label-free
predictors of g_in / g_out (how much of the outline is tumour, how much of the tumour is in the outline). No image is read; no organ type is
used as an input. For each host h of the lesion's credible set S_L (a single organ or a composite 'a+b'; territory = union of the organs'
territories) the outline xi is described by
  lvr        log(volume of xi / volume of the host territory)
  occ        share of the host territory covered by xi
  in_share   share of xi inside the host territory
  rel_thick  thickness of xi / thickness of the host (thickness = 2 x largest inscribed distance)
  rel_depth  mean depth of xi's voxels inside the host / largest depth of the host;  rel_depth_max: the deepest voxel
  border     share of xi's voxels inside the host that lie within 3 mm of the host border
  out_mm     mean distance from the host of xi's voxels outside it (0 if none)
and the features are (a) the S_P-weighted mean over the host set (prefix w_), (b) the values for the most probable host (prefix top_);
plus n_hosts, the largest host probability and the entropy of the host probabilities.
One row per (scan, setting, accepted group); training scans; resumable.   python s2q_hostgeo.py --route ID [--part 0 --parts 2]"""
import os, sys, json, glob, time, argparse
K0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, K0); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage
FEATS = ('lvr', 'occ', 'in_share', 'rel_thick', 'rel_depth', 'rel_depth_max', 'border', 'out_mm'); MAXVOX = 6e6


def host_features(xi, parts, sp):
    """xi: Patch of the outline; parts: Patches of the organ territories forming the host; sp: voxel size (mm)"""
    sls = [xi.sl] + [p.sl for p in parts if p is not None and p.any()]
    if len(sls) < 2 or not xi.any(): return None
    lo = [min(s[a].start for s in sls) for a in range(3)]; hi = [max(s[a].stop for s in sls) for a in range(3)]; shp = tuple(h - l for l, h in zip(lo, hi))
    put = lambda P: tuple(slice(P.sl[a].start - lo[a], P.sl[a].stop - lo[a]) for a in range(3))
    X = np.zeros(shp, bool); X[put(xi)] = np.asarray(xi.crop, bool); H = np.zeros(shp, bool)
    for p in parts:
        if p is not None and p.any(): H[put(p)] |= np.asarray(p.crop, bool)
    sp = np.asarray(sp, float); vx, vh = int(X.sum()), int(H.sum())
    if vx == 0 or vh == 0: return None
    thick_x = 2.0 * float(ndimage.distance_transform_edt(np.pad(X[put(xi)], 1), sampling=sp).max())          # at full resolution, on the outline's own box
    st = [1, 1, 1]
    while X.size / np.prod(st) > MAXVOX:                                                                    # large hosts: coarser grid for the distances only
        a = int(np.argmin(sp * np.array(st))); st[a] *= 2
    Xs = X[::st[0], ::st[1], ::st[2]]; Hs = H[::st[0], ::st[1], ::st[2]]; sps = sp * np.array(st)
    dH = ndimage.distance_transform_edt(np.pad(Hs, 1), sampling=sps)[1:-1, 1:-1, 1:-1]; dmax = float(dH.max()); ins = Xs & Hs; out = Xs & ~Hs
    f = dict(lvr=float(np.log(vx / vh)), occ=float((X & H).sum() / vh), in_share=float((X & H).sum() / vx), rel_thick=float(thick_x / max(2.0 * dmax, 1e-6)),
             rel_depth=float(dH[ins].mean() / max(dmax, 1e-6)) if ins.any() else 0.0, rel_depth_max=float(dH[ins].max() / max(dmax, 1e-6)) if ins.any() else 0.0,
             border=float((dH[ins] <= 3.0).mean()) if ins.any() else 1.0, out_mm=float(ndimage.distance_transform_edt(~Hs, sampling=sps)[out].mean()) if out.any() else 0.0)
    return f


def lesion_row(L, organs, sp):
    SP = {h: float(p) for h, p in L['S_P'].items() if p > 0}
    if not SP: return None
    tot = sum(SP.values()); top = max(SP, key=SP.get); per = {}
    for h in SP:
        f = host_features(L['xi'], [organs[o]['theta'] for o in h.split('+') if o in organs], sp)
        if f is not None: per[h] = f
    if not per: return None
    wt = sum(SP[h] for h in per); pr = np.array([SP[h] / tot for h in SP]); r = dict(n_hosts=len(SP), sp_max=float(SP[top] / tot), sp_entropy=float(-(pr * np.log(pr)).sum()), top_host_ok=int(top in per))
    for k in FEATS:
        r['w_' + k] = float(sum(SP[h] * per[h][k] for h in per) / wt); r['top_' + k] = float(per[top][k]) if top in per else float('nan')
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', default='ID'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--budget', type=float, default=1e9); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--source', default='training', help='training (default), v3, v3tf: pancia_kb/stage2/sources.py'); a = ap.parse_args()
    import pandas as pd
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import bwin as BW, paths, interface_g as IG, host_g as HG, expert as EX, sources as SO
    ext = a.source != 'training'; O = paths.out_dir('credibility'); outp = os.path.join(O, f'{SO.hostgeo_tag(a.source, a.route)}.part{a.part}.jsonl'); t00 = time.time()
    done = {json.loads(l)['scan'] for l in open(outp)} if os.path.exists(outp) else set(); train = set()
    for f in glob.glob(os.path.join(paths.out_dir('lprior', 'cache'), f'done_{a.route}*.txt')): train |= set(open(f).read().split())       # the training scans (as s2s_fit)
    R_ = os.path.join(BW.LED(), BW.RUNS[a.route]); c = pd.read_csv(os.path.join(R_, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(R_, 'groups.csv'), low_memory=False)
    for x_ in (c, g): x_['case'] = x_.case.astype(str); x_['group'] = x_.group.astype(str)
    if ext:          # another set of scans: its own stage-1 tables, every scan with an accepted group
        c, g = SO.tables(a.source, a.route); tfm = g.tumour_free.astype(str) == 'True'; acc = g[(g.dec_det == 'accepted') & (tfm if SO.tumour_free(a.source) else ~tfm)]; scans = sorted({f'{d}/{k}' for d, k in zip(acc.ds, acc.case)})
    else: acc = g[(g.dec_det == 'accepted') & (g.tumour_free.astype(str) != 'True')]; scans = sorted({f'{d}/{k}' for d, k in zip(acc.ds, acc.case)} & train)
    scans = [s for i, s in enumerate(scans) if i % a.parts == a.part]; todo = [s for s in scans if s not in done]
    if a.limit: todo = todo[:a.limit]
    print(f'=== s2q_hostgeo source {a.source} route {a.route} part {a.part}/{a.parts}: {len(todo)} of {len(scans)} scans to do', flush=True)
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base'))
    for key in todo:
        if time.time() - t00 > a.budget: print('budget reached'); break
        ds, case = key.split('/'); site = EX.SITE_OF[ds]; t0 = time.time(); rec = dict(scan=key, site=site, rows=[])
        try:
            curve = IG.load_curve(a.route, site); beta = HG.load_beta(held_out=ds) if ds in BW.TESTBED else HG.load_beta(); gg = SO.groups_of(a.source, g, ds, case)
            for setting in IG.SETTINGS:
                S1 = SO.stage1g(a.source, kb, ds, case, setting, a.route, c[(c.ds == ds) & (c.case == case)], gg) if ext else IG.Stage1G(kb, c[(c.ds == ds) & (c.case == case)], gg, curve, beta, setting, 'det')
                if S1.c.empty: continue
                s1 = S1.series(ds, case, load_image=False)
                for L in s1['lesions'] or []:
                    r = lesion_row(L, s1['organs'], s1['sp'])
                    if r is None: continue
                    vox = int(np.asarray(L['xi'].crop, bool).sum()); r.update(setting=setting, group=str(L['group']), n_members=len(L['members']), vox=vox, ml=float(vox * np.prod(s1['sp']) / 1000.0), p_max=float(np.max(L['p_cal'])))
                    rec['rows'].append(r)
        except Exception as ex:
            rec['error'] = f'{type(ex).__name__}: {ex}'; print('  error', key, rec['error'], flush=True)
        rec['sec'] = round(time.time() - t0, 1); open(outp, 'a').write(json.dumps(rec) + '\n'); print(site, key, len(rec['rows']), 'rows', rec['sec'], 's', flush=True)
    print('=== done', flush=True)


if __name__ == '__main__': main()
