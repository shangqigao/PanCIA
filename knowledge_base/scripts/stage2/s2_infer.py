"""Stage 2, graph v20: inference on scans (the model fixed on 31 Dec 2026; pancia_kb/stage2/infer.py). No expert annotation is read.

Inputs, all from stage 1: the accepted groups of the route's decision table with their member probabilities, the organ territories and the
credible host sets, and per group the stage-1 features (geometry, tumour-host contrast) and the geometry relative to the host set.
Per scan and outline version (BP+VT, BP, VT) it writes, on the scan's grid:
  <case>__tumour_if_present.nii.gz   segmentation map: probability that an expert labels the voxel as tumour, if the accepted groups are tumours
  <case>__tumour_mask.nii.gz         that map at 0.5
  <case>__tumour_probability.nii.gz  the same probability with the probability that each group is a tumour at all (g_in > 0)
  <case>__samples.nii.gz             N samples of the tumour extent (default 8): bit k of the voxel value is sample k; a sample is a coherent
                                     outline (no voxel-wise noise: that belongs to the labelling)
  <case>__report.json                per accepted group: probability of a tumour, g_in and g_out with 80 % intervals, volume with 80 % interval; per window
                                     the total volume; the draws behind every sample; parameters used
Windows are solved on the stage-2 grid (strided for large crops) and written back to the full grid by nearest neighbour.
Limits: R2Seg layout (interface_g.Stage1G) and stage-1 features from the training ledger: another cohort needs its own adapter. The credibility
model is a pickle tied to the machine that fitted it (python s2c_cred_fit.py --final).
  python s2_infer.py --route ID --setting BP+VT --scans scoring [--fit fold|final] [--samples 8] [--part 0 --parts 2]"""
import os, sys, json, time, argparse, glob, zlib
K0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, K0); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np


def to_full(vals, w, shape):
    """values on the window's voxels -> (full-grid slices, array) by nearest neighbour"""
    ROI = np.asarray(w['ROI'], bool); A = np.zeros(ROI.shape, np.asarray(vals).dtype); A[ROI] = vals; fac = [int(q) for q in w['meta']['stride']]
    Wf = tuple(slice(s.start * q, min(s.stop * q, n)) for s, q, n in zip(w['Wp'], fac, shape))
    for k, q in enumerate(fac):
        if q > 1: A = np.repeat(A, q, axis=k)
    return Wf, A[tuple(slice(0, s.stop - s.start) for s in Wf)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', default='ID'); ap.add_argument('--setting', default='BP+VT'); ap.add_argument('--scans', default='scoring', help='scoring, training, or a text file with one <dataset>/<case> per line')
    ap.add_argument('--fit', default='fold', choices=('fold', 'final'), help='geometric posterior and credibility model: fold = fitted without the scan (training scans); final = fitted on all training scans')
    ap.add_argument('--source', default='training', help='training (default), v3, v3tf, trainchk: pancia_kb/stage2/sources.py'); ap.add_argument('--samples', type=int, default=8); ap.add_argument('--part', type=int, default=0); ap.add_argument('--parts', type=int, default=1); ap.add_argument('--only', default=None); ap.add_argument('--budget', type=float, default=1e9); ap.add_argument('--out', default='v20', help='output folder under PanCIA_outputs/stage2'); ap.add_argument('--redo', action='store_true', help='run scans that already have a report again (their files are overwritten)'); a = ap.parse_args()
    assert 0 <= a.samples <= 8, 'samples are stored as the bits of one byte'
    import pandas as pd, nibabel as nib
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import paths, bwin as BW, expert as EX, cred as CR, infer as INF, frozen as FZ, sources as SO
    ext = a.source not in ('training', 'trainchk')
    if ext:
        assert a.fit == 'final', 'scans outside the training set are run with the final models: --fit final'
        if a.out == 'v20': a.out = f'v20_{a.source}'
    fzman = FZ.verify()          # frozen version (PANCIA_S2_FROZEN): parameter files and core code must equal the manifest
    O = paths.out_dir(a.out, a.route, a.setting); logf = open(os.path.join(O, f'infer.part{a.part}.log'), 'a'); t00 = time.time()
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    c, g = SO.tables(a.source, a.route)
    if ext: pool = [list(p) for p in SO.scans(a.source, a.route, g)]
    elif a.scans in ('scoring', 'training'):
        man = json.load(open(os.path.join(paths.out_dir('bfield'), f'v8fit_{a.route}.manifest.json'))); pool = [list(p) for p in man['picks']['eval']]
        if a.scans == 'training':
            tr = set()
            for f in glob.glob(os.path.join(paths.out_dir('lprior', 'cache'), f'done_{a.route}*.txt')): tr |= set(open(f).read().split())
            pool = [k.split('/', 1) for k in sorted(tr - {f'{p[0]}/{p[1]}' for p in pool})]
    else: pool = [l.strip().split('/', 1) for l in open(a.scans) if l.strip()]
    picks = [p for i, p in enumerate(pool) if i % a.parts == a.part]
    if a.only: picks = [p for p in pool if f'{p[0]}/{p[1]}' == a.only]
    todo = [p for p in picks if a.redo or not os.path.exists(os.path.join(O, p[0], p[1] + '__report.json'))]
    log('frozen version ' + (f"{fzman['version']} ({fzman['frozen']}), verified" if fzman else 'none: working copies of the fitted files'))
    log(f'=== s2_infer source {a.source} route {a.route} setting {a.setting} fit {a.fit} part {a.part}/{a.parts}: {len(todo)} of {len(picks)} scans to do; samples {a.samples}; field {CR.field_fit()}')
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base')); M = CR.Model()
    d = SO.candidates(a.source, a.route); d = d[d['mode'] == a.setting]; H = SO.host_rows(a.source, a.route)
    if ext and not H: log('no host-relative geometry for this source: run s2q_hostgeo.py --source ' + a.source + ' first'); return
    for ds, case in todo:
        key = f'{ds}/{case}'
        if time.time() - t00 > a.budget: log('budget reached'); break
        t0 = time.time(); site = EX.SITE_OF[ds]; rng = np.random.default_rng(zlib.crc32(f'{key}|{a.setting}|{a.route}'.encode())); os.makedirs(os.path.join(O, ds), exist_ok=True); base = os.path.join(O, ds, case)
        rep = dict(scan=key, site=site, source=a.source, route=a.route, setting=a.setting, fit=a.fit, model='graph v20, 31 Dec 2026', frozen=(dict(version=fzman['version'], frozen=fzman['frozen']) if fzman else None), field=dict(zip(('sigma_zeta', 'ell_mm'), CR.field_fit())), kappa=CR.KT, windows=[])
        try:
            fit = json.load(open(paths.fold_fit(site) if a.fit == 'fold' else paths.param_path('stage2_fit_g2.json'))); gg = SO.groups_of(a.source, g, ds, case)
            s1 = SO.load_stage1(a.source, kb, ds, case, a.setting, a.route, c[(c.ds == ds) & (c.case == case)], gg)
            if s1 is None: rep['note'] = 'no accepted group: nothing to infer'
            else:
                shape = tuple(s1['shape']); cond = np.zeros(shape, np.float32); marg = np.zeros(shape, np.float32); samp = np.zeros(shape, np.uint8)
                pc = {str(L['group']): CR.rho_group(L['p_cal']) for L in s1['lesions']}; hosts = {str(L['group']): L.get('S_P') for L in s1['lesions']}; dd = d[(d.ds == ds) & (d.case == case)]
                for j, w in enumerate(BW.windows(s1, fit)):
                    les = []
                    for gid in w['meta']['groups']:          # --fit final: the model of all sites (on route OOD with the OOD precision and the organ-level offset)
                        m = dd[dd.group == str(gid)]; X = pd.DataFrame([CR.group_features(m, H.get((key, a.setting, str(gid)), {})) if len(m) else {k: np.nan for k in CR.FEAT}])[CR.FEAT]
                        pr = M.params(X, a.route, site if a.fit == 'fold' else None, scan=key if a.fit == 'fold' else None); les.append(dict(rho=pc[str(gid)], g_in=(float(pr['g_in'][0][0]), pr['g_in'][1], pr['g_in'][2]), g_out=(float(pr['g_out'][0][0]), pr['g_out'][1], pr['g_out'][2])))
                    r = INF.run_window(w, les, a.samples, rng); bits = np.zeros(len(r['cond']), np.uint8)
                    for i in range(len(r['samples'])): bits[r['reg']] |= (r['samples'][i].astype(np.uint8) << i)
                    for full, vals in ((cond, r['cond'].astype(np.float32)), (marg, r['marg'].astype(np.float32))):
                        Wf, A = to_full(vals, w, shape); full[Wf] = np.maximum(full[Wf], A)
                    Wf, A = to_full(bits, w, shape); samp[Wf] |= A          # bits, not magnitudes: windows are combined by OR
                    for x in r['groups']: x['hosts'] = hosts.get(x['group'])
                    rep['windows'].append(dict(window=j, voxels=int(r['reg'].sum()), stride=[int(q) for q in w['meta']['stride']], spacing_mm=[float(v) for v in w['meta']['sp']], groups=r['groups'],
                                               volume_ml=[round(v, 3) for v in r['volume']['window']], volume_ml_if_tumours=[round(v, 3) for v in r['volume']['window_present']], p_no_tumour=round(r['volume']['p_zero'], 4), sample_draws=r['draws']))
                    log(f"  window {j}: {int(r['reg'].sum())} voxels, {len(r['groups'])} accepted groups")
                for nm, arr in (('tumour_if_present', cond), ('tumour_mask', (cond >= 0.5).astype(np.uint8)), ('tumour_probability', marg), ('samples', samp)): nib.save(nib.Nifti1Image(arr, s1['aff']), base + f'__{nm}.nii.gz')
                rep['quantiles'] = 'volumes are given as the 0.1, 0.5 and 0.9 quantiles'
        except Exception as ex:
            log(f'  error {type(ex).__name__}: {ex}'); rep['error'] = str(ex)
        rep['sec'] = round(time.time() - t0)
        if 'error' not in rep: json.dump(rep, open(base + '__report.json', 'w'), indent=1)
        log(f"--- {key} {rep['sec']}s" + (' ' + rep.get('note', '') if rep.get('note') else ''))
    log('=== done')


if __name__ == '__main__': main()
