"""Learned delta prior, step P1 data (claude/stage2_learned_delta_prior_plan_2026-12-06.md, decisions D1-D3 of 7 Dec): per training scan,
route (ID | OOD), stage-1 setting (BP | VT | BP+VT) and cluster of ALL accepted groups (true and false; deployment does not know), the
inference window of run.solve_cluster at the stage-2 resolution (stride rule, regions R_L, no region growth) with exactly the inference
spatial prior (run.window_prior) and the inputs of the prior fit. No appearance model is run.

  routes   ID : decisions clf_decide_lesion_noproto_nohost_noloc_cvscan__design4_wa (ID thresholds, out of fold), q curve ID_loso[site]
           OOD: decisions clf_decide_lesion_noproto_nohost_noloc__design4_wa (thresholds cv by site), q curve OOD_loso[site]
           host beta held out by collection for the five testbed collections (as S7), else the full beta; spatial prior eta and r from the
           fold fit without the scan's site (validation_g/folds_nov3/fit_<site>.json)
  scans    the 838 training scans (lesions_d4) with >= 1 accepted group in the route (any setting); v3 and the tumour-free reference unused
  labels   D1: every expert tumour voxel in the window is tumour. tl = 1: expert component matched to a true accepted lesion of the cluster,
           2: any other expert tumour (stage-1 miss / rejection / another cluster's lesion); 0: no expert tumour
Per window (arrays on the bounding box of the solve region ROI, strided grid): roi, pi (cluster prior), q (cluster member score),
r (signed distance to the nearest outline xi, mm, negative inside), R (equivalent radius of that lesion, mm), terr (0 credible host of a
cluster lesion with P(h|L) >= 0.05, 1 other organ territory, 2 outside organs), tl; meta json (sp, stride, lesions with truth, cell, ...).
Never reads sex, stage or outcome. Outputs: clinical/PanCIA_outputs/stage2/lprior/cache/<route>/<setting>/<ds>/<case>__c<j>.npz and
done_<route><shard>.txt (scans without error), log_<route><shard>.txt. Resumable (errors are retried); SHARD=i/n.
Not included: region growth of run.solve_cluster (depends on the posterior); eta is the S6 fold fit (fitted on ID-route samples) for both routes.
Usage: [SHARD=i/n] python s2p_build.py --route ID|OOD [--only ds/case,...]"""
import os, sys, json, time, zlib, argparse, traceback, glob
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb import KnowledgeBase                                                     # noqa: E402
from pancia_kb.stage2 import paths, expert as EX, features as F, run as RN, interface as IF, interface_g as IG, host_g as HG, prior as PR   # noqa: E402
import s2g_build as SB                                                                  # noqa: E402  (expert(), on_box(), truth_of())
import s2g_validate as SV                                                               # noqa: E402  (cell_of())

TESTBED = ('Kidney_Tumor_00', 'Liver_Tumor_00', 'Pancreas_Tumor_00', 'Lung_Tumor_01', 'Cervix_Tumor_00')
LED = os.path.join(paths.ledger_dir(), 'decision_s1')
RUNS = dict(ID=os.path.join(LED, 'clf_decide_lesion_noproto_nohost_noloc_cvscan__design4_wa'),
            OOD=os.path.join(LED, 'clf_decide_lesion_noproto_nohost_noloc__design4_wa'))
HOST_MIN = 0.05


def scan_list(g):
    les = pd.read_csv(os.path.join(LED, 'lesions_d4', 'lesions.csv'), usecols=['ds', 'case'], low_memory=False); les['case'] = les.case.astype(str)
    a = g[(g.dec_det == 'accepted') & (g.tumour_free.astype(str) != 'True')]
    scans = sorted(set(zip(les.ds, les.case)) & set(zip(a.ds, a.case)))
    return sorted(scans, key=lambda x: (zlib.crc32(f'{x[0]}/{x[1]}'.encode()), x))


def full_slices(Ws, fac):
    """strided window -> full-grid slices with step fac (index i of the strided grid is i * fac on the full grid)"""
    return tuple(slice(s.start * q, (s.stop - 1) * q + 1, q) for s, q in zip(Ws, fac))


def expert_on(E, Ws, fac):
    """expert tumour component ids on a strided window (nearest: the full-grid voxel i * fac)"""
    Wf = full_slices(Ws, fac)
    box = tuple(slice(s.start, s.stop) for s in Wf)
    A = SB.on_box(E, box)
    return A[tuple(slice(None, None, s.step) for s in Wf)]


def one_cluster(s1, Ls, E, truth, ds, site, fit, SP, route, st, j, O):
    r = float(fit['r_mm'])
    g_ = IF.stride_cluster(s1, Ls); sp = np.asarray(g_['sp'], float); fac = tuple(int(x) for x in g_['fac'])
    regs = [RN.lesion_region(L, g_['organs'], g_['body'], r, g_['shape'], sp) for L in g_['lesions']]
    W = RN.box_union([x.sl for x in regs], g_['shape']); Wp = F.pad_box(W, sp, max(30.0, r), g_['shape'])
    ROI = np.zeros(tuple(s.stop - s.start for s in Wp), bool)
    for x in regs: ROI |= RN.win(x, Wp)
    wp = RN.window_prior(g_['lesions'], g_['organs'], SP, sp, g_['ax'], Wp, ROI)
    # nearest outline: signed distance of the union = min over lesions; equivalent radius of the argmin lesion
    sd = np.stack(wp['sd'], 0); k = np.argmin(sd, 0); rr = np.take_along_axis(sd, k[None], 0)[0]
    vfull = float(np.prod(s1['sp']))
    Req = np.array([(3.0 * float(L['xi'].crop.sum()) * vfull / (4 * np.pi)) ** (1 / 3) for L in Ls], np.float32)
    # territories
    hosts = set()
    for L in Ls: hosts |= {h for h, w in (L.get('PhL') or {}).items() if w >= HOST_MIN}
    th = wp['theta_w']; H = np.zeros(ROI.shape, bool); O_ = np.zeros(ROI.shape, bool)
    for kk, v in th.items():
        if kk in hosts: H |= v
        else: O_ |= v
    terr = np.where(H, 0, np.where(O_, 1, 2)).astype(np.uint8)
    # expert labels (D1): 1 = component matched to a TRUE accepted lesion of the cluster, 2 = any other expert tumour
    ids_true = set()
    for L in Ls:
        if truth.get(str(L['group'])) == 'T':
            ids_true |= set(SB.truth_of(ds, E, L['xi'], s1['sp'])[1])
    lab = expert_on(E, Wp, fac); tl = np.where(lab > 0, np.where(np.isin(lab, sorted(ids_true)), 1, 2), 0).astype(np.uint8)
    # crop to the ROI bounding box
    bb = tuple(slice(a.min(), a.max() + 1) for a in np.nonzero(ROI))
    c = lambda A: A[bb]
    meta = dict(route=route, setting=st, site=site, ds=ds, case=s1['rel'].split('/')[1], cluster=j, mod=s1['mod'], sp=sp.tolist(), stride=list(fac),
                Wp=[[s.start, s.stop] for s in Wp], bb=[[s.start, s.stop] for s in bb], n_roi=int(ROI.sum()),
                n_t1=int((tl[ROI] == 1).sum()), n_t2=int((tl[ROI] == 2).sum()), hosts=sorted(hosts),
                lesions=[dict(group=str(L['group']), truth=truth.get(str(L['group']), '?'), n_members=len(L['members']), h_map=L['h_map'],
                              cell=SV.cell_of(L, s1['mod']), R_eq=round(float(R_), 2)) for L, R_ in zip(Ls, Req)])
    d = os.path.join(O, route, st, ds); os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, f'{meta["case"]}__c{j}.npz'), roi=c(ROI), pi=c(wp['pi_c']).astype(np.float32), q=c(wp['q_c']).astype(np.float16),
                        r=c(rr).astype(np.float32), R=c(Req[k]).astype(np.float16), terr=c(terr), tl=c(tl), meta=json.dumps(meta, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return meta


def run_scan(kb, route, site, ds, case, cands, groups, fit, O):
    curve = IG.load_curve(route, site); beta = HG.load_beta(held_out=ds) if ds in TESTBED else HG.load_beta()
    SP = PR.SpatialPrior(fit['eta']); out = []; E = None
    for st in IG.SETTINGS:
        S1 = IG.Stage1G(kb, cands, groups, curve, beta, st, 'det')
        if S1.c.empty: continue
        s1 = S1.series(ds, case, load_image=True)
        if not s1['lesions']: continue
        if E is None:
            E = SB.expert(ds, case, tuple(s1['shape']))
            if E is None: return [dict(note='no expert tumour / grid mismatch')]
        truth = groups[groups['mode'] == st].set_index('group').truth.to_dict()
        cl, _ = IF.clusters(s1['lesions'], s1['organs'], s1['body'], float(fit['r_mm']), s1['shape'], s1['sp'])
        for j, idx in enumerate(cl):
            out.append(one_cluster(s1, [s1['lesions'][i] for i in idx], E, truth, ds, site, fit, SP, route, st, j, O))
        s1 = None
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', required=True, choices=('ID', 'OOD')); ap.add_argument('--only', default=None)
    a = ap.parse_args()
    SH = os.environ.get('SHARD'); SI, SN = (int(x) for x in SH.split('/')) if SH else (0, 1); SUF = f'_s{SI}' if SH else ''
    O = paths.out_dir('lprior', 'cache')
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base'))
    c = pd.read_csv(os.path.join(RUNS[a.route], 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(RUNS[a.route], 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    tasks = scan_list(g)
    if a.only: tasks = [t for t in tasks if f'{t[0]}/{t[1]}' in a.only.split(',')]
    tasks = [t for i, t in enumerate(tasks) if i % SN == SI]
    done = set()
    for f in glob.glob(os.path.join(O, f'done_{a.route}*.txt')): done |= set(open(f).read().split())
    fits = {}; t0 = time.time(); log = open(os.path.join(O, f'log_{a.route}{SUF}.txt'), 'a')
    for k, (ds, case) in enumerate(tasks):
        key = f'{ds}/{case}'
        if key in done: continue
        site = EX.SITE_OF[ds]
        if site not in fits: fits[site] = json.load(open(os.path.join(paths.out_dir('validation_g', 'folds_nov3'), f'fit_{site}.json')))
        try:
            res = run_scan(kb, a.route, site, ds, case, c[(c.ds == ds) & (c.case == case)],
                           g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')], fits[site], O)
            msg = f'{len(res)} windows, roi {sum(m.get("n_roi", 0) for m in res)}, t1 {sum(m.get("n_t1", 0) for m in res)}, t2 {sum(m.get("n_t2", 0) for m in res)}'
            if res and 'note' in res[0]: msg = res[0]['note']
        except Exception:
            msg = 'error ' + traceback.format_exc()[-600:].replace('\n', ' | ')
        log.write(f'{key}\t{msg}\n'); log.flush()
        if not msg.startswith('error'):                                  # an error is retried by the next (resumed) run
            open(os.path.join(O, f'done_{a.route}{SUF}.txt'), 'a').write(key + '\n')
        print(f'{k + 1}/{len(tasks)} {a.route} {key} {msg[:120]} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
