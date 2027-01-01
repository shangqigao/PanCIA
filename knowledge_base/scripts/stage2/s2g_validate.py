"""S7 of claude/stage2_interface_g_plan_2026-12-05.md: stage 2 (interface g) on REAL accepted groups, leave one site out. Pre-registered
gate: claude/stage2_interface_g_S7_gate_2026-12-06.md (written before this script was run). Expert labels are used for evaluation only.

Per held-out site s (sites of pancia_kb.stage2.expert.SITE_OF; the two lung collections form one site):
  scans     the first --n-val (default 20) scans of s in a fixed order (crc32 of ds/case) among the 838 training scans (lesions_d4) that
            have at least one group accepted in detection mode in any setting (ID out-of-fold decisions, as S5 / S6); v3 and the
            tumour-free reference are not used
  inputs    interface_g.Stage1G per setting (BP, VT, BP+VT) with the q curve ID_loso[s], host beta held out by collection for the five
            testbed collections (as H8), else the full beta; ALL accepted groups (true and false; deployment does not know)
  stage 2   run.solve_cluster per cluster (interface.clusters; stride rule as on TCGA), fit validation_g/folds/fit_<s>.json (S6 fold fit
            without s: eta, r, omega; nu copied from the v8.6 fold fit without s); Bayes factor computed (flag only)
  rows      per accepted group: truth (decision table, strict T / F), the evaluation cell (modality x tissue class of the argmax of the
            host prior PhL; 'unresolved' for the g3 node, 'unknown' without a host), and for true groups the Dice / precision / recall of
            stage 2 (Z_L) and of the outline xi against the expert tumour components the members overlap; for false groups the volumes of
            Z_L and xi (false-positive volume); log BF and its flag; per scan x setting the scan-level union of Z vs all expert tumour
Outputs: clinical/PanCIA_outputs/stage2/validation_g/s7/{rows*.csv, scans*.csv, done*.txt, report.txt}. Resumable; SHARD=i/n splits the
tasks round-robin over sites (task order: scan rank, then site), so a partial run is balanced across sites.
Usage: [SHARD=i/n] python s2g_validate.py [--n-val 20] [--no-bf]      python s2g_validate.py --report"""
import os, sys, json, time, zlib, argparse, traceback, glob
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb import KnowledgeBase                                                     # noqa: E402
from pancia_kb.stage2 import paths, expert as EX, run as RN, interface as IF, interface_g as IG, host_g as HG, nuprior as NP   # noqa: E402
import s2g_build as SB                                                                  # noqa: E402  (expert(), on_box())

SITES = sorted(set(EX.SITE_OF[d] for d in EX.SITE_ENTITY))
TESTBED = ('Kidney_Tumor_00', 'Liver_Tumor_00', 'Pancreas_Tumor_00', 'Lung_Tumor_01', 'Cervix_Tumor_00')
O = lambda: paths.out_dir('validation_g', 's7')
RCOLS = ['site', 'ds', 'case', 'setting', 'group', 'truth', 'mod', 'cell', 'cluster', 'n_members', 'h_map', 'host_prior', 'vol_xi', 'vol_Z', 'log_bf',
         'flag_bf', 'log_bf_per_vox', 'n_grow', 'stride', 'xi_outside_window', 'G_ml', 'dice_Z', 'dice_xi', 'prec_Z', 'rec_Z', 'prec_xi', 'rec_xi',
         'rec_Z_beyond_xi', 'note']          # fixed, so that appended rows never shift (a first row with a note only fixes no header)
SCOLS = ['site', 'ds', 'case', 'setting', 'mod', 'n_accepted', 'n_clusters', 'T_ml', 'dice_scan_Z', 'dice_scan_xi', 'sec']


def cell_of(L, mod):
    ph = L.get('PhL') or {}
    if not ph: return f'{mod} / unknown'
    k = max(ph, key=ph.get)
    if k == IG.NODE: return f'{mod} / unresolved'
    return f'{mod} / {NP.tissue_of(k) or "unknown"}'


def counts(P_W, W, E, ids):
    """(|P & G|, |P|, |G|) with P a bool map on window W and G = expert components ids"""
    Gw = np.isin(SB.on_box(E, W), ids) if ids else np.zeros(P_W.shape, bool)
    Gall = int(np.isin(E['lbT'], ids).sum()) if ids else 0
    return int((P_W & Gw).sum()), int(P_W.sum()), Gall


def dice(i, p, g):
    return 2.0 * i / (p + g) if p + g > 0 else float('nan')


def task_list(n_val):
    les = pd.read_csv(os.path.join(paths.ledger_dir(), 'decision_s1', 'lesions_d4', 'lesions.csv'), usecols=['ds', 'case'], low_memory=False)
    les['case'] = les.case.astype(str)
    g = pd.read_csv(os.path.join(SB.RUN, 'groups.csv'), low_memory=False); g['case'] = g.case.astype(str)
    acc = set(zip(g[(g.dec_det == 'accepted') & (g.tumour_free.astype(str) != 'True')].ds, g[(g.dec_det == 'accepted') & (g.tumour_free.astype(str) != 'True')].case))
    scans = sorted(set(zip(les.ds, les.case)) & acc)
    per = {}
    for ds, case in scans:
        per.setdefault(EX.SITE_OF[ds], []).append((zlib.crc32(f'{ds}/{case}'.encode()), ds, case))
    per = {s: [x[1:] for x in sorted(v)][:n_val] for s, v in per.items()}
    out = []
    for i in range(n_val):
        for s in SITES:
            if i < len(per.get(s, [])): out.append((s,) + per[s][i])
    return out


def run_scan(kb, site, ds, case, cands, groups, fit, bayes):
    curve = IG.load_curve('ID', site); beta = HG.load_beta(held_out=ds) if ds in TESTBED else HG.load_beta()
    rows, srows = [], []; E = None
    for st in IG.SETTINGS:
        S1 = IG.Stage1G(kb, cands, groups, curve, beta, st, 'det')
        if S1.c.empty: continue
        t0 = time.time(); s1 = S1.series(ds, case, load_image=True)
        if not s1['lesions']: continue
        if E is None:
            E = SB.expert(ds, case, tuple(s1['shape']))
            if E is None: return [dict(site=site, ds=ds, case=case, note='no expert tumour / grid mismatch')], []
        truth = groups[(groups['mode'] == st)].set_index('group').truth.to_dict()
        r = float(fit['r_mm'])
        cl, _ = IF.clusters(s1['lesions'], s1['organs'], s1['body'], r, s1['shape'], s1['sp'])
        vml = float(np.prod(s1['sp'])) / 1000.0; ZU = []; mod = s1['mod']
        for j, idx in enumerate(cl):
            Ls = [s1['lesions'][i] for i in idx]
            g_ = IF.stride_cluster(s1, Ls)
            res = RN.solve_cluster(g_['img'], g_['lesions'], g_['organs'], fit, g_['sp'], mod, g_['thick'], g_['ax'], g_['body'], g_['shape'],
                                   bayes=bayes, seq=s1['seq'])
            res = IF.upsample_result(res, g_['fac'], s1['shape']); W = res['W']; ZU.append((W, np.any(np.array(res['ZL']), 0) if res['ZL'] else None))
            for L, r_, ZL in zip(Ls, res['lesions'], res['ZL']):
                tr = truth.get(str(L['group']), '?'); xiW = RN.win(L['xi'], W)
                ids = SB.truth_of(ds, E, L['xi'], s1['sp'])[1] if tr == 'T' else []
                row = dict(site=site, ds=ds, case=case, setting=st, group=str(L['group']), truth=tr, mod=mod, cell=cell_of(L, mod), cluster=j,
                           n_members=len(L['members']), h_map=L['h_map'], host_prior=json.dumps({k: round(v, 3) for k, v in L['PhL'].items()}),
                           vol_xi=round(float(L['xi'].crop.sum()) * vml, 3), vol_Z=round(float(ZL.sum()) * vml, 3), log_bf=r_.get('log_bf'),
                           flag_bf=r_.get('flag_bf'), log_bf_per_vox=r_.get('log_bf_per_vox'), n_grow=res['n_grow'], stride=json.dumps(res.get('stride')),
                           xi_outside_window=int(L['xi'].crop.sum() - xiW.sum()))
                if tr == 'T' and ids:
                    iz, pz, gz = counts(ZL, W, E, ids); ix, px, gx = counts(xiW, W, E, ids)
                    row.update(G_ml=round(gz * vml, 3), dice_Z=round(dice(iz, pz, gz), 4), dice_xi=round(dice(ix, px, gx), 4),
                               prec_Z=round(iz / pz, 4) if pz else None, rec_Z=round(iz / gz, 4) if gz else None,
                               prec_xi=round(ix / px, 4) if px else None, rec_xi=round(ix / gx, 4) if gx else None,
                               rec_Z_beyond_xi=round(float(((ZL & ~xiW) & np.isin(SB.on_box(E, W), ids)).sum()) / max(gz, 1), 4))
                rows.append(row)
        # scan level: union of Z over the accepted groups vs all expert tumour; and the union of the outlines
        Tall = int((E['lbT'] > 0).sum()); iz = pz = 0
        for W, Z in ZU:
            if Z is None: continue
            iz += int((Z & (SB.on_box(E, W) > 0)).sum()); pz += int(Z.sum())
        X = np.zeros(tuple(s1['shape']), bool)
        for L in s1['lesions']: X[L['xi'].sl] |= L['xi'].crop
        ix = int((X[E['bb']] & (E['lbT'] > 0)).sum()); px = int(X.sum())
        srows.append(dict(site=site, ds=ds, case=case, setting=st, mod=mod, n_accepted=len(s1['lesions']), n_clusters=len(cl), T_ml=round(Tall * vml, 3),
                          dice_scan_Z=round(dice(iz, pz, Tall), 4), dice_scan_xi=round(dice(ix, px, Tall), 4), sec=round(time.time() - t0, 1)))
        s1 = g_ = res = X = ZU = None                                   # free the image before the next setting loads it again (memory)
    return rows, srows


def report(n_boot=1000):
    R = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(O(), 'rows*.csv'))], ignore_index=True)
    Sc = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(O(), 'scans*.csv'))], ignore_index=True)
    out = [f'S7 stage-2 validation (interface g) {time.strftime("%Y-%m-%d %H:%M")}; gate: claude/stage2_interface_g_S7_gate_2026-12-06.md',
           f'scans done per site: {Sc.groupby("site").case.nunique().to_dict()}']
    R['flag_bf'] = R.flag_bf.map({True: 1.0, False: 0.0, 'True': 1.0, 'False': 0.0})
    out.append(f'accepted groups by truth: {R.truth.value_counts(dropna=False).to_dict()}; error scans: {int(R.note.astype(str).str.startswith("error").sum())}; '
               f'true groups without expert overlap (no Dice; excluded): {int(((R.truth == "T") & R.dice_Z.isna()).sum())}')
    T = R[(R.truth == 'T') & R.dice_Z.notna()].copy()
    T['d'] = T.dice_Z - T.dice_xi
    # weights: sites equal (within a cell, over the sites present), scans equal within a site, settings share a scan, lesions share a scan x setting
    def weights(D):
        w = 1.0 / D.groupby(['site', 'case', 'setting']).d.transform('size')
        w /= D.groupby(['site', 'case']).setting.transform('nunique')
        w /= D.groupby('site').case.transform('nunique')
        return w / D.site.nunique()
    rows = []; rng = np.random.default_rng(0)
    for cell, D in T.groupby('cell'):
        D = D.copy(); D['w'] = weights(D); m = float((D.w * D.d).sum())
        bs = []
        for _ in range(n_boot):                                       # scans resampled within each site
            parts = []
            for s, Ds in D.groupby('site'):
                cs = Ds.case.unique(); pick = rng.choice(cs, len(cs), replace=True)
                parts.append(pd.concat([Ds[Ds.case == c_].assign(case=f'{c_}#{k}') for k, c_ in enumerate(pick)]))
            B = pd.concat(parts); B['w'] = weights(B); bs.append(float((B.w * B.d).sum()))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        n_les = len(D); n_site = D.site.nunique()
        verdict = 'insufficient (keep outline)' if (n_les < 10 or n_site < 2) else ('stage 2 replaces the outline' if m >= 0 else 'keep outline')
        rows.append(dict(cell=cell, lesions=n_les, scans=D.groupby(['site', 'case']).ngroups, sites=n_site, dice_Z=round(float((D.w * D.dice_Z).sum()), 4),
                         dice_xi=round(float((D.w * D.dice_xi).sum()), 4), delta=round(m, 4), ci95=f'[{lo:+.4f}, {hi:+.4f}]', verdict=verdict))
    if rows: out.append('\nPRIMARY (pre-registered): site-weighted paired Dice difference stage 2 - outline, per cell (true accepted groups):\n'
                        + pd.DataFrame(rows).set_index('cell').to_string())
    if len(T):
        out.append('\nby site x setting (unweighted means over true groups):\n' + T.groupby(['site', 'setting'])[['dice_Z', 'dice_xi', 'd', 'prec_Z', 'rec_Z', 'prec_xi', 'rec_xi', 'rec_Z_beyond_xi']].mean().round(3).to_string())
        out.append('\nby setting (site-weighted over all cells): ' + str({st: round(float((lambda D: (weights(D) * D.d).sum())(T[T.setting == st].copy())), 4) for st in T.setting.unique()}))
    F_ = R[R.truth == 'F']
    if len(F_): out.append(f'\nfalse accepted groups: {len(F_)}; volume xi {F_.vol_xi.sum():.1f} ml, stage 2 Z {F_.vol_Z.sum():.1f} ml; BF flag rate {F_.flag_bf.mean():.3f}')
    if len(T): out.append(f'true accepted groups: {len(T)}; BF flag rate {T.flag_bf.mean():.3f} (flag only; stage 2 does not decide existence)')
    out.append('\nscan level (union over accepted groups vs all expert tumour; unweighted means):\n' + Sc.groupby(['site', 'setting'])[['dice_scan_Z', 'dice_scan_xi']].mean().round(3).to_string())
    open(os.path.join(O(), 'report.txt'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n-val', type=int, default=20); ap.add_argument('--no-bf', action='store_true')
    ap.add_argument('--report', action='store_true'); ap.add_argument('--only', default=None)
    a = ap.parse_args()
    if a.report: return report()
    SH = os.environ.get('SHARD'); SI, SN = (int(x) for x in SH.split('/')) if SH else (0, 1); SUF = f'_s{SI}' if SH else ''
    from pancia_kb.stage2 import vb
    if os.environ.get('PANCIA_GPU', '0') == '1':                          # as s2_run_tcga.py: no silent CPU run when a GPU was asked for
        cp = vb.gpu()
        if cp is None: sys.exit('PANCIA_GPU=1 but cupy / the GPU is unavailable')
        p_ = cp.cuda.runtime.getDeviceProperties(0); nm = p_['name'].decode() if isinstance(p_['name'], bytes) else p_['name']
        print(f'VB on GPU {nm} (CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")})', flush=True)
    else:
        print('VB on CPU', flush=True)
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base'))
    c = pd.read_csv(os.path.join(SB.RUN, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(SB.RUN, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    tasks = task_list(a.n_val)
    if a.only: tasks = [t for t in tasks if f'{t[1]}/{t[2]}' in a.only.split(',')]
    tasks = [t for i, t in enumerate(tasks) if i % SN == SI]
    done = set()
    for f in glob.glob(os.path.join(O(), 'done*.txt')): done |= set(open(f).read().split())
    fits = {}; t0 = time.time()
    for k, (site, ds, case) in enumerate(tasks):
        key = f'{ds}/{case}'
        if key in done: continue
        if site not in fits: fits[site] = json.load(open(os.path.join(paths.out_dir('validation_g', 'folds'), f'fit_{site}.json')))
        try:
            rows, srows = run_scan(kb, site, ds, case, c[(c.ds == ds) & (c.case == case)], g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')],
                                   fits[site], not a.no_bf)
        except Exception:
            rows, srows = [dict(site=site, ds=ds, case=case, note='error ' + traceback.format_exc()[-400:].replace('\n', ' | '))], []
        for nm, rr in (('rows', rows), ('scans', srows)):
            if rr:
                f = os.path.join(O(), f'{nm}{SUF}.csv'); df = pd.DataFrame(rr).reindex(columns=RCOLS if nm == 'rows' else SCOLS)
                df.to_csv(f, mode='a', index=False, header=not os.path.exists(f))
        open(os.path.join(O(), f'done{SUF}.txt'), 'a').write(key + '\n')
        print(f'{k + 1}/{len(tasks)} {site} {key} {len(rows)} groups {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
