"""Stage-2 Bayesian field model on real windows: VI (method A) vs Gibbs (method C), mixing across initialisations
(claude/stage2_bayesian_field_model_plan_2026-12-08.md sections 3, 5). Development / diagnostic only; expert labels used for scoring.
Per scan (default: the three example groups' scans), route ID, the spatial prior pi of setting BP+VT; every cluster window:
  initialisations  the tumour masks of the three stage-1 settings' outlines (BP, VT, BP+VT, projected onto the window) -> trajectory test
  VI               vbfield.VBField from each initialisation (300 iterations max)
  Gibbs            gibbs.GibbsField, one chain per initialisation (--burn + --keep sweeps), split-R-hat of the tumour volume across
                   chains; p = mean over all kept samples of all chains
Theta: --theta-json (e.g. the MC-EM result) else the default start values. Outputs (clinical/PanCIA_outputs/stage2/bfield/diag/):
<ds>__<case>__c<j>.json (volumes, Dice vs expert, R-hat, run times), .npz (maps on the window), .png (slice panels).
Usage: python s2b_diag.py [--scans ds/case,...] [--theta-json path] [--burn 300 --keep 200]"""
import os, sys, json, time, argparse
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import gibbs as GB, vbfield as VF, paths                         # noqa: E402

DEFAULT_SCANS = 'Cervix_Tumor_00/CCTH-A08_MR3_SAG_T2,Kidney_Tumor_00/case_00197,Liver_Tumor_00/FLARE23_0994'
THETA0 = dict(sigma_g=2.0, a_g=2.0, b_g=0.667, sigma_h=3.0, a_h=2.0, b_h=2.0)


def split_rhat(chains):
    """split-R-hat of a scalar over chains (list of 1-D arrays of equal length)"""
    half = [c[: len(c) // 2] for c in chains] + [c[len(c) // 2: 2 * (len(c) // 2)] for c in chains]
    X = np.array(half, np.float64); m, n = X.shape
    if n < 2: return float('nan')
    B = n * X.mean(1).var(ddof=1); W = X.var(1, ddof=1).mean()
    if W <= 0: return float('nan') if B <= 0 else float('inf')
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def outline_mask(s1_other, w, fac):
    """union of the outlines of another setting's accepted groups, on the window's strided grid"""
    shape = tuple(s1_other['shape']); X = np.zeros(shape, bool)
    for L in s1_other['lesions']: X[L['xi'].sl] |= L['xi'].crop
    Wp = w['Wp']; sl = tuple(slice(s.start * q, (s.stop - 1) * q + 1, q) for s, q in zip(Wp, fac))
    M = X[sl]
    return M[w['ROI']]


def dice(a, b):
    s = a.sum() + b.sum(); return float(2 * (a & b).sum() / s) if s else float('nan')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--scans', default=DEFAULT_SCANS); ap.add_argument('--route', default='ID')
    ap.add_argument('--theta-json', default=None); ap.add_argument('--burn', type=int, default=300); ap.add_argument('--keep', type=int, default=200)
    ap.add_argument('--max-vox', type=int, default=800000)
    a = ap.parse_args()
    import pandas as pd
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import bwin as BW, expert as EX
    import s2g_build as SB
    O = paths.out_dir('bfield', 'diag')
    th = dict(THETA0)
    if a.theta_json and os.path.exists(a.theta_json): th = json.load(open(a.theta_json))['theta_hat']
    print('Theta', th, flush=True)
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base'))
    R = os.path.join(BW.LED(), BW.RUNS[a.route])
    c = pd.read_csv(os.path.join(R, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(R, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    for key in a.scans.split(','):
        ds, case = key.split('/'); site = EX.SITE_OF[ds]
        fit = json.load(open(os.path.join(paths.out_dir('validation_g', 'folds_nov3'), f'fit_{site}.json')))
        cc = c[(c.ds == ds) & (c.case == case)]; gg = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
        try:
            s1 = {st: BW.load_stage1(kb, ds, case, st, a.route, cc, gg) for st in ('BP', 'VT', 'BP+VT')}
            if s1['BP+VT'] is None: print(key, 'no accepted group in BP+VT', flush=True); continue
            E = SB.expert(ds, case, tuple(s1['BP+VT']['shape']))
            truth = gg[gg['mode'] == 'BP+VT'].set_index('group').truth.to_dict()
            wins = BW.windows(s1['BP+VT'], fit, E, SB, truth)
        except Exception as e:
            print(key, 'error', type(e).__name__, e, flush=True); continue
        for w in wins:
            if w['meta']['n'] > a.max_vox: print(key, 'window too large', w['meta']['n'], flush=True); continue
            tag = f'{ds}__{case}__c{w["meta"]["cluster"]}'; fac = tuple(w['meta']['stride'])
            inits = {st: outline_mask(s1[st], w, fac) for st in ('BP', 'VT', 'BP+VT') if s1[st] is not None}
            args = (w['Y'], w['pi'], w['coords'], w['types'], w['allowed'], w['tp'], w['bps'], w['edges'], w['nu'], th)
            res = dict(scan=key, cluster=w['meta']['cluster'], n=w['meta']['n'], stride=fac, truth=w['meta']['truth'], theta=th,
                       expert_vox=int(w['t'].sum()), init_vox={k: int(v.sum()) for k, v in inits.items()}, vi={}, gibbs={})
            maps = dict(t=w['t'], pi=w['pi'])
            for st, M in inits.items():
                t0 = time.time(); V = VF.VBField(*args, K=w['K'], alpha0=w['alpha0']).init(BW.init_labels(w, M)).run(max_iter=300)
                p = V.p(); maps[f'vi_{st}'] = p.astype(np.float32)
                res['vi'][st] = dict(sec=round(time.time() - t0, 1), iters=V.iters, converged=V.converged, vol=float(p.sum()),
                                     dice=dice(p >= .5, w['t']), uncertain=float(((p > .1) & (p < .9)).mean()))
                print(tag, 'VI', st, res['vi'][st], flush=True)
            vols, P = [], np.zeros(w['meta']['n'])
            for i, (st, M) in enumerate(inits.items()):
                t0 = time.time()
                G = GB.GibbsField(*args, K=w['K'], alpha0=w['alpha0'], seed=11 + i).init(BW.init_labels(w, M))
                r_ = G.run(n_burn=a.burn, n_keep=a.keep, keep_samples=1)
                vols.append(r_['vol']); P += r_['p'] / len(inits); maps[f'gibbs_{st}'] = r_['p'].astype(np.float32)
                maps[f'sample_{st}'] = (r_['samples'][0] < w['K']) if r_['samples'] else np.zeros(w['meta']['n'], bool)
                res['gibbs'][st] = dict(sec=round(time.time() - t0, 1), sec_per_sweep=round((time.time() - t0) / (a.burn + a.keep), 3),
                                        vol_mean=float(r_['vol'].mean()), vol_sd=float(r_['vol'].std()), dice=dice(r_['p'] >= .5, w['t']),
                                        uncertain=float(((r_['p'] > .1) & (r_['p'] < .9)).mean()), cg_median=int(np.median(r_['cg'])))
                print(tag, 'Gibbs', st, res['gibbs'][st], flush=True)
            res['gibbs_pooled'] = dict(rhat_volume=split_rhat(vols), dice=dice(P >= .5, w['t']), uncertain=float(((P > .1) & (P < .9)).mean()),
                                       vol=float(P.sum()))
            maps['gibbs_pooled'] = P.astype(np.float32)
            print(tag, 'pooled', res['gibbs_pooled'], flush=True)
            json.dump(res, open(os.path.join(O, tag + '.json'), 'w'), indent=1, default=str)
            np.savez_compressed(os.path.join(O, tag + '.npz'), ROI=w['ROI'], Y0=w['Y'][:, 0].astype(np.float32), **maps)
            try:
                panel(os.path.join(O, tag + '.png'), w, maps, inits, res)
            except Exception as e:
                print('figure failed', e, flush=True)
        s1 = None


def panel(f, w, maps, inits, res):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ROI = w['ROI']; full = lambda v: (lambda A: (A.__setitem__(ROI, v), A)[1])(np.zeros(ROI.shape, np.float32))
    T = full(maps['t'].astype(np.float32)); k = int(np.argmax(T.sum(axis=(0, 1)))) if T.sum() else ROI.shape[2] // 2
    sl = lambda A: np.rot90(A[:, :, k])
    img = full(w['Y'][:, 0]); keys = ['pi'] + [f'vi_{s}' for s in inits] + ['gibbs_pooled'] + [f'sample_{s}' for s in list(inits)[:2]]
    fig, axs = plt.subplots(2, 4, figsize=(16, 8)); axs = axs.ravel()
    axs[0].imshow(sl(img), cmap='gray'); axs[0].contour(sl(T), [0.5], colors='lime'); axs[0].set_title('image, expert (green)')
    for a_, key in zip(axs[1:], keys):
        A = full(maps[key].astype(np.float32)); a_.imshow(sl(img), cmap='gray'); a_.imshow(sl(A), cmap='magma', vmin=0, vmax=1, alpha=0.7)
        a_.contour(sl(T), [0.5], colors='lime', linewidths=0.6); a_.set_title(key, fontsize=9)
    for a_ in axs: a_.axis('off')
    fig.suptitle(f'{res["scan"]} cluster {res["cluster"]}: R-hat(volume) {res["gibbs_pooled"]["rhat_volume"]:.2f}', fontsize=10)
    fig.tight_layout(); fig.savefig(f, dpi=90); plt.close(fig)


if __name__ == '__main__':
    main()
