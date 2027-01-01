"""Stage 2, graph v17: a criterion for 'characterising the tumour inside the accepted outline' that is not the expert-label score of the
whole region (user, 22 Dec): INSIDE the accepted outline of a window, how well does a per-voxel quantity separate the voxels the expert
labelled as tumour from those the expert did not label?  AUC = P(value at a labelled voxel > value at an unlabelled voxel), per window.
Quantities (all label-free; the expert labels only define the two groups):
  pi        the spatial prior (outline geometry only) = P(S) at w_y = 0: the reference
  gamma_T   typicality with respect to the accepted tumour (region.outputs)
  1-gamma_B one minus the typicality with respect to background
  p_full    per-voxel posterior with the image at full weight, sigmoid(logit pi + L_T - L_B) (no field)
  PS_<w>    P(S_v = 1) of the field model at w_y = <w> (chains; sigma_zeta of the BP+VT fit v8fit_<route>.json, also for --setting BP / VT)
Because unlabelled voxels sit mostly near the rim, where pi is lower, every quantity is also scored WITHIN strata of pi (deciles of pi
among the outline voxels; strata with >= 10 voxels of each group; pooled by the number of labelled x unlabelled pairs): 'AUC given pi'
= what the quantity adds to the geometry. pi itself is scored the same way: its value above 0.5 is what the strata leave of the geometry
(the baseline against which the other 'given pi' values are read). Windows need >= N_MIN voxels of each group inside the outline.
Scans: the training and scoring scans of the v8 run (never v3); conditional on the true accepted groups. Weights: windows by their
outline voxels within a scan, scans equal within a site, sites equal. Summaries only are written.
Resumable per scan. Output: <out>/bfield/inside_<route>_<setting>.jsonl, .log, .report.txt
Usage: python s2h_inside.py --route ID [--setting BP+VT] [--quick] [--only ds/case,...] [--report]"""
import os, sys, json, time, argparse, gc
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
from scipy.stats import rankdata
from scipy.special import expit, logit
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import fieldA as FA, fieldS as FS, region as RG, paths      # noqa: E402

WY = [0.002, 0.005]; N_MIN = 50; N_STRATA = 10; N_STR_MIN = 10
QS = ['pi', 'gamma_T', '1-gamma_B', 'p_full'] + [f'PS_{w:g}' for w in WY]


def auc(v, t):
    """P(v at t = 1 > v at t = 0), ties count one half; None if a group is empty"""
    t = np.asarray(t, bool); n1 = int(t.sum()); n0 = int((~t).sum())
    if not n1 or not n0: return None
    r = rankdata(v); return float((r[t].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auc_given(v, t, pi):
    """AUC within strata of pi (deciles), pooled by the number of pairs; None if no stratum has both groups"""
    q = np.quantile(pi, np.linspace(0, 1, N_STRATA + 1)[1:-1]); g = np.digitize(pi, q); num = den = 0.0
    for k in range(N_STRATA):
        m = g == k; n1 = int(t[m].sum()); n0 = int((~t[m]).sum())
        if n1 < N_STR_MIN or n0 < N_STR_MIN: continue
        num += auc(v[m], t[m]) * n1 * n0; den += n1 * n0
    return float(num / den) if den else None


def fields(x, s_hat, sweeps, burn0, burn, seed):
    G = FS.make(x, 0.0, 1.0, s_hat, w=0.0, seed=seed); out = {}; first = True
    for wy in WY:
        G.w = float(wy); G.adapt = True
        for j in range(burn0 if first else burn):
            if j % 20 == 0: G.precond()
            G.sweep()
        first = False; G.precond(); G.adapt = False; PS = np.zeros(G.n)
        for j in range(sweeps): G.sweep(); PS += G.pS()
        out[f'PS_{wy:g}'] = PS / sweeps
    return out


def run_scan(ds, case, a, ctx, log, fout):
    from pancia_kb.stage2 import bwin as BW, expert as EX
    import s2g_build as SB
    kb, c, g = ctx['kb'], ctx['c'], ctx['g']; site = EX.SITE_OF[ds]; key = f'{ds}/{case}'; t0 = time.time(); rec = dict(scan=key, site=site, role=ctx['role'][(ds, case)], windows=[])
    fit = json.load(open(os.path.join(paths.out_dir('validation_g2', 'folds'), f'fit_{site}.json'))); assert len(fit['eta']) == 29
    gg = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
    s1 = BW.load_stage1(kb, ds, case, a.setting, a.route, c[(c.ds == ds) & (c.case == case)], gg)
    E = None if s1 is None else SB.expert(ds, case, tuple(s1['shape']))
    if s1 is None or E is None: rec['note'] = 'no accepted group' if s1 is None else 'no expert labels'
    else:
        acc = gg[(gg['mode'] == a.setting) & (gg.dec_det == 'accepted')]; truth = {str(r_.group): str(r_.truth) for r_ in acc.itertuples()}
        for j, w in enumerate(BW.windows(s1, fit, E, SB, truth=truth)):
            real = [v == 'T' for v in w['meta']['truth']]
            if not any(real): continue
            r = RG.build(w, real=real)
            if r is None: continue
            t = np.asarray(r['t'], bool); A = np.asarray(r['q']) > 0; n1 = int((A & t).sum()); n0 = int((A & ~t).sum()); wr = dict(cluster=j, n=int(len(t)), outline=int(A.sum()), labelled=n1, unlabelled=n0)
            if n1 >= N_MIN and n0 >= N_MIN:
                sp = tuple(float(v) for v in r['sp']); LT, LB = RG.evidence(r); o = RG.outputs(r); pi = np.clip(np.asarray(r['pi'], np.float64), 1e-6, 1 - 1e-6)
                V = dict(pi=pi, gamma_T=o['gamma_T'], p_full=expit(logit(pi) + LT - LB)); V['1-gamma_B'] = 1.0 - o['gamma_B']
                V.update(fields(dict(pi=pi, coords=r['coords'], sp=sp, LT=LT, LB=LB, t=t, CE=FA.CoarseEps(r['coords'], sp)), ctx['s_hat'], a.sweeps, a.burn0, a.burn, seed=900 + j))
                wr['auc'] = {k: auc(V[k][A], t[A]) for k in QS}; wr['auc_given_pi'] = {k: auc_given(V[k][A], t[A], pi[A]) for k in QS}
                wr['median'] = {k: [float(np.median(V[k][A & t])), float(np.median(V[k][A & ~t]))] for k in QS}
            rec['windows'].append(wr)
        del s1, E; gc.collect()
    rec['sec'] = round(time.time() - t0); fout.write(json.dumps(rec) + '\n'); fout.flush()
    U = [w for w in rec['windows'] if 'auc' in w]
    log(f'  {site} {key} [{rec["role"]}]: {len(rec["windows"])} window(s), {len(U)} usable; ' + '; '.join(
        f'labelled {w["labelled"]}, unlabelled {w["unlabelled"]}: AUC pi {w["auc"]["pi"]:.3f}, gamma_T {w["auc"]["gamma_T"]:.3f}, p_full {w["auc"]["p_full"]:.3f}' for w in U) + f' {rec.get("note", "")} {rec["sec"]}s')


def report(path, log):
    R = [json.loads(l) for l in open(path)]; sites = sorted({r['site'] for r in R})
    def scan_val(r, k, given):
        W = [w for w in r['windows'] if 'auc' in w and (w['auc_given_pi' if given else 'auc'].get(k) is not None)]
        return None if not W else float(sum(w['outline'] * w['auc_given_pi' if given else 'auc'][k] for w in W) / sum(w['outline'] for w in W))
    def mean(k, given, sel=lambda r: True):
        per = {}
        for r in R:
            v = scan_val(r, k, given) if sel(r) else None
            if v is not None: per.setdefault(r['site'], []).append(v)
        sm = [np.mean(v) for v in per.values()]; allv = [x for v in per.values() for x in v]
        return (float(np.mean(sm)), float(np.std(allv, ddof=1) / np.sqrt(len(allv))) if len(allv) > 1 else float('nan'), len(allv), per) if sm else (float('nan'), float('nan'), 0, {})
    nW = sum(len(r['windows']) for r in R); nU = sum('auc' in w for r in R for w in r['windows'])
    log(f'scans {len(R)}, sites {len(sites)}, windows {nW}, usable (>= {N_MIN} labelled and unlabelled voxels inside the outline) {nU}; '
        f'unlabelled share of the outline voxels in usable windows: median {np.median([w["unlabelled"] / w["outline"] for r in R for w in r["windows"] if "auc" in w]):.2f}')
    log('quantity      AUC inside the outline (sites equal)   SE over scans   scans > 0.5      AUC given pi   SE    scans > 0.5      scans better than pi')
    for k in QS:
        m, se, n, per = mean(k, False); gt = sum(x > 0.5 for v in per.values() for x in v)
        mg, seg, ng, perg = mean(k, True); gg_ = sum(x > 0.5 for v in perg.values() for x in v)
        if k == 'pi': log(f'  {k:<10s} {m:22.3f} {se:22.3f} {gt:8d}/{n} {mg:17.3f} {seg:6.3f} {gg_:7d}/{ng}   (baseline of the strata)'); continue
        better = sum(1 for r in R if scan_val(r, k, False) is not None and scan_val(r, k, False) > scan_val(r, 'pi', False))
        log(f'  {k:<10s} {m:22.3f} {se:22.3f} {gt:8d}/{n} {mg:17.3f} {seg:6.3f} {gg_:7d}/{ng} {better:18d}/{n}')
    log('by site, AUC inside the outline (AUC given pi in brackets):')
    for s in sites:
        log(f'  {s:<16s} ' + '  '.join(f'{k} {mean(k, False, lambda r: r["site"] == s)[0]:.2f}' + f' ({mean(k, True, lambda r: r["site"] == s)[0]:.2f})' for k in QS))
    for role in sorted({r['role'] for r in R}):
        log(f'  scans of role {role}: ' + '  '.join(f'{k} {mean(k, False, lambda r: r["role"] == role)[0]:.3f}' for k in QS))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', required=True); ap.add_argument('--setting', default='BP+VT'); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--only', default=None); ap.add_argument('--report', action='store_true'); ap.add_argument('--tag', default='')
    ap.add_argument('--sweeps', type=int, default=80); ap.add_argument('--burn0', type=int, default=60); ap.add_argument('--burn', type=int, default=20)
    a = ap.parse_args()
    if a.quick: a.sweeps, a.burn0, a.burn = 6, 4, 2
    O = paths.out_dir('bfield'); base = os.path.join(O, f'inside_{a.route}_{a.setting}{a.tag}'); logf = open(base + '.log', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    if a.report:
        rf = open(base + '.report.txt', 'w'); report(base + '.jsonl', lambda s: (print(s), rf.write(s + '\n'))); return
    t0 = time.time(); log(f'=== discrimination inside the accepted outline (graph v17), route {a.route}, setting {a.setting}, w_y {WY}, sweeps {a.sweeps} (burn {a.burn0} / {a.burn})'
                          f'{" QUICK" if a.quick else ""}, start {time.strftime("%F %T")}')
    j = json.load(open(os.path.join(O, f'v8fit_{a.route}.json'))); s_hat = float(j['fit']['s_hat']); man = json.load(open(os.path.join(O, f'v8fit_{a.route}.manifest.json')))
    role = {tuple(p): 'train' for p in man['picks']['train']}; role.update({tuple(p): 'eval' for p in man['picks']['eval']})
    picks = list(role) if a.only is None else [tuple(k.split('/')) for k in a.only.split(',')]
    for p in picks: role.setdefault(p, 'other')
    import pandas as pd
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import bwin as BW
    R_ = os.path.join(BW.LED(), BW.RUNS[a.route]); c = pd.read_csv(os.path.join(R_, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(R_, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    ctx = dict(kb=KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base')), c=c, g=g, s_hat=s_hat, role=role)
    done = {json.loads(l)['scan'] for l in open(base + '.jsonl')} if os.path.exists(base + '.jsonl') else set()
    log(f'sigma_zeta {s_hat:.4f} (v8fit_{a.route}.json); scans {len(picks)}, done already {len(done)}')
    with open(base + '.jsonl', 'a') as fout:
        for ds, case in picks:
            if f'{ds}/{case}' in done: continue
            try: run_scan(ds, case, a, ctx, log, fout)
            except Exception as e: log(f'  {ds}/{case}: error {type(e).__name__}: {e}')
    rf = open(base + '.report.txt', 'w'); report(base + '.jsonl', lambda s: (log(s), rf.write(s + '\n')))
    log(f'=== done, total {(time.time() - t0) / 60:.0f} min, end {time.strftime("%F %T")}')


if __name__ == '__main__':
    main()
