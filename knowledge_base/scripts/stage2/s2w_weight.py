"""Stage 2, graph v17: does a weight of the image evidence that VARIES OVER THE VOXELS change what the field does with it? (24 Dec 2026)
So far the weight w_y was one scalar for the whole region, and in the field model 0 was best (the field adds the evidence of thousands of
correlated voxels). Here w_y,v is a fixed function of the signed distance d_v of the voxel to the accepted outline (label-free; mm; surface
half a voxel beyond the outermost outline voxel), in the SAME model (graph v17: field and voxel see the same weighted evidence):
  scalar   w_v = w0
  ramp     w_v = w0 min(|d_v| / D0, 1), D0 = 4 mm          (no trust in the image at the outline, full trust from 4 mm on either side)
  inout    w_v = w0 / 2 inside the outline, w0 outside
w0 in W0 (and w0 = 0 = the reference). Shapes and D0 are set beforehand; nothing is fitted here.
For every configuration, on every window, two models with the same weights:
  field     graph v17 with sigma_zeta of v8 (chains): the field aggregates the weighted evidence
  no field  sigma_zeta = 0 (voxels independent given pi; exact, no sampling): P(S_v = 1) = sigmoid(logit pi_v + w_v Delta_v)
Both are scored in the same way: expert-predictive log score (P(t_v = 1) with a_v, the expert field and m_v integrated), log score of
P(S_v = 1) against the label, expected volume / expert volume, AUC given pi inside and outside the outline (s2h_inside).
At w0 = 0 the two models have the same marginals: their difference is the Monte Carlo error of the chains.
Scans: the scoring scans of the v8 run (never v3); true accepted groups; prior g2 (fold of the site). Summaries only are written.
--tumour-ref expert (diagnostic of 24 Dec, an upper bound, NOT a model): the tumour appearance distribution is fitted on the voxels the
expert labelled as tumour inside R (>= N_EXP voxels, else the window is skipped) instead of on the outline core; features, background
classes, field and weights unchanged. Question: is the image evidence useless to the field because the reference 'what the tumour looks
like' comes from the outline itself (then this run gains), or because the features are too weak (then it does not)?
--features I+g2 (25 Dec, after the feature screening claude/stage2_voxel_feature_screening_2026-12-25.md): the per-voxel features are the
normalised intensity and the gradient magnitude of the image smoothed at 2 mm in the acquisition plane (log scale), instead of the four
current ones (I, two first differences, LoG at 1 mm); background classes and the tumour distribution are refitted on them; tail weights
nu as now. Default base4 = the current features.
Resumable per scan. Output: <out>/bfield/weight_<route>[_expertref][_Ig2].jsonl, .log, .report.txt
Usage: python s2w_weight.py --route ID [--tumour-ref expert] [--features I+g2] [--quick] [--only ds/case,...] [--report]"""
import os, sys, json, time, argparse, gc
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import fieldA as FA, fieldS as FS, region as RG, paths, features as F      # noqa: E402
from s2h_inside import auc_given, N_MIN                                             # noqa: E402

N_EXP = 50
W0 = [0.005, 0.02, 0.05, 0.1]; SHAPES = ['scalar', 'ramp', 'inout']; D0 = 4.0; TOL = 0.005
CONFIGS = ['0'] + [f'{s}|{w:g}' for s in SHAPES for w in W0]


CAP = []; _image_features = F.image_features


def _capture(Xn, sp, thick, ax):
    """bwin.windows calls features.image_features once per window, in order: keep the normalised image of the window"""
    CAP.append((np.asarray(Xn, np.float64), np.asarray(sp, float), int(ax))); return _image_features(Xn, sp, thick, ax)


def features_Ig2(Xn, sp, ax):
    """(2, *shape): normalised intensity; log(1 + g / median g), g = gradient magnitude (per mm) of the image smoothed at 2 mm in plane"""
    ip = [a for a in range(3) if a != ax]; sig = [2.0 / sp[a] if a != ax else 0.0 for a in range(3)]; g2 = np.zeros(Xn.shape)
    for a in ip:
        o = [0, 0, 0]; o[a] = 1; g2 += (ndimage.gaussian_filter(Xn, sig, order=o) / sp[a]) ** 2
    g = np.sqrt(g2); return np.stack([Xn, np.log1p(g / max(float(np.median(g)), 1e-9))])


def signed_distance(coords, sp, A):
    """signed distance (mm) of the region voxels to the surface of the accepted outline A (bool over the region voxels): negative inside.
    Distance to the nearest voxel of the other side minus half the smallest voxel spacing (the surface lies between the two), >= 0."""
    cs = np.asarray(coords); lo = cs.min(0) - 1; shp = tuple(cs.max(0) - lo + 2); ic = tuple((cs - lo).T); X = np.zeros(shp, bool); X[ic] = A
    sp = np.asarray(sp, float); h = 0.5 * float(sp.min())
    out = np.maximum(ndimage.distance_transform_edt(~X, sampling=sp)[ic] - h, 0.0); ins = np.maximum(ndimage.distance_transform_edt(X, sampling=sp)[ic] - h, 0.0)
    return np.where(A, -ins, out)


def weights(cfg, d):
    if cfg == '0': return np.zeros(len(d))
    shape, w0 = cfg.split('|'); w0 = float(w0)
    if shape == 'scalar': return np.full(len(d), w0)
    if shape == 'ramp': return w0 * np.minimum(np.abs(d) / D0, 1.0)
    if shape == 'inout': return np.where(d < 0, 0.5 * w0, w0)
    raise ValueError(cfg)


def _summ(P, PS, t, A, pi):
    P = np.clip(P, 1e-6, 1 - 1e-6); Q = np.clip(PS, 1e-6, 1 - 1e-6); o = dict(score=float(np.where(t, np.log(P), np.log1p(-P)).mean()),
        score_S=float(np.where(t, np.log(Q), np.log1p(-Q)).mean()), vol=float(P.sum()), vol_S=float(PS.sum()))
    for nm, m in (('in', A), ('out', ~A)):
        ok = int((m & t).sum()) >= N_MIN and int((m & ~t).sum()) >= N_MIN
        o['auc_' + nm] = auc_given(PS[m], t[m], pi[m]) if ok else None
    return o


def run_window(x, A, s_hat, sweeps, burn0, burn, seed=0, log=None):
    """x: window dict (pi, coords, sp, LT, LB, t, CE). Returns {cfg: dict(field=..., nofield=..., acc=...)} and the reference AUCs of pi."""
    t = np.asarray(x['t'], bool); pi = np.asarray(x['pi'], float); d = signed_distance(x['coords'], x['sp'], A); vv = np.ones(len(t)); out = {}
    G = FS.make(dict(x, LT=np.zeros(len(t)), LB=np.zeros(len(t))), 0.0, 1.0, s_hat, w=1.0, seed=seed)
    for j in range(burn0):
        if j % 20 == 0: G.precond()
        G.sweep()
    base = G.chain_state(); base = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base.items()}; prev = None
    for cfg in CONFIGS:
        wv = weights(cfg, d); LT = wv * x['LT']; LB = wv * x['LB']
        G0 = FS.make(dict(x, LT=LT, LB=LB), 0.0, 1.0, 0.0, w=1.0, seed=seed)                      # sigma_zeta = 0: no field, exact
        rec = dict(nofield=_summ(G0.p_expert(vv), G0.pS(), t, A, pi), w_mean=float(wv.mean()))
        shape = cfg.split('|')[0]
        if shape != prev: G.load_chain_state(dict(base)); prev = shape                               # every shape starts from the w0 = 0 chain
        G.LT, G.LB = LT, LB; G.adapt = True
        for j in range(burn):
            if j % 20 == 0: G.precond()
            G.sweep()
        G.precond(); G.adapt = False; P = np.zeros(G.n); PS = np.zeros(G.n); acc = []
        for j in range(sweeps): G.sweep(); P += G.p_expert(vv); PS += G.pS(); acc.append(G.acc)
        rec['field'] = _summ(P / sweeps, PS / sweeps, t, A, pi); rec['acc'] = round(float(np.mean(acc)), 2); out[cfg] = rec
    return out


def run_scan(ds, case, a, ctx, log, fout):
    from pancia_kb.stage2 import bwin as BW, expert as EX
    import s2g_build as SB
    kb, c, g = ctx['kb'], ctx['c'], ctx['g']; site = EX.SITE_OF[ds]; key = f'{ds}/{case}'; t0 = time.time(); rec = dict(scan=key, site=site, windows=[])
    fit = json.load(open(os.path.join(paths.out_dir('validation_g2', 'folds'), f'fit_{site}.json'))); assert len(fit['eta']) == 29
    gg = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
    s1 = BW.load_stage1(kb, ds, case, 'BP+VT', a.route, c[(c.ds == ds) & (c.case == case)], gg)
    E = None if s1 is None else SB.expert(ds, case, tuple(s1['shape']))
    if s1 is None or E is None: rec['note'] = 'no accepted group' if s1 is None else 'no expert labels'
    else:
        acc = gg[(gg['mode'] == 'BP+VT') & (gg.dec_det == 'accepted')]; truth = {str(r_.group): str(r_.truth) for r_ in acc.itertuples()}
        del CAP[:]; Wl = BW.windows(s1, fit, E, SB, truth=truth)
        if a.features != 'base4': assert len(CAP) == len(Wl), (len(CAP), len(Wl))
        for j, w in enumerate(Wl):
            real = [v == 'T' for v in w['meta']['truth']]
            if not any(real): continue
            if a.features == 'I+g2':
                Xn, sp_, ax = CAP[j]; ROI = np.asarray(w['ROI'], bool); assert Xn.shape == ROI.shape; w = dict(w, Y=features_Ig2(Xn, sp_, ax)[:, ROI].T)
            r = RG.build(w, real=real)
            if r is None: continue
            t = np.asarray(r['t'], bool); A = np.asarray(r['q']) > 0; sp = tuple(float(v) for v in r['sp'])
            if a.tumour_ref == 'expert':
                if int(t.sum()) < N_EXP: rec.setdefault('skipped', []).append(dict(cluster=j, expert=int(t.sum()))); continue
                r['rho_fixed'], r['tum_fixed'] = RG.tmix_fit(np.asarray(r['Y'])[t], float(r['nu'][0]), 1)
            LT, LB = RG.evidence(r)
            pi = np.clip(np.asarray(r['pi'], np.float64), 1e-6, 1 - 1e-6)
            x = dict(pi=pi, coords=r['coords'], sp=sp, LT=LT, LB=LB, t=t, CE=FA.CoarseEps(r['coords'], sp))
            wr = dict(cluster=j, n=int(len(t)), outline=int(A.sum()), expert=int(t.sum()), delta_abs=float(np.abs(LT - LB).mean()), delta_in=float((LT - LB)[A].mean()) if A.any() else None,
                      delta_t1=float((LT - LB)[t].mean()) if t.any() else None, delta_t0=float((LT - LB)[~t].mean()) if (~t).any() else None,
                      cfg=run_window(x, A, ctx['s_hat'], a.sweeps, a.burn0, a.burn, seed=700 + j))
            rec['windows'].append(wr)
        del s1, E; gc.collect()
    rec['sec'] = round(time.time() - t0); fout.write(json.dumps(rec) + '\n'); fout.flush()
    def one(w, k): return f'{w["cfg"][k]["field"]["score"]:.3f} / {w["cfg"][k]["nofield"]["score"]:.3f}'
    log(f'  {site} {key}: {len(rec["windows"])} window(s); ' + '; '.join(
        f'n {w["n"]}: score field / no field at 0: {one(w, "0")}, scalar 0.05: {one(w, "scalar|0.05")}, ramp 0.05: {one(w, "ramp|0.05")}' for w in rec['windows']) + f' {rec.get("note", "")} {rec["sec"]}s')


def report(path, log):
    R = [json.loads(l) for l in open(path)]; R = [r for r in R if r['windows']]; sites = sorted({r['site'] for r in R})
    def scan_val(r, cfg, model, key):
        """per-voxel mean over the windows of a scan (scores) or ratio of sums (volumes); None if not available"""
        W = r['windows']
        if key in ('vol', 'vol_S'): return sum(w['cfg'][cfg][model][key] for w in W) / max(sum(w['expert'] for w in W), 1)
        V = [(w['n'], w['cfg'][cfg][model][key]) for w in W if w['cfg'][cfg][model].get(key) is not None]
        return None if not V else sum(n * v for n, v in V) / sum(n for n, _ in V)
    def site_mean(cfg, model, key, sel=None):
        per = {}
        for r in R:
            if sel is not None and r['site'] not in sel: continue
            v = scan_val(r, cfg, model, key)
            if v is not None: per.setdefault(r['site'], []).append(v)
        return float(np.mean([np.mean(v) for v in per.values()])) if per else float('nan')
    def paired(cfg, model, key, ref_model=None):
        """per-scan difference to the reference (the exact w0 = 0, i.e. pi as it is; or another model at the same cfg): mean, SE, scans better"""
        d = []
        for r in R:
            a_ = scan_val(r, cfg, model, key); b_ = scan_val(r, cfg if ref_model else '0', ref_model or 'nofield', key)
            if a_ is not None and b_ is not None: d.append(a_ - b_)
        d = np.array(d); return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float('nan'), int((d > 0).sum()), len(d)
    nW = sum(len(r['windows']) for r in R); log(f'scans {len(R)}, sites {len(sites)}, windows {nW}; shapes {SHAPES}, w0 {W0}, D0 {D0} mm')
    dd = [(w['delta_t1'], w['delta_t0']) for r in R for w in r['windows'] if w.get('delta_t1') is not None and w.get('delta_t0') is not None]
    if dd: log(f'mean Delta = L_T - L_B on voxels the expert labelled / did not label (median over windows): {np.median([v[0] for v in dd]):+.2f} / {np.median([v[1] for v in dd]):+.2f}; '
               f'windows with mean Delta > 0 on labelled voxels {sum(v[0] > 0 for v in dd)}/{len(dd)}, < 0 on the others {sum(v[1] < 0 for v in dd)}/{len(dd)}')
    b_f = site_mean('0', 'field', 'score'); b_n = site_mean('0', 'nofield', 'score'); m, se, _, n = paired('0', 'field', 'score', 'nofield')
    log(f'reference w0 = 0 (sites equal): expert-predictive score field {b_f:.4f}, no field (exact) {b_n:.4f}; per scan field minus no field {m:+.4f} +- {se:.4f} = Monte Carlo error of the chains')
    log('REFERENCE for both models: the exact w0 = 0 (pi as it is). The chains of the field model carry the Monte Carlo error above, which counts against the field.')
    log('expert-predictive log score, sites equal (relative change against the reference; [ok] = not worse than 0.5 %); per scan: mean difference +- SE, scans better;')
    log('volume = expected expert volume / expert volume (ratio of sums within a scan, scans equal within a site, sites equal)')
    log('config            mean w    FIELD: score   change        per scan             volume    worst window            NO FIELD: score  change        per scan             volume    field minus no field per scan')
    ok = {'field': [], 'nofield': []}
    for cfg in CONFIGS:
        wm = float(np.mean([w['cfg'][cfg]['w_mean'] for r in R for w in r['windows']])); line = f'  {cfg:<14s} {wm:8.4f}'
        for model, b in (('field', b_n), ('nofield', b_n)):
            s = site_mean(cfg, model, 'score'); ch = (s - b) / abs(b); m, se, nb, n = paired(cfg, model, 'score'); vol = site_mean(cfg, model, 'vol'); good = ch >= -TOL
            if good and cfg != '0': ok[model].append(cfg)
            line += f'   {s:10.4f} {100 * ch:+7.2f} %{" [ok]" if good else "     "} {m:+.4f} +- {se:.4f} {nb:2d}/{n} {vol:8.2f}'
            if model == 'field':
                wd = min(((w['cfg'][cfg]['field']['score'] - w['cfg']['0']['nofield']['score'], r['site'], w['cfg'][cfg]['field']['vol'] / max(w['expert'], 1)) for r in R for w in r['windows']), key=lambda v: v[0])
                line += f'   {wd[0]:+.3f} {wd[1][:8]:<8s} vol {wd[2]:5.2f}'
        m, se, nb, n = paired(cfg, 'field', 'score', 'nofield'); log(line + f'   {m:+.4f} +- {se:.4f} {nb:2d}/{n}')
    log('log score of P(S_v = 1) against the expert label (the expert layer not applied), and AUC given pi of P(S_v = 1) inside / outside the outline (sites equal):')
    log('config            FIELD: score_S  change     AUC in   AUC out      NO FIELD: score_S  change     AUC in   AUC out')
    for cfg in CONFIGS:
        line = f'  {cfg:<14s}'
        for model in ('field', 'nofield'):
            b = site_mean('0', 'nofield', 'score_S'); s = site_mean(cfg, model, 'score_S')
            line += f'   {s:12.4f} {100 * (s - b) / abs(b):+7.2f} % {site_mean(cfg, model, "auc_in"):8.3f} {site_mean(cfg, model, "auc_out"):8.3f}      '
        log(line)
    log('by site, FIELD model: change of the expert-predictive score against the reference (per-voxel mean within a scan, scans equal); and the same for NO FIELD in brackets')
    for cfg in [c_ for c_ in CONFIGS if c_ != '0' and c_.split('|')[1] in ('0.02', '0.05')]:
        log(f'  {cfg:<14s} ' + '  '.join(f'{s[:6]} {site_mean(cfg, "field", "score", [s]) - site_mean("0", "nofield", "score", [s]):+.3f} ({site_mean(cfg, "nofield", "score", [s]) - site_mean("0", "nofield", "score", [s]):+.3f})' for s in sites))
    for model in ('field', 'nofield'):
        log(f'{model}: configurations not worse than {100 * TOL:.1f} % on the real outlines: {ok[model] or "none"}')
        tot = []; pick = {}
        for s in sites:                                              # leave one site out: best configuration on the other sites, scored on the site
            rest = [x for x in sites if x != s]; best = max(CONFIGS, key=lambda c_: site_mean('0', 'nofield', 'score', rest) if c_ == '0' else site_mean(c_, model, 'score', rest)); pick[s] = best
            tot.append(0.0 if best == '0' else site_mean(best, model, 'score', [s]) - site_mean('0', 'nofield', 'score', [s]))
        log(f'  leave one site out (best configuration on the other sites, scored on the held-out site against the reference): mean {np.mean(tot):+.4f}, better on {sum(v > 0 for v in tot)}/{len(sites)} sites; '
            f'chosen: ' + ', '.join(f'{s[:6]} {pick[s]} ({v:+.3f})' for s, v in zip(sites, tot)))
    log('windows with the largest expected volume / expert volume at w0 = 0 (outline larger than the expert tumour), FIELD score change and volume by configuration:')
    Wl = sorted(((w['cfg']['0']['field']['vol'] / max(w['expert'], 1), r['site'], w) for r in R for w in r['windows'] if w['expert'] >= 50), key=lambda v: -v[0])[:4]
    for v0, s, w in Wl:
        log(f'  {s:<16s} n {w["n"]:6d}, volume ratio at 0: {v0:.2f}: ' + '  '.join(
            f'{cfg} {w["cfg"][cfg]["field"]["score"] - w["cfg"]["0"]["nofield"]["score"]:+.3f} (vol {w["cfg"][cfg]["field"]["vol"] / max(w["expert"], 1):.2f}; no field {w["cfg"][cfg]["nofield"]["score"] - w["cfg"]["0"]["nofield"]["score"]:+.3f})'
            for cfg in CONFIGS if cfg != '0' and cfg.split('|')[1] in ('0.02', '0.05', '0.1')))
    acc = [w['cfg'][c_]['acc'] for r in R for w in r['windows'] for c_ in CONFIGS]; log(f'acceptance of the chains: median {np.median(acc):.2f}, minimum {min(acc):.2f}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', required=True); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--only', default=None); ap.add_argument('--report', action='store_true'); ap.add_argument('--tag', default='')
    ap.add_argument('--tumour-ref', dest='tumour_ref', default='outline', choices=['outline', 'expert'])
    ap.add_argument('--features', default='base4', choices=['base4', 'I+g2'])
    ap.add_argument('--sweeps', type=int, default=120); ap.add_argument('--burn0', type=int, default=60); ap.add_argument('--burn', type=int, default=25)
    a = ap.parse_args()
    if a.quick: a.sweeps, a.burn0, a.burn = 4, 4, 2
    O = paths.out_dir('bfield'); base = os.path.join(O, f'weight_{a.route}{"_expertref" if a.tumour_ref == "expert" else ""}{"_Ig2" if a.features == "I+g2" else ""}{a.tag}')
    if a.features != 'base4': F.image_features = _capture; logf = open(base + '.log', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    if a.report:
        rf = open(base + '.report.txt', 'w'); report(base + '.jsonl', lambda s: (print(s), rf.write(s + '\n'))); return
    t0 = time.time(); log(f'=== weight of the image evidence as a function of the distance to the outline (graph v17), route {a.route}, {len(CONFIGS)} configurations, '
                          f'tumour reference: {a.tumour_ref}, features: {a.features}, sweeps {a.sweeps} (burn {a.burn0} / {a.burn}){" QUICK" if a.quick else ""}, start {time.strftime("%F %T")}')
    j = json.load(open(os.path.join(O, f'v8fit_{a.route}.json'))); s_hat = float(j['fit']['s_hat']); man = json.load(open(os.path.join(O, f'v8fit_{a.route}.manifest.json')))
    picks = [tuple(p) for p in man['picks']['eval']] if a.only is None else [tuple(k.split('/')) for k in a.only.split(',')]
    import pandas as pd
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import bwin as BW
    R_ = os.path.join(BW.LED(), BW.RUNS[a.route]); c = pd.read_csv(os.path.join(R_, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(R_, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    ctx = dict(kb=KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base')), c=c, g=g, s_hat=s_hat)
    done = {json.loads(l)['scan'] for l in open(base + '.jsonl')} if os.path.exists(base + '.jsonl') else set()
    log(f'sigma_zeta {s_hat:.4f} (v8fit_{a.route}.json); scoring scans {len(picks)}, done already {len(done)}')
    with open(base + '.jsonl', 'a') as fout:
        for ds, case in picks:
            if f'{ds}/{case}' in done: continue
            try: run_scan(ds, case, a, ctx, log, fout)
            except Exception as e: log(f'  {ds}/{case}: error {type(e).__name__}: {e}')
    rf = open(base + '.report.txt', 'w'); report(base + '.jsonl', lambda s: (log(s), rf.write(s + '\n')))
    log(f'=== done, total {(time.time() - t0) / 60:.0f} min, end {time.strftime("%F %T")}')


if __name__ == '__main__':
    main()
