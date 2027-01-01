"""Stage 2, graph v17: the degraded-outline experiment that fixes the weight w_y of the appearance evidence; one route per process.
Plan: project doc stage2_degraded_outline_experiment_plan_2026-12-21 (rule fixed before any run). Reduced on 22 Dec: the edge evidence d_vw
left the graph (weight 0 by step 1 of the rule: on the real outlines the site-equal score was 27 % worse at w_d = 0.1), so only w_y is varied.

On R2Seg the agents' outlines already use the image, so real outlines cannot fix w_y. Here the outlines of the TRUE accepted groups are made
wrong on purpose (pancia_kb/stage2/degrade.py: shift 3 / 6 mm, grow 3 / 6 mm, shrink 2 / 4 mm, truncate 20 / 40 %, and the original), and
everything stage 2 derives from the outline is recomputed as at inference: host set, spatial prior (fixed coefficients, prior g2), region R,
anchor pools and background classes, the tumour distribution. Fixed, not recomputed: sigma_zeta (v8fit_<route>.json). The expert labels are
used for scoring only.
Scans: the scoring scans of the v8 run (2 per site; never v3). Per scan x version x w_y: inference chains on every window, warm-started from
the previous w_y of the same window. Scores per window, on the window's own region R (the same voxels for every w_y):
  per-voxel expert-predictive log score (4 batches kept for its Monte Carlo error), Brier score, expected / expert volume,
  average symmetric surface distance of {P(S = 1) >= 1/2} to the expert tumour, and of the given outline to the expert tumour (mm);
  expert tumour voxels outside R (lost whatever the weight).
Report (--report, also at the end): the rule of the plan
  1. keep the w_y that are at most TOL (0.5 %) worse than w_y = 0 on the original outlines;
  2. among them the best mean score on the degraded outlines (kinds equal, the two amounts of a kind equal, scans equal within a site, sites equal);
  3. leave one site out: choose on 8 sites, look at the 9th.
Resumable per scan x version. Output: <out>/bfield/degraded_<route>.jsonl, .log, .report.txt (summaries only; scan identifiers of the public sets).
Usage: python s2x_degraded.py --route ID [--quick] [--only ds/case,...] [--versions orig,shift3,...] [--report]"""
import os, sys, json, time, argparse, gc
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import fieldA as FA, fieldS as FS, region as RG, degrade as DG, paths      # noqa: E402

WY = [0.0, 0.002, 0.005]; TOL = 0.005; NB = 4; K0 = '0'
vname = lambda k, a: 'orig' if k == 'orig' else f'{k}{a:g}'


def chains(x, s_hat, sweeps, burn0, burn, seed):
    """all w_y on one window (one chain, warm-started from the previous w_y); returns {key: summaries}"""
    t = x['t']; vv = np.ones(len(t)); out = {}; G = FS.make(x, 0.0, 1.0, s_hat, w=0.0, seed=seed); first = True
    for wy in WY:
        G.w = float(wy); G.adapt = True
        for j in range(burn0 if first else burn):
            if j % 20 == 0: G.precond()
            G.sweep()
        first = False; G.precond(); G.adapt = False; P = np.zeros(G.n); PS = np.zeros(G.n); B = []; L = sweeps // NB; acc = []
        for b in range(NB):
            Pb = np.zeros(G.n)
            for j in range(L): G.sweep(); Pb += G.p_expert(vv); PS += G.pS(); acc.append(G.acc)
            P += Pb; Pb = np.clip(Pb / L, 1e-6, 1 - 1e-6); B.append(float(np.where(t, np.log(Pb), np.log1p(-Pb)).mean()))
        P = np.clip(P / (NB * L), 1e-6, 1 - 1e-6); PS = PS / (NB * L)
        out[f'{wy:g}'] = dict(score=float(np.where(t, np.log(P), np.log1p(-P)).mean()), batches=[round(v, 5) for v in B], brier=float(((P - t) ** 2).mean()),
                              vol_ratio=float(P.sum() / max(t.sum(), 1)), volS_ratio=float(PS.sum() / max(t.sum(), 1)),
                              assd=DG.assd(PS >= 0.5, t, x['coords'], x['sp']), acc=round(float(np.mean(acc)), 2))
    return out


def run_scan(ds, case, a, ctx, log, done, fout):
    from pancia_kb.stage2 import bwin as BW, expert as EX, interface_g as IG, host_g as HG
    import s2g_build as SB
    kb, c, g = ctx['kb'], ctx['c'], ctx['g']; site = EX.SITE_OF[ds]; key = f'{ds}/{case}'
    todo = [(k, am) for k, am in DG.VERSIONS if (a.versions is None or vname(k, am) in a.versions) and (key, vname(k, am)) not in done]
    if not todo: return
    fit = json.load(open(os.path.join(paths.out_dir('validation_g2', 'folds'), f'fit_{site}.json'))); assert len(fit['eta']) == 29
    gg = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
    s1 = BW.load_stage1(kb, ds, case, a.setting, a.route, c[(c.ds == ds) & (c.case == case)], gg)
    if s1 is None: log(f'  {key}: no accepted group'); return
    E = SB.expert(ds, case, tuple(s1['shape']))
    if E is None: log(f'  {key}: no expert labels'); return
    acc = gg[(gg['mode'] == a.setting) & (gg.dec_det == 'accepted')]; truth = {str(r_.group): str(r_.truth) for r_ in acc.itertuples()}
    organs_raw, _ = IG.whole_organs(kb, ds, case, tuple(s1['shape'])); beta = HG.load_beta(held_out=ds) if ds in BW.TESTBED else HG.load_beta()
    sp0 = np.asarray(s1['sp'], float)
    for kind, am in todo:
        vn = vname(kind, am); t0 = time.time(); orgs = dict(s1['organs']); Ls = []; na = False
        for L in s1['lesions']:
            L = dict(L); L.pop('_pi_w', None)
            if truth.get(str(L['group'])) == 'T':
                L = DG.relesion(L, kind, am, f'{key}/{L["group"]}/{vn}', organs_raw, orgs, sp0, int(s1['ax']), tuple(s1['shape']), beta)
                if L is None: na = True; break
            Ls.append(L)
        rec = dict(scan=key, site=site, version=vn, kind=kind, amount=am, windows=[])
        if na: rec['note'] = 'not applicable (a true lesion would vanish)'
        else:
            try: ws = BW.windows(dict(s1, lesions=Ls, organs=orgs), fit, E, SB, truth=truth)
            except Exception as e: ws = []; rec['note'] = f'windows failed: {type(e).__name__}: {e}'
            for j, w in enumerate(ws):
                real = [v == 'T' for v in w['meta']['truth']]
                if not any(real): continue
                try: r = RG.build(w, real=real)
                except Exception as e: rec.setdefault('skipped', []).append(f'c{j}: {type(e).__name__}: {e}'); continue
                if r is None: rec.setdefault('skipped', []).append(f'c{j}: no region / no anchor pool'); continue
                mt = r['meta']; sp = tuple(float(v) for v in r['sp']); LT, LB = RG.evidence(r); t = np.asarray(r['t'], bool); out = np.asarray(r['q']) > 0
                x = dict(pi=np.asarray(r['pi'], np.float64), coords=r['coords'], sp=sp, LT=LT, LB=LB, t=t, CE=FA.CoarseEps(r['coords'], sp))
                res = chains(x, ctx['s_hat'], a.sweeps, a.burn0, a.burn, seed=700 + j)
                pi = np.clip(x['pi'], 1e-6, 1 - 1e-6)
                rec['windows'].append(dict(cluster=j, n=int(len(t)), expert_in=int(t.sum()), expert_out=int(mt['expert_outside_region'] or 0), outline=int(out.sum()),
                                           assd_outline=DG.assd(out, t, r['coords'], sp), score_pi=float(np.where(t, np.log(pi), np.log1p(-pi)).mean()),
                                           vol_pi=float(pi.sum() / max(t.sum(), 1)), res=res))
        rec['sec'] = round(time.time() - t0); fout.write(json.dumps(rec) + '\n'); fout.flush()
        W = rec['windows']; nn = sum(w['n'] for w in W)
        sc = lambda k: sum(w['n'] * w['res'][k]['score'] for w in W) / nn if nn else float('nan')
        log(f'  {site} {key} {vn}: {len(W)} window(s), {nn} voxels, score at w_y ' + ', '.join(f'{k}: {sc(k):.4f}' for k in (f'{w:g}' for w in WY)) + ', pi as is '
            f'{(sum(w["n"] * w["score_pi"] for w in W) / nn if nn else float("nan")):.4f}; {rec.get("note", "")} {rec["sec"]}s')
    del s1, E; gc.collect()


# ------------------------------------------------------------------------------------------------------------------------------- report
def load(path):
    R = {}
    for l in open(path):
        r = json.loads(l); R[(r['scan'], r['version'])] = r
    return R


def table(R):
    """scan-level values: T[(site, scan, version)][combo] = dict(score, se, assd gain, vol ratio); windows weighted by their voxels"""
    T = {}
    for (scan, vn), r in R.items():
        W = r['windows']; nn = sum(w['n'] for w in W)
        if not nn: continue
        d = {}
        for k in W[0]['res']:
            sc = sum(w['n'] * w['res'][k]['score'] for w in W) / nn
            bt = np.array([[w['res'][k]['batches'][b] for b in range(NB)] for w in W]); bm = (np.array([w['n'] for w in W])[:, None] * bt).sum(0) / nn
            ga = [w['assd_outline'] - w['res'][k]['assd'] for w in W if w['assd_outline'] is not None and w['res'][k]['assd'] is not None]
            d[k] = dict(score=sc, se=float(bm.std(ddof=1) / np.sqrt(NB)), assd_gain=float(np.mean(ga)) if ga else None,
                        vol=sum(w['res'][k]['vol_ratio'] * w['expert_in'] for w in W) / max(sum(w['expert_in'] for w in W), 1))
        T[(r['site'], scan, vn)] = d
    return T


def site_mean(T, versions, key, field='score', sites=None):
    """sites equal, scans equal within a site; versions: kinds equal, the amounts of a kind equal"""
    out = []
    for s in sorted({k[0] for k in T}):
        if sites is not None and s not in sites: continue
        per_scan = []
        for scan in sorted({k[1] for k in T if k[0] == s}):
            kinds = {}
            for vn in versions:
                v = T.get((s, scan, vn), {}).get(key, {}).get(field)
                if v is not None: kinds.setdefault(vn.rstrip('0123456789.'), []).append(v)
            if kinds: per_scan.append(np.mean([np.mean(v) for v in kinds.values()]))
        if per_scan: out.append(np.mean(per_scan))
    return float(np.mean(out)) if out else float('nan')


def choose(T, sites=None):
    DEG = [vname(k, a) for k, a in DG.VERSIONS if k != 'orig']; keys = [f'{wy:g}' for wy in WY]
    ref = site_mean(T, ['orig'], K0, sites=sites); ok = [k for k in keys if site_mean(T, ['orig'], k, sites=sites) >= ref - TOL * abs(ref)]
    best = max(ok, key=lambda k: site_mean(T, DEG, k, sites=sites)); return best, ok, DEG, keys


def report(path, log):
    R = load(path); T = table(R); sites = sorted({k[0] for k in T})
    if not T: log('no results'); return
    best, ok, DEG, keys = choose(T)
    log(f'scans {len({k[1] for k in T})}, sites {len(sites)}, scan x version records {len(R)}; not applicable / failed: {sum(1 for r in R.values() if r.get("note"))}')
    log('w_y            original: score   rel. to w_y = 0   kept   degraded: score   gain over w_y = 0   surface distance gained (mm)   volume ratio')
    r0 = site_mean(T, ['orig'], K0); d0 = site_mean(T, DEG, K0)
    for k in keys:
        so = site_mean(T, ['orig'], k); sd = site_mean(T, DEG, k)
        log(f'  {k:<12s} {so:20.4f} {100 * (so - r0) / abs(r0):+13.2f} % {"yes" if k in ok else "no":>5s} {sd:17.4f} {sd - d0:+16.4f} {site_mean(T, DEG, k, "assd_gain"):+22.2f} {site_mean(T, DEG, k, "vol"):18.2f}')
    se = np.sqrt(np.mean([v[K0]['se'] ** 2 for v in T.values()]) / max(len({k[1] for k in T}), 1))
    log(f'Monte Carlo error of a mean score over the scans of one version (from the batches, rough): {se:.4f}; tolerance of step 1: {TOL * abs(r0):.4f}')
    log(f'chosen by the rule: w_y = {best}' + (' (no w_y > 0 beats w_y = 0 on the degraded outlines)' if best == K0 else ''))
    log('by kind, degraded score: w_y = 0 -> chosen; surface distance gained (mm): w_y = 0 -> chosen; and the score of pi as is')
    for kd in ('shift', 'grow', 'shrink', 'trunc'):
        vs = [v for v in DEG if v.startswith(kd)]
        X = [w for r in R.values() if r['kind'] == kd for w in r['windows']]
        log(f'  {kd:<7s} {site_mean(T, vs, K0):.4f} -> {site_mean(T, vs, best):.4f};  {site_mean(T, vs, K0, "assd_gain"):+.2f} -> {site_mean(T, vs, best, "assd_gain"):+.2f};  '
            f'pi {sum(w["n"] * w["score_pi"] for w in X) / max(sum(w["n"] for w in X), 1):.4f} (voxel-weighted); expert tumour outside the region: '
            f'{100 * sum(w["expert_out"] for w in X) / max(sum(w["expert_in"] + w["expert_out"] for w in X), 1):.1f} %; outline to expert surface distance '
            f'{np.mean([w["assd_outline"] for w in X if w["assd_outline"] is not None]):.2f} mm')
    log('leave one site out: chosen on the other sites; on the held-out site: degraded score w_y = 0 -> chosen, original score w_y = 0 -> chosen')
    wins = 0
    for s in sites:
        if len(sites) < 2: break
        b, _, _, _ = choose(T, sites=[x for x in sites if x != s]); a0 = site_mean(T, DEG, K0, sites=[s]); a1 = site_mean(T, DEG, b, sites=[s]); wins += a1 > a0
        log(f'  {s:<16s} {b:<10s} {a0:.4f} -> {a1:.4f} ({a1 - a0:+.4f});  {site_mean(T, ["orig"], K0, sites=[s]):.4f} -> {site_mean(T, ["orig"], b, sites=[s]):.4f}')
    log(f'held-out sites where the chosen w_y beats w_y = 0 on the degraded outlines: {wins} of {len(sites)}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', required=True); ap.add_argument('--setting', default='BP+VT'); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--only', default=None); ap.add_argument('--versions', default=None); ap.add_argument('--report', action='store_true'); ap.add_argument('--tag', default='')
    ap.add_argument('--sweeps', type=int, default=200); ap.add_argument('--burn0', type=int, default=80); ap.add_argument('--burn', type=int, default=30)
    a = ap.parse_args(); a.versions = None if a.versions is None else set(a.versions.split(','))
    if a.quick: a.sweeps, a.burn0, a.burn = 8, 6, 2
    O = paths.out_dir('bfield'); base = os.path.join(O, f'degraded_{a.route}{a.tag}'); logf = open(base + '.log', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    if a.report:
        rf = open(base + '.report.txt', 'w'); report(base + '.jsonl', lambda s: (print(s), rf.write(s + '\n'))); return
    t0 = time.time(); log(f'=== degraded-outline experiment (graph v17), route {a.route}, setting {a.setting}, w_y {WY}, sweeps {a.sweeps} (burn {a.burn0} / {a.burn})'
                          f'{" QUICK" if a.quick else ""}, start {time.strftime("%F %T")}')
    j = json.load(open(os.path.join(O, f'v8fit_{a.route}.json'))); assert j['fit']['done']; s_hat = float(j['fit']['s_hat']); log(f'sigma_zeta {s_hat:.4f} (v8fit_{a.route}.json)')
    man = json.load(open(os.path.join(O, f'v8fit_{a.route}.manifest.json')))
    picks = [tuple(p) for p in man['picks']['eval']] if a.only is None else [tuple(k.split('/')) for k in a.only.split(',')]
    import pandas as pd
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import bwin as BW
    R_ = os.path.join(BW.LED(), BW.RUNS[a.route]); c = pd.read_csv(os.path.join(R_, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(R_, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    ctx = dict(kb=KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base')), c=c, g=g, s_hat=s_hat)
    done = set(load(base + '.jsonl')) if os.path.exists(base + '.jsonl') else set()
    log(f'scans {len(picks)}, versions {len(DG.VERSIONS)}, w_y values {len(WY)}; done already: {len(done)} scan x version')
    with open(base + '.jsonl', 'a') as fout:
        for ds, case in picks:
            try: run_scan(ds, case, a, ctx, log, done, fout)
            except Exception as e: log(f'  {ds}/{case}: error {type(e).__name__}: {e}')
    rf = open(base + '.report.txt', 'w'); report(base + '.jsonl', lambda s: (log(s), rf.write(s + '\n')))
    log(f'=== done, total {(time.time() - t0) / 60:.0f} min, end {time.strftime("%F %T")}')


if __name__ == '__main__':
    main()
