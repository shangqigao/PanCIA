"""Stage 2, graph v20, step 2 (30 Dec 2026): the inference model (b) on whole windows, false accepted groups included.

Per accepted group L of a window:  rho_L (calibrated stage-1 probability that the group is a tumour), q(g_in), q(g_out) (pancia_kb/stage2/cred.py).
Expert-label probability of a voxel:   p_v = 1 - prod_L (1 - rho_L E_g[pi~_L,v]),   pi~_L = pi_L shifted inside the outline of L to the mean g_in.
Variants scored against the expert labels (ablation):  pi (every accepted group at its full pi: the model without credibility), pi_rho, pi_g,
full (rho and g), truth / truth_g (reference: the false groups removed by an oracle, as in the evaluations up to 29 Dec).
Volume of the window: sum_L z_L g_in,L n_L / g_out,L with z_L ~ Bernoulli(rho_L), n_L the voxels of the outline; with --field also from samples of the
residual field (a = KT Phi^-1(p) + sigma zeta + noise; isotropic; sigma and ell from stage2_field_fit.json, re-fitted 31 Dec: 0.7, 5 mm).
Groups whose truth cannot be judged (excl) are hidden with their range {pi_L >= 0.02}, as in the fits. Scored region: {pi >= 0.02} of the judged groups.
q(g_in) has a mass 1 - rho_L at 0 (g_in is defined for every accepted group; a false group has g_in = 0), so "rho" below is that weight.
Scans: --scans scoring: the scoring scans of the v8 manifest (not used by the credibility fit); --scans training: the training scans (all, or
--per-site N per site, seeded), any --setting (BP+VT, BP, VT), each predicted by a model that did not see it (route ID: the fold model without the scan; route OOD: the model without the site).
Writes scores and counts only; resumable.
  python s2c_eval.py --route ID [--scans training --per-site 40] [--part 0 --parts 2] [--field 24]      python s2c_eval.py --route ID [--scans training] --report"""
import os, sys, json, time, argparse, glob
K0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, K0); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
PI_MIN = 0.02; NS = 400; VARIANTS = ('pi', 'pi_rho', 'pi_g', 'full', 'truth', 'truth_g')


def dice(a, b):
    s = a.sum() + b.sum(); return float(2.0 * (a & b).sum() / s) if s else None


def nll(p, t):
    return float(-np.where(t, np.log(p), np.log1p(-p)).mean()) if len(t) else None


def eval_window(w, les, n_field, rng, max_n, log):
    from pancia_kb.stage2 import cred as CR
    from scipy.special import ndtri
    truth = list(w['meta']['truth']); t = np.asarray(w['t'], bool); n = len(t); J = [i for i, v in enumerate(truth) if v in ('T', 'F')]; hidden = np.zeros(n, bool)
    for i, v in enumerate(truth):
        if v not in ('T', 'F'): hidden |= np.asarray(w['piL'][i]) >= PI_MIN
    if not J: return None
    PL = [np.clip(np.asarray(w['piL'][i], np.float64), 1e-6, 1 - 1e-6) for i in J]; IN = [np.asarray(w['qL'][i]) > 0 for i in J]; isT = np.array([truth[i] == 'T' for i in J]); L = [les[i] for i in J]
    reg = (CR.noisy_or(PL) >= PI_MIN) & ~hidden
    if reg.sum() < 50: return None
    sp = np.asarray(w['meta']['sp'], float); vox = float(np.prod(sp) / 1000.0); zero = np.zeros(n)
    EX = [CR.expect_shift(PL[k], IN[k], *CR.nodes(*L[k]['g_in'])) for k in range(len(J))]
    V = dict(pi=CR.noisy_or(PL), pi_rho=CR.noisy_or([L[k]['rho'] * PL[k] for k in range(len(J))]), pi_g=CR.noisy_or(EX), full=CR.noisy_or([L[k]['rho'] * EX[k] for k in range(len(J))]),
             truth=CR.noisy_or([PL[k] if isT[k] else zero for k in range(len(J))]), truth_g=CR.noisy_or([EX[k] if isT[k] else zero for k in range(len(J))]))
    own = isT[np.argmax(np.stack(PL), axis=0)]; tr = t[reg]; oT = own[reg]; UT = np.zeros(n, bool)
    for k in range(len(J)):
        if isT[k]: UT |= IN[k]
    out = dict(n=int(reg.sum()), expert=int(tr.sum()), vox_ml=vox, nT=int(oT.sum()), nF=int((~oT).sum()), n_true=int(isT.sum()), n_false=int((~isT).sum()), hidden_groups=len(truth) - len(J),
               g_in_T=float(t[UT & reg].mean()) if (UT & reg).any() else None, g_out_T=float(t[UT & reg].sum() / tr.sum()) if tr.sum() else None, scores={}, lesions=[])
    for k in range(len(J)):
        m = IN[k] & reg; out['lesions'].append(dict(truth='T' if isT[k] else 'F', rho=round(L[k]['rho'], 4), mu_in=round(float(L[k]['g_in'][0]), 4), mu_out=round(float(L[k]['g_out'][0]), 4), n_in=int(m.sum()), g_in=float(t[m].mean()) if m.any() else None))
    for nm, p in V.items():
        p = np.clip(p[reg], 1e-6, 1 - 1e-6); out['scores'][nm] = dict(ll=nll(p, tr), ll_T=nll(p[oT], tr[oT]), ll_F=nll(p[~oT], tr[~oT]), dice=dice(p >= 0.5, tr), ml=float(p.sum() * vox))
    out['expert_ml'] = float(tr.sum() * vox); n_in = np.array([(IN[k] & reg).sum() for k in range(len(J))], float); q = [0.1, 0.5, 0.9]
    gi = np.stack([CR.draw_g(*L[k]['g_in'], rng, NS) for k in range(len(J))]); go = np.stack([CR.draw_g(*L[k]['g_out'], rng, NS, lo=0.05, hi=0.99) for k in range(len(J))]); z = rng.random((len(J), NS)) < np.array([l['rho'] for l in L])[:, None]
    out['vol'] = dict(full=[float(v) for v in np.quantile((z * gi * n_in[:, None] / go).sum(0) * vox, q)], truth_g=[float(v) for v in np.quantile((isT[:, None] * gi * n_in[:, None] / go).sum(0) * vox, q)],
                      mean_full=float((z * gi * n_in[:, None] / go).sum(0).mean() * vox), p_zero=float(((z * n_in[:, None]).sum(0) == 0).mean()))
    if n_field and reg.sum() <= max_n:
        from pancia_kb.stage2 import fieldV as FV
        SIGMA, ELL = CR.field_fit(); t0 = time.time(); cs = np.asarray(w['coords'])[reg]; F = FV.VoxField(cs, sp, seed=11, n_var=40, ell=ELL); Z = F.draw(n_field); one = np.ones(n); vs = []; ds = []; INr = [m[reg] for m in IN]
        se = float(np.sqrt(CR.SIGMA_E ** 2 + CR.TAU_E ** 2))
        for s in range(n_field):
            zz = rng.random(len(J)) < np.array([l['rho'] for l in L]); g1 = [float(CR.draw_g(*L[k]['g_in'], rng, 1)[0]) for k in range(len(J))]; g2 = [float(CR.draw_g(*L[k]['g_out'], rng, 1, lo=0.05, hi=0.99)[0]) for k in range(len(J))]
            p = np.clip(CR.noisy_or([CR.shift_inside(PL[k], IN[k], one, g1[k]) if zz[k] else zero for k in range(len(J))])[reg], 1e-6, 1 - 1e-6)
            a = CR.KT * ndtri(p) + SIGMA * Z[s] + np.sqrt(1 - SIGMA ** 2) * rng.standard_normal(len(p)); te = a + se * rng.standard_normal(len(p)) > 0
            vs.append(sum((te & INr[k]).sum() / g2[k] for k in range(len(J))) * vox); ds.append(dice(te, tr))
        dd = [v for v in ds if v is not None]; out['field'] = dict(vol=[float(v) for v in np.quantile(vs, q)], dice_mean=float(np.mean(dd)) if dd else None, dice_best=float(np.max(dd)) if dd else None, n=n_field, sec=round(time.time() - t0))
    return out


def report(route, log, tag=''):
    from pancia_kb.stage2 import paths
    O = paths.out_dir('credibility'); R = list({r['scan']: r for r in (json.loads(l) for p in sorted(glob.glob(os.path.join(O, f'eval_{route}{tag}.part*.jsonl'))) for l in open(p))}.values())
    log(f"route {route}: scans {len(R)}, errors {sum('error' in r for r in R)}, windows {sum(len(r['windows']) for r in R)}"); R = [r for r in R if r['windows']]; sites = sorted({r['site'] for r in R})
    W = [w for r in R for w in r['windows']]; les = [l for w in W for l in w['lesions']]
    log(f"judged accepted groups {len(les)}: true {sum(l['truth'] == 'T' for l in les)}, false {sum(l['truth'] == 'F' for l in les)}; hidden (cannot be judged) {sum(w['hidden_groups'] for w in W)}; mean rho of the true {np.mean([l['rho'] for l in les if l['truth'] == 'T']):.2f}, of the false {np.mean([l['rho'] for l in les if l['truth'] == 'F'] or [np.nan]):.2f}")
    def site_mean(f):
        per = {}
        for r in R:
            v = f(r)
            if v is not None: per.setdefault(r['site'], []).append(v)
        return float(np.mean([np.mean(v) for v in per.values()])) if per else float('nan')
    def pooled(r, v, key, cnt):
        ws = [(w[cnt], w['scores'][v][key]) for w in r['windows'] if w['scores'][v][key] is not None and w[cnt] > 0]; return sum(a * b for a, b in ws) / sum(a for a, _ in ws) if ws else None
    log('expert-label log loss (lower is better; windows pooled by voxels within a scan, scans equal within a site, sites equal), Dice of p >= 0.5, predicted / expert volume:')
    log(f"  {'variant':9s} {'all':>8s} {'true grp':>9s} {'false grp':>9s} {'Dice':>7s} {'volume ratio':>13s} {'ml in windows without expert tumour':>37s}")
    for v in VARIANTS:
        dc = site_mean(lambda r: (lambda x: float(np.mean(x)) if x else None)([w['scores'][v]['dice'] for w in r['windows'] if w['expert'] > 0 and w['scores'][v]['dice'] is not None]))
        vr = site_mean(lambda r: (sum(w['scores'][v]['ml'] for w in r['windows']) / sum(w['expert_ml'] for w in r['windows'])) if sum(w['expert_ml'] for w in r['windows']) > 0 else None)
        fz = [w['scores'][v]['ml'] for w in W if w['expert'] == 0]
        log(f"  {v:9s} {site_mean(lambda r: pooled(r, v, 'll', 'n')):8.4f} {site_mean(lambda r: pooled(r, v, 'll_T', 'nT')):9.4f} {site_mean(lambda r: pooled(r, v, 'll_F', 'nF')):9.4f} {dc:7.3f} {vr:13.2f} {np.mean(fz) if fz else float('nan'):20.2f} (n {len(fz)})")
    def cov(ws, get):
        x = [(get(w), w['expert_ml']) for w in ws if get(w) is not None]
        return (f"coverage of the 80 % interval {np.mean([a[0] <= e <= a[2] for a, e in x]):.2f}, relative width {np.median([(a[2] - a[0]) / max(a[1], 1e-6) for a, e in x]):.2f}, median / expert {np.median([a[1] / e for a, e in x if e > 0]) if any(e > 0 for _, e in x) else float('nan'):.2f} (n {len(x)})") if x else 'none'
    kinds = (('all windows', W), ('with expert tumour', [w for w in W if w['expert'] > 0]), ('over-drawn (g_in < 0.6)', [w for w in W if w['g_in_T'] is not None and w['g_in_T'] < 0.6]),
             ('under-drawn only', [w for w in W if w['g_in_T'] is not None and w['g_in_T'] >= 0.6 and w['g_out_T'] is not None and w['g_out_T'] < 0.6]),
             ('good', [w for w in W if w['g_in_T'] is not None and w['g_in_T'] >= 0.6 and w['g_out_T'] is not None and w['g_out_T'] >= 0.6]), ('no true group', [w for w in W if w['n_true'] == 0]))
    log('volume of the window:')
    for nm, ws in kinds:
        if not ws: continue
        log(f'  {nm} ({len(ws)} windows)'); log('     rho and g:            ' + cov(ws, lambda w: w['vol']['full'])); log('     g, truth known:       ' + cov(ws, lambda w: w['vol']['truth_g']))
        if any('field' in w for w in ws): log('     rho, g and the field: ' + cov(ws, lambda w: w['field']['vol'] if 'field' in w else None))
    fw = [w for w in W if 'field' in w and w['field']['dice_mean'] is not None]
    if fw: log(f"samples with the field ({len(fw)} windows with expert tumour): Dice of a sample, mean {np.mean([w['field']['dice_mean'] for w in fw]):.3f}, best of {fw[0]['field']['n']} {np.mean([w['field']['dice_best'] for w in fw]):.3f}; Dice of p >= 0.5 (full) on the same windows {np.mean([w['scores']['full']['dice'] for w in fw if w['scores']['full']['dice'] is not None]):.3f}")
    log('by window kind, log loss pi -> full (voxels pooled): ' + '; '.join(f"{nm} {sum(w['n'] * w['scores']['pi']['ll'] for w in ws) / sum(w['n'] for w in ws):.4f} -> {sum(w['n'] * w['scores']['full']['ll'] for w in ws) / sum(w['n'] for w in ws):.4f}" for nm, ws in kinds if ws))
    log('by site, log loss pi -> full: ' + '  '.join(f"{s[:8]} {np.mean([pooled(r, 'pi', 'll', 'n') for r in R if r['site'] == s]):.4f} -> {np.mean([pooled(r, 'full', 'll', 'n') for r in R if r['site'] == s]):.4f}" for s in sites))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', default='ID'); ap.add_argument('--setting', default='BP+VT'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--field', type=int, default=0); ap.add_argument('--max-n', type=int, default=400000); ap.add_argument('--budget', type=float, default=1e9); ap.add_argument('--only', default=None); ap.add_argument('--report', action='store_true'); ap.add_argument('--scans', default='scoring', choices=('scoring', 'training')); ap.add_argument('--per-site', type=int, default=0, help='training scans per site (seeded); 0 = all'); ap.add_argument('--source', default='training', help='training (default), trainchk, v3: pancia_kb/stage2/sources.py'); ap.add_argument('--fit', default='fold', choices=('fold', 'final')); a = ap.parse_args()
    ext = a.source not in ('training', 'trainchk'); tag = f'_{a.source}_{a.setting}' if a.source != 'training' else ('' if a.scans == 'scoring' else f'_training_{a.setting}')
    if ext:          # held-back scans: expert labels are read here, so this runs only inside the pre-registered read
        assert a.fit == 'final', 'scans outside the training set are scored with the final models: --fit final'
        assert a.report or os.environ.get('PANCIA_V3_READ') == '1', 'the expert labels of held-back scans are read once, by run_s2_v3_read.sh'
    from pancia_kb.stage2 import paths
    O = paths.out_dir('credibility')
    if a.report:
        with open(os.path.join(O, f'eval_{a.route}{tag}.report.txt'), 'w') as fh: report(a.route, lambda s: (print(s), fh.write(s + '\n')), tag)
        return
    import pandas as pd
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import bwin as BW, expert as EX, cred as CR, sources as SO, frozen as FZ
    import s2g_build as SB
    fzman = FZ.verify()
    outp = os.path.join(O, f'eval_{a.route}{tag}.part{a.part}.jsonl'); logf = open(outp.replace('.jsonl', '.log'), 'a'); t00 = time.time()
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    man = json.load(open(os.path.join(paths.out_dir('bfield'), f'v8fit_{a.route}.manifest.json'))); pool = [list(p) for p in man['picks']['eval']]
    if a.scans == 'training':
        tr = set()
        for f in glob.glob(os.path.join(paths.out_dir('lprior', 'cache'), f'done_{a.route}*.txt')): tr |= set(open(f).read().split())
        tr = sorted(tr - {f'{p[0]}/{p[1]}' for p in pool}); by = {}
        for k in np.random.default_rng(0).permutation(len(tr)): by.setdefault(EX.SITE_OF[tr[k].split('/')[0]], []).append(tr[k].split('/', 1))
        pool = [p for s_ in sorted(by) for p in by[s_][:a.per_site or None]]
    c, g = SO.tables(a.source, a.route)
    if ext: pool = [list(p) for p in SO.scans(a.source, a.route, g)]
    picks = [p for i, p in enumerate(pool) if i % a.parts == a.part]
    if a.only: picks = [p for p in pool if f'{p[0]}/{p[1]}' == a.only]
    done = {json.loads(l)['scan'] for p_ in glob.glob(os.path.join(O, f'eval_{a.route}{tag}.part*.jsonl')) for l in open(p_)}; todo = [p for p in picks if f'{p[0]}/{p[1]}' not in done]
    log('frozen version ' + (f"{fzman['version']} ({fzman['frozen']}), verified" if fzman else 'none: working copies of the fitted files'))
    log(f'=== s2c_eval source {a.source} fit {a.fit} route {a.route} setting {a.setting} part {a.part}/{a.parts}: {len(todo)} of {len(picks)} {a.scans} scans to do; field samples {a.field}')
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base')); M = CR.Model()
    d = SO.candidates(a.source, a.route); d = d[d['mode'] == a.setting]; H = SO.host_rows(a.source, a.route); rng = np.random.default_rng(7)
    assert H, 'no host-relative geometry for this source and route: run s2q_hostgeo.py first'
    for ds, case in todo:
        key = f'{ds}/{case}'
        if time.time() - t00 > a.budget: log('budget reached'); break
        t0 = time.time(); site = EX.SITE_OF[ds]; rec = dict(scan=key, site=site, windows=[]); log(f'--- {site} {key}')
        try:
            fit = json.load(open(paths.fold_fit(site) if a.fit == 'fold' else paths.param_path('stage2_fit_g2.json'))); gg = SO.groups_of(a.source, g, ds, case)
            s1 = SO.load_stage1(a.source, kb, ds, case, a.setting, a.route, c[(c.ds == ds) & (c.case == case)], gg)
            if s1 is None: raise RuntimeError('no accepted group')
            E = SB.expert(ds, case, tuple(s1['shape'])); acc = gg[(gg['mode'] == a.setting) & (gg.dec_det == 'accepted')]; truth = {str(r_.group): str(r_.truth) for r_ in acc.itertuples()}
            pc = {str(L['group']): CR.rho_group(L['p_cal']) for L in s1['lesions']}; dd = d[(d.ds == ds) & (d.case == case)]
            for j, w in enumerate(BW.windows(s1, fit, E, SB, truth=truth)):
                les = []
                for gid in w['meta']['groups']:
                    m = dd[dd.group == str(gid)]
                    X = pd.DataFrame([CR.group_features(m, H.get((key, a.setting, str(gid)), {})) if len(m) else {k: np.nan for k in CR.FEAT}])[CR.FEAT]; pr = M.params(X, a.route, site if a.fit == 'fold' else None, scan=key if a.fit == 'fold' else None)
                    les.append(dict(rho=pc[str(gid)], g_in=(float(pr['g_in'][0][0]), pr['g_in'][1], pr['g_in'][2]), g_out=(float(pr['g_out'][0][0]), pr['g_out'][1], pr['g_out'][2])))
                r = eval_window(w, les, a.field, rng, a.max_n, log)
                if r is None: continue
                rec['windows'].append(r); log(f"  window {j}: {r['n']} voxels, groups true {r['n_true']} false {r['n_false']} hidden {r['hidden_groups']}; log loss pi {r['scores']['pi']['ll']:.4f} -> full {r['scores']['full']['ll']:.4f} (truth_g {r['scores']['truth_g']['ll']:.4f})")
        except Exception as ex:
            log(f'  error {type(ex).__name__}: {ex}'); rec['error'] = str(ex)
        rec['sec'] = round(time.time() - t0); open(outp, 'a').write(json.dumps(rec) + '\n'); log(f'  done {key} {rec["sec"]}s')
    log('=== done')


if __name__ == '__main__': main()
