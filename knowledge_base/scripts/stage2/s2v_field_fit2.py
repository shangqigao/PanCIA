"""Stage 2, graph v20 (31 Dec 2026): re-fit of the residual field of the posterior, a_v = kappa Phi^-1(pi~_v) + sigma_zeta zeta_v + noise
(isotropic voxel field, pancia_kb/stage2/fieldV.py), by the held-out (block) expert-predictive score (fieldVp.py).

Differences from the fit of 27 Dec (s2v_field_fit.py): (1) kappa = sqrt(1 + sigma_e^2 + tau_e^2), so that the predicted expert-label probability
without the field is pi~ (the expert perturbation is counted once); (2) the mean is pi~, the geometric posterior shifted inside each true
accepted group to its g_in: the field is the residual GIVEN g, so g_in is the group's actual value, computed from the VISIBLE blocks only
(the hidden labels are not used); (3) isotropic field only; (4) the region is built as in s2c_eval.py (true accepted groups; every other
accepted group hidden with {pi_L >= 0.02}); no image is used beyond what bwin.windows reads.
For comparison every cell is also fitted with the unshifted pi (mean 'pi'). Training scans of the v8 manifest. Stage 2 is agent-agnostic: one
sigma_zeta and one ell for the three outline versions; --setting runs one version, the report pools the versions found and shows each alone.
Scores and counts only.
  python s2v_field_fit2.py --route ID --setting BP [--part 0 --parts 2] [--block 16] [--ells 2.5,5,10]        python s2v_field_fit2.py --route ID --report"""
import os, sys, json, time, argparse, glob
K0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, K0); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ELLS = (2.5, 5.0, 10.0); SIGS = (0.3, 0.5, 0.7, 0.85, 0.95, 0.99); MEANS = ('pit', 'pi'); SWEEPS, BURN, NVAR = 24, 8, 40; PI_MIN = 0.02


def run_window(w, block, max_n, log):
    from pancia_kb.stage2 import fieldV as FV, fieldVp as FP, cred as CR
    truth = list(w['meta']['truth']); t_all = np.asarray(w['t'], bool); n = len(t_all); J = [i for i, v in enumerate(truth) if v == 'T']; hidden = np.zeros(n, bool)
    if not J: return None
    for i, v in enumerate(truth):
        if v != 'T': hidden |= np.asarray(w['piL'][i]) >= PI_MIN
    PL = [np.clip(np.asarray(w['piL'][i], np.float64), 1e-6, 1 - 1e-6) for i in J]; IN = [np.asarray(w['qL'][i]) > 0 for i in J]; reg = (CR.noisy_or(PL) >= PI_MIN) & ~hidden
    if reg.sum() < 200 or t_all[reg].sum() < 50: return None
    if reg.sum() > max_n: log(f'    {int(reg.sum())} voxels, over --max-n, skipped'); return None
    sp = np.asarray(w['meta']['sp'], float); cs = np.asarray(w['coords'])[reg]; t = t_all[reg]; vis = FP.blocks(cs, sp, block); hid = ~vis; V = np.zeros(n, bool); V[np.flatnonzero(reg)[vis]] = True; one = np.ones(n); g = []
    for k in range(len(J)):
        m = IN[k] & V
        if m.sum() < 20: m = IN[k] & reg
        g.append(float(np.clip(t_all[m].mean(), 0.02, 0.98)) if m.any() else None)
    PT = [CR.shift_inside(PL[k], IN[k], one, g[k]) if g[k] is not None else PL[k] for k in range(len(J))]
    P = dict(pi=np.clip(CR.noisy_or(PL)[reg], 1e-6, 1 - 1e-6), pit=np.clip(CR.noisy_or(PT)[reg], 1e-6, 1 - 1e-6))
    out = dict(n=int(reg.sum()), expert=int(t.sum()), hidden=int(hid.sum()), groups=len(J), g_in=[round(v, 3) if v is not None else None for v in g], sp=[float(v) for v in sp],
               prior={m: FP.prior_score(P[m], t, hid, kappa=CR.KT) for m in MEANS}, cells={}, cg_fail=0)
    for e in ELLS:
        t0 = time.time(); F = FV.VoxField(cs, sp, seed=11, n_var=NVAR, ell=e)
        for m in MEANS:
            for s in SIGS:
                sc, _, its, fl = FP.heldout(F, P[m], t, vis, s, sweeps=SWEEPS, burn=BURN, seed=3, kappa=CR.KT); out['cells'][f'{m}|{e:g}|{s:g}'] = round(sc, 5); out['cg_fail'] += fl
        log(f"    ell {e:g}: {time.time() - t0:.0f}s, CG its {its:.0f}; " + '; '.join(m + ' ' + ' '.join(f"{out['cells'][f'{m}|{e:g}|{s:g}']:.4f}" for s in SIGS) + f" (no field {out['prior'][m]:.4f})" for m in MEANS) + (f"; solves not converged so far: {out['cg_fail']}" if out['cg_fail'] else ''))
    return out


def report(route, block, log):
    """pooled over the outline versions found (stage 2 is agent-agnostic: one sigma_zeta, one ell for BP+VT, BP and VT), then each version alone"""
    from pancia_kb.stage2 import paths
    global ELLS, SIGS, MEANS
    R = list({(r['scan'], r['setting']): r for p in sorted(glob.glob(os.path.join(paths.out_dir('bfield'), f'vfit2_{route}_*_b{block:g}.part*.jsonl'))) for r in map(json.loads, open(p))}.values())
    log(f"records (scan x outline version) {len(R)}, errors {sum('error' in r for r in R)}; solves not converged: {sum(w.get('cg_fail', 0) for r in R for w in r['windows'])}"); R = [r for r in R if r['windows']]
    sites = sorted({r['site'] for r in R}); sets = [s_ for s_ in ('BP+VT', 'BP', 'VT') if any(r['setting'] == s_ for r in R)]
    ks = set.intersection(*[set(w['cells']) for r in R for w in r['windows']])          # the cells every window has
    MEANS = tuple(m for m in ('pit', 'pi') if any(k.startswith(m + '|') for k in ks)); SIGS = tuple(sorted({float(k.split('|')[2]) for k in ks}))
    ELLS = tuple(e for e in sorted({float(k.split('|')[1]) for k in ks}) if all(f'{m}|{e:g}|{s_:g}' in ks for m in MEANS for s_ in SIGS))
    cnt = ', '.join(s_ + ' ' + str(sum(r['setting'] == s_ for r in R)) for s_ in sets)
    log(f"with windows {len(R)} ({cnt}), windows {sum(len(r['windows']) for r in R)}, sites {len(sites)}; held-out expert-predictive log score (higher is better; records equal within a site, sites equal)")
    def sv(r, k, m=None): return sum(w['hidden'] * (w['cells'][k] if m is None else w['prior'][m]) for w in r['windows']) / sum(w['hidden'] for w in r['windows'])
    def sm(RR, k, m=None, drop=None, only=None):
        per = {}
        for r in RR:
            if r['site'] != drop and (only is None or r['site'] == only): per.setdefault(r['site'], []).append(sv(r, k, m))
        return float(np.mean([np.mean(v) for v in per.values()])) if per else float('nan')
    def grid(RR, m): return np.array([[sm(RR, f'{m}|{e:g}|{s:g}') for s in SIGS] for e in ELLS])
    best = {}
    for m in MEANS:
        M = grid(R, m); i, j = np.unravel_index(M.argmax(), M.shape); best[m] = (ELLS[i], SIGS[j], M[i, j]); kb = f'{m}|{ELLS[i]:g}|{SIGS[j]:g}'
        log(f"== all outline versions pooled, mean = {'pi~ (shifted to g_in)' if m == 'pit' else 'pi (unshifted)'}: without the field {sm(R, None, m):.4f}; rows ell {ELLS} mm, columns sigma_zeta {SIGS}"); log(str(np.round(M, 4)))
        log(f'  best: ell {ELLS[i]:g} mm, sigma_zeta {SIGS[j]:g}, score {M[i, j]:.4f} (gain over no field {M[i, j] - sm(R, None, m):+.4f})')
        ch = []
        for s_ in sites:
            Md = np.array([[sm(R, f'{m}|{e:g}|{s:g}', drop=s_) for s in SIGS] for e in ELLS]); a, b = np.unravel_index(Md.argmax(), Md.shape); k = f'{m}|{ELLS[a]:g}|{SIGS[b]:g}'; ch.append((s_[:6], ELLS[a], SIGS[b], round(sm(R, k, only=s_) - sm(R, None, m, only=s_), 4)))
        log('  leave one site out (held-out site, chosen ell, chosen sigma, held-out gain over no field): ' + str(ch))
        # is the sample enough? bootstrap over the records within a site: how often is each cell chosen
        keys = [f'{m}|{e:g}|{s:g}' for e in ELLS for s in SIGS]; S_ = np.array([[sv(r, k) for k in keys] for r in R]); st = np.array([r['site'] for r in R]); rng = np.random.default_rng(0); cnt = {}; nb = 2000
        for _ in range(nb):
            idx = np.concatenate([rng.choice(np.flatnonzero(st == q), int((st == q).sum())) for q in sites]); k = keys[int(np.mean([S_[idx][st[idx] == q].mean(0) for q in sites], axis=0).argmax())]; cnt[k] = cnt.get(k, 0) + 1
        log('  bootstrap over records within a site (2000 resamples), share of resamples choosing each cell (ell | sigma): ' + ', '.join(f"{k.split('|', 1)[1]} {100 * v / nb:.0f}%" for k, v in sorted(cnt.items(), key=lambda z: -z[1])[:6]))
        d = S_[:, keys.index(kb)][:, None] - S_; se = d.std(0, ddof=1) / np.sqrt(len(R)); log('  cells not distinguishable from the chosen one (difference below 2 standard errors over records): ' + (', '.join(f"{k.split('|', 1)[1]} ({d[:, j].mean():+.4f} +- {se[j]:.4f})" for j, k in enumerate(keys) if k != kb and d[:, j].mean() < 2 * se[j]) or 'none'))
        for s_ in sets:          # does one pair of parameters suit every outline version?
            RS = [r for r in R if r['setting'] == s_]; Ms = grid(RS, m); a, b = np.unravel_index(Ms.argmax(), Ms.shape)
            log(f"  {s_} alone: best ell {ELLS[a]:g} mm, sigma_zeta {SIGS[b]:g}, score {Ms[a, b]:.4f}; at the pooled choice {sm(RS, kb):.4f} (loss from sharing {sm(RS, kb) - Ms[a, b]:+.4f}); without the field {sm(RS, None, m):.4f}"); log('     ' + str(np.round(Ms, 4)).replace('\n', '\n     '))
    if len(MEANS) == 2: log(f"shifted mean at its best cell minus unshifted mean at its best cell: {best['pit'][2] - best['pi'][2]:+.4f}; without the field: {sm(R, None, 'pit') - sm(R, None, 'pi'):+.4f}")
    for s_ in sets:
        g = np.array([v for r in R if r['setting'] == s_ for w in r['windows'] for v in w['g_in'] if v is not None]); log(f'{s_}: true groups {len(g)}, g_in (visible blocks) median {np.median(g):.2f}, share below 0.6 {np.mean(g < 0.6):.2f}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', default='ID'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--parts', type=int, default=1); ap.add_argument('--block', type=float, default=16.0); ap.add_argument('--setting', default='BP+VT')
    ap.add_argument('--budget', type=float, default=1e9); ap.add_argument('--max-n', type=int, default=400000); ap.add_argument('--only', default=None); ap.add_argument('--report', action='store_true'); ap.add_argument('--ells', default=None); ap.add_argument('--sigs', default=None); ap.add_argument('--means', default=None, help='pit (shifted mean), pi (unshifted), or both: pit,pi'); a = ap.parse_args()
    global ELLS, SIGS, MEANS
    if a.ells: ELLS = tuple(float(v) for v in a.ells.split(','))
    if a.sigs: SIGS = tuple(float(v) for v in a.sigs.split(','))
    if a.means: MEANS = tuple(a.means.split(','))
    from pancia_kb.stage2 import paths
    O = paths.out_dir('bfield'); tag = f'{a.route}_{a.setting}_b{a.block:g}'
    if a.report:
        with open(os.path.join(O, f'vfit2_{a.route}_b{a.block:g}.report.txt'), 'w') as fh: report(a.route, a.block, lambda s: (print(s), fh.write(s + '\n')))
        return
    import pandas as pd
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import bwin as BW, expert as EX
    import s2g_build as SB
    outp = os.path.join(O, f'vfit2_{tag}.part{a.part}.jsonl'); logf = open(outp.replace('.jsonl', '.log'), 'a'); t00 = time.time()
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    man = json.load(open(os.path.join(O, f'v8fit_{a.route}.manifest.json'))); pool = [list(p) for p in man['picks']['train']]; picks = [p for i, p in enumerate(pool) if i % a.parts == a.part]
    if a.only: picks = [p for p in pool if f'{p[0]}/{p[1]}' == a.only]
    done = {json.loads(l)['scan'] for p_ in glob.glob(os.path.join(O, f'vfit2_{tag}.part*.jsonl')) for l in open(p_)}; todo = [p for p in picks if f'{p[0]}/{p[1]}' not in done]
    log(f'=== s2v_field_fit2 route {a.route} setting {a.setting} part {a.part}/{a.parts} block {a.block:g} mm: {len(todo)} of {len(picks)} scans to do; grid ell {ELLS} sigma {SIGS} means {MEANS}; sweeps {SWEEPS} burn {BURN}')
    kb = KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base')); R_ = os.path.join(BW.LED(), BW.RUNS[a.route])
    c = pd.read_csv(os.path.join(R_, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(R_, 'groups.csv'), low_memory=False)
    for x_ in (c, g): x_['case'] = x_.case.astype(str); x_['group'] = x_.group.astype(str)
    for ds, case in todo:
        key = f'{ds}/{case}'
        if time.time() - t00 > a.budget: log('budget reached'); break
        t0 = time.time(); site = EX.SITE_OF[ds]; rec = dict(scan=key, setting=a.setting, site=site, windows=[]); log(f'--- {site} {key}')
        try:
            fit = json.load(open(os.path.join(paths.out_dir('validation_g2', 'folds'), f'fit_{site}.json'))); gg = g[(g.ds == ds) & (g.case == case) & (g.tumour_free.astype(str) != 'True')]
            s1 = BW.load_stage1(kb, ds, case, a.setting, a.route, c[(c.ds == ds) & (c.case == case)], gg)
            if s1 is None: raise RuntimeError('no accepted group')
            E = SB.expert(ds, case, tuple(s1['shape'])); acc = gg[(gg['mode'] == a.setting) & (gg.dec_det == 'accepted')]; truth = {str(r_.group): str(r_.truth) for r_ in acc.itertuples()}
            for j, w in enumerate(BW.windows(s1, fit, E, SB, truth=truth)):
                log(f"  window {j}: {len(w['t'])} voxels, groups {w['meta']['truth']}"); r = run_window(w, a.block, a.max_n, log)
                if r is not None: rec['windows'].append(r)
        except Exception as ex:
            log(f'  error {type(ex).__name__}: {ex}'); rec['error'] = str(ex)
        rec['sec'] = round(time.time() - t0); open(outp, 'a').write(json.dumps(rec) + '\n'); log(f'  done {key} {rec["sec"]}s')
    log('=== done')


if __name__ == '__main__': main()
