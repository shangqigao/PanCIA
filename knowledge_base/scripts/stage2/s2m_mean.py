"""Stage 2, graph v18 (draft): the mean of the tumour prior smoothed along the image structure, tested alone (25 Dec 2026).
    mu = (I + lambda L(upsilon))^-1 Phi^-1(pi),      P(S_v = 1) = Phi(mu_v),      P(t_v = 1) = Phi(mu_v / sqrt(1 + sigma_e^2 + tau_e^2))
This part of the model needs no tumour field and no sampling: one sparse solve per lambda.
  image structure   pancia_kb/stage2/imgdec.py, first differences, on the bounding box of the solve region R + 10 mm, kappa in KAPPAS
  L(upsilon)        Laplacian of the voxel graph of R; conductance of the edge (v, v + d) = w_d / (1 + w_d (x_{v+d} - x_v)^2 / (2 b_ups)),
                    w_d = (min spacing / spacing_d)^2: large inside a homogeneous image region, small across an edge of the structure
  control 'flat'    the same smoothing with constant conductances w_d (no image): what blurring pi does by itself
lambda in LAMS (0 = pi as it is). In a flat region the smoothing length is about sqrt(lambda) voxels of the finest spacing.
Second form (26 Dec, stated before its run; the first run showed that with every voxel's pi trusted equally the transition is only
widened, not moved): trust in pi that depends on the voxel,
    mu = (R + lambda L)^-1 R Phi^-1(pi),   R = diag(rho_v),  rho_v in [0.001, 1]
  trust 'pi'   rho_v = min(1, z_v^2), z_v = Phi^-1(pi_v): full trust where pi <= 0.16 or >= 0.84, none at pi = 1/2 (no constant to choose)
  trust 'd4', 'd8'   rho_v = min(1, (|d_v| / d0)^2), d_v = signed distance (mm) to the surface of the accepted outline, d0 = 4 or 8 mm
               (inside the outline d0 is capped at half the largest depth, so that a thin lesion keeps a trusted core): the outline is
               trusted away from its border; d0 is the size of the outline error the model allows for
  with the conductances of the image structure (kappa = KAPPA_T) and with constant conductances (control).
Names: '<trust>:<conductances>|<lambda>'; without '<trust>:' the trust is uniform (first form).
Outlines: as in the degraded-outline experiment (s2x_degraded.py; pancia_kb/stage2/degrade.py): the outlines of the TRUE accepted groups as
they are and made wrong on purpose (shift 3 / 6 mm, grow 3 / 6 mm, shrink 2 / 4 mm, truncate 20 / 40 %); host set, prior pi (fixed
coefficients, prior g2) and region R are recomputed from the outline of every version. The expert labels are used for scoring only.
Rule (as 21 Dec, fixed before the run): 1. keep the configurations at most TOL (0.5 %) worse than lambda = 0 on the original outlines
(expert-predictive log score, sites equal); 2. among them the best mean score on the degraded outlines (kinds equal, amounts of a kind
equal, scans equal within a site, sites equal); 3. leave one site out. Everything is deterministic (no Monte Carlo error).
Scans: the scoring scans of the v8 run (never v3). Resumable per scan x version. Output: <out>/bfield/mean2_<route>.jsonl, .log, .report.txt
(the first run, uniform trust only: mean_<route>.*, code b2e20d1d)
Usage: python s2m_mean.py --route ID [--only ds/case,...] [--versions orig,shift6,...] [--report]"""
import os, sys, json, time, argparse, gc
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import cg
from scipy.special import ndtr, ndtri
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import fieldA as FA, fieldS as FS, region as RG, degrade as DG, imgdec as ID, features as F, paths      # noqa: E402

KAPPAS = [0.03, 0.1, 0.3]; LAMS = [0.3, 1.0, 3.0, 10.0, 30.0]; TOL = 0.005; K0 = '0'; PAD_MM = 10.0
TRUSTS = ['pi', 'd4', 'd8']; KAPPA_T = 0.1; RHO_MIN = 1e-3
CONFIGS = [K0] + [f'flat|{l:g}' for l in LAMS] + [f'{k:g}|{l:g}' for k in KAPPAS for l in LAMS] \
    + [f'{tr}:{cd}|{l:g}' for tr in TRUSTS for cd in ('flat', f'{KAPPA_T:g}') for l in LAMS]
KT = float(np.sqrt(1.0 + FS.SIGMA_E ** 2 + FA.TAU_T ** 2))
vname = lambda k, a: 'orig' if k == 'orig' else f'{k}{a:g}'
CAP = []; _image_features = F.image_features


def _capture(Xn, sp, thick, ax):
    CAP.append((np.asarray(Xn, np.float64), np.asarray(sp, float), int(ax))); return _image_features(Xn, sp, thick, ax)


def signed_distance(coords, sp, A):
    """signed distance (mm) of the region voxels to the surface of the outline A (negative inside): distance to the nearest voxel of the
    other side minus half the smallest voxel spacing, >= 0 (as s2w_weight.signed_distance)"""
    from scipy import ndimage
    cs = np.asarray(coords); lo = cs.min(0) - 1; shp = tuple(cs.max(0) - lo + 2); ic = tuple((cs - lo).T); X = np.zeros(shp, bool); X[ic] = A
    sp = np.asarray(sp, float); h = 0.5 * float(sp.min())
    out = np.maximum(ndimage.distance_transform_edt(~X, sampling=sp)[ic] - h, 0.0); ins = np.maximum(ndimage.distance_transform_edt(X, sampling=sp)[ic] - h, 0.0)
    return np.where(A, -ins, out)


def graph(coords, sp):
    """edges of the voxel graph of R: (i, j, axis) index arrays into the region voxels, and the physical weights w_d"""
    cs = np.asarray(coords); lo = cs.min(0); shp = tuple(cs.max(0) - lo + 1); idx = -np.ones(shp, np.int64); idx[tuple((cs - lo).T)] = np.arange(len(cs))
    sp = np.asarray(sp, float); wd = (sp.min() / sp) ** 2; E = []
    for a in range(3):
        if shp[a] < 2: continue
        sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3; sl0[a] = slice(0, -1); sl1[a] = slice(1, None)
        i = idx[tuple(sl0)].ravel(); j = idx[tuple(sl1)].ravel(); ok = (i >= 0) & (j >= 0); E.append((i[ok], j[ok], np.full(int(ok.sum()), a)))
    return np.concatenate([e[0] for e in E]), np.concatenate([e[1] for e in E]), np.concatenate([e[2] for e in E]), wd


def laplacian(n, I, J, c):
    W = sps.coo_matrix((np.concatenate([c, c]), (np.concatenate([I, J]), np.concatenate([J, I]))), shape=(n, n)).tocsr()
    return (sps.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()


def smooth(z, L, lam, x0=None, rho=None):
    """(R + lam L)^-1 R z, R = diag(rho) (identity if rho is None)"""
    R = sps.identity(len(z), format='csr') if rho is None else sps.diags(rho); A = (R + lam * L).tocsr(); dg = A.diagonal()
    out, info = cg(A, z if rho is None else rho * z, x0=z if x0 is None else x0, M=sps.diags(1.0 / dg), rtol=1e-8, maxiter=4000); return out


def trust(kind, z, d):
    """rho_v of the second form (module docstring); d = signed distance (mm) to the outline surface, negative inside"""
    if kind == 'pi': return np.clip(z * z, RHO_MIN, 1.0)
    d0 = float(kind[1:]); din = -d[d < 0]; cap = min(d0, 0.5 * float(din.max())) if len(din) else d0
    return np.clip(np.where(d < 0, (np.abs(d) / max(cap, 1e-6)) ** 2, (d / d0) ** 2), RHO_MIN, 1.0)


def summ(mu, t, coords, sp):
    P = np.clip(ndtr(mu / KT), 1e-6, 1 - 1e-6); PS = np.clip(ndtr(mu), 1e-6, 1 - 1e-6); M = mu > 0
    return dict(score=float(np.where(t, np.log(P), np.log1p(-P)).mean()), score_S=float(np.where(t, np.log(PS), np.log1p(-PS)).mean()),
                dice=float(2.0 * (M & t).sum() / max(M.sum() + t.sum(), 1)), vol_ratio=float(P.sum() / max(t.sum(), 1)), assd=DG.assd(M, t, coords, sp))


def run_window(r, Xn, sp, ax, log=None):
    """all configurations on one built region; Xn = normalised image of the window grid (the grid r['coords'] index)"""
    cs = np.asarray(r['coords']); t = np.asarray(r['t'], bool); z = ndtri(np.clip(np.asarray(r['pi'], np.float64), 1e-4, 1 - 1e-4)); n = len(z)
    pad = [int(np.ceil(PAD_MM / sp[a])) for a in range(3)]; sl = tuple(slice(max(0, cs[:, a].min() - pad[a]), min(Xn.shape[a], cs[:, a].max() + pad[a] + 1)) for a in range(3))
    Xc = Xn[sl]; off = np.array([s.start for s in sl]); I, J, AX, wd = graph(cs, sp); out = {K0: summ(z, t, cs, sp)}
    Lf = laplacian(n, I, J, wd[AX]); prev = None
    for l in LAMS: prev = smooth(z, Lf, l, prev); out[f'flat|{l:g}'] = summ(prev, t, cs, sp)
    info = dict(crop=int(Xc.size), edges=int(len(I))); dq = signed_distance(cs, sp, np.asarray(r['q']) > 0); RH = {tr: trust(tr, z, dq) for tr in TRUSTS}
    for tr in TRUSTS:
        prev = None; info[f'trust_{tr}'] = float(RH[tr].mean())
        for l in LAMS: prev = smooth(z, Lf, l, prev, RH[tr]); out[f'{tr}:flat|{l:g}'] = summ(prev, t, cs, sp)
    for kappa in KAPPAS:
        d = ID.decompose(Xc, sp, kappa=kappa, order=1, iters=20); xr = d['x'][tuple((cs - off).T)]
        c = wd[AX] / (1.0 + wd[AX] * (xr[J] - xr[I]) ** 2 / (2 * d['b_ups'])); L = laplacian(n, I, J, c); prev = None
        info[f'cond_{kappa:g}'] = float(np.mean(c / wd[AX])); info['sigma_n'] = float(d['sigma_n'])
        for l in LAMS: prev = smooth(z, L, l, prev); out[f'{kappa:g}|{l:g}'] = summ(prev, t, cs, sp)
        if kappa == KAPPA_T:
            for tr in TRUSTS:
                prev = None
                for l in LAMS: prev = smooth(z, L, l, prev, RH[tr]); out[f'{tr}:{kappa:g}|{l:g}'] = summ(prev, t, cs, sp)
    return out, info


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
            del CAP[:]
            try: ws = BW.windows(dict(s1, lesions=Ls, organs=orgs), fit, E, SB, truth=truth); assert len(CAP) == len(ws)
            except Exception as e: ws = []; rec['note'] = f'windows failed: {type(e).__name__}: {e}'
            for j, w in enumerate(ws):
                real = [v == 'T' for v in w['meta']['truth']]
                if not any(real): continue
                try: r = RG.build(w, real=real)
                except Exception as e: rec.setdefault('skipped', []).append(f'c{j}: {type(e).__name__}: {e}'); continue
                if r is None: rec.setdefault('skipped', []).append(f'c{j}: no region / no anchor pool'); continue
                Xn, sp, ax = CAP[j]; assert Xn.shape == np.asarray(w['ROI']).shape
                res, info = run_window(r, Xn, sp, ax); t = np.asarray(r['t'], bool); outl = np.asarray(r['q']) > 0; mt = r['meta']
                rec['windows'].append(dict(cluster=j, n=int(len(t)), expert_in=int(t.sum()), expert_out=int(mt['expert_outside_region'] or 0), outline=int(outl.sum()),
                                           assd_outline=DG.assd(outl, t, r['coords'], tuple(float(v) for v in r['sp'])), dice_outline=float(2.0 * (outl & t).sum() / max(outl.sum() + t.sum(), 1)),
                                           info=info, res=res))
        rec['sec'] = round(time.time() - t0); fout.write(json.dumps(rec) + '\n'); fout.flush()
        W = rec['windows']; nn = sum(w['n'] for w in W)
        sc = lambda k: sum(w['n'] * w['res'][k]['score'] for w in W) / nn if nn else float('nan')
        log(f'  {site} {key} {vn}: {len(W)} window(s), {nn} voxels, score lambda 0: {sc(K0):.4f}; uniform trust, image 1: {sc("0.1|1"):.4f}; trust pi, image 3 / 10: '
            f'{sc("pi:0.1|3"):.4f} / {sc("pi:0.1|10"):.4f}; trust d8, flat 10 / image 10: {sc("d8:flat|10"):.4f} / {sc("d8:0.1|10"):.4f}; {rec.get("note", "")} {rec["sec"]}s')
    del s1, E; gc.collect()


# ------------------------------------------------------------------------------------------------------------------------------- report
def load(path):
    R = {}
    for l in open(path):
        r = json.loads(l); R[(r['scan'], r['version'])] = r
    return R


def table(R):
    """T[(site, scan, version)][config][field]: windows of a scan weighted by their voxels (volume: ratio of sums)"""
    T = {}
    for (scan, vn), r in R.items():
        W = r['windows']; nn = sum(w['n'] for w in W)
        if not nn: continue
        d = {}
        for k in W[0]['res']:
            e = {f: sum(w['n'] * w['res'][k][f] for w in W) / nn for f in ('score', 'score_S', 'dice')}
            ga = [w['assd_outline'] - w['res'][k]['assd'] for w in W if w['assd_outline'] is not None and w['res'][k]['assd'] is not None]
            e['assd_gain'] = float(np.mean(ga)) if ga else None; e['dice_gain'] = e['dice'] - sum(w['n'] * w['dice_outline'] for w in W) / nn
            e['vol'] = sum(w['res'][k]['vol_ratio'] * w['expert_in'] for w in W) / max(sum(w['expert_in'] for w in W), 1); d[k] = e
        T[(r['site'], scan, vn)] = d
    return T


def site_mean(T, versions, key, field='score', sites=None):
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


def choose(T, sites=None, keys=CONFIGS):
    DEG = [vname(k, a) for k, a in DG.VERSIONS if k != 'orig']
    ref = site_mean(T, ['orig'], K0, sites=sites); ok = [k for k in keys if site_mean(T, ['orig'], k, sites=sites) >= ref - TOL * abs(ref)]
    return max(ok, key=lambda k: site_mean(T, DEG, k, sites=sites)), ok, DEG


def report(path, log):
    R = load(path); T = table(R); sites = sorted({k[0] for k in T})
    if not T: log('no results'); return
    keys = [k for k in CONFIGS if all(k in v for v in T.values())]; IMG = [k for k in keys if 'flat' not in k]
    best, ok, DEG = choose(T, keys=keys); best_i, ok_i, _ = choose(T, keys=IMG)
    log(f'scans {len({k[1] for k in T})}, sites {len(sites)}, scan x version records {len(R)}; not applicable / failed: {sum(1 for r in R.values() if r.get("note"))}')
    log('configuration = [trust:]conductances|lambda (trust: none = every voxel equally, pi, d4, d8; conductances: flat = no image, number = kappa of the image structure)')
    log('score = expert-predictive log score, sites equal; Dice of {P(S) >= 1/2} with the expert')
    log('config          original: score   rel. to lambda 0   kept   Dice    | degraded: score   gain over lambda 0   Dice   Dice - outline   surface distance gained (mm)   volume ratio')
    r0 = site_mean(T, ['orig'], K0); d0 = site_mean(T, DEG, K0)
    for k in keys:
        so = site_mean(T, ['orig'], k); sd = site_mean(T, DEG, k)
        log(f'  {k:<13s} {so:14.4f} {100 * (so - r0) / abs(r0):+13.2f} % {"yes" if k in ok else "no":>6s} {site_mean(T, ["orig"], k, "dice"):7.3f}    | {sd:12.4f} {sd - d0:+16.4f} {site_mean(T, DEG, k, "dice"):9.3f} '
            f'{site_mean(T, DEG, k, "dice_gain"):+11.3f} {site_mean(T, DEG, k, "assd_gain"):+22.2f} {site_mean(T, DEG, k, "vol"):18.2f}')
    log(f'chosen by the rule among all configurations: {best}; among lambda 0 and the image configurations only: {best_i}')
    bd = max(keys, key=lambda k: site_mean(T, DEG, k, 'dice')); log(f'largest Dice on the degraded outlines (no filter): {bd}: {site_mean(T, DEG, bd, "dice"):.3f} '
        f'(lambda 0: {site_mean(T, DEG, K0, "dice"):.3f}); its original outlines: score {100 * (site_mean(T, ["orig"], bd) - r0) / abs(r0):+.1f} %, Dice {site_mean(T, ["orig"], bd, "dice"):.3f} (lambda 0: {site_mean(T, ["orig"], K0, "dice"):.3f})')
    def per_scan(k, versions, field='score'):
        return {scan: site_mean({kk: v for kk, v in T.items() if kk[1] == scan}, versions, k, field) for scan in sorted({kk[1] for kk in T})}
    def paired(k1, k2, versions, field='score'):
        a_, b_ = per_scan(k1, versions, field), per_scan(k2, versions, field); d = np.array([a_[s] - b_[s] for s in a_ if np.isfinite(a_[s]) and np.isfinite(b_[s])])
        return f'{d.mean():+.4f} +- {d.std(ddof=1) / np.sqrt(len(d)):.4f} ({int((d > 0).sum())}/{len(d)})'
    log(f'image (kappa {KAPPA_T:g}) against no image at the same trust and lambda, per scan: score on degraded; score on original; Dice on degraded; Dice on original')
    for tr in [''] + [t_ + ':' for t_ in TRUSTS]:
        for l in LAMS:
            k1, k2 = f'{tr}{KAPPA_T:g}|{l:g}', f'{tr}flat|{l:g}'
            if k1 in keys and k2 in keys:
                log(f'  {(tr or "uniform:"):<9s} lambda {l:<4g} {paired(k1, k2, DEG)};   {paired(k1, k2, ["orig"])};   {paired(k1, k2, DEG, "dice")};   {paired(k1, k2, ["orig"], "dice")}')
    for nm, kk in (('chosen image configuration', best_i), ('largest Dice on the degraded outlines', bd)):
        log(f'by kind, {nm} ({kk}): degraded score lambda 0 -> {kk}; Dice lambda 0 -> {kk}')
        for kd in ('shift', 'grow', 'shrink', 'trunc'):
            vs = [v for v in DEG if v.startswith(kd)]
            log(f'  {kd:<7s} {site_mean(T, vs, K0):.4f} -> {site_mean(T, vs, kk):.4f};   Dice {site_mean(T, vs, K0, "dice"):.3f} -> {site_mean(T, vs, kk, "dice"):.3f}')
        log(f'by site, {kk} against lambda 0: degraded score, degraded Dice; original score, original Dice')
        for s_ in sites:
            g = lambda vs, f: site_mean(T, vs, kk, f, sites=[s_]) - site_mean(T, vs, K0, f, sites=[s_])
            log(f'  {s_:<16s} {g(DEG, "score"):+.4f}, {g(DEG, "dice"):+.3f};   {g(["orig"], "score"):+.4f}, {g(["orig"], "dice"):+.3f}')
    log('leave one site out (image configurations and lambda 0): chosen on the other sites; held-out site: degraded score lambda 0 -> chosen, original score lambda 0 -> chosen')
    wins = 0
    for s_ in sites:
        if len(sites) < 2: break
        b, _, _ = choose(T, sites=[x for x in sites if x != s_], keys=IMG); a0 = site_mean(T, DEG, K0, sites=[s_]); a1 = site_mean(T, DEG, b, sites=[s_]); wins += a1 > a0
        log(f'  {s_:<16s} {b:<12s} {a0:.4f} -> {a1:.4f} ({a1 - a0:+.4f});  {site_mean(T, ["orig"], K0, sites=[s_]):.4f} -> {site_mean(T, ["orig"], b, sites=[s_]):.4f}')
    log(f'held-out sites where the chosen configuration beats lambda 0 on the degraded outlines: {wins} of {len(sites)}')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', required=True); ap.add_argument('--setting', default='BP+VT')
    ap.add_argument('--only', default=None); ap.add_argument('--versions', default=None); ap.add_argument('--report', action='store_true'); ap.add_argument('--tag', default='')
    a = ap.parse_args(); a.versions = None if a.versions is None else set(a.versions.split(','))
    O = paths.out_dir('bfield'); base = os.path.join(O, f'mean2_{a.route}{a.tag}'); logf = open(base + '.log', 'a')
    def log(s): print(s, flush=True); logf.write(s + '\n'); logf.flush()
    if a.report:
        rf = open(base + '.report.txt', 'w'); report(base + '.jsonl', lambda s: (print(s), rf.write(s + '\n'))); return
    F.image_features = _capture
    t0 = time.time(); log(f'=== mean of the tumour prior smoothed along the image structure (graph v18 draft), route {a.route}, setting {a.setting}, kappa {KAPPAS}, lambda {LAMS}, start {time.strftime("%F %T")}')
    man = json.load(open(os.path.join(O, f'v8fit_{a.route}.manifest.json')))
    picks = [tuple(p) for p in man['picks']['eval']] if a.only is None else [tuple(k.split('/')) for k in a.only.split(',')]
    import pandas as pd
    from pancia_kb import KnowledgeBase
    from pancia_kb.stage2 import bwin as BW
    R_ = os.path.join(BW.LED(), BW.RUNS[a.route]); c = pd.read_csv(os.path.join(R_, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(R_, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    ctx = dict(kb=KnowledgeBase.load(os.path.join(paths.kb_dir(), 'knowledge_base')), c=c, g=g)
    done = set(load(base + '.jsonl')) if os.path.exists(base + '.jsonl') else set()
    log(f'scans {len(picks)}, versions {len(DG.VERSIONS)}, configurations {len(CONFIGS)}; done already: {len(done)} scan x version')
    with open(base + '.jsonl', 'a') as fout:
        for ds, case in picks:
            try: run_scan(ds, case, a, ctx, log, done, fout)
            except Exception as e: log(f'  {ds}/{case}: error {type(e).__name__}: {e}')
    rf = open(base + '.report.txt', 'w'); report(base + '.jsonl', lambda s: (log(s), rf.write(s + '\n')))
    log(f'=== done, total {(time.time() - t0) / 60:.0f} min, end {time.strftime("%F %T")}')


if __name__ == '__main__':
    main()
