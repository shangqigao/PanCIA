"""Learning curve of the stage-1 classifier on the design set (user, 1 Dec 2026; claude/stage1_learning_curve_plan_2026-12-02.md).
DESIGN SET ONLY (v1 + v2); jobs_v3.csv / v3 outputs are never read. Question: does performance still rise with the number of training
scans (decides whether to draw v4; claude/stage1_training_size_decision_2026-12-01.md)?
Design
- Versions S0 (noproto_nohost_noloc) and SA (noloc_a); schemes 'site' (leave one site out) and 'scan' (5 folds by scan, crc32 as in
  s1_clf_decide_lesion); model, features and weights as frozen (s1_clf_quick.model / weights, default weighting).
- Only the TRAINING scans are subsampled; every held-out fold is always scored in full, so all fractions are evaluated on the same
  rows. Fractions 0.25 / 0.5 / 0.75 / 1.0 of the training scans of each site (at least 1 scan per site); for each repeat r one
  random permutation of the design scans per site (seed 1000 + r) and prefixes of it, so the subsets are nested (25% in 50% in 75%).
  Repeats: --reps for fractions < 1 (1.0 is deterministic).
- Part 'auc' (one-level cross-validation): out-of-fold candidate probabilities -> mean within-site AUC per agent setting (in-scope
  true / false candidates of the tumour scans; sites with >= 5 of each).
- Part 'dec' (nested, as s1_clf_decide_lesion.run): inner cross-validation on the subsampled training scans only gives t_det / t_scr
  (alpha 0.05, sites equal); the outer fold is decided with them -> decidable-lesion miss (detection, screening), false groups
  accepted, tumour-free scans with an accepted group (reference 135), and the spread of the fold thresholds.
- Resumable: one row per run key in learning_curve/{auc_runs.csv, dec_runs.csv}; --summary writes report.txt: mean and SD over
  repeats per fraction, and a log-linear fit AUC = a + b log2(n training scans) per version x scheme x setting, with b (= expected
  gain per doubling) and its 95% interval from resampling the repeats (2,000).
Usage: S1_GRAPH=design_wa.csv python s1_learning_curve.py --part auc|dec [--reps 5] [--versions S0,SA] [--schemes scan,site]
       S1_GRAPH=design_wa.csv python s1_learning_curve.py --summary"""
import os, sys, time, zlib, argparse, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_clf_validate as V, s1_clf_decide as CD, s1_clf_decide_lesion as DL   # noqa: E402
OD = os.path.join(Q.L, 'decision_s1', 'learning_curve')
VERSIONS = {'S0': 'noproto_nohost_noloc', 'SA': 'noloc_a'}; FRACS = (0.25, 0.5, 0.75, 1.0); MODES = ['BP', 'BP+VT', 'VT']


def setup():
    assert Q.GRAPH == 'design_wa.csv' and not Q.WEIGHTS
    d, X = Q.build(); d['expl'] = d.member == 'explained'; d['group'] = d.group.astype(str)
    les = pd.read_csv(os.path.join(DL.LD, 'lesions.csv')); les = les[les.note.isna() | (les.note == '')].copy()
    pairs = pd.read_csv(os.path.join(DL.LD, 'pairs.csv')).drop_duplicates(['ds', 'case', 'mode', 'cid', 'lesion'])
    for x in (les, pairs): x['case'] = x.case.astype(str)
    les['measurable'] = les.measurable.astype(str) == 'True'
    scans = set(zip(les.ds, les.case))
    d['scan'] = d.ds + '/' + d.case
    tr_all = (~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F']) & pd.Series([(u, v) in scans for u, v in zip(d.ds, d.case)], index=d.index)
    sites = d[~d.tumour_free].drop_duplicates('scan').set_index('scan').site
    return d, X, les, pairs, tr_all, sites


def units(d, scheme):
    return d.site if scheme == 'site' else d.scan.map(lambda c: zlib.crc32(c.encode()) % 5)


def keep_scans(train_scans, sites, frac, rep):
    """per site, the first ceil(frac * n) training scans in a fixed random order of all design scans of that site (nested in frac)"""
    out = set()
    for s in sorted(sites.unique()):
        order = sites[sites == s].index.to_numpy()
        order = order[np.random.default_rng(1000 + rep + zlib.crc32(s.encode())).permutation(len(order))]
        tr = [c for c in order if c in train_scans]
        if tr: out |= set(tr[:max(1, int(np.ceil(frac * len(tr))))])
    return out


def within(d, p):
    x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])].assign(p=p[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])])
    return {m: float(np.nanmean([Q.auc(h.lab == 'T', h.p) for _, h in g.groupby('site')])) for m, g in x.groupby('mode')}


def run_auc(d, X, tr_all, sites, cols, scheme, frac, rep):
    u = units(d, scheme); p = pd.Series(np.nan, index=d.index); ntr = []
    for s in sorted(u[tr_all].unique()):
        trs = tr_all & (u != s); ks = keep_scans(set(d.scan[trs]), sites, frac, rep); tr = trs & d.scan.isin(ks)
        te = u == s; p[te] = CD.fitpred(d, X, cols, tr, te); ntr.append(len(ks))
    return within(d, p), float(np.mean(ntr))


def run_dec(d, X, les, pairs, tr_all, sites, cols, scheme, frac, rep):
    u = units(d, scheme); les = les.merge(d[['ds', 'case', 'site']].drop_duplicates(['ds', 'case']), on=['ds', 'case'])
    les['unit'] = les.site if scheme == 'site' else (les.ds + '/' + les.case).map(lambda c: zlib.crc32(c.encode()) % 5)
    G, L, thr, ntr = [], [], {}, []
    for s in sorted(u[tr_all].unique()):
        trs = tr_all & (u != s); ks = keep_scans(set(d.scan[trs]), sites, frac, rep); tr = trs & d.scan.isin(ks); ntr.append(len(ks))
        inner = pd.Series(np.nan, index=d.index)
        for s2 in sorted(u[tr].unique()):
            b = (u == s2) & (~d.tumour_free) & d.scan.isin(ks); inner[b] = CD.fitpred(d, X, cols, tr & (u != s2), b)
        di = d[inner.notna()]; gi = CD.group_table(di, inner[inner.notna()]); gi['group'] = gi.group.astype(str)
        li = DL.lesion_table(di, gi, les[(les.unit != s) & (les.ds + '/' + les.case).isin(ks)], pairs); li = li[li.decidable]
        t_det = CD.wq(li.acc_score, 1.0 / li.groupby('site').site.transform('size'), CD.ALPHA)
        Fi = gi[(gi.truth == 'F') & ~gi.all_expl]; t_scr = CD.wq(Fi.S, 1.0 / Fi.groupby('site').site.transform('size'), 1 - CD.ALPHA)
        thr[s] = (t_det, t_scr)
        te = u == s; sc = pd.Series(np.nan, index=d.index); sc[te] = CD.fitpred(d, X, cols, tr, te)
        go = CD.decide(CD.group_table(d[te], sc[te]), t_det, t_scr); go['group'] = go.group.astype(str)
        lo = DL.lesion_table(d[te], go, les[les.unit == s], pairs)
        lo['det_acc'] = lo.acc_score.fillna(-np.inf) >= t_det; lo['scr_acc'] = lo.acc_score.fillna(-np.inf) >= max(t_scr, t_det)
        G.append(go); L.append(lo)
    g = pd.concat(G, ignore_index=True); l = pd.concat(L, ignore_index=True); out = {}
    for m in MODES:
        dec = l[(l['mode'] == m) & l.decidable]; gm = g[g['mode'] == m]; F = gm[gm.truth == 'F']; TF = gm[gm.truth == 'F_tf']
        out[m] = dict(miss_det=100 * (~dec.det_acc).mean(), miss_det_sites=100 * dec.groupby('site').det_acc.apply(lambda q: (~q).mean()).mean(),
                      miss_scr=100 * (~dec.scr_acc).mean(), Facc_det=100 * (F.dec_det == 'accepted').mean(), Facc_scr=100 * (F.dec_scr == 'accepted').mean(),
                      TF_scr=int(TF[TF.dec_scr == 'accepted'][['ds', 'case']].drop_duplicates().shape[0]))
    t = np.array(list(thr.values()))
    return out, dict(t_det_mean=t[:, 0].mean(), t_det_sd=t[:, 0].std(), t_scr_mean=t[:, 1].mean(), t_scr_sd=t[:, 1].std()), float(np.mean(ntr))


def summary():
    out = ['Learning curve (design set only). Training scans subsampled per site; held-out folds always complete.', '']
    a = pd.read_csv(os.path.join(OD, 'auc_runs.csv')) if os.path.exists(os.path.join(OD, 'auc_runs.csv')) else None
    if a is not None:
        out.append('== within-site AUC: mean (SD over repeats) by fraction of training scans ==')
        t = a.groupby(['version', 'scheme', 'mode', 'frac']).agg(n_train=('n_train', 'mean'), auc=('auc', 'mean'), sd=('auc', 'std')).round(4)
        out.append(t.to_string())
        out.append('\n== log-linear fit AUC = a + b log2(n training scans): b = expected gain per doubling (95% interval, repeats resampled) ==')
        rng = np.random.default_rng(0)

        def slope(h):
            return np.polyfit(np.log2(h.n_train.to_numpy()), h.auc.to_numpy(), 1)[0] if h.frac.nunique() > 1 else np.nan
        rows = []
        for (v, sch, m), h in a.groupby(['version', 'scheme', 'mode']):
            res = {}
            for nm, hh0 in (('all', h), ('upper', h[h.frac >= 0.5])):      # upper half: is the curve still rising near 100%?
                full = hh0[hh0.frac == 1.0]; part = hh0[hh0.frac < 1.0]; reps = part.rep.unique(); bs = []
                for _ in range(2000):
                    pick = rng.choice(reps, len(reps)); bs.append(slope(pd.concat([full] + [part[part.rep == r] for r in pick])))   # 100% kept
                res[nm] = (slope(hh0), np.nanquantile(bs, .025), np.nanquantile(bs, .975))
            rows.append(dict(version=v, scheme=sch, mode=m, **{f'b_{k}': '%+.4f (%+.4f, %+.4f)' % res[k] for k in res},
                             upper_lo_pos=bool(res['upper'][1] > 0)))
            ext = np.log2(800 / 340)                                     # planned extension: ~800 design scans instead of 340
            out.append(f"{v} {sch:4s} {m:6s} b(all fractions) = {res['all'][0]:+.4f} ({res['all'][1]:+.4f}, {res['all'][2]:+.4f}); "
                       f"b(50-100%) = {res['upper'][0]:+.4f} ({res['upper'][1]:+.4f}, {res['upper'][2]:+.4f}); "
                       f"projected AUC gain at ~800 scans = {res['upper'][0] * ext:+.3f} ({res['upper'][1] * ext:+.3f}, {res['upper'][2] * ext:+.3f})")
        R = pd.DataFrame(rows)
        out.append('\n== pre-stated reading (claude/stage1_learning_curve_plan_2026-12-02.md): a version still rises if, under 5-fold by scan, '
                   'the lower bound of b(50-100%) is > 0 in >= 2 of 3 settings ==')
        for v, h in R[R.scheme == 'scan'].groupby('version'):
            k = int(h.upper_lo_pos.sum()); out.append(f'{v}: {k} of 3 settings -> {"still rising" if k >= 2 else "flat"}')
    dfile = os.path.join(OD, 'dec_runs.csv')
    if os.path.exists(dfile):
        dd = pd.read_csv(dfile); out.append('\n== nested decision: mean (SD) over repeats ==')
        cols = ['miss_det', 'miss_det_sites', 'miss_scr', 'Facc_det', 'Facc_scr', 'TF_scr', 't_det_sd', 't_scr_sd']
        out.append(dd.groupby(['version', 'scheme', 'mode', 'frac'])[cols].agg(['mean', 'std']).round(2).to_string())
    os.makedirs(OD, exist_ok=True); open(os.path.join(OD, 'report.txt'), 'w').write('\n'.join(out)); print('\n'.join(out))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--part', choices=['auc', 'dec']); ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--versions', default='S0,SA'); ap.add_argument('--schemes', default='scan,site'); ap.add_argument('--fracs', default='0.25,0.5,0.75,1.0')
    ap.add_argument('--summary', action='store_true'); a = ap.parse_args()
    if a.summary: return summary()
    os.makedirs(OD, exist_ok=True); d, X, les, pairs, tr_all, sites = setup(); S = V.sets(list(X.columns))
    f = os.path.join(OD, f'{a.part}_runs.csv'); done = set()
    if os.path.exists(f):
        r = pd.read_csv(f); done = set(zip(r.version, r.scheme, r.frac.round(2), r.rep))
    for v in a.versions.split(','):
        cols = S[VERSIONS[v]]
        for sch in a.schemes.split(','):
            for fr in [float(x) for x in a.fracs.split(',')]:
                for rep in (range(a.reps) if fr < 1 else [0]):
                    if (v, sch, round(fr, 2), rep) in done: continue
                    t0 = time.time()
                    if a.part == 'auc':
                        w, ntr = run_auc(d, X, tr_all, sites, cols, sch, fr, rep)
                        rows = [dict(version=v, scheme=sch, frac=fr, rep=rep, n_train=ntr, mode=m, auc=w.get(m, np.nan)) for m in MODES]
                    else:
                        o, th, ntr = run_dec(d, X, les, pairs, tr_all, sites, cols, sch, fr, rep)
                        rows = [dict(version=v, scheme=sch, frac=fr, rep=rep, n_train=ntr, mode=m, **o[m], **th) for m in MODES]
                    pd.DataFrame(rows).to_csv(f, mode='a', header=not os.path.exists(f), index=False)
                    print(f'{a.part} {v} {sch} frac {fr} rep {rep}: n_train {ntr:.0f}; {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
