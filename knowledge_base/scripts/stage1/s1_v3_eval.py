"""Phase B (claude/stage1_freeze_and_v3_plan_2026-12-01.md; gate approved by the user 1 Dec 2026): the held-back v3 sample.
jobs_v3.csv: 160 fresh tumour scans (seed 3; 8 sites, no cervix) + the tumour-free reference (the same scans as in the design set).
Modes:
  --make_jobs  writes evidence_screen/jobs_v3_tumour.csv (the 160 tumour scans of jobs_v3.csv; no label read)
  --sanity     checks graph_v3/v3_wa.csv and decision_s1/augment_v3/real.csv before any result: scans processed, error rows,
               appearance errors, column set vs design_wa.csv, missing rates of the appearance features vs the design set
               -> decision_s1/v3_gate/sanity.txt
  (default)    the ONE gate evaluation -> decision_s1/v3_gate/report.txt (+ per version x threshold set: cands, groups, lesions csv)
Evaluation (frozen versions S0 / SA from decision_s1/frozen/, files checked against their manifest md5; s1_apply_frozen.apply; no
refit, no threshold re-estimated): v3 tumour scans from graph_v3/v3_wa.csv + augment_v3; tumour-free rows from design_wa.csv
(+ augment_e2j/real_tf.csv), reference = cohort 'negative' (135; NOT fresh); expert lesions from decision_s1/lesions_v3/.
Gate (per version x agent setting; primary = ID thresholds; sites equal; 95% intervals by a scan bootstrap stratified by site, 2,000):
  G1 detection miss among decidable expert lesions: met if the interval's lower bound <= 5%
  G2 false groups accepted in tumour scans, screening mode: met if the interval's lower bound <= 5%
  G3 SA vs S0, paired on the same candidates: within-site AUC gain (scan bootstrap 300, s1_indomain_summary.boot); replicates if the
     lower bound > 0 in >= 2 of 3 settings and the median >= 0 in all 3; also lesion-level detection (exact McNemar) and the screening
     miss difference (reported).
Reported, not gated: OOD thresholds; tumour-free scans with an accepted group (of 135; not fresh); per-site misses; lesions out of
reach (never outlined, non-measurable, no eligible group).
Reading (approved): both versions continue to external data; SA becomes the default for seen cancer types only if G1 and G2 are met
for SA and G3 replicates; otherwise S0 is the default for both and SA is reported as an alternative.
Usage: S1_GRAPH=design_wa.csv python s1_v3_eval.py [--make_jobs | --sanity]"""
import os, sys, json, hashlib, argparse, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import binomtest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_clf_decide_lesion as DL, s1_apply_frozen as AF, s1_indomain_summary as S1I   # noqa: E402
LD = os.path.join(Q.L, 'decision_s1'); OD = os.path.join(LD, 'v3_gate'); ES = os.path.join(Q.L, 'evidence_screen')
MODES = ['BP', 'BP+VT', 'VT']; ALPHA = 0.05


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def make_jobs():
    j = pd.read_csv(os.path.join(ES, 'jobs_v3.csv'), dtype={'case': str}); t = j[j.tumour_free.astype(str) != 'True']
    t.to_csv(os.path.join(ES, 'jobs_v3_tumour.csv'), index=False)
    print(f'jobs_v3_tumour.csv: {len(t)} tumour scans', t.ds.value_counts().to_dict())


def sanity():
    os.makedirs(OD, exist_ok=True); out = []
    a = pd.read_csv(os.path.join(Q.L, 'graph_v3', 'v3_wa.csv'), low_memory=False); b = pd.read_csv(os.path.join(Q.L, 'graph_v3', 'design_wa.csv'), low_memory=False, nrows=5)
    j = pd.read_csv(os.path.join(ES, 'jobs_v3_tumour.csv'), dtype={'case': str}); a['case'] = a.case.astype(str)
    done = a[['ds', 'case']].drop_duplicates(); out.append(f'v3_wa.csv: {len(a)} rows, {len(done)} of {len(j)} jobs processed')
    out.append(f'column set identical to design_wa.csv: {list(a.columns) == list(b.columns)}' + ('' if list(a.columns) == list(b.columns) else f' (only v3: {sorted(set(a.columns) - set(b.columns))}; only design: {sorted(set(b.columns) - set(a.columns))})'))
    err = a[a.note.astype(str).str.startswith('error')]; out.append(f'error rows: {len(err)} ' + ('' if err.empty else str(err[['ds', 'case', 'note']].head(10).values.tolist())))
    an = a[a.a_note.astype(str).str.startswith('appearance')] if 'a_note' in a else a.iloc[:0]; out.append(f'appearance errors: {len(an)}')
    f = pd.read_csv(os.path.join(LD, 'augment_v3', 'real.csv'), low_memory=False); f['case'] = f.case.astype(str)
    k = ['ds', 'case', 'mode', 'cid']; m = a[a.note.isna() | (a.note == '')][k].merge(f[k], on=k, how='left', indicator=True)
    out.append(f'4g rows without candidate features: {(m._merge != "both").sum()}')
    d, X = Q.build(graph='v3_wa.csv', aug='augment_v3'); dd, XD = Q.build(graph='design_wa.csv')
    out.append(f'v3 build: {len(d)} rows; tumour_free rows {int(d.tumour_free.sum())} (must be 0); in-scope T / F rows: '
               + str(d[d.in_scope & d.lab.isin(['T', 'F'])].groupby(['mode', 'lab']).size().unstack().to_dict()))
    rows = []
    for nm, dx, xx in (('design', dd[~dd.tumour_free], XD[~dd.tumour_free]), ('v3', d, X)):
        for mod, h in dx.groupby('mod'):
            rows.append(dict(sample=nm, mod=mod, n=len(h), **{c: round(float(xx.loc[h.index, c].isna().mean()), 3) for c in Q.AFEAT}))
    out += ['missing rate of the appearance features (tumour scans):', pd.DataFrame(rows).set_index(['sample', 'mod']).T.to_string()]
    out.append('rows per site x mode (v3):\n' + d.groupby(['site', 'mode']).size().unstack(fill_value=0).to_string())
    open(os.path.join(OD, 'sanity.txt'), 'w').write('\n'.join(out)); print('\n'.join(out))


def boot_rate(df, col, B=2000, seed=0):
    """site-equal rate (%) of boolean df[col] with a scan bootstrap stratified by site"""
    df = df.assign(_k=df.ds + '/' + df.case.astype(str)); rng = np.random.default_rng(seed); point = 100 * df.groupby('site')[col].mean().mean()
    by = {s: {k: v[col].to_numpy() for k, v in h.groupby('_k')} for s, h in df.groupby('site')}
    res = []
    for _ in range(B):
        r = []
        for s, sc in by.items():
            keys = list(sc); pick = rng.integers(len(keys), size=len(keys)); v = np.concatenate([sc[keys[i]] for i in pick])
            r.append(v.mean())
        res.append(100 * np.mean(r))
    return round(float(point), 2), round(float(np.quantile(res, .025)), 2), round(float(np.quantile(res, .975)), 2)


def evaluate():
    os.makedirs(OD, exist_ok=True); out = []
    for ver in ('S0', 'SA'):                                           # frozen files unchanged since A1
        man = json.load(open(os.path.join(AF.FZ, ver, 'manifest.json')))
        for f, h in man['files_md5'].items():
            assert md5(os.path.join(AF.FZ, ver, f)) == h, f'{ver}/{f} changed after freezing'
        out.append(f'frozen {ver}: {man["feature_set"]}, frozen {man["frozen"]}, files md5 verified')
    dT, XT = Q.build(graph='v3_wa.csv', aug='augment_v3'); assert not dT.tumour_free.any()
    dD, XD = Q.build(graph='design_wa.csv'); tf = dD.tumour_free
    feats = json.load(open(os.path.join(AF.FZ, 'SA', 'features.json')))
    d = pd.concat([dT, dD[tf]], ignore_index=True); X = pd.concat([XT[feats], XD.loc[tf, feats]], ignore_index=True)
    les = pd.read_csv(os.path.join(LD, 'lesions_v3', 'lesions.csv'), low_memory=False); les['case'] = les.case.astype(str)
    pairs = pd.read_csv(os.path.join(LD, 'lesions_v3', 'pairs.csv')).drop_duplicates(['ds', 'case', 'mode', 'cid', 'lesion']); pairs['case'] = pairs.case.astype(str)
    nles_scans = les[['ds', 'case']].drop_duplicates().shape[0]
    njobs = len(pd.read_csv(os.path.join(ES, 'jobs_v3_tumour.csv')))
    assert nles_scans == njobs, f'lesion map incomplete: {nles_scans} of {njobs} scans'
    les = les[les.note.isna() | (les.note == '')].copy(); les['measurable'] = les.measurable.astype(str) == 'True'
    les['site'] = les.ds.map(dT.groupby('ds').site.first())          # by collection: lesions of scans without any candidate stay (never outlined)
    assert les.site.notna().all(), 'lesion collection without v3 candidates'
    ntf = d[d.tumour_free][['ds', 'case']].drop_duplicates().shape[0]
    out.append(f'v3 tumour scans with candidates {dT[["ds", "case"]].drop_duplicates().shape[0]}; lesion map scans {nles_scans}; '
               f'expert lesions {len(les)}; tumour-free reference scans with candidates {ntf} (of 135; not fresh)')
    R, P, Lz = {}, {}, {}
    for ver in ('S0', 'SA'):
        for ts in ('ID', 'OOD'):
            c, g = AF.apply(d, X, ver, ts); t = g[['t_det', 't_scr']].iloc[0]
            lo = DL.lesion_table(c, g, les, pairs)
            lo['det_acc'] = lo.acc_score.fillna(-np.inf) >= t.t_det; lo['scr_acc'] = lo.acc_score.fillna(-np.inf) >= max(t.t_scr, t.t_det)
            c[['ds', 'case', 'site', 'mode', 'cid', 'group', 'lab', 'member', 'p']].to_csv(os.path.join(OD, f'cands_{ver}_{ts}.csv'), index=False)
            g.to_csv(os.path.join(OD, f'groups_{ver}_{ts}.csv'), index=False); lo.to_csv(os.path.join(OD, f'lesions_{ver}_{ts}.csv'), index=False)
            P[ver, ts], Lz[ver, ts] = c, lo
            for mode in MODES:
                x = lo[(lo['mode'] == mode)]; dec = x[x.decidable]; gm = g[g['mode'] == mode]; F = gm[gm.truth == 'F']; TF = gm[gm.truth == 'F_tf']
                R[ver, ts, mode] = dict(
                    lesions=len(x), never_outlined=int((~x.agent_hit).sum()), nonmeasurable=int((x.agent_hit & ~x.measurable).sum()),
                    no_eligible=int((x.agent_hit & x.measurable & ~x.decidable).sum()), decidable=len(dec),
                    miss_det_pooled=round(100 * (~dec.det_acc).mean(), 1), miss_det_sites=boot_rate(dec.assign(m=~dec.det_acc), 'm'),
                    miss_scr_sites=boot_rate(dec.assign(m=~dec.scr_acc), 'm'),
                    Facc_det_sites=boot_rate(F.assign(a=F.dec_det == 'accepted'), 'a'), Facc_scr_sites=boot_rate(F.assign(a=F.dec_scr == 'accepted'), 'a'),
                    TF_det=int(TF[TF.dec_det == 'accepted'][['ds', 'case']].drop_duplicates().shape[0]),
                    TF_scr=int(TF[TF.dec_scr == 'accepted'][['ds', 'case']].drop_duplicates().shape[0]),
                    worst_site_det=dec.groupby('site').det_acc.apply(lambda q: round(100 * (~q).mean(), 1)).sort_values().tail(1).to_dict(),
                    t_det=round(float(t.t_det), 4), t_scr=round(float(t.t_scr), 4))
    out.append('\n== G1 / G2 (ID thresholds; site-equal rate %, 95% interval; met if lower bound <= 5) ==')
    for ver in ('S0', 'SA'):
        for mode in MODES:
            r = R[ver, 'ID', mode]; g1 = r['miss_det_sites'][1] <= 5; g2 = r['Facc_scr_sites'][1] <= 5
            out.append(f'{ver} {mode:6s} G1 detection miss {r["miss_det_sites"]} -> {"met" if g1 else "NOT met"}; '
                       f'G2 screening false groups accepted {r["Facc_scr_sites"]} -> {"met" if g2 else "NOT met"}')
            R[ver, 'ID', mode]['G1'], R[ver, 'ID', mode]['G2'] = g1, g2
    b = S1I.boot(d, pd.Series(P['SA', 'ID'].p.values, index=d.index), pd.Series(P['S0', 'ID'].p.values, index=d.index))
    g3 = sum(v[1] > 0 for v in b.values()) >= 2 and all(v[0] >= 0 for v in b.values())
    out += ['\n== G3 SA vs S0 (paired) ==', f'within-site AUC gain SA - S0 (median, 95% CI): {b} -> {"replicates" if g3 else "does NOT replicate"}']
    for mode in MODES:
        a0 = Lz['S0', 'ID']; a1 = Lz['SA', 'ID']; k = ['ds', 'case', 'mode', 'lesion']
        m = a0[(a0['mode'] == mode) & a0.decidable][k + ['det_acc', 'scr_acc']].merge(a1[k + ['det_acc', 'scr_acc', 'decidable']], on=k, suffixes=('_0', '_a'))
        n01 = int((m.det_acc_0 & ~m.det_acc_a).sum()); n10 = int((~m.det_acc_0 & m.det_acc_a).sum())
        pv = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        out.append(f'{mode:6s} detection, decidable lesions {len(m)} (decidability equal in both: {bool(m.decidable.all())}): only S0 detects {n01}, '
                   f'only SA detects {n10}, exact McNemar p = {pv:.3f}; screening miss S0 {100 * (~m.scr_acc_0).mean():.1f}% vs SA {100 * (~m.scr_acc_a).mean():.1f}%')
    sa_ok = all(R['SA', 'ID', m_]['G1'] and R['SA', 'ID', m_]['G2'] for m_ in MODES)
    out += ['\n== Reading (approved rule) ==',
            f'SA meets G1 and G2 in every setting: {sa_ok}; G3 replicates: {g3} -> default for seen cancer types: '
            + ('SA' if (sa_ok and g3) else 'S0 (SA reported as an alternative)'),
            'S0 meets G1 / G2: ' + str({m_: (R['S0', 'ID', m_]['G1'], R['S0', 'ID', m_]['G2']) for m_ in MODES})]
    out.append('\n== All results (sites equal; tuples = rate %, 95% interval; TF = tumour-free scans with an accepted group, of the reference) ==')
    out.append(pd.DataFrame({f'{v} {t} {m}': r for (v, t, m), r in R.items()}).T.to_string())
    for key, lo in Lz.items():
        dec = lo[lo.decidable]
        out.append(f'\nper-site detection miss % ({key[0]}, {key[1]}):\n' + dec.groupby(['site', 'mode']).det_acc.apply(lambda q: round(100 * (~q).mean(), 1)).unstack().to_string())
    open(os.path.join(OD, 'report.txt'), 'w').write('\n'.join(out)); print('\n'.join(out))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--make_jobs', action='store_true'); ap.add_argument('--sanity', action='store_true'); a = ap.parse_args()
    if a.make_jobs: return make_jobs()
    if a.sanity: return sanity()
    if os.path.exists(os.path.join(OD, 'report.txt')):
        sys.exit('v3_gate/report.txt exists: the gate is evaluated once (move the folder to _to_delete only if the run failed)')
    evaluate()


if __name__ == '__main__':
    main()
