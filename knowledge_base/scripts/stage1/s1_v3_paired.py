"""v3 paired check of the extended versions (2 Dec 2026; user adopted the v4 extension on the learning curve and the extension
comparison, claude/stage1_v4_extension_results_2026-12-02.md). Pre-registered before any v3 result of S0-2 / SA-2 is seen.
v3 was read once before, for the gate of S0 / SA (decision_s1/v3_gate/); nothing about the extension was chosen on v3.
Inputs as in s1_v3_eval.py (same rows, same lesion map, same tumour-free reference of 135, not fresh); frozen S0, SA, S0-2, SA-2
(files checked against their manifests; no refit, no threshold re-estimated). For S0 / SA the probabilities stored by the gate run
(v3_gate/cands_*.csv) are used, so the original side is exactly the reported gate; the re-applied probabilities are compared with
them and any difference is reported (a dry run on another platform differed in 13 of 6,525 candidates, max 0.009).
Reported (sites equal; 95% intervals by a scan bootstrap stratified by site):
  1 per version x threshold set x agent setting: the gate quantities of s1_v3_eval (G1 detection miss, G2 screening false-group
    acceptance, screening miss, tumour-free scans accepted, lesions out of reach)
  2 G1 / G2 for S0-2 and SA-2 (ID thresholds; met if the interval's lower bound <= 5%), G3 SA-2 vs S0-2 (rule of s1_v3_eval)
  3 extended vs original, paired on the same candidates, groups and lesions (ID thresholds): within-site AUC gain (S0-2 - S0,
    SA-2 - SA; 300 scan resamples), differences in detection miss, screening miss and screening false-group acceptance (2,000),
    lesion-level detection discordance (exact McNemar)
Reading (pre-registered):
  a adoption stands (decided on the design set); it is flagged back to the user before deployment if, in any agent setting, an
    extended version fails G1 or G2 where its original met it, or its paired AUC gain has an upper bound < 0;
  b default for seen cancer types: SA-2 if SA-2 meets G1 and G2 in every setting and G3 (SA-2 vs S0-2) replicates; otherwise S0-2,
    with SA-2 reported as an alternative; unseen types: S0-2 with OOD thresholds.
Output: decision_s1/v3_gate_ext/report.txt (+ cands / groups / lesions csv per extended version x threshold set). Runs once.
Usage: S1_GRAPH=design_wa.csv python s1_v3_paired.py"""
import os, sys, json, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import binomtest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_clf_decide as CD, s1_clf_decide_lesion as DL, s1_apply_frozen as AF, s1_indomain_summary as S1I, s1_v3_eval as E   # noqa: E402
OG = E.OD; OD = os.path.join(E.LD, 'v3_gate_ext'); MODES = E.MODES
OLD, NEW = ('S0', 'SA'), ('S0-2', 'SA-2'); PAIR = {'S0-2': 'S0', 'SA-2': 'SA'}


def boot_diff(df, a, b, B=2000, seed=1):
    """site-equal difference (percentage points) of the rates of boolean columns a - b, paired by row, scan bootstrap by site"""
    df = df.assign(_k=df.ds + '/' + df.case.astype(str), _d=df[a].astype(float) - df[b].astype(float)); rng = np.random.default_rng(seed)
    point = 100 * df.groupby('site')._d.mean().mean(); by = {s: [v._d.to_numpy() for _, v in h.groupby('_k')] for s, h in df.groupby('site')}
    res = [100 * np.mean([np.concatenate([sc[i] for i in rng.integers(len(sc), size=len(sc))]).mean() for sc in by.values()]) for _ in range(B)]
    return round(float(point), 2), round(float(np.quantile(res, .025)), 2), round(float(np.quantile(res, .975)), 2)


def main():
    assert Q.GRAPH == 'design_wa.csv' and Q.AUG == 'augment_e2j', 'run with S1_GRAPH=design_wa.csv and S1_AUG unset'
    if os.path.exists(os.path.join(OD, 'report.txt')):
        sys.exit('v3_gate_ext/report.txt exists: evaluated once (move the folder to _to_delete only if the run failed)')
    os.makedirs(OD, exist_ok=True); out = []
    for ver in OLD + NEW:
        man = json.load(open(os.path.join(AF.FZ, ver, 'manifest.json')))
        for f, h in man['files_md5'].items():
            assert E.md5(os.path.join(AF.FZ, ver, f)) == h, f'{ver}/{f} changed after freezing'
        out.append(f'frozen {ver}: {man["feature_set"]}, frozen {man["frozen"]}, training scans {man.get("training_scans", 340)}, files md5 verified')
    dT, XT = Q.build(graph='v3_wa.csv', aug='augment_v3'); assert not dT.tumour_free.any()
    dD, XD = Q.build(graph='design_wa.csv'); tf = dD.tumour_free
    feats = json.load(open(os.path.join(AF.FZ, 'SA', 'features.json')))
    for ver in NEW:
        assert set(json.load(open(os.path.join(AF.FZ, ver, 'features.json')))) <= set(feats)
    d = pd.concat([dT, dD[tf]], ignore_index=True); X = pd.concat([XT[feats], XD.loc[tf, feats]], ignore_index=True)
    les = pd.read_csv(os.path.join(E.LD, 'lesions_v3', 'lesions.csv'), low_memory=False); les['case'] = les.case.astype(str)
    pairs = pd.read_csv(os.path.join(E.LD, 'lesions_v3', 'pairs.csv')).drop_duplicates(['ds', 'case', 'mode', 'cid', 'lesion']); pairs['case'] = pairs.case.astype(str)
    les = les[les.note.isna() | (les.note == '')].copy(); les['measurable'] = les.measurable.astype(str) == 'True'
    les['site'] = les.ds.map(dT.groupby('ds').site.first()); assert les.site.notna().all()
    out.append(f'v3 tumour scans {dT[["ds", "case"]].drop_duplicates().shape[0]}; expert lesions {len(les)}; '
               f'tumour-free reference scans {d[d.tumour_free][["ds", "case"]].drop_duplicates().shape[0]} (of 135; not fresh)')
    R, P, G, Lz = {}, {}, {}, {}
    for ver in OLD + NEW:
        for ts in ('ID', 'OOD'):
            c, g = AF.apply(d, X, ver, ts); t = g[['t_det', 't_scr']].iloc[0]
            if ver in OLD:                                             # original side = the stored gate probabilities
                ref = pd.read_csv(os.path.join(OG, f'cands_{ver}_{ts}.csv'), low_memory=False); kk = ['ds', 'case', 'mode', 'cid']
                assert len(ref) == len(c) and (ref[kk].astype(str).values == c[kk].astype(str).values).all(), f'{ver} {ts}: rows differ from v3_gate'
                dp = np.abs(ref.p.to_numpy() - c.p.to_numpy())
                out.append(f'{ver} {ts}: re-applied vs stored gate probabilities: {int((dp > 1e-12).sum())} of {len(dp)} differ (max {dp.max():.2g}); stored used')
                c = c.assign(p=ref.p.to_numpy())
                g = CD.decide(CD.group_table(c.assign(expl=c.member == 'explained'), c.p), t.t_det, t.t_scr); g['group'] = g.group.astype(str)
                g['version'], g['thr_set'], g['t_det'], g['t_scr'] = ver, ts, t.t_det, t.t_scr
                gs = pd.read_csv(os.path.join(OG, f'groups_{ver}_{ts}.csv'), low_memory=False)
                assert len(gs) == len(g) and (gs.dec_det.values == g.dec_det.values).all() and (gs.dec_scr.values == g.dec_scr.values).all(), \
                    f'{ver} {ts}: decisions differ from the stored gate groups'
            lo = DL.lesion_table(c, g, les, pairs)
            lo['det_acc'] = lo.acc_score.fillna(-np.inf) >= t.t_det; lo['scr_acc'] = lo.acc_score.fillna(-np.inf) >= max(t.t_scr, t.t_det)
            if ver in NEW:
                c[['ds', 'case', 'site', 'mode', 'cid', 'group', 'lab', 'member', 'p']].to_csv(os.path.join(OD, f'cands_{ver}_{ts}.csv'), index=False)
                g.to_csv(os.path.join(OD, f'groups_{ver}_{ts}.csv'), index=False); lo.to_csv(os.path.join(OD, f'lesions_{ver}_{ts}.csv'), index=False)
            P[ver, ts], G[ver, ts], Lz[ver, ts] = c, g, lo
            for mode in MODES:
                x = lo[lo['mode'] == mode]; dec = x[x.decidable]; gm = g[g['mode'] == mode]; F = gm[gm.truth == 'F']; TF = gm[gm.truth == 'F_tf']
                R[ver, ts, mode] = dict(
                    decidable=len(dec), never_outlined=int((~x.agent_hit).sum()), nonmeasurable=int((x.agent_hit & ~x.measurable).sum()),
                    no_eligible=int((x.agent_hit & x.measurable & ~x.decidable).sum()),
                    miss_det_sites=E.boot_rate(dec.assign(m=~dec.det_acc), 'm'), miss_scr_sites=E.boot_rate(dec.assign(m=~dec.scr_acc), 'm'),
                    Facc_det_sites=E.boot_rate(F.assign(a=F.dec_det == 'accepted'), 'a'), Facc_scr_sites=E.boot_rate(F.assign(a=F.dec_scr == 'accepted'), 'a'),
                    TF_scr=int(TF[TF.dec_scr == 'accepted'][['ds', 'case']].drop_duplicates().shape[0]),
                    t_det=round(float(t.t_det), 4), t_scr=round(float(t.t_scr), 4))
    gates = {}
    out.append('\n== G1 / G2 (ID thresholds; site-equal rate %, 95% interval; met if lower bound <= 5) ==')
    for ver in OLD + NEW:
        for mode in MODES:
            r = R[ver, 'ID', mode]; gates[ver, mode] = (r['miss_det_sites'][1] <= 5, r['Facc_scr_sites'][1] <= 5)
            out.append(f'{ver:4s} {mode:6s} G1 detection miss {r["miss_det_sites"]} -> {"met" if gates[ver, mode][0] else "NOT met"}; '
                       f'G2 screening false groups accepted {r["Facc_scr_sites"]} -> {"met" if gates[ver, mode][1] else "NOT met"}')
    ps = lambda v: pd.Series(P[v, 'ID'].p.values, index=d.index)
    b3 = S1I.boot(d, ps('SA-2'), ps('S0-2')); g3 = sum(v[1] > 0 for v in b3.values()) >= 2 and all(v[0] >= 0 for v in b3.values())
    out += ['\n== G3 SA-2 vs S0-2 (paired) ==', f'within-site AUC gain SA-2 - S0-2 (median, 95% CI): {b3} -> {"replicates" if g3 else "does NOT replicate"}']
    out.append('\n== Extended vs original, paired (ID thresholds; percentage points, 95% interval) ==')
    flags = []; k = ['ds', 'case', 'mode', 'lesion']; kg = ['ds', 'case', 'mode', 'group']
    for new, old in PAIR.items():
        ba = S1I.boot(d, ps(new), ps(old)); out.append(f'{new} - {old} within-site AUC gain: {ba}')
        for mode in MODES:
            a0, a1 = Lz[old, 'ID'], Lz[new, 'ID']
            m = a0[(a0['mode'] == mode) & a0.decidable][k + ['site', 'det_acc', 'scr_acc']].merge(a1[k + ['det_acc', 'scr_acc', 'decidable']], on=k, suffixes=('_0', '_1'))
            n01 = int((m.det_acc_0 & ~m.det_acc_1).sum()); n10 = int((~m.det_acc_0 & m.det_acc_1).sum())
            pv = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
            g0, g1_ = G[old, 'ID'], G[new, 'ID']
            gg = g0[(g0['mode'] == mode) & (g0.truth == 'F')][kg + ['site', 'dec_scr']].merge(g1_[kg + ['dec_scr']], on=kg, suffixes=('_0', '_1'))
            assert len(gg) == ((g1_['mode'] == mode) & (g1_.truth == 'F')).sum(), 'groups differ between versions'
            out.append(f'  {mode:6s} lesions {len(m)} (decidable in both: {bool(m.decidable.all())}): detection miss '
                       f'{boot_diff(m.assign(x=~m.det_acc_1, y=~m.det_acc_0), "x", "y")}, only {old} detects {n01}, only {new} detects {n10}, '
                       f'McNemar p = {pv:.3f}; screening miss {boot_diff(m.assign(x=~m.scr_acc_1, y=~m.scr_acc_0), "x", "y")}; '
                       f'screening false-group acceptance {boot_diff(gg.assign(x=gg.dec_scr_1 == "accepted", y=gg.dec_scr_0 == "accepted"), "x", "y")}')
            if (gates[old, mode][0] and not gates[new, mode][0]) or (gates[old, mode][1] and not gates[new, mode][1]):
                flags.append(f'{new} {mode}: fails G1/G2 where {old} met it')
            if ba[mode][2] < 0: flags.append(f'{new} {mode}: AUC gain upper bound < 0')
    sa_ok = all(gates['SA-2', m_][0] and gates['SA-2', m_][1] for m_ in MODES)
    out += ['\n== Reading (pre-registered) ==',
            'a adoption: ' + ('stands (no regression flag)' if not flags else 'FLAGGED back to the user: ' + '; '.join(flags)),
            f'b SA-2 meets G1 and G2 in every setting: {sa_ok}; G3 replicates: {g3} -> default for seen cancer types: '
            + ('SA-2' if (sa_ok and g3) else 'S0-2 (SA-2 reported as an alternative)') + '; unseen types: S0-2 with OOD thresholds',
            'S0-2 meets G1 / G2: ' + str({m_: gates['S0-2', m_] for m_ in MODES})]
    out.append('\n== All results (sites equal; tuples = rate %, 95% interval; TF_scr = tumour-free scans with an accepted group, of 135) ==')
    out.append(pd.DataFrame({f'{v} {t} {m}': r for (v, t, m), r in R.items()}).T.to_string())
    for ver in NEW:
        dec = Lz[ver, 'ID'][Lz[ver, 'ID'].decidable]
        out.append(f'\nper-site detection miss % ({ver}, ID):\n' + dec.groupby(['site', 'mode']).det_acc.apply(lambda q: round(100 * (~q).mean(), 1)).unstack().to_string())
    open(os.path.join(OD, 'report.txt'), 'w').write('\n'.join(out)); print('\n'.join(out))


if __name__ == '__main__':
    main()
