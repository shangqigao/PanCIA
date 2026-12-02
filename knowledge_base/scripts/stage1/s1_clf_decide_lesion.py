"""Stage-1 decision with the noproto classifier, misses counted per EXPERT LESION (29 Nov 2026; user: clinically the miss rate is
per scan and per annotated lesion, not per fragment; fragment groups stay the decision unit). DESIGN SET ONLY; v3 never read.
Same classifier, group scores and decision as s1_clf_decide.py, except the detection threshold:
  lesion accept-score = max S_elig over the groups that contain a TRUE member (strict truth) overlapping the lesion
  (decision_s1/lesions/pairs.csv from s1_lesion_map.py);
  t_det = site-weighted 5% quantile of the accept-scores of 'decidable' lesions = RECIST-measurable lesions with at least one
  eligible group (inner leave-one-site-out scores only, nested as before) -> at most 5% of decidable lesions missed.
  Lesions the threshold cannot reach are reported separately: agent miss (no true candidate in this mode), structural (only
  non-measurable / outside-region / explained groups: S0, O0, V / W / R), non-measurable lesions.
t_scr unchanged (95% quantile of false-group scores). Decision: rejected = all explained or S < t_det; detection: accepted if
S_elig >= t_det; screening: accepted if S_elig >= max(t_scr, t_det); else uncertain.
Reported per mode and held-out site: lesion miss rate among decidable lesions (target <= 5%), all-lesion detection, per-scan miss
rate (mean over scans of missed / decidable lesions), tumour scans with all decidable lesions missed, plus the group-level figures
and tumour-free behaviour as in s1_clf_decide.
Feature set: --set (default noproto; 29 Nov: noproto_nohost = without the host KB category, see s1_clf_validate.sets).
Output: ledger/decision_s1/clf_decide_lesion[_<set>]/{report.txt, lesions.csv, groups.csv}. --cv site (leave one site out = unseen cancer type) | scan (5 folds by scan, all sites seen = seen cancer types, as in v3).
Usage: python s1_clf_decide_lesion.py [--set noproto_nohost] [--cv scan]"""
import os, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q          # noqa: E402
import s1_clf_validate as V       # noqa: E402
import s1_clf_decide as CD        # noqa: E402

GK = CD.GK; ALPHA = CD.ALPHA
LD = os.path.join(Q.L, 'decision_s1', os.environ.get('S1_LESIONS', 'lesions'))   # 2 Dec: v4 extension uses lesions_d4
# 2 Dec (v4 extension, cervix: several MR per patient): S1_GROUP_PATIENT=1 makes the 5-fold units patients (cervix images of one
# patient share a fold); default off = units are scans, identical to every earlier run (one image per patient there).
GROUP_PATIENT = os.environ.get('S1_GROUP_PATIENT', '') == '1'


def scan_key(ds, case):
    return ds + '/' + (case.split('_MR')[0] if (GROUP_PATIENT and ds == 'Cervix_Tumor_00') else case)


def lesion_table(d, g, les, pairs):
    """per (mode, lesion): accept-score, structural status"""
    t = d[d.lab == 'T'][['ds', 'case', 'mode', 'cid', 'group']].merge(pairs, on=['ds', 'case', 'mode', 'cid'])
    t = t.merge(g[GK + ['S', 'S_elig', 'all_expl']], on=GK)
    a = t.groupby(['ds', 'case', 'mode', 'lesion']).agg(acc_score=('S_elig', 'max'), any_score=('S', 'max')).reset_index()
    out = []
    for mode in ('BP', 'VT', 'BP+VT'):
        x = les.assign(mode=mode).merge(a[a['mode'] == mode], on=['ds', 'case', 'mode', 'lesion'], how='left'); out.append(x)
    x = pd.concat(out, ignore_index=True)
    x['agent_hit'] = x.acc_score.notna()
    x['decidable'] = x.measurable & x.agent_hit & np.isfinite(x.acc_score.fillna(-np.inf))
    return x


def run(fset='noproto', cv='site'):
    import zlib
    d, X = Q.build(); d['expl'] = d.member == 'explained'; d['group'] = d.group.astype(str)
    # cv 'site': leave one site out (unseen cancer type); 'scan': 5 folds by scan, every site seen in training (seen cancer types)
    d['unit'] = d.site if cv == 'site' else pd.Series([zlib.crc32(scan_key(a, b).encode()) % 5 for a, b in zip(d.ds, d.case)], index=d.index)
    cols = V.sets(list(X.columns))[fset]; ntf = d[d.tumour_free][['ds', 'case']].drop_duplicates().shape[0]
    les = pd.read_csv(os.path.join(LD, 'lesions.csv')); les = les[les.note.isna() | (les.note == '')].copy()
    pairs = pd.read_csv(os.path.join(LD, 'pairs.csv')).drop_duplicates(['ds', 'case', 'mode', 'cid', 'lesion'])
    for x in (les, pairs): x['case'] = x.case.astype(str)
    les['measurable'] = les.measurable.astype(str) == 'True'
    site = d[['ds', 'case', 'site', 'unit']].drop_duplicates(['ds', 'case']); les = les.merge(site, on=['ds', 'case'])
    scans = set(zip(les.ds, les.case))
    tr_all = (~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F']) & pd.Series([(u, v) in scans for u, v in zip(d.ds, d.case)], index=d.index)
    G, L, thr, CS = [], [], {}, []
    for s in sorted(d[tr_all].unit.unique()):
        tr = tr_all & (d.unit != s)
        inner = pd.Series(np.nan, index=d.index)
        for s2 in sorted(d[tr].unit.unique()):
            b = (d.unit == s2) & (~d.tumour_free); inner[b] = CD.fitpred(d, X, cols, tr & (d.unit != s2), b)
        di = d[inner.notna()]; gi = CD.group_table(di, inner[inner.notna()]); gi['group'] = gi.group.astype(str)
        li = lesion_table(di, gi, les[les.unit != s], pairs); li = li[li.decidable]
        w = 1.0 / li.groupby('site').site.transform('size')
        t_det = CD.wq(li.acc_score, w, ALPHA)
        Fi = gi[(gi.truth == 'F') & ~gi.all_expl]; t_scr = CD.wq(Fi.S, 1.0 / Fi.groupby('site').site.transform('size'), 1 - ALPHA)
        thr[s] = (t_det, t_scr)
        te = d.unit == s; sc = pd.Series(np.nan, index=d.index); sc[te] = CD.fitpred(d, X, cols, tr, te)
        CS.append(d[te][['ds', 'case', 'site', 'mode', 'cid', 'group', 'lab', 'member']].assign(p=sc[te].values))   # 30 Nov: candidate scores (paper figures)
        go = CD.decide(CD.group_table(d[te], sc[te]), t_det, t_scr); go['group'] = go.group.astype(str); go['t_det'], go['t_scr'] = t_det, t_scr
        lo = lesion_table(d[te], go, les[les.unit == s], pairs)
        lo['det_acc'] = lo.acc_score.fillna(-np.inf) >= t_det; lo['scr_acc'] = lo.acc_score.fillna(-np.inf) >= max(t_scr, t_det)
        G.append(go); L.append(lo)
    run.cands = pd.concat(CS, ignore_index=True)
    return pd.concat(G, ignore_index=True), pd.concat(L, ignore_index=True), thr, ntf


def report(g, l, thr, ntf):
    out = [f'fold thresholds: t_det {sorted(round(v[0], 3) for v in thr.values())}; t_scr {sorted(round(v[1], 3) for v in thr.values())}']
    rows = []
    for mode, x in l.groupby('mode'):
        dec = x[x.decidable]
        for m, col in (('detection', 'det_acc'), ('screening', 'scr_acc')):
            ps = dec.groupby(['ds', 'case'])[col].apply(lambda q: 1 - q.mean())
            rows.append(dict(mode=mode, setting=m, lesions=len(x), decidable=len(dec), agent_miss=int((~x.agent_hit).sum()),
                             nonmeasurable=int((~x.measurable).sum()), structural=int((x.measurable & x.agent_hit & ~x.decidable).sum()),
                             miss_decidable=round((~dec[col]).mean() * 100, 1),
                             worst_site=round(dec.groupby('site')[col].apply(lambda q: (~q).mean() * 100).max(), 1),
                             per_scan_miss=round(ps.mean() * 100, 1), scans_all_missed=round((ps == 1).mean() * 100, 1),
                             all_lesions_detected=round(x[col].mean() * 100, 1)))
    out += ['\nLESIONS (decidable = RECIST-measurable, reached by an eligible group; target miss <= 5%):', pd.DataFrame(rows).to_string(index=False)]
    dec = l[l.decidable]
    out += ['\nDecidable-lesion miss rate by held-out site (detection):', dec.groupby(['mode', 'site']).det_acc.apply(lambda q: round((~q).mean() * 100, 1)).unstack(0).to_string(),
            '\nDecidable-lesion miss rate by held-out site (screening):', dec.groupby(['mode', 'site']).scr_acc.apply(lambda q: round((~q).mean() * 100, 1)).unstack(0).to_string(),
            '\nLesions the threshold cannot reach, by site (mode BP): ' + str(l[(l['mode'] == 'BP') & ~l.decidable].assign(
                why=lambda q: np.where(~q.agent_hit, 'agent_miss', np.where(~q.measurable, 'non-measurable', 'structural'))).groupby(['site', 'why']).size().unstack(fill_value=0).to_dict('index'))]
    gr = []
    for mode, h in g.groupby('mode'):
        F = h[h.truth == 'F']; tf = h[h.truth == 'F_tf']
        for m in ('det', 'scr'):
            c = f'dec_{m}'
            gr.append(dict(mode=mode, setting='detection' if m == 'det' else 'screening', F_groups_acc=round((F[c] == 'accepted').mean() * 100, 1),
                           tf_acc_per_scan=round((tf[c] == 'accepted').sum() / ntf, 2), tf_scans_any=int(tf[tf[c] == 'accepted'][['ds', 'case']].drop_duplicates().shape[0])))
    out += ['\nFalse groups (tumour scans) and tumour-free scans:', pd.DataFrame(gr).to_string(index=False)]
    return '\n'.join(out)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--set', default='noproto'); ap.add_argument('--cv', choices=['site', 'scan'], default='site'); a = ap.parse_args()
    od = os.path.join(Q.L, 'decision_s1', 'clf_decide_lesion' + ('' if a.set == 'noproto' else '_' + a.set) + ('' if a.cv == 'site' else '_cvscan') + ('' if Q.GRAPH == 'design_r.csv' else '__' + Q.GRAPH[:-4]) + ('__w' + Q.WEIGHTS if Q.WEIGHTS else '')); os.makedirs(od, exist_ok=True); t0 = time.time()   # 1 Dec: __wmode = mode-equal weights (diagnostic)
    g, l, thr, ntf = run(a.set, a.cv); txt = f'{a.set} classifier, cv {a.cv}, weights {Q.WEIGHTS or "sites equal"}, lesion-level detection threshold, nested; {time.time() - t0:.0f}s\n' + report(g, l, thr, ntf)
    g.to_csv(os.path.join(od, 'groups.csv'), index=False); l.to_csv(os.path.join(od, 'lesions.csv'), index=False)
    run.cands.to_csv(os.path.join(od, 'cands.csv'), index=False)
    print(txt); open(os.path.join(od, 'report.txt'), 'w').write(txt)


if __name__ == '__main__':
    main()
