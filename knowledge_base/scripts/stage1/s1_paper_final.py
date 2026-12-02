"""Paper numbers for the final models S0+ / SA+ (2 Dec 2026; user: main text written in stages, development on v1 + v2, final models
trained on v1 + v2 + v4). Reads stored nested out-of-fold decisions only (no model is fit).
  decision table: per version x scheme x agent setting, on ALL scans of the run (original: 340 design scans; extended: 838), with the
  definitions of tab:s1_decision (pooled miss over decidable lesions; worst held-out site; false groups accepted in tumour scans;
  tumour-free scans of the 135 with an accepted group; lesion fates; range of the fold thresholds; within-site AUC)
  --check: the same table for the original runs, to compare with the published tab:s1_decision (must reproduce it)
Output: decision_s1/paper_figdata_plus/{decision_table.csv, decision_table_original.csv, lesions_S0_loso.csv}
Usage: python s1_paper_final.py [--check]"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_extend_compare as XC   # noqa: E402
LD = os.path.join(Q.L, 'decision_s1'); OD = os.path.join(LD, 'paper_figdata_plus'); MODES = ['BP', 'BP+VT', 'VT']
SETS = {'S0': 'noproto_nohost_noloc', 'SA': 'noloc_a'}; SCH = {'loso': '', 'scan': '_cvscan'}


def table(tag, d):
    rows = []
    for ver, name in SETS.items():
        for sch, cv in SCH.items():
            g, l, c = XC.load(name, cv, tag)
            for col in ('measurable', 'agent_hit'): l[col] = l[col].astype(str) == 'True'
            x = d[(~d.tumour_free) & d.in_scope & d.lab.isin(['T', 'F'])][XC.K + ['site', 'lab']].merge(c[XC.K + ['p']], on=XC.K)
            t = g[['t_det', 't_scr']].drop_duplicates()
            for m in MODES:
                lm = l[l['mode'] == m]; dec = lm[lm.decidable]; gm = g[g['mode'] == m]; F = gm[gm.truth == 'F']; TF = gm[gm.truth == 'F_tf']
                ws = (~dec.det_acc).groupby(dec.site).mean() * 100
                nscan = lambda h: h[['ds', 'case']].drop_duplicates().shape[0]
                rows.append(dict(version=ver, scheme=sch, mode=m, scans=nscan(lm), lesions=len(lm),
                                 never_outlined=int((~lm.agent_hit).sum()), nonmeasurable=int((lm.agent_hit & ~lm.measurable).sum()),
                                 no_eligible=int((lm.agent_hit & lm.measurable & ~lm.decidable).sum()), decidable=len(dec),
                                 auc_within=round(float(np.nanmean([Q.auc(h.lab == 'T', h.p) for _, h in x[x['mode'] == m].groupby('site')])), 3),
                                 miss_det=round(100 * (~dec.det_acc).mean(), 1), worst_det=round(float(ws.max()), 1), worst_site=ws.idxmax(),
                                 Facc_det=round(100 * (F.dec_det == 'accepted').mean(), 1), TF_det=nscan(TF[TF.dec_det == 'accepted']),
                                 miss_scr=round(100 * (~dec.scr_acc).mean(), 1), Facc_scr=round(100 * (F.dec_scr == 'accepted').mean(), 1),
                                 TF_scr=nscan(TF[TF.dec_scr == 'accepted']), tf_ref=nscan(gm[gm.tumour_free.astype(str) == 'True']) if 'tumour_free' in gm else None,
                                 t_det_range=f'{t.t_det.min():.2f}-{t.t_det.max():.2f}', t_scr_range=f'{t.t_scr.min():.2f}-{t.t_scr.max():.2f}'))
            if ver == 'S0' and sch == 'loso' and tag == 'design4_wa':
                l.to_csv(os.path.join(OD, 'lesions_S0_loso.csv'), index=False)
    return pd.DataFrame(rows)


def main():
    os.makedirs(OD, exist_ok=True)
    if '--check' in sys.argv:
        d, _ = Q.build(graph='design_wa.csv', aug='augment_e2j'); r = table('design_wa', d)
        r.to_csv(os.path.join(OD, 'decision_table_original.csv'), index=False); print(r.to_string(index=False)); return
    d, _ = Q.build(graph='design4_wa.csv', aug='augment_d4'); r = table('design4_wa', d)
    r.to_csv(os.path.join(OD, 'decision_table.csv'), index=False); print(r.to_string(index=False))


if __name__ == '__main__':
    main()
