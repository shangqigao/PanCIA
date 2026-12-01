"""Apply the corrected tumour-free reference (1 Dec 2026, user) to the existing stage-1 decision outputs. DESIGN SET ONLY.
Cohort change (cohort/r2seg_tumour_free.csv): Lung_Tumor_01 LUNG1-103_CT, LUNG1-171_CT, LUNG1-252_CT negative -> unannotated
(NSCLC-Radiomics patients with an empty label file; visible masses); Prostate_Tumor_00 071_t2 negative -> duplicate (identical to
070_t2). Tumour-free reference 139 -> 135.
Why an exact post-hoc correction is possible: tumour-free rows never enter training or threshold estimation in
s1_clf_decide_lesion.py (training rows require ~tumour_free; inner threshold scores are computed for ~tumour_free rows only); they are
only scored by the outer model. Removing their rows from groups.csv / cands.csv therefore gives exactly what a rerun with the
corrected reference gives. lesions.csv has no tumour-free rows (checked).
For every ledger/decision_s1/clf_decide_lesion_*/ folder: originals of groups.csv, cands.csv, report.txt are copied to
PanCIA_outputs/_to_delete/2026-12-01/tf_fix/<folder>/; the rows of the 4 scans are removed; report.txt is regenerated with
s1_clf_decide_lesion.report() (first line kept, correction noted). Then the pre-registered C2 / D2 tumour-free conditions are
re-evaluated with the corrected counts -> ledger/decision_s1/wa_round/tf_reference_fix.txt (summary.txt and indomain_summary.txt are
kept as run; this file is the correction).
Usage: python s1_tf_reference_fix.py"""
import os, sys, glob, shutil
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_clf_quick as Q, s1_clf_decide_lesion as DL   # noqa: E402
LD = os.path.join(Q.L, 'decision_s1'); BK = os.path.join(os.path.dirname(Q.L), '_to_delete', '2026-12-01', 'tf_fix')
NOTE = ('[1 Dec 2026: tumour-free reference corrected (139 -> 135: LUNG1-103/171/252 unannotated, 071_t2 duplicate of 070_t2); '
        'rows of these scans removed post hoc by s1_tf_reference_fix.py; models, thresholds and lesion results unchanged]')


def main():
    t = pd.read_csv(Q.TF_COHORT, dtype={'case': str}); neg = Q.tf_negative()
    gone = {('Lung_Tumor_01', 'LUNG1-103_CT'), ('Lung_Tumor_01', 'LUNG1-171_CT'), ('Lung_Tumor_01', 'LUNG1-252_CT'), ('Prostate_Tumor_00', '071_t2')}
    assert not (gone & neg), 'cohort file not yet corrected'
    out = [NOTE, '']
    for D in sorted(glob.glob(os.path.join(LD, 'clf_decide_lesion_*'))):
        gf = os.path.join(D, 'groups.csv')
        if not os.path.exists(gf): continue
        name = os.path.basename(D); b = os.path.join(BK, name); os.makedirs(b, exist_ok=True)
        g = pd.read_csv(gf, low_memory=False); g['case'] = g.case.astype(str)
        if 'tf_fixed' in open(os.path.join(D, 'report.txt')).readline() + (open(os.path.join(D, 'report.txt')).read()[:600]):
            out.append(f'{name}: already corrected, skipped'); continue
        for f in ('groups.csv', 'cands.csv', 'report.txt', 'lesions.csv'):
            if os.path.exists(os.path.join(D, f)) and not os.path.exists(os.path.join(b, f)): shutil.copy2(os.path.join(D, f), os.path.join(b, f))
        tf = g.tumour_free.astype(str) == 'True'; key = list(zip(g.ds, g.case))
        drop = np.array([k in gone for k in key]); assert (tf[drop]).all(), 'a dropped scan is not tumour-free in groups.csv'
        ntf_old = g[tf][['ds', 'case']].drop_duplicates().shape[0]
        g = g[~drop]; g.to_csv(gf, index=False)
        cf = os.path.join(D, 'cands.csv')
        if os.path.exists(cf):
            c = pd.read_csv(cf, low_memory=False); c['case'] = c.case.astype(str)
            c = c[[k not in gone for k in zip(c.ds, c.case)]]; c.to_csv(cf, index=False)
        l = pd.read_csv(os.path.join(D, 'lesions.csv'), low_memory=False); l['case'] = l.case.astype(str)
        assert not any(k in gone for k in zip(l.ds, l.case)), 'lesions.csv contains a dropped scan'
        for c_ in ('measurable', 'agent_hit', 'decidable', 'det_acc', 'scr_acc'): l[c_] = l[c_].astype(str) == 'True'
        for c_ in ('tumour_free', 'all_expl'):
            if c_ in g: g[c_] = g[c_].astype(str) == 'True'
        thr = {i: (a, b_) for i, (a, b_) in enumerate(g[['t_det', 't_scr']].drop_duplicates().itertuples(index=False))}
        # tumour-free scans in the reference: those of the old count that remain (scans with no candidate in any mode included)
        ntf = ntf_old - len({k for k, d_ in zip(key, drop) if d_})
        old = open(os.path.join(D, 'report.txt')).read().splitlines()[0]
        txt = old + '\n' + NOTE + ' [tf_fixed]\n' + DL.report(g, l, thr, ntf)
        open(os.path.join(D, 'report.txt'), 'w').write(txt)
        out.append(f'{name}: removed {int(drop.sum())} group rows of {len({k for k, d_ in zip(key, drop) if d_})} scans; tumour-free scans with groups {ntf_old} -> {ntf}')
    # pre-registered C2 / D2 tumour-free conditions with the corrected counts
    def tfscr(name):
        g = pd.read_csv(os.path.join(LD, f'clf_decide_lesion_{name}', 'groups.csv'), low_memory=False)
        return {m: int(h[(h.truth == 'F_tf') & (h.dec_scr == 'accepted')][['ds', 'case']].drop_duplicates().shape[0]) for m, h in g.groupby('mode')}
    out.append('\nTumour-free scans with an accepted group, screening mode (corrected reference):')
    res = {}
    for key_, name in [('S0 LOSO', 'noproto_nohost_noloc__design_wa'), ('SW LOSO', 'noloc_w__design_wa'), ('SA LOSO', 'noloc_a__design_wa'),
                       ('SWA LOSO', 'noloc_wa__design_wa'), ('S0 5-fold', 'noproto_nohost_noloc_cvscan__design_wa'),
                       ('SA 5-fold', 'noloc_a_cvscan__design_wa'), ('SWA 5-fold', 'noloc_wa_cvscan__design_wa')]:
        if os.path.exists(os.path.join(LD, f'clf_decide_lesion_{name}', 'groups.csv')): res[key_] = tfscr(name); out.append(f'  {key_}: {res[key_]}')
    out.append('\nC2 / D2 tumour-free condition (<= S0 + 2 in every mode) with corrected counts:')
    for k, ref in [('SW LOSO', 'S0 LOSO'), ('SA LOSO', 'S0 LOSO'), ('SWA LOSO', 'S0 LOSO'), ('SA 5-fold', 'S0 5-fold')]:
        if k in res and ref in res:
            ok = all(res[k][m] <= res[ref][m] + 2 for m in res[k]); out.append(f'  {k} vs {ref}: {"PASS" if ok else "FAIL"}')
    out.append('The other parts of C1 / C2 / C3 and D1 / D2 do not use tumour-free scans and are unchanged; overall verdicts are re-stated '
               'only if this condition changed (see the record doc).')
    os.makedirs(os.path.join(LD, 'wa_round'), exist_ok=True)
    open(os.path.join(LD, 'wa_round', 'tf_reference_fix.txt'), 'w').write('\n'.join(out)); print('\n'.join(out))


if __name__ == '__main__':
    main()
