"""Training extension v4 (claude/stage1_training_size_decision_2026-12-01.md, decisions 3-6; recorded before any v3 result was read).
Draws v4 = additional DESIGN (training) scans: training set becomes v1 + v2 + v4; v3 stays held out and is never used here.
Pool: R2Seg tumour scans (cohort status 'tumour'; Uterus excluded; VoxTell plan manifest present), patients disjoint from v1, v2, v3.
The 30-per-site expert-geometry calibration patients and the 20 lungx MSD scans ARE eligible (user, 1 Dec). Per site (lung pooled):
up to 100 design scans in total (100 - scans already in v1 + v2), one image per patient, seed 4; cervix (CC-Tumor-Heterogeneity,
three MR per patient during chemoradiotherapy): every image not yet in v1 + v2 (user, 1 Dec: images are candidate-level samples;
validation groups them by patient, S1_GROUP_PATIENT=1 in s1_clf_decide_lesion.py).
Output: ledger/evidence_screen/jobs_v4.csv (ds, case, tumour_free=False). Usage: python s1_make_jobs_v4.py [--dry]  (refuses to overwrite)"""
import os, sys, argparse
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import paths            # noqa: E402
import s1_evidence_screen as SC                # noqa: E402
import s1_explanation_v2 as X2                 # noqa: E402
OUT = SC.OUT; JF = os.path.join(OUT, 'jobs_v4.csv'); CAP = 100; SEED = 4


def make_jobs():
    def jobs(f):
        return pd.read_csv(os.path.join(OUT, f), dtype={'case': str})
    design = pd.concat([jobs('jobs.csv'), jobs('jobs_v2.csv')]); design = design[design.tumour_free.astype(str) != 'True']
    v3 = jobs('jobs_v3.csv')
    used_pat = {(d, SC.patient(d, c)) for d, c in zip(pd.concat([design, v3]).ds, pd.concat([design, v3]).case)}
    v3_pat = {(d, SC.patient(d, c)) for d, c in zip(v3.ds, v3.case)}
    used_img = set(zip(design.ds, design.case))
    C = pd.read_csv(os.path.join(os.path.dirname(paths.ledger_dir()), 'cohort', 'r2seg_tumour_free.csv'), dtype={'case': str})[['ds', 'case', 'status']]
    t = pd.read_csv(os.path.join(paths.ledger_dir(), 'v86_r2seg_bp2', 'diag', 'anchor_truth_lite.csv'), usecols=['ds', 'case'], low_memory=False).drop_duplicates()
    t = t[t.ds != 'Uterus_Tumor_00']; t['case'] = t.case.astype(str)
    t = t.merge(C, on=['ds', 'case'], how='left'); t['status'] = t.status.fillna('tumour'); t = t[t.status == 'tumour'].copy()
    S = paths.root('R2Seg_Seg'); t = t[[os.path.exists(os.path.join(S, 'VoxTell', f'{d}/{c}_plan_manifest.json')) for d, c in zip(t.ds, t.case)]]
    t['site'] = t.ds.map(X2.EX.SITE_ENTITY); t['pat'] = [SC.patient(d, c) for d, c in zip(t.ds, t.case)]
    have = design.assign(site=design.ds.map(X2.EX.SITE_ENTITY)).groupby('site').size()
    out = []
    for site, g in t.groupby('site'):
        if site == 'cervix':                                            # every image not yet used; never a v3 patient (v3 has no cervix)
            g = g[[(d, c) not in used_img and (d, p) not in v3_pat for d, c, p in zip(g.ds, g.case, g.pat)]]
            out.append(g); continue
        g = g[[(d, p) not in used_pat for d, p in zip(g.ds, g.pat)]]
        n = max(0, CAP - int(have.get(site, 0)))
        out.append(g.sample(frac=1, random_state=SEED).drop_duplicates('pat').head(n))
    v4 = pd.concat(out).assign(tumour_free=False)
    assert not (set(zip(v4.ds, v4.pat)) & v3_pat), 'v3 patient in v4'
    assert not (set(zip(v4.ds, v4.case)) & used_img), 'design image in v4'
    return v4


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true'); a = ap.parse_args()
    if os.path.exists(JF) and not a.dry: sys.exit(f'{JF} exists; not overwritten')
    v4 = make_jobs()
    print(f'v4: {len(v4)} scans, {v4[["ds", "pat"]].drop_duplicates().shape[0]} patients; per site:', v4.groupby('site').size().to_dict(),
          '; per collection:', v4.groupby('ds').size().to_dict())
    if not a.dry: v4[['ds', 'case', 'tumour_free']].to_csv(JF, index=False); print('saved', JF)


if __name__ == '__main__':
    main()
