"""Expert lesions and their candidates (29 Nov 2026; user: the clinical unit for misses is the expert-annotated lesion per scan,
not the fragment). DESIGN SET tumour scans only (v1 + v2 jobs); jobs_v3.csv never read. Expert labels are used for evaluation only.
Per scan: lesions = 26-connected components of the expert tumour label (all sizes), with volume, RECIST longest diameter (same
definition as step 4g: in-plane Feret diameter on the acquisition plane) and measurability (>= max(10 mm, 2 x slice spacing)).
Per mode (BP, VT, BP+VT; candidates = 26-connected components of the raw agent mask, numbered exactly as in 4g): every
(candidate, lesion) pair with overlapping voxels.
Output: ledger/decision_s1/lesions/{lesions.csv, pairs.csv} (resumable by scan). Usage: python s1_lesion_map.py [--budget 150]
1 Dec 2026 (v3 gate, claude/stage1_freeze_and_v3_plan_2026-12-01.md): --jobs / --od select another job list and output folder
(v3: --jobs jobs_v3_tumour.csv --od lesions_v3, only after the frozen versions are saved); defaults unchanged."""
import os, sys, csv, time, argparse
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import paths, expert as EX   # noqa: E402
import s1_graph_v3 as G3                             # noqa: E402  (slice_axis, longest_diameter, RECIST_MIN_MM)

R = paths.root('R2Seg'); S = paths.root('R2Seg_Seg'); OD = os.path.join(paths.ledger_dir(), 'decision_s1', 'lesions')
LCOLS = ['ds', 'case', 'lesion', 'ml', 'ld_mm', 'measurable', 'note']; PCOLS = ['ds', 'case', 'mode', 'cid', 'lesion', 'overlap_vox']


def one(ds, case):
    bp = os.path.join(S, 'BiomedParse', ds, case + '_tumor.nii.gz'); vp = os.path.join(S, 'VoxTell', ds, case + '_tumor.nii.gz')
    lp = os.path.join(R, ds, 'labels', case + '_seg.nii.gz')
    if not os.path.exists(lp): return [dict(ds=ds, case=case, note='no label')], []
    bimg = nib.load(bp); sp = tuple(float(x) for x in bimg.header.get_zooms()[:3]); vml = float(np.prod(sp)) / 1000
    sax = G3.slice_axis(bimg.affine, sp); min_ld = max(G3.RECIST_MIN_MM, 2 * sp[sax])
    T = np.isin(EX._read_labels(lp), EX.APPEARANCE[ds]['tumour'])
    lbT, nT = ndimage.label(T, structure=EX.STRUCT26); del T
    if nT == 0: return [dict(ds=ds, case=case, note='no lesion')], []
    les = []
    for i, ob in enumerate(ndimage.find_objects(lbT), start=1):
        m = lbT[ob] == i; ld = G3.longest_diameter(m, sp, sax)
        les.append(dict(ds=ds, case=case, lesion=i, ml=round(float(m.sum()) * vml, 4), ld_mm=round(ld, 1), measurable=bool(ld >= min_ld)))
    B = np.asanyarray(bimg.dataobj) > 0; V = np.asanyarray(nib.load(vp).dataobj) > 0
    pairs = []
    for mode, M in (('BP', B), ('VT', V), ('BP+VT', B | V)):
        lb, n = ndimage.label(M, structure=EX.STRUCT26)
        sel = (lb > 0) & (lbT > 0)
        if sel.any():
            key = lb[sel].astype(np.int64) * (nT + 1) + lbT[sel]
            u, c = np.unique(key, return_counts=True)
            for k, cnt in zip(u, c):
                pairs.append(dict(ds=ds, case=case, mode=mode, cid=int(k // (nT + 1)), lesion=int(k % (nT + 1)), overlap_vox=int(cnt)))
        del lb
    return les, pairs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--budget', type=float, default=1e9); ap.add_argument('--only', default='')
    ap.add_argument('--jobs', default='jobs.csv,jobs_v2.csv'); ap.add_argument('--od', default='lesions'); a = ap.parse_args()
    global OD
    OD = os.path.join(paths.ledger_dir(), 'decision_s1', a.od); os.makedirs(OD, exist_ok=True)
    J = pd.concat([pd.read_csv(os.path.join(paths.ledger_dir(), 'evidence_screen', f)) for f in a.jobs.split(',')]).drop_duplicates(['ds', 'case'])
    J = J[J.tumour_free.astype(str) != 'True']; J['case'] = J.case.astype(str)
    if a.only: J = J[(J.ds + '/' + J.case).isin(a.only.split(','))]
    lf, pf = os.path.join(OD, 'lesions.csv'), os.path.join(OD, 'pairs.csv')
    done = set(zip(*[pd.read_csv(lf, usecols=['ds', 'case']).astype(str)[c] for c in ('ds', 'case')])) if os.path.exists(lf) else set()
    t0, n = time.time(), 0
    for ds, case in J[['ds', 'case']].itertuples(index=False):
        if (ds, case) in done: continue
        if time.time() - t0 > a.budget: break
        try:
            les, pairs = one(ds, case)
        except Exception as e:
            les, pairs = [dict(ds=ds, case=case, note='error ' + repr(e)[:150])], []
        for f, cols, rows in ((pf, PCOLS, pairs), (lf, LCOLS, les)):          # lesions last: a scan counts as done only when both are written
            new = not os.path.exists(f)
            with open(f, 'a', newline='') as fh:
                w = csv.DictWriter(fh, cols, extrasaction='ignore'); new and w.writeheader()
                for r in rows: w.writerow({k: r.get(k, '') for k in cols})
        n += 1
    left = sum((d, c) not in done for d, c in zip(J.ds, J.case)) - n
    print(f'processed {n}; remaining {left}; {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
