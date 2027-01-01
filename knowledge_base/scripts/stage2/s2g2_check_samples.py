"""The g_samples2 build must reproduce the 6 Dec samples exactly in every column they share (same seed, same draws): compares all
files present in both; stops the run only if a shared column differs. Usage: python s2g2_check_samples.py"""
import os, sys, glob, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from pancia_kb.stage2 import paths                                          # noqa: E402
A, B = os.path.join(paths.out_dir('g_samples'), 'samples'), os.path.join(paths.out_dir('g_samples2'), 'samples')
fa, fb = {os.path.basename(f) for f in glob.glob(A + '/*.npz')}, {os.path.basename(f) for f in glob.glob(B + '/*.npz')}
bad = 0; worst = 0.0; n = 0; thin_in = []; thin_out = 0.0
for f in sorted(fa & fb):
    a, b = np.load(os.path.join(A, f)), np.load(os.path.join(B, f)); n += 1
    for k in a.files:
        if k == 'meta':
            ma, mb = json.loads(str(a[k])), json.loads(str(b[k])); ok = all(ma[x] == mb[x] for x in ma)
        else:
            ok = a[k].shape == b[k].shape and np.array_equal(a[k], b[k])
            if a[k].shape == b[k].shape and a[k].dtype.kind == 'f': worst = max(worst, float(np.abs(a[k] - b[k]).max()))
        if not ok: bad += 1; print('DIFFERS', f, k)
    ins = b['sdL'] <= 0; thin_out = max(thin_out, float(b['thinL'][~ins].max()) if (~ins).any() else 0.0)
    if ins.any(): thin_in.append(float(b['thinL'][ins].mean()))
print(f'files: 6 Dec {len(fa)}, new {len(fb)}, in both {n}, only old {len(fa - fb)}, only new {len(fb - fa)}; columns that differ {bad}; largest |difference| {worst:.2e}')
print(f'thin: mean inside the outline (median over files) {np.median(thin_in) if thin_in else float("nan"):.3f}; largest value outside the outline {thin_out:.3f}')
if len(fa - fb) or len(fb - fa): print('NOTE: the two builds do not hold the same files (see the notes*.csv of the new build); the comparison covers the files in both')
sys.exit(1 if (bad or n == 0) else 0)
