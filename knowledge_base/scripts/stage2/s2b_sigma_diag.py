"""Diagnostic for the diverged sigma_e fit (15 Dec): per training window of a route's manifest, how much expert tumour lies where the
prior pi is near 0 (stage-1 misses / non-accepted lesions) and how much pi >= 1/2 lies on expert non-tumour (accepted false groups or
outline excess), and each window's contribution to the sigma_e score at the last checkpoint (eta^T Q eta - m, weighted as in the fit).
Only counts and fractions are printed (no images, no patient-level records).
Usage: python s2b_sigma_diag.py --route ID [--from 0 --to 18]"""
import os, sys, json, pickle, argparse
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..'))); sys.path.insert(0, HERE)
from pancia_kb.stage2 import fieldA as FA, paths                                       # noqa: E402
import s2b_fit_sigma as FS                                                              # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', required=True); ap.add_argument('--from', dest='i0', type=int, default=0)
    ap.add_argument('--to', dest='i1', type=int, default=99); ap.add_argument('--tag', default='')
    a = ap.parse_args(); base = os.path.join(paths.out_dir('bfield'), f'sigma_fit_{a.route}{a.tag}')
    man = json.load(open(base + '.manifest.json')); st = pickle.load(open(base + '.ckpt.pkl', 'rb'))
    fit = st['fit']; N = fit['N']; se = float(np.exp(fit['u']))
    picks = man['picks'][a.i0:a.i1]
    args = argparse.Namespace(route=a.route, setting=man['setting'], cap_mm=man['cap_mm'], max_vox=800000, only=None, n_site=99)
    wins, _ = FS.build_windows(args, picks, lambda s: None)
    allw = man['windows']; out = []
    for w in wins:
        m = w['meta']; i = next(k for k, x in enumerate(allw) if x['scan'] == m['scan'] and x['cluster'] == m['cluster'])
        ch = st['windows'][i]['chain']; wt = st['windows'][i]['wt']
        pi = np.asarray(w['pi']); t = np.asarray(w['t'], bool)
        CE = FA.CoarseEps(w['coords'], w['sp'], n_cal=300)
        stat = CE.quad(ch['eta']) - CE.m; contrib = wt * N / m['n'] * stat
        S = ch['Cl'] < (w['K'])
        e = se * (CE.P @ ch['eta'])
        out.append(dict(i=i, site=m['site'], n=m['n'], expert=int(t.sum()), t_pi_lt_001=round(float(np.mean(pi[t] < 0.01)), 3) if t.any() else None,
                        t_pi_lt_01=round(float(np.mean(pi[t] < 0.1)), 3) if t.any() else None,
                        pi_ge_05=int((pi >= 0.5).sum()), pi05_not_t=round(float(np.mean(~t[pi >= 0.5])), 3) if (pi >= 0.5).any() else None,
                        S_vs_t_disagree=round(float(np.mean(S != t)), 4), S_on_t=round(float(np.mean(S[t])), 3) if t.any() else None,
                        abs_e_med_on_t=round(float(np.median(np.abs(e[t]))), 2) if t.any() else None, ctrl=CE.m,
                        score_stat=round(float(stat), 1), score_contrib=round(float(contrib), 1)))
        print(json.dumps(out[-1]), flush=True)


if __name__ == '__main__':
    main()
