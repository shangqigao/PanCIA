"""F0 of claude/stage2_field_model_plan_2026-12-06.md: nu and the nu cell prior WITHOUT the v3 scans (the stage-2 test set), so that
nothing in stage 2 has seen v3. The tail study (components.csv) and the expert nu samples (nu_samples*.jsonl) were drawn from R2Seg in
October, before the v1-v4 split, and contain v3 scans.
  check   with no scan exclusion, the stored v8.6 values are reproduced (full fit and the 9 folds): nu and nu_prior
  write   the S6 fits (stage2_fit_g.json; validation_g/folds/fit_<site>.json) with nu and nu_prior refitted without v3 (and without
          the fold's site) -> stage2_fit_g_nov3.json; validation_g/folds_nov3/fit_<site>.json (S6 / S7 files untouched)
Usage: python s2f_nu_refit.py"""
import os, sys, json, glob, datetime
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..')))
from pancia_kb.stage2 import paths, fit as FT, expert as EX, nuprior as NP   # noqa: E402

SITES = sorted(set(EX.SITE_ENTITY.values()))


def v3_scans():
    v = pd.read_csv(os.path.join(paths.ledger_dir(), 'decision_s1', 'lesions_v3', 'lesions.csv'), usecols=['ds', 'case'], low_memory=False)
    return set(zip(v.ds, v.case.astype(str)))


_NU = []


def _per_tumour():
    """per expert tumour, the Student-t df of its standardised intensities exactly as fit.fit_nu computes it (once; cached)"""
    if not _NU:
        rows = []
        for f in sorted(glob.glob(os.path.join(paths.out_dir('expert'), 'nu_samples*.jsonl'))):
            rows += [json.loads(l) for l in open(f) if l.strip()]
        for r in rows:
            xs = np.asarray(r.get('tumour_xs') or [], float)
            if len(xs) < 200 or xs.std() <= 0: continue
            z = (xs - np.median(xs)) / xs.std()
            try:
                df, _, _ = stats.t.fit(z)
            except Exception:
                continue
            _NU.append((r['ds'], str(r['case']), float(np.clip(df, 2.0, 50.0))))
    return _NU


def nu_whole(excl_ds, excl_scans):
    """fit.fit_nu with sites weighted equally (weighted median over the kept tumours)"""
    keep = [(d, n) for d, c, n in _per_tumour() if d not in excl_ds and (d, c) not in excl_scans]
    nus = [n for _, n in keep]
    return FT.wquantile(nus, FT.site_weights([EX.SITE_OF[d] for d, _ in keep]), 0.5), len(keep)


def same(a, b, tol=1e-9):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


def main():
    V3 = v3_scans(); print('v3 scans', len(V3))
    ref_dir = paths.out_dir('validation_agents', 'folds_agent_beyond')
    jobs = [(None, paths.fit_path('stage2_fit_agent_beyond.json'), paths.fit_path('stage2_fit_g.json'), paths.fit_path('stage2_fit_g_nov3.json'))]
    od = paths.out_dir('validation_g', 'folds_nov3')
    for s in SITES:
        jobs.append((s, os.path.join(ref_dir, f'fit_{s}.json'), os.path.join(paths.out_dir('validation_g', 'folds'), f'fit_{s}.json'),
                     os.path.join(od, f'fit_{s}.json')))
    rep = [f'F0 nu refit without v3 ({datetime.date.today()}); v3 scans {len(V3)}']
    for s, ref, src, dst in jobs:
        excl = [d for d, v in EX.SITE_ENTITY.items() if v == s] if s else []
        R = json.load(open(ref))
        p0 = json.loads(json.dumps(NP.fit_prior(exclude=excl)))                       # reproduction check (no scan exclusion)
        nu0, n0 = nu_whole(set(excl), set())
        ok_p = same({k: v for k, v in p0.items() if k != 'excluded_scans'}, {k: v for k, v in R['nu_prior'].items() if k != 'excluded_scans'}, 1e-6)
        ok_n = abs(nu0 - float(R['nu'])) < 1e-6
        p1 = json.loads(json.dumps(NP.fit_prior(exclude=excl, exclude_scans=V3)))
        nu1, n1 = nu_whole(set(excl), V3)
        F = json.load(open(src)); F['nu'] = nu1; F['nu_prior'] = p1
        F['nu_source'] = 'WHOLE TUMOUR, without v3 scans (s2f_nu_refit.py, F0)'; F['nu_excluded_v3_scans'] = len(V3)
        F['derived_from'] = os.path.basename(src)
        json.dump(F, open(dst, 'w'), indent=1)
        cells0 = {k: v['nu_at_mean'] for k, v in p0['tumour']['cells'].items()}; cells1 = {k: v['nu_at_mean'] for k, v in p1['tumour']['cells'].items()}
        rep.append(f'{s or "full"}: reproduce v8.6 nu_prior {ok_p}, nu {ok_n} ({nu0:.3f} vs {float(R["nu"]):.3f}); '
                   f'nu {nu0:.2f} -> {nu1:.2f} (tumours {n0} -> {n1}); tumour cells nu_at_mean {cells0} -> {cells1}')
    out = os.path.join(od, 'nu_refit_report.txt'); open(out, 'w').write('\n'.join(rep) + '\n'); print('\n'.join(rep)); print('wrote', out)


if __name__ == '__main__':
    main()
