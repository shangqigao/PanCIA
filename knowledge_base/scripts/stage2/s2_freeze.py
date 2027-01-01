"""Stage 2, graph v20: freeze (1 Jan 2027). Run once, on the machine that will run the inference (the pickled trees are tied to it).

  python s2_freeze.py [--version v20]
      fits the credibility model a last time, copies the fitted parameter sets and the fits without one site into
      PanCIA_outputs/stage2/frozen/<version>/ and writes manifest.json. Refuses to run when the version exists.
  python s2_freeze.py --version v20 --compare <folder A> <folder B>
      self-test: the outputs of s2_infer.py in two folders under PanCIA_outputs/stage2 (route ID, BP+VT) must agree;
      writes frozen/<version>_selftest.txt.
The frozen version is used when PANCIA_S2_FROZEN=<version> is set (run_s2_infer.sh sets it when the folder exists)."""
import os, sys, json, glob, time, shutil, argparse, subprocess, platform
K0 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, K0); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

LIMITS = ['no gain in expert-label log loss for VoxTell alone (more true groups down-weighted than false groups removed)',
          'windows whose accepted groups under-draw the tumour get worse; tumour outside every accepted outline is not recovered',
          'over-drawn tissue is down-weighted as a whole, not relocated: the model says how much of an outline is tumour, not where',
          'the existence of a tumour is taken from stage 1; the gain is bounded by its separation of true and false groups',
          'a sample with a low g_in shows the tumour as an irregular part of the outline; it is to be read as "somewhere in here"',
          'the residual field is not separable from the smooth perturbation of one expert; samples are outlines an expert could draw',
          'no image evidence is used; credibility comes from the geometry, the contrast and the host-relative shape of the group',
          'developed on R2Seg, which both agents have seen; generalisation to unseen data is to be shown on external cohorts']


def freeze(a):
    import joblib, scipy, sklearn
    from pancia_kb.stage2 import paths, frozen as FZ, cred as CR, infer as INF
    assert not os.environ.get('PANCIA_S2_FROZEN'), 'unset PANCIA_S2_FROZEN before freezing (the working copies are what is frozen)'
    root = os.path.join(paths.root('outputs'), 'stage2', 'frozen'); fz = os.path.join(root, a.version); tmp = fz + '.tmp'; os.makedirs(root, exist_ok=True)
    if os.path.exists(fz): sys.exit(f'{fz} exists: a frozen version is never overwritten')
    if os.path.exists(tmp):          # left by an interrupted attempt: moved aside, never deleted
        d = os.path.join(paths.root('outputs'), '_to_delete', time.strftime('%Y-%m-%d'), f'frozen_{a.version}_tmp_{time.strftime("%H%M%S")}'); os.makedirs(os.path.dirname(d), exist_ok=True); shutil.move(tmp, d); print('moved an unfinished attempt to', d)
    os.makedirs(os.path.join(tmp, 'folds')); mp = os.path.join(tmp, 'cred_model.joblib'); note = []
    if a.copy_model:          # test only: a model fitted before on this machine
        shutil.copy2(a.copy_model, mp); note.append(f'TEST: credibility model copied from {a.copy_model}, not fitted by the freeze')
    else:
        r = subprocess.run([sys.executable, 's2c_cred_fit.py', '--final', '--out', mp], cwd=os.path.dirname(os.path.abspath(__file__)))
        if r.returncode or not os.path.exists(mp): sys.exit('s2c_cred_fit.py --final failed; nothing frozen (unfinished folder: ' + tmp + ')')
    J = joblib.load(mp); fit = J['fit']; json.dump(fit, open(os.path.join(tmp, 'stage2_cred_fit.json'), 'w'), indent=1)
    wf = paths.fit_path('stage2_cred_fit.json'); dif = None
    if os.path.exists(wf):          # the working copy was fitted by an earlier run of the same code on the same table: the freeze should reproduce it
        w = json.load(open(wf)); dif = max(abs(fit['targets'][t][k] - w['targets'][t][k]) for t in CR.TARGETS for k in ('phi_id', 'phi_ood', 'tau'))
    for f in ('stage2_fit_g2.json', 'stage2_field_fit.json'): shutil.copy2(paths.fit_path(f), os.path.join(tmp, f))
    sites = list(fit['sites']); fo = paths.out_dir('validation_g2', 'folds')          # the training sites
    for s in sites: shutil.copy2(os.path.join(fo, f'fit_{s}.json'), os.path.join(tmp, 'folds', f'fit_{s}.json'))
    g2 = json.load(open(os.path.join(tmp, 'stage2_fit_g2.json'))); fld = json.load(open(os.path.join(tmp, 'stage2_field_fit.json')))
    files = sorted(os.path.relpath(p, tmp) for p in glob.glob(os.path.join(tmp, '**', '*'), recursive=True) if os.path.isfile(p))
    ref = {}          # inputs of the fits and of the inference, recorded only
    s1 = os.path.join(paths.ledger_dir(), 'decision_s1', 'frozen')
    for p in [os.path.join(s1, 'S0-2', 'manifest.json')] + sorted(glob.glob(os.path.join(s1, 'calibration', '*.json'))) + [os.path.join(paths.out_dir('credibility'), 'group_table.csv')]:
        if os.path.exists(p): ref[os.path.relpath(p, paths.root('outputs'))] = FZ.md5(p)
    man = dict(version=a.version, model='stage 2, graph v20 (inference model b)', frozen=time.strftime('%Y-%m-%d %H:%M:%S'), notes=note,
               files_md5={f: FZ.md5(os.path.join(tmp, f)) for f in files}, core_code_md5=FZ.code_md5(FZ.CORE), other_code_md5=FZ.code_md5([f for f in FZ.RECORD if os.path.exists(os.path.join(paths.kb_dir(), f))]),
               libraries=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, joblib=joblib.__version__, platform=platform.platform()),
               parameters=dict(
                   geometric_posterior=dict(file='stage2_fit_g2.json', basis=g2.get('basis'), coefficients=len(g2['eta']), rows=g2.get('rows'), fitted=g2.get('date'), sites=sorted(g2.get('files_per_site', {})), used_on='both routes (one fit of all sites)'),
                   credibility=dict(file='cred_model.joblib', unit=fit['unit'], features=len(fit['features']), groups=fit['n_groups'], scans=fit['n_scans'], offset_scale=fit['offset_scale'],
                                    **{t: {k: round(float(fit['targets'][t][k]), 4) for k in ('phi_id', 'phi_ood', 'tau')} for t in CR.TARGETS}, difference_from_working_copy=dif),
                   residual_field=dict(file='stage2_field_fit.json', sigma_zeta=fld['sigma_zeta'], ell_mm=fld['ell_mm'], kappa=fld['kappa'])),
               conventions=dict(latent='a_v = kappa Phi^-1(pi~_v) + sigma_zeta zeta_v; no voxel-wise noise in a', shift='uniform logit shift inside the outline to g_in; outside unchanged',
                                g_in='(1 - s) delta_0 + s Beta(mu phi, (1 - mu) phi); s = calibrated stage-1 probability of the group', g_out='acts on the volume only',
                                routes='ID: organ-level offset 0; OOD: offset integrated (Gauss-Hermite)', combination='noisy-or over the accepted groups of a window',
                                region_pi_min=INF.PI_MIN, volume_draws=INF.NS_VOL, min_voxels_for_field=INF.MIN_FIELD, beta_nodes=[float(v) for v in CR.Q_NODES], kappa=CR.KT, samples_per_window=8,
                                outputs=['tumour_if_present', 'tumour_mask (0.5)', 'tumour_probability', 'samples', 'report']),
               stage1=dict(version='S0-2', note='decisions, calibrated probabilities and hosts are inputs; nothing of stage 1 is changed'), reference_md5=ref, evaluation_only=['folds/fit_<site>.json', 'leave-one-site-out and fold models inside cred_model.joblib'],
               not_part_of_this_version=['knowledge_base/stage2/stage2_fit.json', 'stage2_fit_agent*.json', 'stage2_fit_g.json', 'stage2_fit_g_nov3.json', 'nu_prior.json', 'pancia_kb/stage2/run.py (old entry)'], known_limits=LIMITS)
    json.dump(man, open(os.path.join(tmp, 'manifest.json'), 'w'), indent=1); os.rename(tmp, fz)
    os.environ['PANCIA_S2_FROZEN'] = a.version; FZ.verify()
    print(f"frozen {a.version} at {man['frozen']} in {fz}: {len(files)} files; credibility model {'copied (TEST)' if a.copy_model else 'fitted'}; largest difference of phi / tau from the working copy: {dif}")
    print('libraries', man['libraries'])


def compare(a):
    import nibabel as nib
    from pancia_kb.stage2 import paths
    A, B = [os.path.join(paths.root('outputs'), 'stage2', d, 'ID', 'BP+VT') for d in a.compare]; rows = []; worst = {}
    for rb in sorted(glob.glob(os.path.join(B, '*', '*__report.json'))):
        rel = os.path.relpath(rb, B); ra = os.path.join(A, rel)
        if not os.path.exists(ra): continue
        d = {}
        for k in ('tumour_if_present', 'tumour_probability', 'tumour_mask', 'samples'):
            fa, fb = ra.replace('__report.json', f'__{k}.nii.gz'), rb.replace('__report.json', f'__{k}.nii.gz')
            if os.path.exists(fa) != os.path.exists(fb): d[k] = float('inf'); continue
            if not os.path.exists(fa): continue
            x, y = np.asarray(nib.load(fa).dataobj), np.asarray(nib.load(fb).dataobj)
            d[k] = float(np.abs(x.astype(float) - y.astype(float)).max()) if k in ('tumour_if_present', 'tumour_probability') else float((x != y).mean())
            worst[k] = max(worst.get(k, 0.0), d[k])
        ja, jb = json.load(open(ra)), json.load(open(rb)); ga = [g for w in ja.get('windows', []) for g in w.get('groups', [])]; gb = [g for w in jb.get('windows', []) for g in w.get('groups', [])]
        d['groups'] = len(ga) == len(gb); d['g_in'] = max([abs(x['g_in']['mean'] - y['g_in']['mean']) for x, y in zip(ga, gb)] or [0.0]); worst['g_in'] = max(worst.get('g_in', 0.0), d['g_in']); rows.append((rel, d))
    ok = bool(rows) and all(r[1]['groups'] for r in rows) and worst.get('tumour_if_present', 1) < 1e-5 and worst.get('tumour_probability', 1) < 1e-5 and worst.get('tumour_mask', 1) == 0 and worst.get('g_in', 1) < 1e-4
    txt = [f"self-test of frozen version {a.version} ({time.strftime('%Y-%m-%d %H:%M:%S')}): {a.compare[1]} (frozen) against {a.compare[0]} (working copies), route ID, BP+VT",
           f'scans compared {len(rows)}; largest difference: probability maps {worst.get("tumour_if_present")}, {worst.get("tumour_probability")}; share of mask voxels that differ {worst.get("tumour_mask")}; share of sample voxels that differ {worst.get("samples")}; predicted mean of g_in {worst.get("g_in")}',
           'maps, masks and group reports ' + ('REPRODUCED' if ok else 'NOT REPRODUCED') + '; samples ' + ('identical' if worst.get('samples', 1) == 0 else 'differ (they depend on the random draws)')]
    print('\n'.join(txt)); open(os.path.join(paths.root('outputs'), 'stage2', 'frozen', f'{a.version}_selftest.txt'), 'w').write('\n'.join(txt) + '\n'); sys.exit(0 if ok else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--version', default='v20'); ap.add_argument('--copy-model', dest='copy_model', default=None, help='TEST only'); ap.add_argument('--compare', nargs=2, default=None); a = ap.parse_args()
    compare(a) if a.compare else freeze(a)
