"""Stage 2: frozen versions (1 Jan 2027). A frozen version is a folder PanCIA_outputs/stage2/frozen/<version>/ written once by
scripts/stage2/s2_freeze.py: the three fitted parameter sets (geometric posterior, credibility model, residual field), the fits
without one site used for the evaluation on the training scans, and manifest.json (md5 of every file and of the core code).
It is used when the environment variable PANCIA_S2_FROZEN names it; paths.param_path / paths.fold_fit and cred.Model then read
from the folder, and verify() refuses to go on when a parameter file or a core code file differs from the manifest."""
import os, json, hashlib
from . import paths

# code that defines the inference model; a change here is a new version
CORE = ['pancia_kb/stage2/infer.py', 'pancia_kb/stage2/cred.py', 'pancia_kb/stage2/prior.py', 'pancia_kb/stage2/thick.py', 'pancia_kb/stage2/fieldV.py',
        'pancia_kb/stage2/bwin.py', 'pancia_kb/stage2/interface_g.py', 'pancia_kb/stage2/interface.py', 'pancia_kb/stage2/features.py']
# recorded only (entry points, fitting and evaluation code)
RECORD = ['pancia_kb/stage2/frozen.py', 'pancia_kb/stage2/paths.py', 'pancia_kb/stage2/fieldVp.py', 'pancia_kb/stage2/expert.py', 'scripts/stage2/s2_infer.py',
          'scripts/stage2/s2_infer_check.py', 'scripts/stage2/s2_freeze.py', 'scripts/stage2/s2c_cred_fit.py', 'scripts/stage2/s2c_eval.py', 'scripts/stage2/s2q_hostgeo.py',
          'scripts/stage2/s2v_field_fit2.py', 'scripts/stage2/s2g_build.py', 'scripts/stage2/s2g_fit.py']
_OK = {}


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def code_md5(files):
    return {f: md5(os.path.join(paths.kb_dir(), f)) for f in files}


def verify():
    """None when no frozen version is active; otherwise its manifest, after checking the files and the core code against it"""
    fz = paths.frozen_dir()
    if fz is None: return None
    if fz in _OK: return _OK[fz]
    mf = os.path.join(fz, 'manifest.json')
    if not os.path.exists(mf): raise RuntimeError(f'PANCIA_S2_FROZEN is set but {mf} does not exist')
    man = json.load(open(mf))
    bad = [f for f, h in man['files_md5'].items() if not os.path.exists(os.path.join(fz, f)) or md5(os.path.join(fz, f)) != h]
    if bad: raise RuntimeError(f"frozen version {man['version']}: files differ from the manifest or are missing: {bad}")
    cur = code_md5(list(man['core_code_md5'])); badc = [f for f, h in man['core_code_md5'].items() if cur[f] != h]
    if badc: raise RuntimeError(f"frozen version {man['version']}: core code differs from the manifest: {badc}. A change of the model is a new version.")
    _OK[fz] = man; return man
