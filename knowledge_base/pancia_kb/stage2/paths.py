"""Data roots. Order: environment variable PANCIA_<NAME> (e.g. PANCIA_R2SEG), then ~/mnt/<name> (Cowork VM), then the Mac
defaults below. Names: PanCIA, clinical, outputs, TCGA_Seg, TCGA_NIFTI, R2Seg, R2Seg_Seg, Totalsegmentator.
outputs (16 Nov 2026): pipeline outputs live in a local, non-OneDrive folder (~/Datasets/PanCIA_outputs); OneDrive file locks,
timeouts and online-only eviction broke stage-1 runs and evaluations. clinical/PanCIA_outputs is the old location (kept as archive)."""
import os

_MAC = {
    'PanCIA': '/Users/sg2162/Library/CloudStorage/OneDrive-UniversityofCambridge/backup/project/PanCIA',
    'clinical': '/Users/sg2162/Library/CloudStorage/OneDrive-UniversityofCambridge/backup/project/Experiments/clinical',
    'outputs': '/Users/sg2162/Datasets/PanCIA_outputs',
    'TCGA_Seg': '/Users/sg2162/Datasets/CancerDatasets/PanCIA/TCGA-TCIA/TCGA_Seg',
    'TCGA_NIFTI': '/Users/sg2162/Datasets/CancerDatasets/PanCIA/TCGA-TCIA/TCGA_NIFTI',
    'R2Seg': '/Users/sg2162/Datasets/CancerDatasets/R2Seg',
    'R2Seg_Seg': '/Users/sg2162/Datasets/CancerDatasets/R2Seg_Seg',
    'Totalsegmentator': '/Users/sg2162/Datasets/Totalsegmentator',
}


def root(name):
    env = os.environ.get('PANCIA_' + name.upper())
    if env:
        return env
    vm = os.path.join(os.path.expanduser('~'), 'mnt', 'PanCIA_outputs' if name == 'outputs' else name)
    if os.path.isdir(vm):
        return vm
    return _MAC[name]


def kb_dir():
    return os.path.join(root('PanCIA'), 'knowledge_base')


def fit_path(tag='stage2_fit.json'):
    """fitted stage-2 values live with the code (knowledge_base/knowledge_base/stage2/), not in an output folder"""
    return os.path.join(kb_dir(), 'knowledge_base', 'stage2', tag)


def frozen_dir():
    """folder of the frozen stage-2 version named by the environment variable PANCIA_S2_FROZEN (e.g. v20); None when it is not set"""
    v = os.environ.get('PANCIA_S2_FROZEN')
    return os.path.join(root('outputs'), 'stage2', 'frozen', v) if v else None


def param_path(tag):
    """a fitted stage-2 file for reading: the frozen copy when a frozen version is active, otherwise the working copy (fit_path).
    Fitting code writes to fit_path only, so a frozen folder is never written through this module."""
    fz = frozen_dir()
    return os.path.join(fz, tag) if fz else fit_path(tag)


def fold_fit(site):
    """geometric posterior fitted without one site (evaluation on the training scans)"""
    fz = frozen_dir()
    return os.path.join(fz, 'folds', f'fit_{site}.json') if fz else os.path.join(out_dir('validation_g2', 'folds'), f'fit_{site}.json')


def ledger_dir():
    return os.path.join(root('outputs'), 'ledger')


def out_dir(*sub):
    d = os.path.join(root('outputs'), 'stage2', *sub)
    os.makedirs(d, exist_ok=True)
    return d
