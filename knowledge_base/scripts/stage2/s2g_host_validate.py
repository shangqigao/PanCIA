"""S5 = H8 of claude/stage2_interface_g_plan_2026-12-05.md (approved 5 Dec): the host module (pancia_kb.stage2.host_g, decisions H1-H7 and
A / B / option 4 of 5 Dec) on REAL 2g anatomy and the accepted groups of S0+ (nested 5-fold out of fold, detection mode; three settings),
on the 838 training scans. Expert labels give the truth only.
Unit: per scan, the expert lesion = the largest tumour component whose 3 mm ring touches an expert-labelled organ (collections with
organ labels; as s2g_tb_build8), else the largest component (Breast, Bladder, Colon, Lung_Tumor_00); per setting, the accepted group
overlapping it most (none -> counted as 'not reached', excluded).
Truth host (entities): expert-labelled organ of the lesion (Kidney, Liver / Pancreas [FLARE], Lung_Tumor_01, Cervix, Prostate [zones]),
or the site's organ (Breast: breast either side; Bladder; Colon: colon or rectum; Lung_Tumor_00: lung). Cervix: uterus, cervix or the g3
node; Prostate: prostate or the node. The cancer type enters the evaluation only.
beta: fit_host8 held out by collection for the five testbed collections (their scans overlap the testbed), else beta on all collections.
Compared with the 4g host (argmax territory overlap of the group's largest member; s1_graph_v3 'host').
top1 = the option-4 prior's argmax (a composite counts for its better-scoring single organ); coverage = any entity of the
credible set (composites contribute both parts). Gate H8 (pre-stated 5 Dec): per site (settings pooled), coverage of the credible set >= 4g top-1 minus one lesion (1/lesions).
Outputs: ledger/v8/host_h8/{rows*.csv, report.txt}. Resumable per scan (done*.txt); SHARD=i/n. Usage: python s2g_host_validate.py [--report]"""
import os, sys, time
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage
KBD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, KBD)
from pancia_kb import KnowledgeBase                                    # noqa: E402
from pancia_kb.stage2 import paths as PTH, interface_g as IG, host_g as HG, expert as EX, run as RN   # noqa: E402
from pancia_kb import grounding_g1 as G1                               # noqa: E402
L_ = PTH.ledger_dir(); O = os.path.join(L_, 'v8', 'host_h8'); os.makedirs(O, exist_ok=True)
RUN = os.path.join(L_, 'decision_s1', 'clf_decide_lesion_noproto_nohost_noloc_cvscan__design4_wa')
TESTBED = ('Kidney_Tumor_00', 'Liver_Tumor_00', 'Pancreas_Tumor_00', 'Lung_Tumor_01', 'Cervix_Tumor_00')
NODE = IG.NODE
ORG_ENT = {'adrenal_gland': {'adrenal_gland', 'adrenal'}}
SITE_TRUTH = {'Breast_Tumor_00': {'breast'}, 'Bladder_Tumor_00': {'urinary_bladder'}, 'Colon_Tumor_00': {'colon', 'rectum'},
              'Lung_Tumor_00': {'lung'}}
EXTRA = {'Cervix_Tumor_00': {'uterus', 'cervix', NODE}, 'Prostate_Tumor_00': {'prostate', NODE}}
COLS = ['ds', 'case', 'setting', 'truth', 'note', 'group', 'n_members', 'overlap_vox', 'host4g', 'top1_4g', 'map', 'pmap', 'top1', 'cov',
        'size', 'n_alt', 'comp_in_S', 'node_in_S', 'S', 'sec']   # fixed: rows with a note only must not shift the appended CSV
SH = os.environ.get('SHARD'); SI, SN = (int(x) for x in SH.split('/')) if SH else (0, 1); SUF = f'_s{SI}' if SH else ''


def truth_lesion(ds, case, sp):
    """(G full-grid bool, truth entity set) or (None, None). Work in the tumour bounding box (+3 mm) to keep memory low on big grids."""
    lab = EX._read_labels(os.path.join(PTH.root('R2Seg'), ds, 'labels', case + '_seg.nii.gz')); shape = lab.shape
    ap = EX.APPEARANCE[ds]; T = np.isin(lab, ap['tumour'])
    if not T.any(): return None, None
    pad = [int(np.ceil(3.0 / s)) + 1 for s in sp]
    bb = tuple(slice(max(o.start - p, 0), min(o.stop + p, n)) for o, p, n in zip(ndimage.find_objects(T.view(np.uint8))[0], pad, shape))
    labc = lab[bb].copy(); T = T[bb]; del lab
    lb, n = ndimage.label(T); sz = np.bincount(lb.ravel()); sz[0] = 0
    orgs = {k: np.isin(labc, v) for k, v in ap['organs'].items()}
    obs = ndimage.find_objects(lb)
    for j in np.argsort(-sz):
        if j == 0 or sz[j] * np.prod(sp) / 1000 < 0.5: break
        g = lb == j; hit = None
        if not orgs: hit = set(SITE_TRUTH[ds])
        else:
            w = tuple(slice(max(o.start - p, 0), min(o.stop + p, q)) for o, p, q in zip(obs[j - 1], pad, lb.shape))   # 3 mm ring
            ring = G1.dil(g[w], sp, 3.0) & ~g[w]
            cnt = {k: int((ring & m[w]).sum()) for k, m in orgs.items()}
            k = max(cnt, key=cnt.get)
            if cnt[k] > 0: hit = set(ORG_ENT.get(k, {k})) | EXTRA.get(ds, set())
        if hit is not None:
            G = np.zeros(shape, bool); G[bb] = g
            return G, hit
    return None, None


def _ent(k, organs):
    if k == NODE: return NODE
    if k in organs and organs[k]['ents']: return organs[k]['ents'][0]
    return k[:-5] if k.endswith('_left') else (k[:-6] if k.endswith('_right') else k)


def ents_of(key, h, organs):
    """entities of a credible-set key; a composite 'a+b' contributes both parts"""
    return {_ent(p, organs) for p in (h['comp'][key] if key in h['comp'] else (key,))}


def one(kb, ds, case, cands, groups, g4, beta_all, betas):
    S = PTH.root('R2Seg_Seg'); bimg = nib.load(os.path.join(S, 'BiomedParse', ds, case + '_tumor.nii.gz')); shape = bimg.shape[:3]
    sp = np.array(bimg.header.get_zooms()[:3], float)
    G, truth = truth_lesion(ds, case, sp)
    if G is None: return [dict(ds=ds, case=case, note='no truth lesion')]
    if G.shape != shape: return [dict(ds=ds, case=case, note='grid mismatch')]
    B = np.asanyarray(bimg.dataobj) > 0; V = np.asanyarray(nib.load(os.path.join(S, 'VoxTell', ds, case + '_tumor.nii.gz')).dataobj) > 0
    organs, meta = IG.whole_organs(kb, ds, case, shape)
    beta = betas[ds] if ds in betas else beta_all
    rows, cache = [], {}
    for setting, M in (('BP', B), ('VT', V), ('BP+VT', B | V)):
        base = dict(ds=ds, case=case, setting=setting, truth='|'.join(sorted(truth)))
        acc = groups[(groups['mode'] == setting)]
        cs = cands[(cands['mode'] == setting)].merge(acc[['group']], on='group')
        if cs.empty: rows.append(dict(base, note='no accepted group')); continue
        lb, n = ndimage.label(M, structure=IG.STRUCT26); obs = ndimage.find_objects(lb)
        best, bov = None, 0
        for gid, gr in cs.groupby('group'):
            ov = 0
            for cid in gr.cid.astype(int):
                ob = obs[cid - 1]; ov += int(((lb[ob] == cid) & G[ob]).sum())
            if ov > bov: best, bov = gid, ov
        if best is None: rows.append(dict(base, note='not reached')); continue
        gr = cs[cs.group == best]; mem = []
        for cid in gr.cid.astype(int):
            ob = obs[cid - 1]; mem.append(RN.Patch(ob, lb[ob] == cid))
        xi = IG._union_patch(mem, shape)
        hk = (tuple((q.start, q.stop) for q in xi.sl), hash(xi.crop.tobytes()))   # same outline in another setting -> same host set
        t0 = time.time(); h = cache[hk] if hk in cache else HG.host_set(xi, organs, sp, shape, beta); cache[hk] = h
        r4 = g4[(g4['mode'] == setting) & g4.cid.isin(gr.cid.astype(int))].sort_values('ml', ascending=False)
        h4 = str(r4.host.iloc[0]) if len(r4) and isinstance(r4.host.iloc[0], str) else ''
        e4 = _ent(h4, organs) if h4 else ''
        prior = {}                                                     # option 4: a composite counts for its better-scoring single organ
        for k, w in h['PS'].items():
            kk = max(h['comp'][k], key=lambda x: HG.score(h['phi'][x], beta)) if k in h['comp'] else k
            prior[kk] = prior.get(kk, 0.0) + w
        pmap = max(prior, key=prior.get) if prior else ''
        map_e = {_ent(pmap, organs)} if pmap else set()
        set_e = set().union(*[ents_of(k, h, organs) for k in h['S']]) if h['S'] else set()
        rows.append(dict(base, group=best, n_members=len(mem), overlap_vox=bov, host4g=h4, top1_4g=float(e4 in truth),
                         map=h['map'] or '', pmap=pmap, top1=float(bool(map_e & truth)), cov=float(bool(set_e & truth)), size=len(set_e),
                         n_alt=len(h['P']), comp_in_S=int(sum(k in h['comp'] for k in h['S'])), node_in_S=int(NODE in set_e),
                         S='|'.join(f'{k}:{h["PS"][k]:.3f}' for k in h['S']), sec=round(time.time() - t0, 2)))
        del lb, obs
    return rows


def report():
    import glob
    R = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(O, 'rows*.csv'))], ignore_index=True)
    R['site'] = R.ds.map(EX.SITE_ENTITY); out = [f'H8 host validation {time.strftime("%Y-%m-%d %H:%M")}; scans {R.case.nunique()}']
    out.append('notes: ' + str(R.note.value_counts(dropna=True).to_dict()) if 'note' in R else '')
    X = R[R.get('top1').notna()] if 'top1' in R else R.iloc[:0]
    cols = ['top1_4g', 'top1', 'cov', 'size', 'n_alt', 'comp_in_S', 'node_in_S']
    out.append('\nby site x setting:\n' + X.groupby(['site', 'setting'])[cols].mean().round(3).to_string())
    P = X.groupby('site').agg(n=('cov', 'size'), lesions=('case', 'nunique'), top1_4g=('top1_4g', 'mean'), top1=('top1', 'mean'),
                              cov=('cov', 'mean'), size=('size', 'mean'))
    P['gate'] = (P['cov'] >= P['top1_4g'] - 1.0 / P['lesions'] - 1e-12)     # one lesion's worth of the pooled rate
    out.append('\nGATE H8 (per site, settings pooled; coverage >= 4g top-1 minus one lesion = 1/lesions):\n' + P.round(3).to_string())
    out.append(f'\nGATE H8: {"MET" if P.gate.all() else "NOT MET (" + ", ".join(P.index[~P.gate]) + ")"}')
    W = X[X.top1_4g == 0]; M = X[(X.top1_4g == 1) & (X['cov'] == 0)]
    out.append(f'\n4g host wrong: {len(W)} units; new top-1 right {int(W.top1.sum())}; covered by the credible set {int(W["cov"].sum())}')
    out.append(f'4g host right but the credible set misses: {len(M)} units ' + str(M.site.value_counts().to_dict()))
    if len(M): out.append(M[['ds', 'case', 'setting', 'truth', 'host4g', 'S']].to_string())
    out.append('size distribution (all units): ' + str(X['size'].value_counts().sort_index().to_dict()))
    out.append('units with the node in S: ' + str(int(X.node_in_S.sum())) + ' (' + str(X[X.node_in_S == 1].site.value_counts().to_dict()) + ')')
    open(os.path.join(O, 'report.txt'), 'w').write('\n'.join(out)); print('\n'.join(out))


def main():
    if '--report' in sys.argv: return report()
    kb = KnowledgeBase.load(os.path.join(KBD, 'knowledge_base'))
    c = pd.read_csv(os.path.join(RUN, 'cands.csv'), low_memory=False); g = pd.read_csv(os.path.join(RUN, 'groups.csv'), low_memory=False)
    for x in (c, g): x['case'] = x.case.astype(str); x['group'] = x.group.astype(str)
    g = g[(g.tumour_free.astype(str) != 'True') & (g.dec_det == 'accepted')]
    g4 = pd.read_csv(os.path.join(L_, 'graph_v3', 'design4_wa.csv'), usecols=['ds', 'case', 'mode', 'cid', 'ml', 'host'], low_memory=False)
    g4['case'] = g4.case.astype(str)
    les = pd.read_csv(os.path.join(L_, 'decision_s1', 'lesions_d4', 'lesions.csv'), usecols=['ds', 'case'], low_memory=False)
    les['case'] = les.case.astype(str); scans = sorted(set(zip(les.ds, les.case)))
    scans = [s for i, s in enumerate(scans) if i % SN == SI]
    beta_all = HG.load_beta(); betas = {d: HG.load_beta(held_out=d) for d in TESTBED}
    done = set()
    for f in [os.path.join(O, x) for x in os.listdir(O) if x.startswith('done')]: done |= set(open(f).read().split())
    t0 = time.time()
    for ds, case in scans:
        key = f'{ds}/{case}'
        if key in done: continue
        try:
            rows = one(kb, ds, case, c[(c.ds == ds) & (c.case == case)], g[(g.ds == ds) & (g.case == case)],
                       g4[(g4.ds == ds) & (g4.case == case)], beta_all, betas)
        except Exception:
            import traceback; rows = [dict(ds=ds, case=case, note='error ' + traceback.format_exc()[-250:].replace('\n', ' | '))]
        f = os.path.join(O, f'rows{SUF}.csv'); pd.DataFrame(rows).reindex(columns=COLS).to_csv(f, mode='a', header=not os.path.exists(f), index=False)
        open(os.path.join(O, f'done{SUF}.txt'), 'a').write(key + '\n')
        print(key, len(rows), round(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
