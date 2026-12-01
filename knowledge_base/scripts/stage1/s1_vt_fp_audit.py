"""Visual audit of VT false groups accepted in screening mode (1 Dec 2026, user request). DESIGN SET ONLY; nothing is fitted.
Selection: S0 (noproto_nohost_noloc), nested leave-one-site-out decisions (clf_decide_lesion_noproto_nohost_noloc__design_wa),
mode VT, dec_scr == 'accepted', truth F (tumour scans) or F_tf (tumour-free scans): 54 groups in 48 scans.
Graph building is not re-implemented: step 4g (s1_graph_v3.one) runs unchanged through the dump hook of
s1_paper_example_extract.py; candidate ids are checked against graph_v3/design_wa.csv.
Per group: the unexplained member with the highest held-out p is shown on the acquisition slice where it is largest
(context, zoom with outlines, zoom without outlines). Orange: that member; yellow dashed: other members; blue: expert tumour.
Output: ledger/decision_s1/vt_fp_audit/{audit.pdf, png/NN.png, index.csv}. index.csv has empty columns 'class' and 'note' for the
reader: unannotated lesion / benign lesion (cyst etc.) / normal structure / tumour-adjacent fragment / unclear.
Usage: python s1_vt_fp_audit.py [--only N]"""
import os, sys, argparse, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_paper_example_extract as E   # noqa: E402  (builds the dump-hooked step-4g function E.ONE)
G = E.G
from pancia_kb import KnowledgeBase    # noqa: E402
LD = os.path.join(G.paths.ledger_dir(), 'decision_s1')
DEC = os.path.join(LD, 'clf_decide_lesion_noproto_nohost_noloc__design_wa')
OD = os.path.join(LD, 'vt_fp_audit')
MODE = 'VT'


def select():
    g = pd.read_csv(os.path.join(DEC, 'groups.csv'), low_memory=False); g['case'] = g.case.astype(str); g['group'] = g.group.astype(str)
    s = g[(g['mode'] == MODE) & (g.dec_scr == 'accepted') & g.truth.isin(['F', 'F_tf'])].copy()
    s['tf'] = s.tumour_free.astype(str) == 'True'
    c = pd.read_csv(os.path.join(DEC, 'cands.csv'), low_memory=False); c['case'] = c.case.astype(str); c['group'] = c.group.astype(str)
    c = c[c['mode'] == MODE]
    return s.sort_values(['tf', 'site', 'ds', 'case', 'group']).reset_index(drop=True), c


def window(x, mod):
    if str(mod).upper().startswith('CT'): return -160, 240
    v = x[np.isfinite(x)]; return np.percentile(v, 0.5), np.percentile(v, 99.8)


def show(ax, im, sp_h, sp_v, lo, hi):
    ax.imshow(im.T, cmap='gray', vmin=lo, vmax=hi, origin='lower', aspect=sp_v / sp_h, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])


OPP = dict(L='R', R='L', A='P', P='A', S='I', I='S')


def letters(ax, codes, h, v):
    ax.text(0.01, 0.5, OPP[codes[h]], color='yellow', fontsize=7, transform=ax.transAxes, va='center')
    ax.text(0.97, 0.5, codes[h], color='yellow', fontsize=7, transform=ax.transAxes, va='center')
    ax.text(0.5, 0.97, codes[v], color='yellow', fontsize=7, transform=ax.transAxes, ha='center', va='top')


def outline(ax, m, **kw):
    if m.any(): ax.contour(m.T.astype(float), levels=[0.5], origin='lower', **kw)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', type=int, default=0); a = ap.parse_args()
    os.makedirs(os.path.join(OD, 'png'), exist_ok=True)
    sel, C = select(); print(f'{len(sel)} groups in {sel[["ds", "case"]].drop_duplicates().shape[0]} scans', flush=True)
    ref = pd.read_csv(os.path.join(G.OUTD, 'design_wa.csv'), low_memory=False); ref['case'] = ref.case.astype(str)
    ref = ref[ref['mode'] == MODE]
    kb = KnowledgeBase.load(f'{G.KBD}/knowledge_base')
    rows, n = [], 0
    pdf = PdfPages(os.path.join(OD, 'audit.pdf' if not a.only else 'audit_smoke.pdf'))
    for (ds, case), sub in sel.groupby(['ds', 'case'], sort=False):
        if a.only and n >= a.only: break
        tf = bool(sub.tf.iloc[0])
        E.NS['_DUMP'].clear(); out = E.ONE(kb, ds, case, tf); D = E.NS['_DUMP']
        R = ref[(ref.ds == ds) & (ref.case == case)].set_index('cid')
        got = {int(cid): (pad, cb) for cid, pad, cb in D['cands'][MODE]}
        assert set(got) == set(R.index.astype(int)), f'{ds}/{case}: candidate ids differ from design_wa.csv'
        shp, sp, sax = D['shp'], np.array(D['sp'], float), int(np.atleast_1d(D['sax'])[0])
        img = nib.load(D['ip']); codes = nib.aff2axcodes(img.affine); X = np.asanyarray(img.dataobj); X = X[..., 0] if X.ndim == 4 else X
        X = np.asarray(X[D['crop']], np.float32); assert X.shape == tuple(shp), (X.shape, shp)
        T = np.asarray(D['T'], bool); dist = ndimage.distance_transform_edt(~T, sampling=sp) if T.any() else None
        mod = R['mod'].iloc[0] if 'mod' in R else ''
        for _, gr in sub.iterrows():
            mem = C[(C.ds == ds) & (C.case == case) & (C.group == gr.group)]
            ue = mem[mem.member != 'explained']; top = (ue if len(ue) else mem).sort_values('p', ascending=False).iloc[0]
            cid = int(top.cid); m = np.zeros(shp, bool); pad, cb = got[cid]; m[pad][cb] = True
            allm = np.zeros(shp, bool)
            for k in mem.cid.astype(int):
                p_, c_ = got[k]; allm[p_][c_] = True
            r = R.loc[cid]
            dmin = float(dist[m].min()) if dist is not None else np.nan
            ax_in = [i for i in range(3) if i != sax]; h, v = ax_in
            area = m.sum(axis=tuple(ax_in)); k = int(np.argmax(area))
            sl = lambda A: np.take(A, k, axis=sax)
            im, mm, oo, tt = sl(X), sl(m), sl(allm & ~m), sl(T)
            lo, hi = window(im, mod)
            ii, jj = np.nonzero(mm); ci, cj = int(ii.mean()), int(jj.mean())
            ri, rj = int(np.ceil(40 / sp[h])), int(np.ceil(40 / sp[v]))
            zi = slice(max(0, ci - ri), ci + ri + 1); zj = slice(max(0, cj - rj), cj + rj + 1)
            n += 1
            fig, axs = plt.subplots(1, 4, figsize=(14.5, 4.2))
            show(axs[0], im, sp[h], sp[v], lo, hi); outline(axs[0], mm, colors='orange', linewidths=0.8)
            axs[0].add_patch(plt.Rectangle((zi.start, zj.start), zi.stop - zi.start, zj.stop - zj.start, fill=False, ec='yellow', lw=0.8))
            letters(axs[0], codes, h, v)
            show(axs[1], im[zi, zj], sp[h], sp[v], lo, hi)
            outline(axs[1], mm[zi, zj], colors='orange', linewidths=1.2)
            outline(axs[1], oo[zi, zj], colors='yellow', linewidths=0.8, linestyles='dashed')
            outline(axs[1], tt[zi, zj], colors='deepskyblue', linewidths=1.2)
            show(axs[2], im[zi, zj], sp[h], sp[v], lo, hi)
            if T.any():   # expert tumour on its own largest slice (same plane), candidate outline if present there
                kt = int(np.argmax(T.sum(axis=tuple(ax_in)))); imt = np.take(X, kt, axis=sax)
                show(axs[3], imt, sp[h], sp[v], *window(imt, mod)); outline(axs[3], np.take(T, kt, axis=sax), colors='deepskyblue', linewidths=0.8)
                outline(axs[3], np.take(m, kt, axis=sax), colors='orange', linewidths=0.8)
                t3 = f'slice {kt}: expert tumour, largest slice\n({abs(kt - k) * sp[sax]:.0f} mm {codes[sax] if kt > k else OPP[codes[sax]]} of slice {k})'
                letters(axs[3], codes, h, v)
            else:
                axs[3].set_axis_off(); t3 = 'no expert tumour in this scan'
            for ax_, t_ in zip(axs, [f'slice {k}, context', 'zoom 80 mm: orange VT, blue expert', 'zoom, no outlines', t3]): ax_.set_title(t_, fontsize=8)
            fig.suptitle(f"#{n:02d}  {gr.site} | {'TUMOUR-FREE scan' if tf else 'tumour scan'} | {mod} | p = {top.p:.2f} (t_scr {gr.t_scr:.2f}) | "
                         f"{r.ml:.2f} ml, LD {r.ld_mm:.0f} mm, thick {r.thick_mm:.0f} mm | host {r.host} ({r.dom}) | "
                         f"group {int(gr.n)} member(s) | nearest expert voxel (3D) {('%.0f mm' % dmin) if np.isfinite(dmin) else 'none'}", fontsize=8)
            fig.tight_layout(); fig.savefig(os.path.join(OD, 'png', f'{n:02d}.png'), dpi=110); pdf.savefig(fig); plt.close(fig)
            rows.append(dict(n=n, ds=ds, case=case, site=gr.site, tumour_free=tf, mod=mod, group=gr.group, cid=cid, p=round(float(top.p), 3),
                             t_scr=round(float(gr.t_scr), 3), ml=r.ml, ld_mm=r.ld_mm, thick_mm=r.thick_mm, host=r.host, dom=r.dom,
                             group_n=int(gr.n), dist_expert_mm=round(dmin, 1) if np.isfinite(dmin) else None, slice_axis=sax, slice=k,
                             **{'class': '', 'note': ''}))
            print(f'#{n:02d} {ds}/{case} group {gr.group}: p {top.p:.2f}, {r.ml:.2f} ml, host {r.host}, dist {dmin:.0f}', flush=True)
    pdf.close()
    pd.DataFrame(rows).to_csv(os.path.join(OD, 'index.csv' if not a.only else 'index_smoke.csv'), index=False)
    print('saved', OD, flush=True)


if __name__ == '__main__':
    main()
