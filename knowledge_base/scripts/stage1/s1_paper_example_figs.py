"""Stage-1 example figures (30 Nov 2026): Fig. A graph building (input, anatomy layer, candidate layer in 3D, abstract graph) and
Fig. B explanation and decision, for one example scan extracted by s1_paper_example_extract.py. Public R2Seg data only.
Usage: python s1_paper_example_figs.py <stem> <outprefix> [--cands cands.csv] [--slice j] [--view coronal|axial --fh 0|1 --fv 0|1 --azim deg]"""
import sys, json, argparse
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure
from scipy import ndimage
import networkx as nx

plt.rcParams.update({'hatch.color': '#c0392b', 'hatch.linewidth': 0.5, 'font.size': 7, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.linewidth': 0.6})
INK = '#222222'; GREY = '#8a8f98'
CAT = {'organ': '#d9a877', 'hollow_organ': '#8fbf9a', 'vessel_artery': '#e58f8f', 'vessel_vein': '#8fa8de', 'gland': '#c7b2d6',
       'duct': '#b8d4d0', 'bone': '#d6d2c4', 'muscle': '#d9c3c3', 'fat': '#e8dfb0', 'space': '#cfd8dc', 'unresolved': '#c39bd3'}
CATNAME = {'organ': 'solid organ', 'hollow_organ': 'hollow organ', 'vessel_artery': 'artery', 'vessel_vein': 'vein',
           'unresolved': 'pelvic node (unresolved)'}
MEM = {'unexplained': '#1f5fa8', 'explained': '#6f7377', 'U-region': '#9b59b6', 'U-size': '#e08e0b'}
MEMNAME = {'unexplained': 'unexplained (eligible)', 'explained': 'explained (V / W / R)', 'U-region': 'uncertain: region',
           'U-size': 'uncertain: non-measurable'}
DEC = {'accepted': '#1b7f4c', 'uncertain': '#e3a21a', 'rejected': '#a7abb1'}
CONT = '#c0392b'; EXPERT = '#00a6c8'
RELNAME = {'supply_drain': 'supply/drain', 'vessel_vessel': 'vessel-vessel', 'adjacent': 'adjacent', 'vessel_organ': 'vessel-organ',
           'organ_organ': 'no KB relation', 'other_edge': 'other relation'}
DOMNAME = {'core': 'core', 'outside': 'outside', 'excl': 'unusable organ', 'c_adjacent': 'contested: adjacent',
           'c_organ_organ': 'contested: no KB relation', 'c_vessel_organ': 'contested: vessel-organ', 'c_supply_drain': 'contested: supply/drain',
           'c_vessel_vessel': 'contested: vessel-vessel', 'c_other_edge': 'contested: other'}


def load(stem):
    J = json.load(open(stem + '.json')); z = np.load(stem + '.npz')
    sh = tuple(z['cand'].shape)
    def un(k): return np.unpackbits(z[k])[:int(np.prod(sh))].reshape(sh).astype(bool)
    org = {}
    for o in J['organs']:
        nm = o['name']
        for s in ('_left', '_right'):                       # midline vessels split by side in step 2g: merge for display
            if nm.endswith(s) and any(q['name'] == nm[:-len(s)] for q in J['organs']) and o['category'] and o['category'].startswith('vessel'):
                nm = nm[:-len(s)]
        c, t = un(f"core{o['k']}"), un(f"terr{o['k']}")
        if nm in org: org[nm]['core'] |= c; org[nm]['terr'] |= t
        else: org[nm] = dict(core=c, terr=t, cat=o['category'] or 'space')
    cont = {k[5:]: un(k) for k in z.files if k.startswith('cont_') and not k.endswith('_shape')}
    D = dict(J=J, img=z['img'], cand=z['cand'], sp=z['sp'].astype(float), sax=int(z['sax']), expert=un('expert'), org=org, cont=cont)
    D['excl'] = un('excluded') if 'excluded' in z.files else np.zeros(sh, bool)
    return D


def disp_name(n):
    return n.replace('pelvic_reproductive_unresolved', 'pelvic node').replace('inferior_vena_cava', 'IVC').replace('_', ' ')


def host_of(c):
    h = c['host'] or ''
    for s in ('_left', '_right'):
        if h in ('aorta' + s, 'inferior_vena_cava' + s): h = h[:-len(s)]
    return h


# ------------------------------------------------------------------ 2D helpers. VIEW: fixed axis f, horizontal axis h, vertical axis v;
# fh: the left edge shows the largest h index; fv: the top edge shows the largest v index (set per example from organ positions)
VIEW = dict(f=1, h=0, v=2, fh=True, fv=True, azim=90)


def cor(a, j):
    sl = np.take(a, j, axis=VIEW['f'])
    h, v = [k for k in range(3) if k != VIEW['f']]
    im = sl.T if (h, v) == (VIEW['h'], VIEW['v']) else sl            # rows = v, cols = h
    if VIEW['fv']: im = np.flipud(im)
    if VIEW['fh']: im = np.fliplr(im)
    return im


def proj(m):
    """projection of a 3D mask on the view plane, as a 2D image like cor()"""
    return cor(m.any(axis=VIEW['f'], keepdims=True), 0)


def inplane(m, j):
    return np.take(m, j, axis=VIEW['f']).any()


def ext(D):
    sp = D['sp']; n = D['cand'].shape
    return [0, n[VIEW['h']] * sp[VIEW['h']], 0, n[VIEW['v']] * sp[VIEW['v']]]


def show_ct(ax, D, j):
    im = cor(D['img'], j)
    lo, hi = (-160, 240) if D['J'].get('mod', 'CT') == 'CT' else np.percentile(D['img'], [1, 99.5])
    ax.imshow(im, cmap='gray', vmin=lo, vmax=hi, extent=ext(D), aspect='equal', interpolation='bilinear')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


def contour(ax, D, m2d, **kw):
    if m2d.any():
        sp = D['sp']; sh_, sv_ = sp[VIEW['h']], sp[VIEW['v']]; nr, nc = m2d.shape
        X, Y = np.meshgrid((np.arange(nc) + 0.5) * sh_, (np.arange(nr)[::-1] + 0.5) * sv_)
        ax.contour(X, Y, m2d.astype(float), levels=[0.5], **kw)


def centroid_mm(m, sp):
    w = np.argwhere(m); c = w.mean(0) * sp
    return c


def to2d(D, c3):
    n = D['cand'].shape; sp = D['sp']; h, v = VIEW['h'], VIEW['v']
    x = n[h] * sp[h] - c3[h] if VIEW['fh'] else c3[h]
    y = c3[v] if VIEW['fv'] else n[v] * sp[v] - c3[v]
    return (x, y)


# ------------------------------------------------------------------ 3D helpers
def mesh(ax, m, sp, color, alpha, step=2):
    if m.sum() < 20: return
    mm = m[::step, ::step, :] if sp[2] > 1.5 * sp[0] else m[::step, ::step, ::step]
    s = (sp[0] * step, sp[1] * step, sp[2] * (1 if sp[2] > 1.5 * sp[0] else step))
    mm = np.pad(ndimage.binary_closing(mm, iterations=1), 1)
    try:
        v, f, _, _ = measure.marching_cubes(mm.astype(np.float32), 0.5, spacing=s)
    except Exception:
        return
    v = v - np.array(s)
    pc = Poly3DCollection(v[f], facecolor=color, edgecolor='none', alpha=alpha); ax.add_collection3d(pc)


def render3d(ax, D, organs, colors_c, labels=True, expert=False):
    sp = D['sp']; n = D['cand'].shape
    for nm in organs:
        o = D['org'][nm]; mesh(ax, o['core'], sp, CAT.get(o['cat'], '#cccccc'), 0.2, step=3)
    for cid, col in colors_c.items():
        m = D['cand'] == cid; mesh(ax, m, sp, col, 0.95, step=1)
        if labels:
            c = centroid_mm(m, sp); ax.text(c[0] - 6, n[1] * sp[1], c[2] + 4, f'c{cid}', fontsize=6.3, color=INK, zorder=10)
    if expert:
        mesh(ax, D['expert'], sp, EXPERT, 0.35, step=1)
    ax.set_xlim(0, n[0] * sp[0]); ax.set_ylim(0, n[1] * sp[1]); ax.set_zlim(0, n[2] * sp[2])
    ax.set_box_aspect((n[0] * sp[0], n[1] * sp[1], n[2] * sp[2]))
    ax.view_init(elev=12, azim=VIEW['azim'])                # anterior view: patient right on the viewer's left
    ax.set_axis_off()


# ------------------------------------------------------------------ abstract graph
RELCOL = {'adjacent': '#9aa0a8', 'vessel_organ': '#d98080', 'supply_drain': '#6f8fd0', 'vessel_vessel': '#6f8fd0',
          'organ_organ': '#c0392b', 'other_edge': '#b0a060'}


def edge_label(c):
    dom = c['dom']
    if dom == 'core': return f"core {c['dom_share']:.2f}"
    if dom == 'outside':
        bc = c.get('bord_cont')
        try: bc = float(bc)
        except (TypeError, ValueError): bc = np.nan
        return f"outside; contact {bc:.2f}" if np.isfinite(bc) and bc >= 0 else 'outside'
    return DOMNAME.get(dom, dom).replace('contested: ', 'contested\n')


def graph(ax, D, cands, show_dec=None):
    """layered graph: organ nodes in one row (ordered right-to-left as on the image), candidates above / below their host
    (superior / inferior to the host's centre); organ-organ edges = KB relations of contested regions, drawn as arcs"""
    J = D['J']; sp = D['sp']
    hosts = sorted({host_of(c) for c in cands if host_of(c) in D['org']},
                   key=lambda h: to2d(D, centroid_mm(D['org'][h]['core'] | D['org'][h]['terr'], sp))[0])
    pos = {h: (i * 1.6, 0.0) for i, h in enumerate(hosts)}
    zc = {h: centroid_mm(D['org'][h]['core'] | D['org'][h]['terr'], sp)[2] for h in hosts}
    by = {}
    for c in sorted(cands, key=lambda c: c['cid']):
        h = host_of(c)
        if h not in pos: continue
        up = centroid_mm(D['cand'] == c['cid'], sp)[2] >= zc[h]
        by.setdefault((h, up), []).append(c)
    cpos = {}
    for (h, up), cs in by.items():
        k = len(cs)
        for i, c in enumerate(cs):
            cpos[c['cid']] = (pos[h][0] + (i - (k - 1) / 2) * 0.62, 1.25 if up else -1.25, i)
    for up in (True, False):                                 # alternate label heights along each row so neighbours never collide
        row = sorted((v[0], k) for k, v in cpos.items() if (v[1] > 0) == up)
        for i, (_, k) in enumerate(row): cpos[k] = (cpos[k][0], cpos[k][1], i)
    # organ-organ arcs
    seen = set()
    for p in J['pairs']:
        a_, b_ = p['a'], p['b']
        for s_ in ('_left', '_right'):
            a_ = a_[:-len(s_)] if a_.endswith(s_) and a_[:-len(s_)] in ('aorta', 'inferior_vena_cava') else a_
            b_ = b_[:-len(s_)] if b_.endswith(s_) and b_[:-len(s_)] in ('aorta', 'inferior_vena_cava') else b_
        key = tuple(sorted((a_, b_)))
        if a_ in pos and b_ in pos and a_ != b_ and key not in seen:
            seen.add(key); x1, x2 = sorted((pos[a_][0], pos[b_][0])); w = x2 - x1
            t = np.linspace(0, np.pi, 40)
            ax.plot(x1 + w / 2 - w / 2 * np.cos(t), -0.35 * (w ** 0.6) * np.sin(t), color=RELCOL.get(p['cat'], '#aaa'), lw=0.9, zorder=1, alpha=0.9)
    for cid, (x, y, idx) in cpos.items():
        c = next(q for q in cands if q['cid'] == cid); h = host_of(c); hx, hy = pos[h]
        dom = c['dom']; ls = '-' if dom == 'core' else ((0, (1, 1.2)) if dom.startswith('c_') else (0, (3, 2)))
        ax.plot([x, hx], [y - np.sign(y) * 0.17, hy + np.sign(y) * 0.2], color=INK, lw=0.8, ls=ls, zorder=1)
        stag = 0.0 if idx % 2 == 0 else 0.42
        ax.text(x, y + np.sign(y) * (0.38 + stag), edge_label(c).replace('; ', '\n').replace('core ', 'core\n'), fontsize=4.7, ha='center', va='center', color=INK, linespacing=0.95)
        col = MEM[c['member']] if show_dec is None else DEC[show_dec[cid]]
        ax.scatter(x, y, s=150, marker='s', color=col, edgecolor='white', lw=0.6, zorder=3)
        ax.text(x, y, f'c{cid}', fontsize=5.4, ha='center', va='center', color='white', fontweight='bold', zorder=4)
    for h, (x, y) in pos.items():
        ax.scatter(x, y, s=520, color=CAT.get(D['org'][h]['cat'], '#ccc'), edgecolor=INK, lw=0.5, zorder=3)
        ax.text(x, y, disp_name(h).replace(' ', '\n').replace('gallbladder', 'gall-\nbladder').replace('duodenum', 'duode-\nnum').replace('esophagus', 'oeso-\nphagus').replace('pancreas', 'pan-\ncreas').replace('stomach', 'sto-\nmach'), fontsize=4.6, linespacing=0.9, ha='center', va='center', color=INK, zorder=4)
    ax.set_xlim(-0.8, (len(hosts) - 1) * 1.6 + 0.8); ax.set_ylim(-2.35, 2.35)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stem'); ap.add_argument('out'); ap.add_argument('--cands', default='')
    ap.add_argument('--slice', type=int, default=-1)
    ap.add_argument('--view', default='coronal', help='coronal (CT: axis 1 fixed, axis 0 = patient right +) or axial (axis 2 fixed)')
    ap.add_argument('--fh', type=int, default=1); ap.add_argument('--fv', type=int, default=1); ap.add_argument('--azim', type=float, default=90)
    a = ap.parse_args()
    VIEW.update(dict(f=1, h=0, v=2) if a.view == 'coronal' else dict(f=2, h=0, v=1)); VIEW.update(fh=bool(a.fh), fv=bool(a.fv), azim=a.azim)
    D = load(a.stem); J = D['J']; sp = D['sp']; cands = J['cands']
    if a.cands:                                             # held-out candidate scores of the published run
        import pandas as pd
        P = pd.read_csv(a.cands); P['case'] = P.case.astype(str)
        P = P[(P.ds == J['ds']) & (P.case == J['case']) & (P['mode'] == J['mode'])].set_index('cid').p
        for c in cands: c['p'] = float(P.loc[c['cid']])
    grp = {str(g['group']): g for g in J['groups']}
    tumour = max((c for c in cands if c['lab'] == 'T'), key=lambda c: c['ml'])
    j = a.slice if a.slice >= 0 else int(np.round(np.argwhere(D['cand'] == tumour['cid'])[:, VIEW['f']].mean()))
    shown = [c for c in cands]
    vml = float(np.prod(sp)) / 1000
    organs3d = sorted(h for h in {host_of(c) for c in cands} if h in D['org'] and D['org'][h]['core'].sum() * vml < 600)

    # ================= Figure A: graph building
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1.05], wspace=0.1, hspace=0.14)
    a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[0, 1]); a3 = fig.add_subplot(gs[1, 0]); a4 = fig.add_subplot(gs[1, 1])
    # (a) input
    show_ct(a1, D, j)
    for c in shown:
        m = D['cand'] == c['cid']; inpl = inplane(m, j)
        contour(a1, D, cor(m, j) if inpl else proj(m),
                colors=['#ffd400'], linewidths=0.9 if inpl else 0.6, linestyles='solid' if inpl else 'dotted')
        x, y = to2d(D, centroid_mm(m, sp)); a1.text(x, y + 9, f"c{c['cid']}", color='#ffd400', fontsize=6, ha='center', fontweight='bold', clip_on=True)
    a1.set_title(f"a  Input: {J['mode']} candidates (dotted: out of this slice)", loc='left', fontsize=7.5)
    # (b) anatomy layer
    show_ct(a2, D, j)
    for nm, o in D['org'].items():
        cm = cor(o['core'], j)
        if cm.any():
            rgba = np.zeros(cm.shape + (4,)); rgba[cm] = matplotlib.colors.to_rgba(CAT.get(o['cat'], '#ccc'), 0.6)
            a2.imshow(rgba, extent=ext(D), aspect='equal', interpolation='nearest')
            contour(a2, D, cor(o['terr'], j), colors=[CAT.get(o['cat'], '#ccc')], linewidths=0.5)
    cm = np.zeros(D['cand'].shape, bool)
    for k, m in D['cont'].items(): cm |= m
    if cor(cm, j).any():
        c2 = cor(cm, j); nr, nc = c2.shape
        a2.contourf(*np.meshgrid((np.arange(nc) + 0.5) * sp[VIEW['h']], (np.arange(nr)[::-1] + 0.5) * sp[VIEW['v']]),
                    c2.astype(float), levels=[0.5, 1.5], colors='none', hatches=['////'], zorder=3)
        contour(a2, D, cor(cm, j), colors=[CONT], linewidths=0.4)
    for nm, o in D['org'].items():
        cmj = np.take(o['core'], j, axis=VIEW['f'])
        if cmj.sum() > 150:
            w = np.argwhere(cmj); hv = [k for k in range(3) if k != VIEW['f']]; c3 = np.zeros(3)
            c3[hv[0]] = w[:, 0].mean() * sp[hv[0]]; c3[hv[1]] = w[:, 1].mean() * sp[hv[1]]; x, y = to2d(D, c3)
            a2.text(x, y, disp_name(nm), fontsize=5.3, ha='center', va='center', color=INK,
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.7))
    cats = sorted({o['cat'] for o in D['org'].values() if cor(o['core'], j).any()}, key=lambda c: list(CAT).index(c) if c in CAT else 99)
    h = [Patch(fc=CAT.get(c, '#ccc'), ec='none', label=CATNAME.get(c, c.replace('_', ' '))) for c in cats if c in CATNAME]
    h += [Patch(fc='white', ec=CONT, hatch='////', lw=0.5, label='contested region')]
    a2.legend(handles=h, loc='lower left', fontsize=5.2, frameon=True, framealpha=0.85, borderpad=0.3, handlelength=1.2)
    a2.set_title('b  Anatomy layer: organ cores, territories, contested regions', loc='left', fontsize=7.5)
    # (c) candidate layer, 3D
    # (c) candidate layer in 2D: every candidate projected on the view plane, filled by member class, over the organ outlines
    show_ct(a3, D, j); a3.images[-1].set_alpha(0.45)
    hostset = {host_of(c) for c in shown}
    for nm, o in D['org'].items():
        if nm in hostset:
            contour(a3, D, proj(o['core']), colors=[CAT.get(o['cat'], '#ccc')], linewidths=0.9)
    for c in shown:
        m = D['cand'] == c['cid']; p2 = proj(m)
        rgba = np.zeros(p2.shape + (4,)); rgba[p2] = matplotlib.colors.to_rgba(MEM[c['member']], 0.9)
        a3.imshow(rgba, extent=ext(D), aspect='equal', interpolation='nearest', zorder=3)
        x, y = to2d(D, centroid_mm(m, sp))
        a3.text(x + 7, y + 7, f"c{c['cid']}", fontsize=6, color=INK, fontweight='bold', clip_on=True, zorder=4,
                bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.75))
    for nm in hostset:
        if nm in D['org']:
            pm = proj(D['org'][nm]['core'])
            if pm.any():
                rr, cc = np.argwhere(pm).mean(0); x = (cc + 0.5) * sp[VIEW['h']]; y = (pm.shape[0] - rr - 0.5) * sp[VIEW['v']]
                a3.text(x, y, disp_name(nm), fontsize=5.3, ha='center', va='center', color=INK, style='italic', clip_on=True,
                        bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.6))
    h = [Patch(fc=MEM[k], label=MEMNAME[k]) for k in MEM if any(c['member'] == k for c in shown)]
    a3.legend(handles=h, loc='upper center', fontsize=5.2, frameon=False, ncol=3, bbox_to_anchor=(0.5, -0.01), handlelength=1.2, columnspacing=0.8)
    a3.set_title('c  Candidate layer: candidates and host organs', loc='left', fontsize=7.5)
    # (d) abstract graph
    graph(a4, D, shown)
    rels = sorted({p['cat'] for p in J['pairs']} & set(RELCOL))
    h = [Line2D([], [], marker='o', ls='', ms=7, mfc='#dddddd', mec=INK, mew=0.5, label='organ node'),
         Line2D([], [], marker='s', ls='', ms=6, color=MEM['unexplained'], label='candidate node'),
         Line2D([], [], color=INK, lw=0.8, label='in organ core'), Line2D([], [], color=INK, lw=0.8, ls=(0, (1, 1.2)), label='in contested region'),
         Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 2)), label='outside every organ')]
    h += [Line2D([], [], color=RELCOL[r], lw=0.9, label='organs: ' + RELNAME[r]) for r in ('adjacent', 'vessel_organ', 'supply_drain', 'organ_organ') if r in rels]
    a4.legend(handles=h, loc='upper left', fontsize=5.0, frameon=False, ncol=3, bbox_to_anchor=(0, -0.02))
    a4.set_title('d  Graph: organ and candidate nodes, relations', loc='left', fontsize=7.5)
    fig.savefig(a.out + '_A.pdf', bbox_inches='tight'); fig.savefig(a.out + '_A.png', dpi=220, bbox_inches='tight'); plt.close(fig)

    # ================= Figure B: explanation and decision
    t_det = J['groups'][0]['t_det']; t_scr = J['groups'][0]['t_scr']
    dec_det = {c['cid']: grp[str(c['group'])]['dec_det'] for c in cands}; dec_scr = {c['cid']: grp[str(c['group'])]['dec_scr'] for c in cands}
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1.15, 1], wspace=0.08, hspace=0.25)
    b1 = fig.add_subplot(gs[0, :]); b2 = fig.add_subplot(gs[1, 0]); b3 = fig.add_subplot(gs[1, 1])
    # (a) evidence table
    b1.axis('off')
    hdr = ['', 'host (dominant region, share)', 'RECIST diameter', 'normal-structure test', 'class', 'p (held out)']
    rows = []
    for c in sorted(cands, key=lambda c: c['cid']):
        meas = f"{c['ld_mm']:.0f} mm " + ('measurable' if c['measurable'] else 'non-measurable')
        if c['member'] in ('U-size', 'U-region'):
            t = 'not tested (' + ('too small' if c['member'] == 'U-size' else 'no usable organ region') + ')'
        else:
            parts = []
            if c['V']: parts.append('V: in vessel, not thicker than the vessel')
            if c['W']: parts.append('W: in bowel wall, not thicker than the wall')
            if c['R']: parts.append(f"R: at organ rim, {c['thick_mm']:.1f} mm $\\leq$ 2$\\times${max(sp):.1f} mm")
            t = (parts[0] if len(parts) == 1 else ' + '.join(q.split(':')[0] for q in parts) + ' (vessel; organ rim)') if parts else 'none holds'
        dom = DOMNAME.get(c['dom'], c['dom'])
        rows.append([f"c{c['cid']}", f"{disp_name(host_of(c)) or '-'} ({dom}, {c['dom_share']:.2f})", meas, t,
                     {'unexplained': 'eligible', 'explained': 'explained', 'U-region': 'uncertain', 'U-size': 'uncertain'}[c['member']], f"{c['p']:.3f}"])
    tb = b1.table(cellText=rows, colLabels=hdr, loc='upper left', cellLoc='left', colLoc='left',
                  colWidths=[0.04, 0.28, 0.16, 0.36, 0.08, 0.08])
    tb.auto_set_font_size(False); tb.set_fontsize(5.8); tb.scale(1, 1.18)
    for (r, cc), cell in tb.get_celld().items():
        cell.set_edgecolor('#e2e4e8'); cell.set_linewidth(0.4)
        if r == 0: cell.set_text_props(fontweight='bold'); cell.set_facecolor('#f3f4f6')
        elif cc == 0:
            cell.set_facecolor(MEM[sorted(cands, key=lambda c: c['cid'])[r - 1]['member']]); cell.set_text_props(color='white', fontweight='bold')
    b1.set_title('a  Evidence per candidate: location, RECIST size, normal-structure explanation, classifier probability',
                 loc='left', fontsize=7.5)
    # (b) score axis with the two thresholds
    lanes = {'detection': (1.0, dec_det, t_det), 'screening': (0.0, dec_scr, max(t_det, t_scr))}
    lo = 1e-3
    for name, (yv, dec, t) in lanes.items():
        b2.axhline(yv, color='#eceef1', lw=6, zorder=0)
        pts = []
        for g in J['groups']:
            S = g['S']; s_ = lo / 1.8 if (S is None or not np.isfinite(S)) else max(S, lo)
            mem = [c['cid'] for c in cands if str(c['group']) == str(g['group'])]
            gd = g['dec_det'] if name == 'detection' else g['dec_scr']
            b2.scatter(s_, yv, s=60, color=DEC[gd], edgecolor='white', lw=0.6, zorder=3)
            pts.append((s_, mem))
        pts.sort(); merged = []
        for s_, mem in pts:
            if merged and np.log10(s_) - np.log10(merged[-1][0]) < 0.06: merged[-1][1].extend(mem)
            else: merged.append([s_, list(mem)])
        last, lev = -9, 0
        for s_, mem in merged:
            lev = lev + 1 if np.log10(s_) - last < 0.35 else 0; last = np.log10(s_)
            b2.text(s_, yv + 0.16 + 0.17 * (lev % 2), ','.join(f'c{m}' for m in sorted(mem)), fontsize=5.2, ha='center', color=INK)
    b2.axvline(t_det, color=INK, lw=0.8, ls=(0, (3, 2))); b2.text(t_det * 0.93, 1.62, f'$t_{{det}}$ = {t_det:.3f}', fontsize=6, ha='right')
    b2.axvline(t_scr, color=INK, lw=0.8, ls=(0, (1, 1.5))); b2.text(t_scr * 0.93, 1.62, f'$t_{{scr}}$ = {t_scr:.3f}', fontsize=6, ha='right')
    b2.axvspan(lo / 3, lo, color='#f6f6f8', zorder=0); b2.text(lo / 1.8, -0.55, 'all\nexplained', fontsize=5, ha='center', color=GREY)
    b2.set_xscale('log'); b2.set_xlim(lo / 3, 1.3); b2.set_ylim(-0.75, 1.8)
    b2.set_yticks([1, 0]); b2.set_yticklabels(['detection', 'screening']); b2.set_xlabel('group score $S_g$ (held out; log scale)')
    for s in ('top', 'right', 'left'): b2.spines[s].set_visible(False)
    b2.tick_params(axis='y', length=0)
    h = [Line2D([], [], marker='o', ls='', ms=5, color=DEC[k], label=k) for k in DEC]
    b2.legend(handles=h, loc='lower right', fontsize=5.6, frameon=False, ncol=3, bbox_to_anchor=(1.0, -0.42))
    b2.set_title('b  Group scores and the two thresholds', loc='left', fontsize=7.5)
    # (c) coronal slice: decisions and the expert tumour
    show_ct(b3, D, j)
    contour(b3, D, cor(D['expert'], j), colors=[EXPERT], linewidths=2.4)
    for c in cands:
        m = D['cand'] == c['cid']; inpl = inplane(m, j)
        m2 = cor(m, j) if inpl else proj(m)
        contour(b3, D, m2, colors=[DEC[dec_det[c['cid']]]], linewidths=1.1 if inpl else 0.7, linestyles='solid' if inpl else 'dotted')
        x, y = to2d(D, centroid_mm(m, sp)); b3.text(x, y + 9, f"c{c['cid']}", color=DEC[dec_det[c['cid']]], fontsize=5.8, ha='center', fontweight='bold', clip_on=True)
    h = [Line2D([], [], color=DEC[k], lw=1.2, label=k) for k in DEC] + [Line2D([], [], color=EXPERT, lw=2.4, label='expert tumour')]
    b3.legend(handles=h, loc='upper center', fontsize=5.4, frameon=False, ncol=4, bbox_to_anchor=(0.5, -0.01), handlelength=1.4, columnspacing=0.8)
    b3.set_title('c  Decision (detection mode) and expert label', loc='left', fontsize=7.5)
    fig.savefig(a.out + '_B.pdf', bbox_inches='tight'); fig.savefig(a.out + '_B.png', dpi=220, bbox_inches='tight'); plt.close(fig)
    print('slice', j, 't_det', t_det, 't_scr', t_scr)


if __name__ == '__main__':
    main()
