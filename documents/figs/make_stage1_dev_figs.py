import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os
# Reads ledger outputs only. Default layout: PanCIA/documents/figs/<this script> and PanCIA_outputs/ next to PanCIA/.
_H=os.path.dirname(os.path.abspath(__file__))
L=os.environ.get('S1_LEDGER',os.path.normpath(os.path.join(_H,'../../../PanCIA_outputs/ledger/decision_s1')))+'/'
D=L+'paper_figdata/'; O=os.environ.get('S1_FIGOUT',_H)+'/'
plt.rcParams.update({'font.size':7.5,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,'pdf.fonttype':42})
MC={'BP':'#0072B2','BP+VT':'#009E73','VT':'#D55E00'}; GREY='#8a8f98'; INK='#222'
SN={'breast':'Breast','cervix':'Cervix','colon':'Colon','kidney':'Kidney','liver':'Liver','lung':'Lung','pancreas':'Pancreas',
    'prostate':'Prostate','urinary_bladder':'Bladder'}

# ---------- Fig 1: site probe ablation
p=pd.read_csv(D+'probe.csv')
order=[('acquisition protocol','Acquisition protocol'),('all','All features'),('all but acquisition','All but acquisition'),
       ('location / graph','Location / graph'),('host KB category only','Host KB category only'),
       ('geometry + group','Geometry + fragment group'),('geometry (shape, size)','Geometry (shape, size)'),
       ('location / graph without host category and W','Location / graph w/o host cat. and W'),('fragment group','Fragment group'),
       ('appearance','Appearance vs host (SA only)')]
ap=pd.read_csv(D+'appearance_probe.csv'); ap['group']=ap['block']; ap['macro_auc']=ap['auc']; p=pd.concat([p,ap],ignore_index=True)
fig,ax=plt.subplots(figsize=(3.45,3.15))
y=np.arange(len(order))[::-1]
for j,(rows,col,lab) in enumerate([('all candidates','#3b6ea5','All candidates'),('true tumours only','#a9c4e2','True tumours only')]):
    v=[p[(p.rows==rows)&(p.group==g)].macro_auc.item() for g,_ in order]
    ax.barh(y+(0.19 if j==0 else -0.19),v,height=0.36,color=col,label=lab,edgecolor='white',linewidth=0.5)
    if j==0:
        for yy,vv in zip(y,v): ax.text(vv+0.005,yy+0.19,f'{vv:.2f}',va='center',fontsize=6.3,color=INK)
ax.set_yticks(y); ax.set_yticklabels(['Acquisition protocol (shortcut)']+[l for _,l in order[1:]])
ax.get_yticklabels()[0].set_color('#b03a2e'); ax.get_yticklabels()[-1].set_color('#6b4c9a')
ax.axhline(y[-1]+0.5,color='#d5d8dc',lw=0.6)
ax.axvline(0.5,color=GREY,lw=0.7,ls=(0,(3,2))); ax.text(0.505,y[0]+0.75,'chance',fontsize=6.3,color=GREY)
ax.set_xlim(0.45,1.06); ax.set_xlabel('Macro AUC for the cancer site\n(5-fold cross-validation by scan)')
ax.legend(frameon=False,loc='lower center',fontsize=6.5,ncol=2,bbox_to_anchor=(0.2,1.0))

fig.tight_layout(); fig.savefig(O+'s1_site_probe.pdf',bbox_inches='tight'); fig.savefig(O+'s1_site_probe.png',dpi=200,bbox_inches='tight'); plt.close(fig)

# ---------- Fig 2: per-site within-site AUC, elongation vs classifier
a=pd.read_csv(D+'site_auc.csv'); sites=['breast','cervix','colon','kidney','liver','lung','pancreas','prostate','urinary_bladder']
fig,axs=plt.subplots(1,3,figsize=(7.0,2.5),sharey=True)
for ax,m in zip(axs,['BP','BP+VT','VT']):
    g=a[a['mode']==m].set_index('site')
    for i,s in enumerate(sites[::-1]):
        r=g.loc[s]
        if np.isnan(r.clf):
            ax.text(0.75,i,'n/a (<5 false)',va='center',ha='center',fontsize=6.2,color=GREY); continue
        ax.plot([r.elong,r.clf],[i,i],color='#c9ccd1',lw=1.2,zorder=1)
        ax.scatter(r.elong,i,s=16,color=GREY,zorder=2)
        ax.scatter(r.clf,i,s=22,color=MC[m],zorder=3)
        ax.scatter(r.clf_lomo,i,s=22,facecolor='none',edgecolor=MC[m],lw=0.9,zorder=4)
    mm=g[['elong','clf','clf_lomo']].mean()
    ax.set_title(f'{m}   mean {mm.elong:.2f} → {mm.clf:.2f}',fontsize=7.5,color=INK)
    ax.axvline(0.5,color=GREY,lw=0.6,ls=(0,(3,2))); ax.set_xlim(0.45,1.02); ax.set_xlabel('Within-site AUC (held-out site)')
    ax.grid(axis='x',color='#eceef1',lw=0.5); ax.set_axisbelow(True)
axs[0].set_yticks(range(len(sites))); axs[0].set_yticklabels([SN[s] for s in sites[::-1]])
h=[Line2D([],[],marker='o',ls='',color=GREY,ms=4,label='Elongation logLR'),
   Line2D([],[],marker='o',ls='',color=INK,ms=4.5,label='Classifier, leave one site out'),
   Line2D([],[],marker='o',ls='',markerfacecolor='none',markeredgecolor=INK,ms=4.5,label='Classifier, also leave the mode out')]
fig.legend(handles=h,loc='lower center',ncol=3,frameon=False,fontsize=6.8,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig(O+'s1_site_auc.pdf',bbox_inches='tight'); fig.savefig(O+'s1_site_auc.png',dpi=200,bbox_inches='tight'); plt.close(fig)

# ---------- Fig 3: borrowed vs own T fraction of categorical values
b=pd.read_csv(D+'borrowed.csv'); b=b[b.n_other>=1]
CC={'host_cat':('#b03a2e','Host KB category'),'dom':('#3b6ea5','Dominant region'),'member':('#7a8b2e','Member class')}
fig,ax=plt.subplots(figsize=(3.45,3.1))
xx=np.linspace(0,1,10); ax.fill_between(xx,xx-0.2,xx+0.2,color='#eef1f5',zorder=0,lw=0)
ax.plot([0,1],[0,1],color=GREY,lw=0.7)
for c,(col,lab) in CC.items():
    g=b[b.col==c]; ax.scatter(g.fT_own,g.fT_borrowed,s=6+np.sqrt(g.n)*2.2,color=col,alpha=0.8,edgecolor='white',lw=0.4,label=lab,zorder=3)
ann=[('host_cat','hollow_organ','urinary_bladder','bladder, hollow organ'),('member','U-size','liver','liver, below RECIST'),
     ('dom','core','colon','colon, organ core'),('dom','core','liver','liver, organ core'),('host_cat','unresolved','urinary_bladder','bladder, pelvic node')]
OFF={'bladder, hollow organ':(-10,-14),'liver, below RECIST':(-20,8),'colon, organ core':(6,6),'liver, organ core':(-40,10),'bladder, pelvic node':(8,-10)}
for c,v,s,t in ann:
    r=b[(b.col==c)&(b.value==v)&(b.site==s)]
    if len(r): r=r.iloc[0]; ax.annotate(t,(r.fT_own,r.fT_borrowed),xytext=OFF[t],textcoords='offset points',fontsize=6,color=INK,
                                        arrowprops=dict(arrowstyle='-',color=GREY,lw=0.5))
ax.set_xlim(-0.03,1.0); ax.set_ylim(-0.03,1.0); ax.set_aspect('equal')
ax.set_xlabel('True fraction in the held-out site'); ax.set_ylabel('True fraction borrowed from other sites')
ax.text(0.03,0.70,'shaded: within ±0.2',ha='left',fontsize=6.2,color=GREY,transform=ax.transAxes)
ax.legend(frameon=False,fontsize=6.5,loc='upper left',markerscale=0.8)
fig.tight_layout(); fig.savefig(O+'s1_borrowed_prior.pdf',bbox_inches='tight'); fig.savefig(O+'s1_borrowed_prior.png',dpi=200,bbox_inches='tight'); plt.close(fig)

# ---------- Fig 4: lesion fates and per-site detection misses
l=pd.read_csv(D+'lesions_noloc.csv')
for c in ['measurable','agent_hit','decidable','det_acc','scr_acc']: l[c]=l[c].astype(str)=='True'
def cat(r):
    if not r.agent_hit: return 'Not outlined by the agent'
    if not r.measurable: return 'Non-measurable (RECIST)'
    if not r.decidable: return 'No eligible group'
    return 'Detected' if r.det_acc else 'Missed (decidable)'
l['c']=l.apply(cat,axis=1)
cats=['Detected','Missed (decidable)','No eligible group','Non-measurable (RECIST)','Not outlined by the agent']
cc=['#2e7d5b','#c0392b','#c9a227','#b9bec6','#e3e6ea']
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.0,2.8),gridspec_kw=dict(width_ratios=[1.0,1.15]))
modes=['BP','BP+VT','VT']; left=np.zeros(3)
for k,col in zip(cats,cc):
    v=np.array([(l[l['mode']==m].c==k).sum() for m in modes])
    a1.barh(range(3)[::-1],v,left=left,color=col,edgecolor='white',lw=0.6,label=k)
    for i,(vv,ll) in enumerate(zip(v,left)):
        if vv>=40: a1.text(ll+vv/2,2-i,str(vv),ha='center',va='center',fontsize=6.3,color='white' if k in cats[:2] else INK)
    left+=v
a1.set_yticks(range(3)[::-1]); a1.set_yticklabels(modes); a1.set_xlabel('Expert lesions (n = 869), detection threshold')
a1.legend(frameon=False,fontsize=6.2,ncol=2,loc='upper center',bbox_to_anchor=(0.5,-0.3))
a1.set_title('a  What happens to each expert lesion',loc='left',fontsize=7.5)
d=l[l.decidable]; sites=['breast','cervix','colon','kidney','liver','lung','pancreas','prostate','urinary_bladder']
M=np.array([[(~d[(d.site==s)&(d['mode']==m)].det_acc).mean()*100 for m in modes] for s in sites])
N=np.array([[len(d[(d.site==s)&(d['mode']==m)]) for m in modes] for s in sites])
cmap=matplotlib.colors.LinearSegmentedColormap.from_list('r',['#f7f8fa','#f2c6bf','#c0392b'])
a2.imshow(M.T,cmap=cmap,vmin=0,vmax=40,aspect='auto')
for i in range(len(sites)):
    for j in range(3):
        a2.text(i,j,('<1' if 0<M[i,j]<1 else f'{M[i,j]:.0f}') if N[i,j] else '–',ha='center',va='center',fontsize=6.6,color='white' if M[i,j]>28 else INK)
a2.set_xticks(range(len(sites))); a2.set_xticklabels([SN[s] for s in sites],rotation=40,ha='right')
a2.set_yticks(range(3)); a2.set_yticklabels(modes)
for s in a2.spines.values(): s.set_visible(False)
a2.set_title('b  Missed decidable lesions (%), held-out site',loc='left',fontsize=7.5)
a2.tick_params(length=0)
fig.tight_layout(); fig.savefig(O+'s1_lesions.pdf',bbox_inches='tight'); fig.savefig(O+'s1_lesions.png',dpi=200,bbox_inches='tight'); plt.close(fig)
print(pd.DataFrame(M,index=sites,columns=modes).round(1)); print(N.T)

# ---------- Fig 5: S0 vs SA (two versions)
_g=pd.read_csv(D+'versions_gain.csv'); _g=_g[_g.subset=='all']   # 2 Dec: raw out-of-fold probabilities in both schemes (s1_paper_versions_data.py)
G={sc:{r['mode']:(r['median'],r['lo'],r['hi']) for _,r in _g[_g.scheme==sc].iterrows()} for sc in ('loso','scan')}
SCH={'loso':('Leave one site out\n(unseen cancer types)','#b03a2e'),'scan':('5-fold by scan\n(seen cancer types)','#2c6e9b')}
v=pd.read_csv(D+'versions_site_auc.csv'); v['d']=v.SA-v.S0
fig=plt.figure(figsize=(7.0,2.75)); gs=fig.add_gridspec(1,2,width_ratios=[0.8,1.5],wspace=0.55)
a1=fig.add_subplot(gs[0]); a2=fig.add_subplot(gs[1])
modes=['BP','BP+VT','VT']
for k,(sc,off) in enumerate([('loso',0.17),('scan',-0.17)]):
    lab,col=SCH[sc]
    for i,m in enumerate(modes):
        md,lo,hi=G[sc][m]; yy=2-i+off
        a1.plot([lo,hi],[yy,yy],color=col,lw=1.6,solid_capstyle='round')
        a1.scatter(md,yy,s=26,color=col,zorder=3,edgecolor='white',lw=0.6,label=lab if i==0 else None)
a1.axvline(0,color=GREY,lw=0.7,ls=(0,(3,2)))
a1.set_yticks([2,1,0]); a1.set_yticklabels(modes); a1.set_xlim(-0.075,0.05)
a1.set_xlabel('Gain in within-site AUC, SA $-$ S0\n(median and 95% bootstrap CI)')
a1.legend(frameon=False,fontsize=6.3,loc='upper center',bbox_to_anchor=(0.4,-0.3),ncol=2,handletextpad=0.2,columnspacing=0.8)
a1.set_title('a  Appearance: worse on unseen types,\n    better (n.s.) on seen types',loc='left',fontsize=7.5)
sites=['breast','cervix','colon','kidney','liver','lung','pancreas','prostate','urinary_bladder']
cols=[(sc,m) for sc in ['loso','scan'] for m in modes]
M=np.array([[v[(v.scheme==sc)&(v['mode']==m)&(v.site==s)].d.item() for sc,m in cols] for s in sites])
cmap=matplotlib.colors.LinearSegmentedColormap.from_list('dv',['#b03a2e','#f3d2cc','#f4f4f4','#cfe0ee','#2c6e9b'])
a2.imshow(M.T,cmap=cmap,vmin=-0.1,vmax=0.1,aspect='auto')
for i in range(len(sites)):
    for j in range(len(cols)):
        x=M[i,j]; t='–' if np.isnan(x) else ('0' if abs(x)<0.005 else f'{x*100:+.0f}')
        a2.text(i,j,t,ha='center',va='center',fontsize=6.3,color='white' if (not np.isnan(x) and abs(x)>0.065) else INK)
a2.set_xticks(range(len(sites))); a2.set_xticklabels([SN[s] for s in sites],rotation=40,ha='right')
a2.set_yticks(range(6)); a2.set_yticklabels([m for _,m in cols])
a2.axhline(2.5,color='white',lw=2.5)
for j,(sc,yc) in enumerate([('loso',1),('scan',4)]):
    a2.text(-1.95,yc,SCH[sc][0].split('\n')[0],rotation=90,ha='right',va='center',fontsize=6.3,color=SCH[sc][1],
            transform=matplotlib.transforms.blended_transform_factory(a2.transAxes,a2.transData) if False else a2.transData)
for s_ in a2.spines.values(): s_.set_visible(False)
a2.tick_params(length=0)
a2.set_title('b  Within-site AUC, SA $-$ S0 (×100) in each site',loc='left',fontsize=7.5)
fig.savefig(O+'s1_versions.pdf',bbox_inches='tight'); fig.savefig(O+'s1_versions.png',dpi=200,bbox_inches='tight'); plt.close(fig)
print(pd.DataFrame(M,index=sites,columns=[f'{a}:{b}' for a,b in cols]).round(3))

# ---------- Fig 6 (appendix): wall check panels
from PIL import Image
P=L+'wall_diag/png/'
WP=[('Colon_Tumor_00__FLARE23_0541__urinary_bladder.png','a  CT, urinary bladder: 95% of the core called wall'),
    ('Colon_Tumor_00__FLARE23_0114__stomach.png','b  CT, stomach: 70% of the core called wall'),
    ('Bladder_Tumor_00__Center2_45__urinary_bladder.png','c  MR, urinary bladder: Otsu split picks speckle'),
    ('Bladder_Tumor_00__Center1_072__urinary_bladder.png','d  MR, urinary bladder: Otsu split follows a gradient')]
fig,axs=plt.subplots(2,2,figsize=(7.0,3.9))
for ax,(f,t) in zip(axs.flat,WP):
    im=np.asarray(Image.open(P+f).convert('RGB'))[24:]
    ax.imshow(im); ax.set_axis_off(); ax.set_title(t,loc='left',fontsize=7.2)
fig.tight_layout(); fig.savefig(O+'s1_wall_check.pdf',bbox_inches='tight',dpi=220); fig.savefig(O+'s1_wall_check.png',dpi=160,bbox_inches='tight'); plt.close(fig)

# ---------- Fig 7a/7b: threshold sweep from detection to screening, S0 vs SA within one validation scheme
# (data: knowledge_base/scripts/stage1/s1_paper_sweep_data.py)
sw=pd.read_csv(D+'threshold_sweep.csv')
VS=[('S0','-','S0 (geometry + graph)'),('SA',(0,(4,2)),'SA (S0 + appearance)')]
PAN=[('miss','a  Decidable lesions missed (%)'),('false_acc','b  False groups accepted (%)'),('tf_scans','c  Tumour-free scans flagged (of 135)')]
YMAX={'miss':48,'false_acc':40,'tf_scans':135}
for sch,fn,xl in [('loso','s1_threshold_sweep_loso','leave one site out'),('scan','s1_threshold_sweep_scan','5-fold cross-validation by scan')]:
    fig,axs=plt.subplots(1,3,figsize=(7.0,2.45))
    for ax,(col,tt) in zip(axs,PAN):
        for ver,ls,_ in VS:
            for m in ['BP','BP+VT','VT']:
                r=sw[(sw.version==ver)&(sw.scheme==sch)&(sw['mode']==m)].sort_values('lam')
                ax.plot(r.lam,r[col],color=MC[m],ls=ls,lw=1.4)
                ax.scatter([0,1],[r[col].iloc[0],r[col].iloc[-1]],s=14,color=MC[m],zorder=3,edgecolor='white',lw=0.5)
        ax.set_xlim(-0.04,1.04); ax.set_xticks([0,0.5,1]); ax.set_xticklabels(['$t_{\\mathrm{det}}$','0.5','$t_{\\mathrm{scr}}$'])
        ax.set_ylim(0,YMAX[col]); ax.grid(axis='y',color='#eceef1',lw=0.5); ax.set_axisbelow(True)
        ax.set_title(tt,loc='left',fontsize=7.5)
        if col=='miss': ax.axhline(5,color=GREY,lw=0.6,ls=(0,(3,2))); ax.text(0.62,2.0,'5% target',fontsize=6,color=GREY)
        if col=='false_acc': ax.axhline(5,color=GREY,lw=0.6,ls=(0,(3,2))); ax.text(0.02,2.0,'5% target',fontsize=6,color=GREY)
    axs[1].set_xlabel(f'Acceptance threshold, from detection ($\\lambda=0$) to screening ($\\lambda=1$); nested {xl}')
    h=[Line2D([],[],color=MC[m],lw=1.6,label=m) for m in ['BP','BP+VT','VT']]+[Line2D([],[],color=INK,ls=ls,lw=1.2,label=lab) for _,ls,lab in VS]
    fig.legend(handles=h,loc='lower center',ncol=5,frameon=False,fontsize=6.5,bbox_to_anchor=(0.5,-0.02))
    fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig(O+fn+'.pdf',bbox_inches='tight'); fig.savefig(O+fn+'.png',dpi=200,bbox_inches='tight'); plt.close(fig)

# ===================== Final models S0+ / SA+ (trained on v1 + v2 + v4; 2 Dec 2026) =====================
# data: knowledge_base/scripts/stage1/s1_paper_final.py, s1_paper_sweep_data.py (S1_SWEEP_TAG=design4_wa), s1_learning_curve.py
DP=L+'paper_figdata_plus/'
if os.path.exists(DP+'threshold_sweep.csv'):
    sw=pd.read_csv(DP+'threshold_sweep.csv')
    VS=[('S0','-','S0+ (geometry + graph)'),('SA',(0,(4,2)),'SA+ (S0+ + appearance)')]
    for sch,fn,xl in [('loso','s1_threshold_sweep_loso_plus','leave one site out'),('scan','s1_threshold_sweep_scan_plus','5-fold cross-validation by patient')]:
        fig,axs=plt.subplots(1,3,figsize=(7.0,2.45))
        for ax,(col,tt) in zip(axs,PAN):
            for ver,ls,_ in VS:
                for m in ['BP','BP+VT','VT']:
                    r=sw[(sw.version==ver)&(sw.scheme==sch)&(sw['mode']==m)].sort_values('lam')
                    ax.plot(r.lam,r[col],color=MC[m],ls=ls,lw=1.4)
                    ax.scatter([0,1],[r[col].iloc[0],r[col].iloc[-1]],s=14,color=MC[m],zorder=3,edgecolor='white',lw=0.5)
            ax.set_xlim(-0.04,1.04); ax.set_xticks([0,0.5,1]); ax.set_xticklabels(['$t_{\\mathrm{det}}$','0.5','$t_{\\mathrm{scr}}$'])
            ax.set_ylim(0,YMAX[col]); ax.grid(axis='y',color='#eceef1',lw=0.5); ax.set_axisbelow(True)
            ax.set_title(tt,loc='left',fontsize=7.5)
            if col=='miss': ax.axhline(5,color=GREY,lw=0.6,ls=(0,(3,2))); ax.text(0.62,2.0,'5% target',fontsize=6,color=GREY)
            if col=='false_acc': ax.axhline(5,color=GREY,lw=0.6,ls=(0,(3,2))); ax.text(0.02,2.0,'5% target',fontsize=6,color=GREY)
        axs[1].set_xlabel(f'Acceptance threshold, from detection ($\\lambda=0$) to screening ($\\lambda=1$); nested {xl}')
        h=[Line2D([],[],color=MC[m],lw=1.6,label=m) for m in ['BP','BP+VT','VT']]+[Line2D([],[],color=INK,ls=ls,lw=1.2,label=lab) for _,ls,lab in VS]
        fig.legend(handles=h,loc='lower center',ncol=5,frameon=False,fontsize=6.5,bbox_to_anchor=(0.5,-0.02))
        fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig(O+fn+'.pdf',bbox_inches='tight'); fig.savefig(O+fn+'.png',dpi=200,bbox_inches='tight'); plt.close(fig)
if os.path.exists(DP+'lesions_S0_loso.csv'):
    l=pd.read_csv(DP+'lesions_S0_loso.csv')
    for c in ['measurable','agent_hit','decidable','det_acc','scr_acc']: l[c]=l[c].astype(str)=='True'
    l['c']=l.apply(cat,axis=1); nl=l[l['mode']=='BP'].shape[0]
    fig,(a1,a2)=plt.subplots(1,2,figsize=(7.0,2.8),gridspec_kw=dict(width_ratios=[1.0,1.15]))
    left=np.zeros(3)
    for k,col in zip(cats,cc):
        v=np.array([(l[l['mode']==m].c==k).sum() for m in modes])
        a1.barh(range(3)[::-1],v,left=left,color=col,edgecolor='white',lw=0.6,label=k)
        for i,(vv,ll) in enumerate(zip(v,left)):
            if vv>=150: a1.text(ll+vv/2,2-i,str(vv),ha='center',va='center',fontsize=6.3,color='white' if k in cats[:2] else INK)
        left+=v
    a1.set_yticks(range(3)[::-1]); a1.set_yticklabels(modes); a1.set_xlabel(f'Expert lesions (n = {nl:,}), detection threshold')
    a1.legend(frameon=False,fontsize=6.2,ncol=2,loc='upper center',bbox_to_anchor=(0.5,-0.3))
    a1.set_title('a  What happens to each expert lesion',loc='left',fontsize=7.5)
    d=l[l.decidable]
    M=np.array([[(~d[(d.site==s)&(d['mode']==m)].det_acc).mean()*100 for m in modes] for s in sites])
    N=np.array([[len(d[(d.site==s)&(d['mode']==m)]) for m in modes] for s in sites])
    cmr=matplotlib.colors.LinearSegmentedColormap.from_list('r',['#f7f8fa','#f2c6bf','#c0392b'])
    a2.imshow(M.T,cmap=cmr,vmin=0,vmax=50,aspect='auto')
    for i in range(len(sites)):
        for j in range(3):
            a2.text(i,j,('<1' if 0<M[i,j]<1 else f'{M[i,j]:.0f}') if N[i,j] else '–',ha='center',va='center',fontsize=6.6,color='white' if M[i,j]>35 else INK)
    a2.set_xticks(range(len(sites))); a2.set_xticklabels([SN[s] for s in sites],rotation=40,ha='right')
    a2.set_yticks(range(3)); a2.set_yticklabels(modes)
    for s in a2.spines.values(): s.set_visible(False)
    a2.set_title('b  Missed decidable lesions (%), held-out site',loc='left',fontsize=7.5); a2.tick_params(length=0)
    fig.tight_layout(); fig.savefig(O+'s1_lesions_plus.pdf',bbox_inches='tight'); fig.savefig(O+'s1_lesions_plus.png',dpi=200,bbox_inches='tight'); plt.close(fig)
    print('S0+ LOSO miss by site\n', pd.DataFrame(M,index=sites,columns=modes).round(1))
LC=L+'learning_curve/auc_runs.csv'
if os.path.exists(LC):
    a=pd.read_csv(LC); s=a.groupby(['version','scheme','mode','frac']).agg(n=('n_train','mean'),m=('auc','mean'),sd=('auc','std')).reset_index()
    fig,axs=plt.subplots(1,4,figsize=(7.0,2.2),sharey=True)
    for ax,(ver,sch,tt) in zip(axs,[('S0','scan','a  S0, 5-fold by scan'),('SA','scan','b  SA, 5-fold by scan'),('S0','site','c  S0, site held out'),('SA','site','d  SA, site held out')]):
        for m in ['BP','BP+VT','VT']:
            r=s[(s.version==ver)&(s.scheme==sch)&(s['mode']==m)].sort_values('frac')
            ax.errorbar(r.n,r.m,yerr=r.sd.fillna(0),color=MC[m],lw=1.3,marker='o',ms=3,capsize=1.5,elinewidth=0.6,label=m)
        ax.set_xscale('log',base=2); ax.set_xticks([75,150,300]); ax.set_xticklabels(['75','150','300'])
        ax.grid(axis='y',color='#eceef1',lw=0.5); ax.set_axisbelow(True); ax.set_title(tt,loc='left',fontsize=7.2)
    axs[0].set_ylabel('Within-site AUC'); axs[1].set_xlabel('Training tumour scans (development sample, log scale)',fontsize=7,x=1.1)
    fig.legend(handles=[Line2D([],[],color=MC[m],lw=1.4,marker='o',ms=3,label=m) for m in ['BP','BP+VT','VT']],loc='lower center',ncol=3,frameon=False,fontsize=6.5,bbox_to_anchor=(0.5,-0.04))
    fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig(O+'s1_learning_curve.pdf',bbox_inches='tight'); fig.savefig(O+'s1_learning_curve.png',dpi=200,bbox_inches='tight'); plt.close(fig)
