import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D='/mnt/user-data/uploads/PanCIA_outputs/ledger/decision_s1/paper_figdata/'; O='/home/claude/paperfigs/'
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
       ('location / graph without host category and W','Location / graph w/o host cat. and W'),('fragment group','Fragment group')]
fig,ax=plt.subplots(figsize=(3.45,2.9))
y=np.arange(len(order))[::-1]
for j,(rows,col,lab) in enumerate([('all candidates','#3b6ea5','All candidates'),('true tumours only','#a9c4e2','True tumours only')]):
    v=[p[(p.rows==rows)&(p.group==g)].macro_auc.item() for g,_ in order]
    ax.barh(y+(0.19 if j==0 else -0.19),v,height=0.36,color=col,label=lab,edgecolor='white',linewidth=0.5)
    if j==0:
        for yy,vv in zip(y,v): ax.text(vv+0.005,yy+0.19,f'{vv:.2f}',va='center',fontsize=6.3,color=INK)
ax.set_yticks(y); ax.set_yticklabels([l for _,l in order])
ax.get_yticklabels()[0].set_color('#b03a2e'); ax.get_yticklabels()[0].set_text('Acquisition protocol (shortcut)')
ax.set_yticklabels([l for _,l in order[:0]]+['Acquisition protocol (shortcut)']+[l for _,l in order[1:]]); ax.get_yticklabels()[0].set_color('#b03a2e')
ax.axvline(0.5,color=GREY,lw=0.7,ls=(0,(3,2))); ax.text(0.505,y[-1]-0.75,'chance',fontsize=6.3,color=GREY)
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
