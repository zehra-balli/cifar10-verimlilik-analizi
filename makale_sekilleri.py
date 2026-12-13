import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
d=pd.read_csv(sys.argv[1]); mj=json.load(open(sys.argv[2])); out=sys.argv[3]
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':11,'axes.titlesize':12,'axes.labelsize':12,
 'xtick.labelsize':11,'ytick.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,
 'axes.grid':True,'grid.color':'#dddddd','grid.linewidth':0.6,'axes.edgecolor':'#444444',
 'xtick.color':'#555555','ytick.color':'#555555','mathtext.fontset':'dejavuserif','legend.frameon':False})
M=['mlp','small_cnn','medium_cnn','deep_cnn']; N={'mlp':'MLP','small_cnn':'SmallCNN','medium_cnn':'MediumCNN','deep_cnn':'DeepCNN'}
C={'mlp':'#2b7de0','small_cnn':'#f0703a','medium_cnn':'#12b886','deep_cnn':'#f0a30a'}
MK={'mlp':'o','small_cnn':'s','medium_cnn':'^','deep_cnn':'D'}
d['inf_ms']=d.inf_time_s*1e3
g=d.groupby(['model','n_train']); mean=g.mean(numeric_only=True); std=g.std(numeric_only=True)
ns=[5000,12500,25000,50000]
def xfmt(ax):
    ax.set_xscale('log'); ax.xaxis.set_major_locator(FixedLocator(ns)); ax.xaxis.set_major_formatter(FixedFormatter(['5k','12.5k','25k','50k']))
    ax.xaxis.set_minor_locator(NullLocator()); ax.set_xlabel('Eğitim örneği sayısı $n$')
def line(ax,col,scale=1.0):
    for m in M:
        y=mean.loc[m][col].values*scale; e=std.loc[m][col].values*scale
        ax.errorbar(ns,y,yerr=e,color=C[m],marker=MK[m],ms=7,mec='white',mew=0.8,lw=1.6,capsize=2.5,label=N[m])
def two(fn,cols,titles,ylab,logy=(True,True),scales=(1,1),size=(5.4,3.27)):
    fig,axs=plt.subplots(1,2,figsize=size)
    for ax,c,t,ly,s in zip(axs,cols,titles,logy,scales):
        line(ax,c,s); xfmt(ax); ax.set_title(t); ax.set_ylabel(ylab)
        if ly: ax.set_yscale('log')
    h,l=axs[0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',ncol=4,fontsize=10.4,handletextpad=0.3,columnspacing=0.9,bbox_to_anchor=(0.5,1.0))
    fig.tight_layout(rect=(0,0,1,0.9),w_pad=1.0); fig.savefig(f'{out}/{fn}',dpi=200); plt.close(fig)
two('image1.png',['train_time_s','inf_time_s'],['(a) Eğitim (10 epok)','(b) Çıkarım (10.000 test)'],'Süre (s)')
two('image4.png',['train_energy_j','inf_energy_j'],['(a) Eğitim enerjisi','(b) Çıkarım enerjisi'],'Enerji (J)')
fig,axs=plt.subplots(1,2,figsize=(5.4,3.27))
for ax,c,t,yl in zip(axs,['f1','accuracy'],['(a) Makro F1','(b) Doğruluk'],['Makro F1','Doğruluk']):
    line(ax,c); xfmt(ax); ax.set_title(t); ax.set_ylabel(yl); ax.set_ylim(0.36,0.88)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=4,fontsize=10.4,handletextpad=0.3,columnspacing=0.9,bbox_to_anchor=(0.5,1.0))
fig.tight_layout(rect=(0,0,1,0.9),w_pad=1.0); fig.savefig(f'{out}/image5.png',dpi=200); plt.close(fig)
# Fig2: us/sample vs MAC
full=mean.xs(50000,level='n_train')
mac=np.array([mj[m]['macs_per_sample'] for m in M])/1e6
tr_us=np.array([full.loc[m,'train_time_s']/(50000*10)*1e6 for m in M])
inf_us=np.array([full.loc[m,'inf_time_s']/10000*1e6 for m in M])
fig,axs=plt.subplots(1,2,figsize=(5.4,3.27))
res={}
for ax,y,t,yl,key in zip(axs,[tr_us,inf_us],['(a) Eğitim','(b) Çıkarım'],['µs / örnek·epok','µs / görüntü'],['train','inf']):
    xx=np.geomspace(mac.min()*0.9,mac.max()*1.1,50)
    ax.plot(xx,y[0]*xx/mac[0],':',color='#555555',lw=1.3,label='Süre ∝ MAC')
    b,a=np.polyfit(np.log(mac),np.log(y),1); res[key]=b
    ax.plot(xx,np.exp(a)*xx**b,'-',color='#999999',lw=0.9,label=f'Uyum (eğim)')
    for i,m in enumerate(M): ax.scatter(mac[i],y[i],color=C[m],marker=MK[m],s=60,zorder=3,edgecolor='white',lw=0.6,label=N[m])
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(t+f' (eğim {b:.2f})'.replace('.',',')); ax.set_ylabel(yl); ax.set_xlabel('MAC / örnek (milyon)')
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=3,fontsize=9.6,handletextpad=0.3,columnspacing=0.8,bbox_to_anchor=(0.5,1.01))
fig.tight_layout(rect=(0,0,1,0.85),w_pad=1.0); fig.savefig(f'{out}/image2.png',dpi=200); plt.close(fig)
print('slopes',res, 'tr_us',tr_us,'inf_us',inf_us)
# Fig3: (a) measured vs theory VRAM bars, (b) RAM vs n
fig,axs=plt.subplots(1,2,figsize=(5.4,3.27))
ax=axs[0]; x=np.arange(4); w=0.2
mtr=[full.loc[m,'train_vram_model_mb'] for m in M]; minf=[full.loc[m,'inf_vram_model_mb'] for m in M]
ttr=[mj[m]['theory_train_vram_mb'] for m in M]; tinf=[mj[m]['theory_inf_vram_mb'] for m in M]
ax.bar(x-1.5*w,mtr,w,color='#2b7de0',label='Eğitim ölçülen'); ax.bar(x-0.5*w,ttr,w,color='#9cc4f2',label='Eğitim teorik')
ax.bar(x+0.5*w,minf,w,color='#f0703a',label='Çıkarım ölçülen'); ax.bar(x+1.5*w,tinf,w,color='#f7bfa3',label='Çıkarım teorik')
ax.set_yscale('log'); ax.set_xticks(x); ax.set_xticklabels(['MLP','Small','Med.','Deep'],fontsize=10.2); ax.set_ylabel('Model VRAM (MB)'); ax.set_title('(a) VRAM: ölçülen / teorik')
ax.grid(axis='x',visible=False); 
ax2=axs[1]; line(ax2,'train_ram_mb',1/1000); xfmt(ax2); ax2.set_ylim(0,3); ax2.set_ylabel('Tepe RAM (GB)'); ax2.set_title('(b) Tepe RAM (eğitim)')
ax2.text(0.5,0.4,'tüm modellerde ≈2,40 GB\n(süreç geneli: veri seti + çerçeve)',transform=ax2.transAxes,ha='center',fontsize=9.1,color='#555555')
h,l=ax.get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=4,fontsize=8.7,handletextpad=0.3,columnspacing=0.7,bbox_to_anchor=(0.5,1.0),handlelength=1.2)
fig.tight_layout(rect=(0,0,1,0.9),w_pad=1.0); fig.savefig(f'{out}/image3.png',dpi=200); plt.close(fig)
# Fig6: pareto
pts=[]
fig,ax=plt.subplots(figsize=(5.3,3.67))
for m in M:
    x=mean.loc[m]['train_energy_j'].values; y=mean.loc[m]['f1'].values; e=std.loc[m]['f1'].values
    ax.errorbar(x,y,yerr=e,color=C[m],marker=MK[m],ms=7,mec='white',mew=0.8,lw=1.6,capsize=2.5,label=N[m])
    pts+= [(xi,yi,m,n) for xi,yi,n in zip(x,y,ns)]
pts.sort(); fr=[]; best=-1
for p in pts:
    if p[1]>best: fr.append(p); best=p[1]
ax.plot([p[0] for p in fr],[p[1] for p in fr],'--',color='#444444',lw=1.1,label='Pareto sınırı',zorder=1)
ax.set_xscale('log'); ax.set_xlabel('Eğitim enerjisi (J, log)'); ax.set_ylabel('Makro F1'); ax.set_xlim(35,7e4); ax.set_ylim(0.36,0.89)
ax.text(0.03,0.95,'Noktalar soldan sağa: $n$ = 5k, 12.5k, 25k, 50k',transform=ax.transAxes,fontsize=9.1,color='#666666',va='top')
ax.legend(loc='lower right',fontsize=9.9)
fig.tight_layout(); fig.savefig(f'{out}/image6.png',dpi=200); plt.close(fig)
print('pareto',[(round(p[0]),round(p[1],3),p[2],p[3]) for p in fr])
# combined time+energy 2x2
fig,axs=plt.subplots(2,2,figsize=(5.4,5.3))
for ax,c,t,yl in zip(axs.flat,['train_time_s','inf_time_s','train_energy_j','inf_energy_j'],['(a) Eğitim süresi','(b) Çıkarım süresi','(c) Eğitim enerjisi','(d) Çıkarım enerjisi'],['Süre (s)','Süre (s)','Enerji (J)','Enerji (J)']):
    line(ax,c); xfmt(ax); ax.set_title(t); ax.set_ylabel(yl); ax.set_yscale('log')
for ax in axs[0]: ax.set_xlabel('')
h,l=axs[0,0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=4,fontsize=10.4,handletextpad=0.3,columnspacing=0.9,bbox_to_anchor=(0.5,1.0))
fig.tight_layout(rect=(0,0,1,0.95),w_pad=1.0,h_pad=0.8); fig.savefig(f'{out}/image1.png',dpi=200); plt.close(fig)
# combined F1 + pareto 1x2 (overwrites image5)
fig,axs=plt.subplots(1,2,figsize=(5.4,3.27))
ax=axs[0]; line(ax,'f1'); xfmt(ax); ax.set_title('(a) F1 – veri boyutu'); ax.set_ylabel('Makro F1'); ax.set_ylim(0.36,0.88)
ax=axs[1]
for m in M:
    x=mean.loc[m]['train_energy_j'].values; y=mean.loc[m]['f1'].values; e=std.loc[m]['f1'].values
    ax.errorbar(x,y,yerr=e,color=C[m],marker=MK[m],ms=7,mec='white',mew=0.8,lw=1.6,capsize=2.5)
ax.plot([p[0] for p in fr],[p[1] for p in fr],'--',color='#444444',lw=1.1,label='Pareto',zorder=1)
ax.set_xscale('log'); ax.set_xlabel('Eğitim enerjisi (J)'); ax.set_ylim(0.36,0.88); ax.set_xlim(35,7e4)
ax.set_title('(b) F1 – enerji'); ax.legend(loc='lower right',fontsize=9.5)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=4,fontsize=10.4,handletextpad=0.3,columnspacing=0.9,bbox_to_anchor=(0.5,1.0))
fig.tight_layout(rect=(0,0,1,0.9),w_pad=1.0); fig.savefig(f'{out}/image5.png',dpi=200); plt.close(fig)
