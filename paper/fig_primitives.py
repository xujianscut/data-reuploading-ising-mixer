import json,numpy as np; from common import *
d=json.load(open(HERE+'suite.json')); assert len(d)>=80
a=lambda m,k: np.array(d[f'{m}|{k}']['acc'])
fig,(A,B)=plt.subplots(1,2,figsize=(6.02,3.1),gridspec_kw=dict(width_ratios=[1,1.45]))
ks=[4,5,6]
fam=[('attention, 1 layer',BLUE,'s',['performer_block','poly_block','hot_block','attn1']),
     ('attention, 2 layers',ORANGE,'D',['deep_attn']),
     ('fixed token mixing (FNet)',AQUA,'v',['fnet']),
     ('multi-body, classical',YELLOW,'^',['mixer_s','tiny_mlp','hofm_all_r2']),
     ('multi-body, circuits',MAG,'o',['vqc_ring_L3','qha'])]
for lab,c,m,ms in fam:
    for i,x in enumerate(ms):
        last=i==len(ms)-1
        A.plot(ks,[a(x,k).mean() for k in ks],color=c,marker=m,lw=2.2 if x=='attn1' else 1.2,alpha=1 if last else .6,label=lab if last else None,mec='white',mew=.5,clip_on=False)
A.axhline(.5,ls='--',color=GREY,lw=.8); A.text(4,.51,'chance',color=GREY,fontsize=7.5)
A.set_xticks(ks); A.set_ylim(.45,1.03); A.set_xlabel('interaction order $k$'); A.set_ylabel('mean test accuracy'); A.set_title('(a) accuracy versus order',loc='left')
pos=[('softmax','attn1',0,BLUE,'s'),('Performer','performer_block',1,BLUE,'s'),('polynomial','poly_block',2,BLUE,'s'),('product','hot_block',3,BLUE,'s'),
('2-layer','deep_attn',4.5,ORANGE,'D'),('FNet','fnet',6,AQUA,'v'),('MLP-Mixer','mixer_s',7.5,YELLOW,'^'),('MLP','tiny_mlp',8.5,YELLOW,'^'),('HOFM','hofm_all_r2',9.5,YELLOW,'^'),
('VQC','vqc_ring_L3',11,MAG,'o'),('DRIM','qha',12,MAG,'o')]
off=np.linspace(-.28,.28,8)
for lab,x,p,c,m in pos:
    v=a(x,6); assert len(v)==8
    B.scatter(p+off,v,s=15,color=c,marker=m,edgecolor='white',linewidth=.4,zorder=3)
    B.text(p,1.045,f'{int((v>=.9).sum())}/8',ha='center',fontsize=7.5)
B.axhline(.5,ls='--',color=GREY,lw=.8); B.axhline(.9,ls=':',color=GREY,lw=.8)
B.set_xticks([p[2] for p in pos]); B.set_xticklabels([p[0] for p in pos],rotation=40,ha='right',rotation_mode='anchor'); B.grid(axis='x',visible=False)
B.set_ylim(.42,1.1); B.set_yticks([.5,.6,.7,.8,.9,1.]); B.set_ylabel('test accuracy'); B.set_title('(b) every seed at $k=6$',loc='left')
fig.tight_layout(rect=(0,.12,1,1)); h,l=A.get_legend_handles_labels(); fig.legend(h,l,ncol=3,loc='lower center',columnspacing=1.2,handletextpad=.4)
fig.savefig(OUT+'primitives.pdf',bbox_inches='tight',pad_inches=.01)
