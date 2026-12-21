import json,glob,collections,numpy as np; from common import *
R=RES+'ablation/'
def load(pat,key,sel=lambda r:True):
    d=collections.defaultdict(list); fs=glob.glob(R+pat); assert fs,pat
    for f in fs:
        for l in open(f):
            r=json.loads(l)
            if r['model']=='quantum' and sel(r): d[key(f,r)].append(r['best_acc'])
    return d
def draw(ax,d,c,m,lab,jit=0):
    xs=sorted(d); y=np.array([np.mean(d[x]) for x in xs]); lo=np.array([min(d[x]) for x in xs]); hi=np.array([max(d[x]) for x in xs])
    ax.errorbar(np.array(xs)+jit,y,yerr=[y-lo,hi-y],color=c,marker=m,label=lab,capsize=2,elinewidth=.9,mec='white',mew=.5)
fig,ax=plt.subplots(2,3,figsize=(7.0,4.1)); ax=ax.ravel()
g=load('grid_n*.jsonl',lambda f,r:(r['n'],r['k'])); n14=load('nscan_n14.jsonl',lambda f,r:r['n'])
for k,c,m,j in [(3,BLUE,'o',-.08),(4,ORANGE,'s',0),(5,AQUA,'D',.08)]:
    d={n:v for (n,kk),v in g.items() if kk==k}
    if k==3: d[14]=n14[14]
    assert all(len(v)==3 for v in d.values()); draw(ax[0],d,c,m,f'$k={k}$',j)
ax[0].set_xticks([8,10,12,14]); ax[0].set_xlabel('sequence length $n$'); ax[0].set_title('(a) sequence length',loc='left'); ax[0].legend(loc=(.62,.22))
d=load('depth_L*.jsonl',lambda f,r:int(f.split('_L')[1][0])); draw(ax[1],d,BLUE,'o',None); ax[1].set_xticks([1,2,3,4]); ax[1].set_xlabel('number of blocks $L$'); ax[1].set_title('(b) depth, $k=4$',loc='left')
s=json.load(open(HERE+'suite.json')); on={k:s[f'qha|{k}']['acc'] for k in (3,4,5,6)}; on[2]=load('main_k2.jsonl',lambda f,r:r['k'])[2]
draw(ax[2],on,BLUE,'o','with $R_{ZZ}$'); draw(ax[2],load('noent_all.jsonl',lambda f,r:r['k']),ORANGE,'s','without $R_{ZZ}$'); ax[2].set_xlabel('interaction order $k$'); ax[2].set_title('(c) entangler',loc='left'); ax[2].legend(loc='center right'); ax[2].set_xticks([2,3,4,5,6])
d=load('sample_nt*.jsonl',lambda f,r:int(f.split('_nt')[1].split('.')[0])); draw(ax[3],d,BLUE,'o',None); ax[3].set_xlabel('training-set size'); ax[3].set_title('(d) sample size, $k=3$',loc='left')
for i in (0,1,2,3): ax[i].set_ylim(.42,1.04); ax[i].axhline(.5,ls='--',color=GREY,lw=.8); ax[i].set_ylabel('test accuracy')
gv=collections.defaultdict(list)
for l in open(R+'gradvar_bf.jsonl'):
    r=json.loads(l)
    if 'fit' not in r: gv[r['entangler']].append((r['n'],r['var']))
for e,c,m,lab in [('ring',AQUA,'D','ring'),('butterfly',ORANGE,'s','butterfly'),('all',BLUE,'o','all-to-all')]:
    x,y=zip(*sorted(gv[e])); assert len(x)==5; ax[4].semilogy(x,y,color=c,marker=m,label=lab,mec='white',mew=.5)
ax[4].set_xlabel('number of qubits $n$'); ax[4].set_ylabel(r'Var$[\partial_\theta\langle Z_1\rangle]$'); ax[4].set_title('(e) gradient variance',loc='left'); ax[4].legend(loc='lower left'); ax[4].set_xticks([4,6,8,10,12])
p=sorted((r['p'],r['acc']) for r in map(json.loads,open(R+'noise_sweep.jsonl'))); x,y=zip(*p); ax[5].plot(x,y,color=BLUE,marker='o',mec='white',mew=.5); ax[5].axhline(.5,ls='--',color=GREY,lw=.8); ax[5].set_ylim(.42,1.04)
ax[5].set_xlabel('depolarizing probability $p$'); ax[5].set_ylabel('test accuracy'); ax[5].set_title('(f) gate noise, $n=8$, $k=3$',loc='left')
fig.tight_layout(); fig.savefig(OUT+'ablation.pdf')
