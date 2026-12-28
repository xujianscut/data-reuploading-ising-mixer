import numpy as np,os,json,warnings; from common import *; warnings.filterwarnings('ignore')
n=12; N=1<<n; idx=np.arange(N); Z=np.array([1-2*((idx>>(n-1-w))&1) for w in range(n)],dtype=np.float32).T
pc=np.array([bin(i).count('1') for i in range(N)]); P=[(i,j) for i in range(n) for j in range(i+1,n)]
def weights(L,fixed,rng):
    enc,rot=rng.uniform(0,2*np.pi,(2,L,n)); psi=np.zeros((N,N),np.complex64); psi[:,0]=1
    for l in range(L):
        for w in range(n):
            v=psi.reshape(N,1<<w,2,-1); a=v[:,:,0].copy(); b=v[:,:,1].copy(); v[:,:,0]=(a+b)/2**.5; v[:,:,1]=(a-b)/2**.5
        g=np.full(len(P),np.pi/2) if fixed else rng.uniform(0,2*np.pi,len(P))
        psi*=np.exp(-.5j*((Z*enc[l].astype(np.float32))@Z.T))
        psi*=np.exp(-.5j*sum(t*Z[:,i]*Z[:,j] for t,(i,j) in zip(g,P)))[None]
        for w in range(n):
            c,s=np.float32(np.cos(rot[l,w]/2)),np.float32(np.sin(rot[l,w]/2))
            v=psi.reshape(N,1<<w,2,-1); a=v[:,:,0].copy(); b=v[:,:,1].copy(); v[:,:,0]=c*a-s*b; v[:,:,1]=s*a+c*b
    f=((np.abs(psi)**2)@Z).T.astype(np.float64)
    for w in range(n):
        v=f.reshape(n,1<<w,2,-1); a=v[:,:,0].copy(); b=v[:,:,1].copy(); v[:,:,0]=a+b; v[:,:,1]=a-b
    f/=N; return np.array([(f[:,pc==d]**2).sum()/n for d in range(n+1)])
c=HERE+'selection.json'
if not os.path.exists(c):
    rng=np.random.default_rng(0); R=10
    out={k:np.mean([weights(L,fx,rng) for _ in range(R)],0).tolist() for k,L,fx in [('rand3',3,False),('cl3',3,True),('cl4',4,True)]}; json.dump(out,open(c,'w'))
o=json.load(open(c)); [print(k,np.array2string(np.array(v),precision=1)) for k,v in o.items()]
fig,ax=plt.subplots(figsize=(4.4,2.75)); x0=np.arange(1,13); fl=1e-18
for k,col,m,l in [('rand3',GREY,'^','random couplings, $L=3$'),('cl3',BLUE,'o',r'$\gamma=\pi/2$, $L=3$'),('cl4',ORANGE,'s',r'$\gamma=\pi/2$, $L=4$')]:
    x=x0+{'rand3':0,'cl3':-.13,'cl4':.13}[k]; y=np.array(o[k])[1:13]; zero=(x0%2==1)&(x0>=3) if k=='cl3' else np.zeros(12,bool)   # zeros proved by Prop. 1(b)
    assert (y[zero]<1e-13).all() and (y[~zero]>1e-14).all()
    ax.plot(x[~zero],y[~zero],ls='none' if k=='cl3' else '-',lw=1,color=col,marker=m,label=l,mec='white',mew=.4)
    if zero.any(): ax.plot(x[zero],np.full(zero.sum(),fl),ls='none',marker=m,mfc='white',mec=col,mew=1)
ax.set_yscale('log'); ax.set_ylim(3e-19,3e0); ax.axhline(fl,color=GREY,lw=.6,ls=':'); ax.set_yticks([1e-18,1e-14,1e-10,1e-6,1e-2]); ax.set_yticklabels(['0','$10^{-14}$','$10^{-10}$','$10^{-6}$','$10^{-2}$']); ax.minorticks_off()
ax.set_xticks(x0); ax.set_xlabel('Fourier degree $|S|$'); ax.set_ylabel('Fourier weight'); ax.legend(loc='lower center',bbox_to_anchor=(.45,1.0),ncol=3,fontsize=8,columnspacing=1.0,handletextpad=.4,borderaxespad=.2); fig.tight_layout(); fig.savefig(OUT+'selection.pdf',bbox_inches='tight',pad_inches=.01)
