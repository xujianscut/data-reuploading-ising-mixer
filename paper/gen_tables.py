"""Suite table and per-seed table, from the merged raw records (suite.json)."""
import json,os,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))+'/'
d=json.load(open(HERE+'suite.json'))
G=[('Attention (pairwise or kernelized scores, value average)',[('attn1','softmax, 1 layer, width tuned'),('performer_block','Performer (linear) attention'),('poly_block','polynomial-kernel attention'),('hot_block','higher-order (HOT-style) attention'),('performer','Performer, mixing layer only'),('polyattn','polynomial kernel, mixing layer only'),('hotattn','HOT-style, mixing layer only'),('deep_attn','softmax, 2-layer Transformer')]),
('Token mixers without attention scores',[('fnet','FNet (fixed Fourier mixing)'),('mixer_s','MLP-Mixer (learned token MLP)')]),
('Dense and explicit high-order classical models',[('tiny_mlp','MLP, 1 hidden layer'),('mlp3','MLP, 3 hidden layers'),('hofm_d6only_r1','HOFM, degree 6 only, rank 1'),('hofm_all_r1','HOFM, degrees 2--6, rank 1'),('hofm_all_r2','HOFM, degrees 2--6, rank 2'),('hofm_all_r8','HOFM, degrees 2--6, rank 8')]),
('Circuits (data re-uploading and entangler)',[('vqc_ring_L3','generic circuit, CNOT ring, $L=3$'),('vqc_all_L3','generic circuit, CNOT all-to-all, $L=3$'),('vqc_ring_L8','generic circuit, CNOT ring, $L=8$'),('qha_frozenzz','DRIM, couplings frozen at random'),('qha_cz',r'DRIM, couplings fixed to $\pi/2$'),('qha','DRIM')])]
def f2(x): return f'{x:.2f}'
t1=[];t2=[];cnt=0
for gi,(g,ms) in enumerate(G):
    if gi: t1.append(r'\colrule')
    t1.append(r'\multicolumn{5}{l}{\emph{%s}}\\'%g)
    for m,l in ms:
        cnt+=1; cells=[];ps=set()
        for k in (4,5,6):
            e=d.get(f'{m}|{k}')
            if e is None: cells.append('---'); assert m=='hofm_d6only_r1'; continue
            v=np.array(e['acc']); assert len(v)==8; ps.add(e['params'])
            cells.append(f'${v.mean():.2f}\\pm{v.std():.2f}$ ({int((v>=.9).sum())})')
            cfg,lr,ep=e['cfg']; extra=f", init {cfg.split('_i')[1]}" if m.startswith('hofm') else ''
            t2.append(f'{l} & {k} & {lr*1e3:g}, {ep}{extra} & {e["ntot"]} & '+' & '.join(f2(x) for x in v)+r' \\')
        assert len(ps)==1,(m,ps)
        t1.append(f'\\quad {l} & {ps.pop()} & '+' & '.join(cells)+r' \\')
assert cnt==22
open(HERE+'suite_rows.tex','w').write('\n'.join(t1)); open(HERE+'perseed_rows.tex','w').write('\n'.join(t2)); print(cnt,len(t2))
