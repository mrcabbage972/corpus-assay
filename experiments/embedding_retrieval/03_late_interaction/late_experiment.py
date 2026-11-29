#!/usr/bin/env python3
"""Synthetic-only controlled late interaction experiment."""
import argparse, hashlib, json, time, math
from pathlib import Path
import generator as gen
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score
HASH=8192

def hashid(s): return int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),'little')%(HASH-1)+1

def prepare(records):
    texts,anchors,pos,neg=gen.flatten(records)
    tok=[gen.TOK.findall(s.lower()) for s in texts]
    vocab={s:i+1 for i,s in enumerate(sorted(set(w for t in tok for w in t)))}
    mat=np.zeros((len(tok),max(map(len,tok))),dtype=np.int64); fs=[]
    for s in vocab:
        t='^'+s+'$'; fs.append([hashid('w:'+s)]+[hashid('c:'+t[i:i+3]) for i in range(len(t)-2)])
    feats=np.zeros((len(vocab)+1,max(map(len,fs))),dtype=np.int64)
    for i,r in enumerate(fs,1): feats[i,:len(r)]=r
    for i,r in enumerate(tok): mat[i,:len(r)]=[vocab[w] for w in r]
    return dict(texts=texts,anchors=anchors,pos=pos,neg=neg,x=torch.from_numpy(mat),features=torch.from_numpy(feats))

class Model(nn.Module):
    def __init__(self,name,d):
        super().__init__(); self.name=name; self.d=d
        self.emb=nn.Embedding(HASH,d,padding_idx=0); nn.init.normal_(self.emb.weight,std=.12)
        with torch.no_grad(): self.emb.weight[0].zero_()
        self.context='conv' in name or name=='cross'
        if self.context:
            self.conv=nn.ModuleList([nn.Conv1d(d,d,5,padding=2) for _ in range(2)])
            self.norm=nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        if name=='cross':
            self.inter=nn.Sequential(nn.Linear(4*d,d*2),nn.GELU(),nn.Linear(d*2,d))
            self.readout=nn.Sequential(nn.Linear(4*d+2,d*2),nn.GELU(),nn.Linear(d*2,1))
        self.bias=nn.Parameter(torch.tensor(-3.)); self.logscale=nn.Parameter(torch.tensor(math.log(8.)))
    def encode(self,ids,features):
        mask=ids.ne(0); m=mask.unsqueeze(-1)
        table=self.emb(features).sum(-2)/features.ne(0).sum(-1).clamp_min(1).sqrt().unsqueeze(-1)
        z=table[ids]*m
        if self.context:
            for conv,norm in zip(self.conv,self.norm): z=norm(z+F.gelu(conv(z.transpose(1,2)).transpose(1,2)))*m
        if self.name.endswith('pool'): return F.normalize(z.sum(1),dim=-1),mask
        return F.normalize(z,dim=-1)*m,mask
    def score(self,q,d,qm,dm):
        if self.name.endswith('pool'): return (q*d).sum(-1)
        m=q@d.transpose(-1,-2)
        f=(m.masked_fill(~dm.unsqueeze(-2),-1e4).amax(-1)*qm).sum(-1)/qm.sum(-1).clamp_min(1)
        if self.name!='cross': return f
        r=(m.masked_fill(~qm.unsqueeze(-1),-1e4).amax(-2)*dm).sum(-1)/dm.sum(-1).clamp_min(1)
        qa=torch.softmax((m*8).masked_fill(~dm.unsqueeze(-2),-1e4),-1)@d
        da=torch.softmax((m.transpose(-1,-2)*8).masked_fill(~qm.unsqueeze(-2),-1e4),-1)@q
        qi=self.inter(torch.cat([q,qa,q-qa,q*qa],-1)); di=self.inter(torch.cat([d,da,d-da,d*da],-1))
        def agg(v,mask): return torch.cat([(v*mask.unsqueeze(-1)).sum(-2)/mask.sum(-1,keepdim=True),v.masked_fill(~mask.unsqueeze(-1),-1e4).amax(-2)],-1)
        return self.readout(torch.cat([agg(qi,qm),agg(di,dm),f[:,None],r[:,None]],-1)).squeeze(-1)

def train(data,name,seed,args):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); model=Model(name,args.dim); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.001)
    pairs=np.array([(p[0],p[1]) for p in data['pos']]); negs={}
    for n in data['neg']: negs.setdefault(n[-1],[]).append(n[1])
    hist=[]; t0=time.perf_counter(); x=data['x']; f=data['features']; bsz=args.batch
    for ep in range(args.epochs):
        losses=[]; margins=[]
        for batch in np.array_split(rng.permutation(len(pairs)),math.ceil(len(pairs)/bsz)):
            a,p=pairs[batch].T; b=len(a); hs=np.array([rng.choice(negs[int(j)],2,replace=False) for j in p]); nr=data['anchors'][rng.integers(0,len(data['anchors']),b)]
            nr=np.where(nr==a,data['anchors'][(np.searchsorted(data['anchors'],nr)+1)%len(data['anchors'])],nr)
            ix=np.column_stack([a,p,hs,nr]); z,m=model.encode(x[ix.ravel()],f); z=z.reshape(b,5,*z.shape[1:]); m=m.reshape(b,5,-1)
            q=z[:,:1].expand(-1,4,*([-1]*(z.ndim-2))).flatten(0,1); d=z[:,1:].flatten(0,1)
            qm=m[:,:1].expand(-1,4,-1).flatten(0,1); dm=m[:,1:].flatten(0,1)
            s=model.score(q,d,qm,dm).reshape(b,4); scale=model.logscale.exp().clamp(1,50); logits=s*scale+model.bias
            labels=torch.zeros_like(logits); labels[:,0]=1
            loss=F.binary_cross_entropy_with_logits(logits,labels)+F.cross_entropy(s*scale,torch.zeros(b,dtype=torch.long))
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
            losses.append(float(loss.detach())); margins.append(float((s[:,0]-s[:,1:3].mean(1)).detach().mean()))
        row=dict(epoch=ep+1,loss=float(np.mean(losses)),hard_margin=float(np.mean(margins)),elapsed_s=time.perf_counter()-t0); hist.append(row); print(name,seed,row,flush=True)
    return model,hist

@torch.no_grad()
def encode(model,data):
    model.eval(); z=[]; masks=[]
    for ids in data['x'].split(512):
        v,m=model.encode(ids,data['features']); z.append(v); masks.append(m)
    return torch.cat(z),torch.cat(masks)

@torch.no_grad()
def pair_scores(model,enc,pairs,method):
    z,m=enc; arr=np.array([(p[0],p[1]) for p in pairs]); scores=[]
    for batch in torch.from_numpy(arr).split(256):
        a,b=batch.T; q,d=z[a],z[b]; qm,dm=m[a],m[b]
        if method=='native': s=model.score(q,d,qm,dm).numpy()
        elif method=='symmetric': s=(.5*(model.score(q,d,qm,dm)+model.score(d,q,dm,qm))).numpy()
        elif method=='assignment':
            sim=(q@d.transpose(-1,-2)).numpy(); s=[]
            for mat,l,r in zip(sim,qm.sum(-1).tolist(),dm.sum(-1).tolist()):
                mat=np.pad(mat[:l,:r],((0,0),(0,l)),constant_values=0)
                ii,jj=linear_sum_assignment(mat,maximize=True); s.append(mat[ii,jj].sum()/l)
            s=np.asarray(s,dtype=np.float32)
        else: raise ValueError(method)
        scores.append(s)
    return np.concatenate(scores)

def cutoff(ns,alpha): return float(np.nextafter(np.sort(ns)[::-1][int(alpha*len(ns))],np.float32(np.inf),dtype=np.float32))
def metrics(ps,ns,data,thresholds):
    nk=np.array([n[2] for n in data['neg']]); fams=np.array([p[3] for p in data['pos']]); nfam=np.array([n[3] for n in data['neg']]); pm={p[1]:s for p,s in zip(data['pos'],ps)}; margins=np.array([pm[n[-1]]-s for n,s in zip(data['neg'],ns)])
    out=dict(auc=float(roc_auc_score(np.r_[np.ones(len(ps)),np.zeros(len(ns))],np.r_[ps,ns])),positive_mean=float(ps.mean()),negative_mean=float(ns.mean()),matched={k:dict(win=float(np.mean(margins[nk==k]>1e-6)),tie=float(np.mean(np.abs(margins[nk==k])<=1e-6)),margin=float(margins[nk==k].mean())) for k in sorted(set(nk))},thresholds={})
    for k,t in thresholds.items():
        out['thresholds'][k]=dict(threshold=t,recall=float(np.mean(ps>=t)),fpr=float(np.mean(ns>=t)),fpr_by_kind={v:float(np.mean(ns[nk==v]>=t)) for v in sorted(set(nk))},family={v:dict(recall=float(np.mean(ps[fams==v]>=t)),fpr=float(np.mean(ns[nfam==v]>=t))) for v in sorted(set(fams))})
    return out

@torch.no_grad()
def retrieval(model,enc,data):
    z,m=enc; anchors=data['anchors']; lookup={a:i for i,a in enumerate(anchors)}; qs=np.array([p[1] for p in data['pos']]); origins=np.array([lookup[p[0]] for p in data['pos']]); a=z[anchors]; am=m[anchors]; ranks=[]; start=time.perf_counter()
    if model.name.endswith('pool'):
        scores=z[qs]@a.T; own=scores[torch.arange(len(qs)),origins]; ranks=(scores>=own[:,None]-1e-6).sum(1).numpy()
    else:
        n,la,dim=a.shape; ad=a.reshape(n*la,dim); am=am[:,None,:]; an=am.sum(-1).clamp_min(1)
        for i in range(0,len(qs),8):
            q=z[qs[i:i+8]]; qm=m[qs[i:i+8]]; b,ld,_=q.shape
            sim=(ad@q.reshape(b*ld,dim).T).reshape(n,la,b,ld).permute(0,2,1,3)
            mx=sim.masked_fill(~qm[None,:,None,:],-1e4).amax(-1); s=((mx*am).sum(-1)/an).T
            own=s[torch.arange(b),origins[i:i+b]]; ranks.extend((s>=own[:,None]-1e-6).sum(-1).tolist())
        ranks=np.asarray(ranks)
    return dict(top1=float(np.mean(ranks<=1)),top10=float(np.mean(ranks<=10)),mrr=float(np.mean(1/ranks)),seconds=time.perf_counter()-start,nitems=len(anchors),queries=len(qs))

@torch.no_grad()
def timing(model,data):
    torch.set_num_threads(1); x=data['x'][:2048]; f=data['features']; z,m=encode(model,data); a,b=np.array([(p[0],p[1]) for p in data['pos'][:2048]]).T; ts=[]; ps=[]
    for _ in range(3):
        t=time.perf_counter()
        for ids in x.split(128): model.encode(ids,f)
        ts.append((time.perf_counter()-t)*1e6/len(x)); t=time.perf_counter()
        for ids in np.array_split(np.arange(len(a)),max(1,math.ceil(len(a)/128))): model.score(z[a[ids]],z[b[ids]],m[a[ids]],m[b[ids]])
        ps.append((time.perf_counter()-t)*1e6/len(a))
    torch.set_num_threads(4); return dict(encode_us_per_doc=float(np.median(ts)),score_us_per_pair=float(np.median(ps)),batch=128,threads=1)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=8131); p.add_argument('--model-seeds',type=int,nargs='+',default=[17]); p.add_argument('--epochs',type=int,default=8); p.add_argument('--batch',type=int,default=128); p.add_argument('--dim',type=int,default=32); p.add_argument('--lr',type=float,default=.005); p.add_argument('--train-per-family',type=int,default=250); p.add_argument('--dev-per-family',type=int,default=120); p.add_argument('--models',nargs='+',default=['word_pool','word_maxsim','conv_pool','conv_maxsim','cross']); p.add_argument('--out',default='results.json'); p.add_argument('--retrieval',action='store_true'); args=p.parse_args(); torch.set_num_threads(4); torch.set_num_interop_threads(1)
    raw,assignment=gen.generate(args.seed,args.train_per_family,args.dev_per_family,True); data={k:prepare(v) for k,v in raw.items()}; out=Path(args.out)
    res=dict(config=vars(args),dataset_sha256=hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest(),family_split=assignment,counts={k:dict(items=len(v['anchors']),positive=len(v['pos']),negative=len(v['neg'])) for k,v in data.items()},results={})
    print('dataset',res['dataset_sha256'],res['counts'],flush=True)
    for name in args.models:
        for seed in args.model_seeds:
            model,hist=train(data['train'],name,seed,args); en={k:encode(model,data[k]) for k in ('calibration','development')}; methods=['native']+(['symmetric','assignment'] if name=='conv_maxsim' else [])
            row=dict(params=sum(p.numel() for p in model.parameters()),history=hist,methods={})
            for method in methods:
                scores={k:(pair_scores(model,en[k],data[k]['pos'],method),pair_scores(model,en[k],data[k]['neg'],method)) for k in en}; pc,nc=scores['calibration']; th={'fpr_0.5pct':cutoff(nc,.005),'fpr_5pct':cutoff(nc,.05),'recall_98pct':float(np.sort(pc)[int(.02*len(pc))])}; r={k:metrics(*scores[k],data[k],th) for k in en}; row['methods'][method]=r; d=r['development']; print('METRICS',name,seed,method,'auc',d['auc'],'thresholds',[(k,v['recall'],v['fpr']) for k,v in d['thresholds'].items()],'matched',[(k,v['win'],v['tie']) for k,v in d['matched'].items()],flush=True)
            row['timing']=timing(model,data['development']); res['results'][f'{name}_{seed}']=row; out.write_text(json.dumps(res,indent=2)); print('saved',name,seed,row['timing'],flush=True)
            if args.retrieval and name!='cross':
                row['retrieval']=retrieval(model,en['development'],data['development']); out.write_text(json.dumps(res,indent=2)); print('retrieval',name,seed,row['retrieval'],flush=True)
    print('done',flush=True)
if __name__=='__main__': main()
