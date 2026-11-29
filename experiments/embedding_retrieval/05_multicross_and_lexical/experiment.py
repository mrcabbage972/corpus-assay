"""Development-only progressive multi-vector ablation. No external datasets/models."""
import argparse,json,hashlib,time,math,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.preprocessing import normalize
import synth as gen
import old

class Model(nn.Module):
    def __init__(self,name,d):
        super().__init__(); self.name=name;self.d=d
        self.emb=nn.Embedding(old.HASH,d,padding_idx=0); nn.init.normal_(self.emb.weight,std=.12)
        with torch.no_grad():self.emb.weight[0].zero_()
        if name!='word':
            self.conv=nn.ModuleList([nn.Conv1d(d,d,5,padding=2) for _ in range(2)])
            self.norm=nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        if name.startswith('multi'):
            self.k=int(name.split('_')[-1]) if name.split('_')[-1].isdigit() else 4
            self.head_queries=nn.Parameter(torch.randn(self.k,d))
        if name=='cross' or name.startswith('multicross'):
            self.inter=nn.Sequential(nn.Linear(4*d,d),nn.GELU(),nn.Linear(d,d))
            self.head=nn.Sequential(nn.Linear(4*d+4,2*d),nn.GELU(),nn.Linear(2*d,1))
        self.bias=nn.Parameter(torch.tensor(-3.));self.logscale=nn.Parameter(torch.tensor(math.log(8.)))
    def base(self,ids,features):
        m=ids.ne(0); table=self.emb(features).sum(-2)/features.ne(0).sum(-1).clamp_min(1).sqrt().unsqueeze(-1)
        raw=table[ids]*m.unsqueeze(-1);return raw,m
    def pool(self,raw,m):
        if not self.name.startswith('multi'):return F.normalize(raw.sum(1),dim=-1)
        logits=(F.normalize(raw,dim=-1)@F.normalize(self.head_queries,dim=-1).T)*6
        w=torch.softmax(logits.masked_fill(~m.unsqueeze(-1),-1e4),dim=1)
        return F.normalize(w.transpose(1,2)@raw,dim=-1)
    def coarse_pair(self,q,d):
        if not self.name.startswith('multi'):return (q*d).sum(-1)
        return (q@d.transpose(-1,-2)).amax(-1).mean(-1)
    def coarse_all(self,q,d):
        if not self.name.startswith('multi'):return q@d.T
        b,k,dim=q.shape;n,j,_=d.shape
        return (q.reshape(b*k,dim)@d.reshape(n*j,dim).T).reshape(b,k,n,j).amax(-1).mean(1)
    def encode(self,ids,features):
        raw,m=self.base(ids,features); v=F.normalize(raw,dim=-1)*m.unsqueeze(-1); pooled=self.pool(raw,m)
        if self.name=='word':return v,v,pooled,m
        z=raw
        for conv,norm in zip(self.conv,self.norm):z=norm(z+F.gelu(conv(z.transpose(1,2)).transpose(1,2)))*m.unsqueeze(-1)
        z=F.normalize(z,dim=-1)*m.unsqueeze(-1)
        return v,z,pooled,m
    @staticmethod
    def mx(m,qm,dm):return (m.masked_fill(~dm.unsqueeze(-2),-1e4).amax(-1)*qm).sum(-1)/qm.sum(-1).clamp_min(1)
    def score(self,q,d):
        qb,qc,qp,qm=q; db,dc,dp,dm=d
        if self.name=='word':return self.mx(qb@db.transpose(-1,-2),qm,dm)
        mat=qc@dc.transpose(-1,-2)
        if self.name=='context':return self.mx(mat,qm,dm)
        if self.name in ('residual','joint') or self.name.startswith('multi_') or self.name=='multi':
            # Preserve an explicitly available lexical/base vector subspace. Joint
            # dot product ensures both components agree on the same matching token.
            return self.mx(.35*(qb@db.transpose(-1,-2))+.65*mat,qm,dm)
        base=qb@db.transpose(-1,-2); f=self.mx(mat,qm,dm);r=self.mx(mat.transpose(-1,-2),dm,qm)
        qa=torch.softmax((mat*8).masked_fill(~dm.unsqueeze(-2),-1e4),-1)@dc
        da=torch.softmax((mat.transpose(-1,-2)*8).masked_fill(~qm.unsqueeze(-2),-1e4),-1)@qc
        qi=self.inter(torch.cat([qc,qa,qc-qa,qc*qa],-1));di=self.inter(torch.cat([dc,da,dc-da,dc*da],-1))
        def agg(v,m):return torch.cat([(v*m.unsqueeze(-1)).sum(-2)/m.sum(-1,keepdim=True),v.masked_fill(~m.unsqueeze(-1),-1e4).amax(-2)],-1)
        return self.head(torch.cat([agg(qi,qm),agg(di,dm),f[:,None],r[:,None],self.mx(base,qm,dm)[:,None],self.coarse_pair(qp,dp)[:,None]],-1)).squeeze(-1)

def train(data,name,seed,args):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);model=Model(name,args.dim);opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.001)
    pairs=np.array([(p[0],p[1]) for p in data['pos']]);negs={}
    for n in data['neg']:negs.setdefault(n[-1],[]).append(n[1])
    hist=[];t0=time.perf_counter();x=data['x'];f=data['features']
    for ep in range(args.epochs):
        losses=[];ms=[]
        for batch in np.array_split(rng.permutation(len(pairs)),math.ceil(len(pairs)/args.batch)):
            a,p=pairs[batch].T;b=len(a);hs=np.array([rng.choice(negs[int(j)],2,replace=False) for j in p]);nr=data['anchors'][rng.integers(0,len(data['anchors']),b)];nr=np.where(nr==a,data['anchors'][(np.searchsorted(data['anchors'],nr)+1)%len(data['anchors'])],nr)
            ix=np.column_stack([a,p,hs,nr]);z=model.encode(x[ix.ravel()],f);z=tuple(v.reshape(b,5,*v.shape[1:]) for v in z)
            q=tuple(v[:,:1].expand(-1,4,*([-1]*(v.ndim-2))).flatten(0,1) for v in z);d=tuple(v[:,1:].flatten(0,1) for v in z)
            s=model.score(q,d).reshape(b,4);scale=model.logscale.exp().clamp(1,50); logits=s*scale+model.bias;labels=torch.zeros_like(logits);labels[:,0]=1
            loss=F.binary_cross_entropy_with_logits(logits,labels)+F.cross_entropy(s*scale,torch.zeros(b,dtype=torch.long))
            if name in ('joint','cross') or name.startswith('multi'):
                # Independent coarse retrieval objective. Same anchor may appear twice
                # in a batch (two positive styles), so mask duplicate in-batch negatives.
                coarse=model.coarse_all(z[2][:,0],z[2][:,1])/.07
                duplicate=torch.from_numpy(a[:,None]==a[None,:]); duplicate.fill_diagonal_(False)
                loss=loss+.5*(F.cross_entropy(coarse.masked_fill(duplicate,-1e4),torch.arange(b))+F.cross_entropy(coarse.T.masked_fill(duplicate,-1e4),torch.arange(b)))/2
                if name.startswith('multi') and model.k>1:
                    g=z[2][:,:2]@z[2][:,:2].transpose(-1,-2); mask=~torch.eye(model.k,dtype=torch.bool);loss=loss+.05*(g[...,mask]**2).mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()));ms.append(float((s[:,0]-s[:,1:3].mean(1)).detach().mean()))
        row=dict(epoch=ep+1,loss=float(np.mean(losses)),hard_margin=float(np.mean(ms)),elapsed_s=time.perf_counter()-t0);hist.append(row);print(name,seed,row,flush=True)
    return model,hist

@torch.no_grad()
def encode(model,data):
    model.eval(); chunks=[model.encode(ids,data['features']) for ids in data['x'].split(256)];return tuple(torch.cat(v) for v in zip(*chunks))
def slice_enc(enc,ix):return tuple(v[ix] for v in enc)
@torch.no_grad()
def pair_scores(model,enc,pairs,method='fine'):
    arr=np.array([(p[0],p[1]) for p in pairs]);out=[]
    for batch in torch.from_numpy(arr).split(256):
        a,b=batch.T;q=slice_enc(enc,a);d=slice_enc(enc,b)
        if method=='base':s=model.coarse_pair(q[2],d[2])
        else:s=model.score(q,d)
        out.append(s.numpy())
    return np.concatenate(out)

def threshold(ns,alpha):return old.cutoff(ns,alpha)
def metrics(ps,ns,data,thresholds):
    r=old.metrics(ps,ns,data,thresholds);psch=np.array([p[4] for p in data['pos']]);nsch=np.array([n[4] for n in data['neg']]);style=np.array([p[2] for p in data['pos']]); pmap={p[1]:s for p,s in zip(data['pos'],ps)};stylookup={p[1]:p[2] for p in data['pos']};nstyle=np.array([stylookup[n[-1]] for n in data['neg']]);nk=np.array([n[2] for n in data['neg']]);margin=np.array([pmap[n[-1]]-s for n,s in zip(data['neg'],ns)])
    r['subsets']={}
    for label,p,n in [(s,psch==s,nsch==s) for s in sorted(set(psch))]+[(f'style_{i}',style==i,nstyle==i) for i in sorted(set(style))]+[('code',np.char.startswith(psch,'code'),np.char.startswith(nsch,'code')),('prose',~np.char.startswith(psch,'code'),~np.char.startswith(nsch,'code'))]:
        r['subsets'][label]={'auc':float(roc_auc_score(np.r_[np.ones(p.sum()),np.zeros(n.sum())],np.r_[ps[p],ns[n]])),'n_pos':int(p.sum()),'n_neg':int(n.sum()),'thresholds':{k:dict(recall=float(np.mean(ps[p]>=t)),fpr=float(np.mean(ns[n]>=t))) for k,t in thresholds.items()},'matched':{k:float(np.mean((margin[n&(nk==k)]>1e-6)+.5*(np.abs(margin[n&(nk==k)])<=1e-6))) for k in sorted(set(nk[n]))}}
    return r

def measure(scores,data):
    pc,nc=scores['calibration'];th={'fpr_0.5pct':threshold(nc,.005),'fpr_5pct':threshold(nc,.05),'recall_98pct':float(np.sort(pc)[int(.02*len(pc))])};return {k:metrics(*scores[k],data[k],th) for k in scores}

def retrieval_metrics(scores,data,th):
    lookup={a:i for i,a in enumerate(data['anchors'])};pairs=data['pos']+data['neg'];orig=np.array([lookup[p[0]] for p in pairs]);own=scores[np.arange(len(pairs)),orig];p=len(data['pos']);ranks=(scores[:p]>=own[:p,None]-1e-6).sum(1);num=(scores>=th).sum(1);out=dict(top1=float(np.mean(ranks<=1)),top10=float(np.mean(ranks<=10)),top50=float(np.mean(ranks<=50)),threshold=th,threshold_recall=float(np.mean(own[:p]>=th)),mean_candidates_positive=float(num[:p].mean()),mean_candidates_negative=float(num[p:].mean()),p95_candidates_positive=float(np.percentile(num[:p],95)),negative_any=float(np.mean(num[p:]>0)),subsets={})
    sch=np.array([x[4] for x in data['pos']]);style=np.array([x[2] for x in data['pos']]);
    for k,m in [(s,sch==s) for s in sorted(set(sch))]+[(f'style_{i}',style==i) for i in sorted(set(style))]:out['subsets'][k]=dict(top1=float(np.mean(ranks[m]<=1)),top10=float(np.mean(ranks[m]<=10)),threshold_recall=float(np.mean(own[:p][m]>=th)),mean_candidates=float(num[:p][m].mean()))
    return out
@torch.no_grad()
def coarse_matrix(model,enc,data):
    a=enc[2][data['anchors']]; q=enc[2][[p[1] for p in data['pos']+data['neg']]]; return torch.cat([model.coarse_all(a,b).T for b in q.split(128)]).numpy()
@torch.no_grad()
def cascade(model,enc,data,coarse,ret_th,cap=16):
    pairs=data['pos']+data['neg'];a=data['anchors'];q=np.array([p[1] for p in pairs]);lookup={i:j for j,i in enumerate(a)};origin=np.array([lookup[p[0]] for p in pairs]);p=len(data['pos']);order=np.argsort(-coarse,axis=1,kind='stable')[:,:cap];valid=np.take_along_axis(coarse,order,1)>=ret_th;r,c=np.where(valid);c=order[r,c];best=np.full(len(q),-np.inf);own=np.full(len(q),-np.inf);allscore=np.full((len(q),cap),-np.inf,dtype=np.float32);rrank=np.repeat(np.arange(len(q)),cap).reshape(len(q),cap);slot=np.where(valid)[1]
    t=time.perf_counter()
    for ix in np.array_split(np.arange(len(r)),max(1,math.ceil(len(r)/256))):
        rr,cc=r[ix],c[ix];s=model.score(slice_enc(enc,a[cc]),slice_enc(enc,q[rr])).numpy();np.maximum.at(best,rr,s);m=cc==origin[rr];own[rr[m]]=s[m];allscore[rr,slot[ix]]=s
    rec=np.isfinite(own[:p]);ranks=(allscore[:p]>=own[:p,None]-1e-6).sum(1);out=dict(candidates=len(r),scoring_seconds=time.perf_counter()-t,mean_candidates=len(r)/len(q),cap=cap,positive_candidate_recall=float(rec.mean()),reranked_top1=float(np.mean(rec&(ranks<=1))),reranked_top10=float(np.mean(rec&(ranks<=10))))
    return out,best,own

def cascade_metrics(out,best,own,p,th):
    return dict(**out,threshold=float(th),positive_origin_recall=float(np.mean(own[:p]>=th)),positive_any_flag=float(np.mean(best[:p]>=th)),negative_any_flag=float(np.mean(best[p:]>=th)),negative_origin_fpr=float(np.mean(own[p:]>=th)),negative_wrong_item_only=float(np.mean((best[p:]>=th)&(own[p:]<th))))

@torch.no_grad()
def timing(model,data):
    torch.set_num_threads(1);x=data['x'][:2048];f=data['features'];enc=encode(model,data);a,b=np.array([(p[0],p[1]) for p in data['pos'][:2048]]).T;ts=[];base=[];pair=[]
    for _ in range(3):
        t=time.perf_counter()
        for ids in x.split(128):model.encode(ids,f)
        ts.append((time.perf_counter()-t)*1e6/len(x));t=time.perf_counter()
        for ids in x.split(128):raw,m=model.base(ids,f);model.pool(raw,m)
        base.append((time.perf_counter()-t)*1e6/len(x));t=time.perf_counter()
        for ix in np.array_split(np.arange(len(a)),max(1,math.ceil(len(a)/128))):model.score(slice_enc(enc,a[ix]),slice_enc(enc,b[ix]))
        pair.append((time.perf_counter()-t)*1e6/len(a))
    torch.set_num_threads(4);return dict(base_pool_us=float(np.median(base)),full_encode_us=float(np.median(ts)),pair_us=float(np.median(pair)),batch=128,threads=1)

def lexical(raw,data):
    # Fit only on train text. Numeric normalization is generic and does not use labels.
    import re
    reverse={gen.words(i):str(i) for i in range(100)};pat=re.compile(r'\b(?:'+'|'.join(re.escape(x) for x in sorted(reverse,key=len,reverse=True))+r')\b')
    def norm(s):return pat.sub(lambda m:reverse[m[0]],s.lower())
    result={}
    for typ in ('tfidf','numeric_tfidf'):
        txt={k:[norm(s) if typ=='numeric_tfidf' else s for s in v['texts']] for k,v in data.items()};vs=[TfidfVectorizer(analyzer='word',token_pattern=r'(?u)\b\w+\b|[^\w\s]',ngram_range=(1,2),sublinear_tf=True,dtype=np.float32),TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True,dtype=np.float32)];zs={k:[] for k in data}
        for v in vs:
            v.fit(txt['train'])
            for k in ('calibration','development'):zs[k].append(v.transform(txt[k]))
        zs={k:normalize(hstack(v).tocsr()) for k,v in zs.items() if v};scores={};ret={}
        for k,z in zs.items():
            d=data[k];scores[k]=tuple(np.asarray(z[[p[0] for p in pairs]].multiply(z[[p[1] for p in pairs]]).sum(1)).ravel() for pairs in (d['pos'],d['neg']));ret[k]=(z[[p[1] for p in d['pos']+d['neg']]]@z[d['anchors']].T).toarray()
        m=measure(scores,data);rt=m['calibration']['thresholds']['recall_98pct']['threshold'];result[typ]=dict(methods={'fine':m},retrieval=retrieval_metrics(ret['development'],data['development'],rt));print('LEXICAL',typ,m['development']['auc'],result[typ]['retrieval']['top1'],flush=True)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=9301);p.add_argument('--model-seeds',nargs='+',type=int,default=[17,29]);p.add_argument('--epochs',type=int,default=6);p.add_argument('--batch',type=int,default=96);p.add_argument('--dim',type=int,default=32);p.add_argument('--train-per-family',type=int,default=100);p.add_argument('--dev-per-family',type=int,default=50);p.add_argument('--models',nargs='+',default=['word','context','residual','joint','cross']);p.add_argument('--out',default='results.json');p.add_argument('--skip-lexical',action='store_true');a=p.parse_args();torch.set_num_threads(4);torch.set_num_interop_threads(1)
    raw,assign=gen.generate(a.seed,a.train_per_family,a.dev_per_family);data={k:old.prepare(v) for k,v in raw.items()};res=dict(config=vars(a),dataset_sha256=hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest(),family_split=assign,counts={k:dict(items=len(d['anchors']),positive=len(d['pos']),negative=len(d['neg']),max_tokens=int(d['x'].shape[1])) for k,d in data.items()},results={});out=Path(a.out);print('DATA',res['counts'],res['dataset_sha256'],flush=True)
    Path('dataset_examples.json').write_text(json.dumps({k:[next(r for r in v if r['schema']==s) for s in gen.F] for k,v in raw.items()},indent=2));
    if not a.skip_lexical:res['results'].update(lexical(raw,data))
    out.write_text(json.dumps(res,indent=2))
    for name in a.models:
        for seed in a.model_seeds:
            m,h=train(data['train'],name,seed,a);enc={k:encode(m,data[k]) for k in ('calibration','development')};row=dict(params=sum(p.numel() for p in m.parameters()),history=h,methods={})
            for method in ('base','fine'):
                scores={k:(pair_scores(m,e,data[k]['pos'],method),pair_scores(m,e,data[k]['neg'],method)) for k,e in enc.items()};row['methods'][method]=measure(scores,data);d=row['methods'][method]['development'];print('METRICS',name,seed,method,'AUC',d['auc'],'fpr0.5',d['thresholds']['fpr_0.5pct']['recall'],d['thresholds']['fpr_0.5pct']['fpr'],flush=True)
            ret_th=row['methods']['base']['calibration']['thresholds']['recall_98pct']['threshold'];coarse={k:coarse_matrix(m,e,data[k]) for k,e in enc.items()};row['retrieval']=retrieval_metrics(coarse['development'],data['development'],ret_th);row['timing']=timing(m,data['development']);casc={k:cascade(m,e,data[k],coarse[k],ret_th) for k,e in enc.items()};ncal=len(data['calibration']['pos']);pair_th=row['methods']['fine']['calibration']['thresholds']['fpr_0.5pct']['threshold'];doc_th=threshold(casc['calibration'][1][ncal:].astype(np.float32),.005);row['cascade']={k:dict(pair_calibrated=cascade_metrics(*v,len(data[k]['pos']),pair_th),doc_calibrated=cascade_metrics(*v,len(data[k]['pos']),doc_th)) for k,v in casc.items()};res['results'][f'{name}_{seed}']=row;out.write_text(json.dumps(res,indent=2));print('DONE',name,seed,row['retrieval']['top1'],row['retrieval']['threshold_recall'],row['cascade']['development']['doc_calibrated'],row['timing'],flush=True)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
