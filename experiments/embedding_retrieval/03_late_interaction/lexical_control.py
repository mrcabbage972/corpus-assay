#!/usr/bin/env python3
"""Exact-token MaxSim baseline. Train-only IDF, no learned encoder."""
import argparse, json, hashlib
from collections import Counter
from pathlib import Path
import generator as gen
from late_experiment import metrics, cutoff
import numpy as np
from scipy.sparse import csr_matrix

def main():
 p=argparse.ArgumentParser(); p.add_argument('--out',default='lexical.json'); args=p.parse_args()
 raw,assignment=gen.generate(8131,250,120,True); ds={k:gen.flatten(v) for k,v in raw.items()}
 tokens={k:[gen.TOK.findall(s.lower()) for s in v[0]] for k,v in ds.items()}; df=Counter(t for r in tokens['train'] for t in set(r)); N=len(tokens['train'])
 vocab={w:i for i,w in enumerate(sorted({t for rows in tokens.values() for r in rows for t in r}))}; results={}
 for mode in ('uniform','idf'):
  out={}; cache={}
  for split in ('calibration','development'):
   texts,anchors,pos,neg=ds[split]; n=len(texts); tok=tokens[split]; cols=[]; data=[]; indptr=[0]
   for row in tok:
    for w,c in Counter(row).items(): cols.append(vocab[w]); data.append(c*(1 if mode=='uniform' else np.log((N+1)/(df[w]+1))+1))
    indptr.append(len(cols))
   q=csr_matrix((np.asarray(data,dtype=np.float32),cols,indptr),shape=(n,len(vocab))); q=q.multiply(1/np.asarray(q.sum(1)).ravel()[:,None]).tocsr(); d=q.copy();d.data[:]=1
   def scores(pairs):
    a,b=np.array([(v[0],v[1]) for v in pairs]).T; return np.asarray(q[a].multiply(d[b]).sum(1)).ravel()
   ps,ns=scores(pos),scores(neg); cache[split]=(ps,ns,{'pos':pos,'neg':neg})
   if split=='development':
    idx={a:i for i,a in enumerate(anchors)}; qs=[v[1] for v in pos]; origin=[idx[v[0]] for v in pos]; sim=(d[qs]@q[anchors].T).toarray(); own=sim[np.arange(len(qs)),origin]; r=(sim>=own[:,None]-1e-6).sum(1); out['retrieval']=dict(top1=float(np.mean(r<=1)),top10=float(np.mean(r<=10)),mrr=float(np.mean(1/r)))
  pc,nc,_=cache['calibration']; th={'fpr_0.5pct':cutoff(nc,.005),'fpr_5pct':cutoff(nc,.05),'recall_98pct':float(np.sort(pc)[int(.02*len(pc))])}; out.update({k:metrics(*v,th) for k,v in cache.items()});results[mode]=out
 Path(args.out).write_text(json.dumps({'dataset_sha256':hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest(),'results':results},indent=2))
 for k,v in results.items(): print(k,v['development']['auc'],v['retrieval'],{n:(t['recall'],t['fpr']) for n,t in v['development']['thresholds'].items()})
if __name__=='__main__': main()
