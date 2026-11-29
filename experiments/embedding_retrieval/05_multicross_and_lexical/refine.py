"""Additional selective anchor ablation and local lexical control."""
import json, math, time, itertools, random, hashlib
from pathlib import Path
import numpy as np
import lexical as lx
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.preprocessing import normalize
import synth as gen

orig=lx.features
def feat(t,kind):
    if kind=='anchors':
        nums=sorted(set(x for x in t if x.isdigit()))
        return {'u:'+w for w in t}|{'n:'+a+':'+b for a,b in itertools.combinations(nums,2)}
    return orig(t,kind)
lx.features=feat

def main():
    raw,ds=lx.data();res={'dataset_sha256':hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest(),'methods':{}}
    def report(name,m):
        d=ds['calibration'];n=d['positive'];t=lx.threshold(m['calibration']['short'][np.arange(n),d['origin'][:n]]);r={k:{mode:lx.measure(x,ds[k],t) for mode,x in v.items()} for k,v in m.items()};res['methods'][name]=r;Path('refine_results.json').write_text(json.dumps(res,indent=2));print(name,{k:{z:round(v[z],4) for z in ('recall','recall_cap16','top1','mean_positive','mean_hard_negative','background_any','background_mean')} for k,v in r['development'].items()},flush=True)
    # Local normalized TF-IDF: same 64 content-token windows as inverted index.
    # Compare a single short threshold on both short and wrapped inputs.
    v1=TfidfVectorizer(analyzer='word',token_pattern=r'(?u)\b\w+\b|[^\w\s]',ngram_range=(1,2),sublinear_tf=True,dtype=np.float32);v2=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True,dtype=np.float32)
    def clean(s):return ' '.join(lx.tokens(s))
    tr=[clean(t) for t in ds['train']['anchors']+ds['train']['docs']];v1.fit(tr);v2.fit(tr)
    def z(s):return normalize(hstack([v1.transform(s),v2.transform(s)]).tocsr())
    for kind in ('anchors','unigram','hybrid'):
        if kind!='anchors':continue
        m={}
        for k in ('calibration','development'):
            d=ds[k];ix=lx.Index(d['anchors'],kind);m[k]={}
            for mode in ('short','wrapped'):
                docs=d['docs'] if mode=='short' else d['wrapped'];m[k][mode]=ix.scores(docs+d['background'])
        report('anchors_local',m)
    # Export reference index/fixture for native parity. Include prose and code,
    # hard negatives, unrelated background, wrapped positives, wrapped negatives.
    d=ds['development']; ix=lx.Index(d['anchors'],'anchors');t=res['methods']['anchors_local']['calibration']['short']['threshold'];rng=np.random.default_rng(917);n=d['positive'];p=rng.choice(n,300,replace=False);ne=rng.choice(np.arange(n,n+d['negative']),300,replace=False);docs=[d['docs'][i] for i in np.r_[p,ne]]+[d['wrapped'][i] for i in np.r_[p,ne]]+d['background'][:600]
    def export(ix,docs,t,stem):
        with open(stem+'.index.tsv','w') as f:
            f.write(f'{ix.n}\t{t:.10g}\n')
            for key,i in ix.vocab.items():
                postings=zip(ix.mat.indices[ix.mat.indptr[i]:ix.mat.indptr[i+1]],ix.mat.data[ix.mat.indptr[i]:ix.mat.indptr[i+1]])
                f.write(key+'\t'+' '.join(f'{j}:{w:.10g}' for j,w in postings)+'\n')
        scores=ix.scores(docs)
        with open(stem+'.docs.tsv','w') as f:
            for doc,row in zip(docs,scores):f.write(','.join(map(str,np.where(row>=t)[0]))+'\t'+doc.replace('\n',' ').replace('\t',' ')+'\n')
    export(ix,docs,t,'native_600')
    # Bigger indices contain additional distinct synthetic instances, not copies.
    big,_=gen.generate(73117,nt=4,nd=200); anchors=list(dict.fromkeys(d['anchors']+[r['anchor'] for r in big['development']]));ix2=lx.Index(anchors,'anchors');export(ix2,docs,t,'native_large');print('NATIVE FIXTURES',ix.n,ix2.n,flush=True)
    m={}
    for k in ('calibration','development'):
        d=ds[k];az=z([clean(s) for s in d['anchors']]);m[k]={}
        for mode in ('short','wrapped'):
            docs=(d['docs'] if mode=='short' else d['wrapped'])+d['background'];out=np.zeros((len(docs),len(d['anchors'])),np.float32)
            for st in range(0,len(docs),256):
                ts=[];own=[]
                for i,s in enumerate(docs[st:st+256]):
                    windows=[' '.join(t) for t in lx.spans(s)];ts+=windows;own += [i]*len(windows)
                score=(z(ts)@az.T).toarray();np.maximum.at(out[st:st+256],own,score)
            m[k][mode]=out
    report('local_tfidf',m)
if __name__=='__main__':main()
