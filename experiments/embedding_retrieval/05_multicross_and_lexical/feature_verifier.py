"""Shallow generic lexical/structural verifier control. No generator-frame fields used.
Do not execute arbitrary corpus code: generated functions were executed only to validate labels.
"""
import ast, collections, hashlib, itertools, json, keyword, re, time, tokenize, io, math
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack
import synth as gen
import experiment as ex

REVERSE={gen.words(i):str(i) for i in range(100)}
NUMWORDS=re.compile(r'\b(?:'+'|'.join(re.escape(x) for x in sorted(REVERSE,key=len,reverse=True))+r')\b',re.I)
TOK=re.compile(r'[a-z]+|\d+|[^\w\s]',re.I)
C=collections.Counter

def numeric(s):return NUMWORDS.sub(lambda m:REVERSE[m[0].lower()],s)

def fsets(a,b):
    # recall, precision, Jaccard, exact equality. Empty both is a match.
    c=sum((a&b).values());sa=sum(a.values());sb=sum(b.values());return (c/max(1,sa) if sa else float(sb==0),c/max(1,sb) if sb else float(sa==0),c/max(1,sa+sb-c) if sa+sb else 1.,float(a==b))

def tokbags(t):return C(t),C(zip(t,t[1:]))

class Features:
    def __init__(self,s):
        self.code=s.startswith('def ');s=numeric(s);raw=TOK.findall(s);t=[v.lower() for v in raw];self.t=t;self.bags=tokbags(t);self.nums=[v for v in t if v.isdigit()];self.num=C(self.nums)
        self.names=C(v.lower() for v in raw if re.fullmatch('[A-Z][a-z]+',v));self.nameset=set(self.names); self.namepos=collections.defaultdict(list);self.numpos=collections.defaultdict(list)
        for i,v in enumerate(raw):
            if v.lower() in self.nameset:self.namepos[v.lower()].append(i)
            if v.isdigit():self.numpos[v].append(i)
        self.bind={}
        for n,ps in self.namepos.items():
            for v,qs in self.numpos.items():
                dist=min(abs(i-j) for i in ps for j in qs)
                if dist<=12:self.bind[n,v]=1/(1+dist)
        # Final sentence's words/initial-cap tokens, generic question-local evidence.
        tail=re.split(r'[.!?]\s+',s.strip())[-1];self.tail=C(v.lower() for v in TOK.findall(tail));self.tailnames=C(v.lower() for v in TOK.findall(tail) if re.fullmatch('[A-Z][a-z]+',v))
        self.ops=C(v for v in t if v in '+ - < > = * / % ! & | ^'.split())
        self.astbag=C();self.astbigrams=C();self.codebags=(C(),C())
        if self.code:
            # Cheap syntax-only normalization. Never execute input.
            try:
                nodes=list(ast.walk(ast.parse(s)));self.astbag=C(type(n).__name__ for n in nodes);self.astbigrams=C((type(n).__name__,type(c).__name__) for n in nodes for c in ast.iter_child_nodes(n));mapping={}; ct=[]
                for v in tokenize.generate_tokens(io.StringIO(s).readline):
                    if v.type in (tokenize.ENCODING,tokenize.ENDMARKER,tokenize.INDENT,tokenize.DEDENT,tokenize.NEWLINE,tokenize.NL,tokenize.COMMENT):continue
                    w=v.string
                    if v.type==tokenize.NAME and not keyword.iskeyword(w) and w not in ('list','map','filter','range','len','sum','min','max','append'):w=mapping.setdefault(w,'id'+str(len(mapping)))
                    ct.append(w)
                self.codebags=tokbags(ct)
            except (SyntaxError,tokenize.TokenError):pass

def features(a,b,cos):
    f=[float(a.code),float(b.code),cos,len(a.t)/max(1,len(b.t)),len(a.nums),len(b.nums),float(a.nums==b.nums)]
    for x,y in zip(a.bags+a.codebags+(a.num,a.names,a.tail,a.tailnames,a.ops,a.astbag,a.astbigrams),b.bags+b.codebags+(b.num,b.names,b.tail,b.tailnames,b.ops,b.astbag,b.astbigrams)):
        f.extend(fsets(x,y))
    shared=a.nameset&b.nameset;nums=set(a.num)&set(b.num);ba={k:v for k,v in a.bind.items() if k[0] in shared and k[1] in nums};bb={k:v for k,v in b.bind.items() if k[0] in shared and k[1] in nums};both=ba.keys()|bb.keys();lo=sum(min(ba.get(k,0),bb.get(k,0)) for k in both);hi=sum(max(ba.get(k,0),bb.get(k,0)) for k in both);f.extend([len(shared),len(nums),lo/max(1e-9,hi),sum(abs(ba.get(k,0)-bb.get(k,0)) for k in both)/max(1,len(both))]);return f

def main():
    raw,assignment=gen.generate();data={k:dict(zip(['texts','anchors','pos','neg'],gen.flatten(v))) for k,v in raw.items()};norm={k:[numeric(s).lower() for s in d['texts']] for k,d in data.items()};v1=TfidfVectorizer(analyzer='word',token_pattern=r'(?u)\b\w+\b|[^\w\s]',ngram_range=(1,2),sublinear_tf=True,dtype=np.float32);v2=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True,dtype=np.float32);v1.fit(norm['train']);v2.fit(norm['train']);zs={k:normalize(hstack([v1.transform(v),v2.transform(v)]).tocsr()) for k,v in norm.items()};fs={k:[Features(s) for s in d['texts']] for k,d in data.items()}
    print('FEATURES READY',flush=True)
    def build(k,pairs,cos=None):
        a,b=np.array([(p[0],p[1]) for p in pairs]).T;z=zs[k];cos=np.asarray(z[a].multiply(z[b]).sum(1)).ravel() if cos is None else cos;f=fs[k];return np.asarray([features(f[x],f[y],c) for x,y,c in zip(a,b,cos)],dtype=np.float32)
    train=data['train']; z=zs['train'];idx=train['anchors'];q=[p[1] for p in train['pos']];true={a:i for i,a in enumerate(idx)};wrong=[]
    for start in range(0,len(q),128):
        ps=train['pos'][start:start+128];sim=(z[[p[1] for p in ps]]@z[idx].T).toarray();sim[np.arange(len(ps)),[true[p[0]] for p in ps]]=-1;wrong.extend((int(idx[j]),p[1]) for p,j in zip(ps,sim.argmax(1)))
    tr=train['pos']+train['neg']+wrong;X=build('train',tr);y=np.r_[np.ones(len(train['pos'])),np.zeros(len(train['neg'])+len(wrong))];model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1.,random_state=17).fit(X,y);print('FIT',len(y),model.score(X,y),flush=True)
    pair={k:tuple(model.predict_proba(build(k,d[p]))[:,1].astype(np.float32) for p in ('pos','neg')) for k,d in data.items() if k!='train'};result={'dataset_sha256':hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest(),'methods':{'fine':ex.measure(pair,data)},'train_wrong_item_negatives':len(wrong),'cascade':{}};casc={}
    for k in ('calibration','development'):
        d=data[k];z=zs[k];a=d['anchors'];pairs=d['pos']+d['neg'];p=len(d['pos']);q=np.array([v[1] for v in pairs]);lookup={v:i for i,v in enumerate(a)};origin=np.array([lookup[v[0]] for v in pairs]);sim=(z[q]@z[a].T).toarray();top=np.argsort(-sim,axis=1,kind='stable')[:,:16];ix=np.arange(len(q));scores=np.zeros_like(top,dtype=np.float32);start=time.perf_counter()
        for j in range(16):
            cs=top[:,j];x=build(k,list(zip(a[cs],q)),sim[ix,cs]);scores[:,j]=model.predict_proba(x)[:,1]
        best=scores.max(1);own=np.where(top==origin[:,None],scores,-np.inf).max(1);rec=np.isfinite(own[:p]);ranks=(scores[:p]>=own[:p,None]-1e-6).sum(1);base=dict(candidates=int(scores.size),scoring_seconds=time.perf_counter()-start,mean_candidates=16,cap=16,positive_candidate_recall=float(rec.mean()),reranked_top1=float(np.mean(rec&(ranks<=1))),reranked_top10=float(np.mean(rec&(ranks<=10))));casc[k]=(base,best,own);print('CASCADE',k,base,flush=True)
    th=ex.threshold(casc['calibration'][1][len(data['calibration']['pos']):],.005);pt=result['methods']['fine']['calibration']['thresholds']['fpr_0.5pct']['threshold'];result['cascade']={k:{'doc_calibrated':ex.cascade_metrics(*v,len(data[k]['pos']),th),'pair_calibrated':ex.cascade_metrics(*v,len(data[k]['pos']),pt)} for k,v in casc.items()};Path('feature_results.json').write_text(json.dumps(result,indent=2));print('RESULT',result['methods']['fine']['development']['auc'],result['methods']['fine']['development']['thresholds']['fpr_0.5pct']['recall'],result['cascade']['development'],flush=True)
if __name__=='__main__':main()
