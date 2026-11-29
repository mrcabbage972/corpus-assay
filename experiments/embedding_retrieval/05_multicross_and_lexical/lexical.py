"""Development-only lexical containment. No benchmark data, no arbitrary code execution.
Index weights computed from indexed items without labels. Thresholds calibration-only.
"""
import collections, hashlib, itertools, json, math, random, re, time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import synth as gen

NUM={gen.words(i):str(i) for i in range(100)}
NUMPAT=re.compile(r'\b(?:'+'|'.join(re.escape(x).replace(r'\ ',r'[ -]') for x in sorted(NUM,key=len,reverse=True))+r')\b',re.I)
TOKEN=re.compile(r'[a-z_][a-z_0-9]*|\d+|==|!=|<=|>=|[-+*/%<>]',re.I)
STOP=set('a an the of to in on at for with from by is are was were be been being has have had it its they them this that these those as and or but then what which who how do does did will would can could should'.split())

def numeric(s):return NUMPAT.sub(lambda m:NUM[m[0].lower().replace('-',' ')],s)
def tokens(s):return [w for w in TOKEN.findall(numeric(s).lower()) if w not in STOP]
def spans(s,size=64,stride=32):
    t=tokens(s)
    if len(t)<=size:return [t]
    starts=list(range(0,len(t)-size+1,stride));
    if starts[-1]!=len(t)-size:starts.append(len(t)-size)
    return [t[i:i+size] for i in starts]
def features(t,kind):
    u={'u:'+w for w in t}
    if kind=='unigram':return u
    p={'p:'+':'.join(sorted((a,b))) for i,a in enumerate(t) for b in t[i+1:i+7] if a!=b}
    if kind=='skip':return u|p
    # All literal pairs within the local span. Retain order-free anchor evidence;
    # this is a candidate feature, never a decision about numeric identity.
    n=sorted(set(w for w in t if w.isdigit()));pnum={'n:'+a+':'+b for a,b in itertools.combinations(n,2)}
    return u|p|pnum

class Index:
    def __init__(self,anchors,kind='hybrid',maxshare=.2):
        self.kind=kind; self.n=len(anchors); sets=[features(tokens(s),kind) for s in anchors]; df=collections.Counter(f for ss in sets for f in ss); self.vocab={f:i for i,(f,d) in enumerate((f,d) for f,d in sorted(df.items()) if d<=max(2,maxshare*self.n))}
        self.weights=np.zeros(len(self.vocab),np.float32)
        for f,i in self.vocab.items():
            # Skip pairs are much more numerous, so discount them. All-numeric pairs
            # are selective anchors even across reordering (not final evidence).
            factor={'u':1.,'p':.20,'n':2.}[f[0]]
            self.weights[i]=factor*(1+math.log((self.n+1)/(df[f]+1)))
        self.mat=self.matrix(sets,weighted=True); self.uncovered_items=np.flatnonzero(np.asarray(self.mat.sum(1)).ravel()==0).tolist(); self.mat=(normalize(self.mat,norm='l1',axis=1) if self.mat.shape[1] else self.mat).T.tocsr()
    def matrix(self,sets,weighted=False):
        rows=[]; cols=[]
        for j,ss in enumerate(sets):
            cs=[self.vocab[f] for f in ss if f in self.vocab];rows.extend([j]*len(cs));cols.extend(cs)
        data=self.weights[cols] if weighted else np.ones(len(cols),np.float32)
        return csr_matrix((data,(rows,cols)),shape=(len(sets),len(self.vocab)),dtype=np.float32)
    def scores(self,docs,local=True):
        out=np.zeros((len(docs),self.n),np.float32)
        for start in range(0,len(docs),256):
            ds=docs[start:start+256]; ss=[]; owner=[]
            for i,s in enumerate(ds):
                ts=spans(s) if local else [tokens(s)]
                ss.extend(features(t,self.kind) for t in ts);owner.extend([i]*len(ts))
            m=(self.matrix(ss)@self.mat).toarray();np.maximum.at(out[start:start+len(ds)],owner,m)
        return out

# Distinct non-benchmark templates, deliberately including names/numbers in some
# distractors. This is synthetic background, not a web-negative validation set.
BG=[
 'The conservation report describes the seasonal changes in a coastal wetland. Birds migrate between shallow estuaries and upland forest. A survey conducted in spring recorded {n} species near the observation platform.',
 'During the meeting {a} discussed the maintenance of the community center. The agenda included replacement of broken windows, accessibility improvements and a review of {n} public comments.',
 'A journal entry by {a} describes a visit to a museum. The exhibition displayed paintings, ceramic vessels and old maps. The guide mentioned that the building opened {n} years ago.',
 'The application logs indicate that a cache was rebuilt after {n} requests. The team investigated memory usage and latency. A release note recommends checking the configuration before deployment.',
 'A local orchestra rehearsed a program of chamber music. {a} joined the percussion section and prepared {n} pages of notation. The performance took place in a hall with wooden paneling.',
 'The recipe uses a large mixing bowl and a small saucepan. Allow the dough to rest for {n} minutes, then shape it gently. Serve the baked bread after it has cooled.',
 'A technical manual describes the assembly of a mechanical hinge. Inspect the mounting bracket, adjust the alignment and tighten each fastener. The diagram identifies {n} components.',
 'The field notebook lists {n} measurements taken near a river. {a} recorded the weather, soil conditions and depth at several locations. The report summarizes seasonal variation.',
]
def background(rng,n):return [rng.choice(BG).format(a=rng.choice(gen.NAMES),n=rng.randint(11,90)) for _ in range(n)]
def wrapped(s,rng):
    parts=background(rng,6);j=rng.randrange(1,6);parts.insert(j,s);return '\n\n'.join(parts)

def data(seed=9301):
    raw,assign=gen.generate(seed);out={};rng=random.Random(62291)
    for k,rows in raw.items():
        ts,aa,pp,nn=gen.flatten(rows); pairs=pp+nn;lookup={a:i for i,a in enumerate(aa)};origin=np.array([lookup[p[0]] for p in pairs]);docs=[ts[p[1]] for p in pairs]; nbg=2000 if k!='train' else 0
        out[k]=dict(anchors=[ts[a] for a in aa],docs=docs,origin=origin,positive=len(pp),negative=len(nn),schema=np.array([p[4] for p in pairs]),style=np.array([p[2] for p in pp]),background=background(rng,nbg),wrapped=[wrapped(s,rng) for s in docs] if k!='train' else [],records=rows)
    return raw,out

def threshold(scores,recall=.98):return float(np.sort(scores)[int((1-recall)*len(scores))])
def measure(m,d,t):
    n=d['positive']; neg=d['negative']; origin=d['origin'];own=m[np.arange(len(origin)),origin];cnt=(m>=t).sum(1); rank=(m[:n]>=own[:n,None]-1e-6).sum(1); rec=(own[:n]>=t);order=np.argsort(-m[:n],axis=1,kind='stable')[:,:16]; capped=(order==origin[:n,None]).any(1)&rec
    r=dict(threshold=t,top1=float((rank<=1).mean()),top16=float((rank<=16).mean()),recall=float(rec.mean()),recall_cap16=float(capped.mean()),mean_positive=float(cnt[:n].mean()),mean_hard_negative=float(cnt[n:n+neg].mean()),background_any=float((cnt[n+neg:]>0).mean()),background_mean=float(cnt[n+neg:].mean()),hard_negative_any=float((cnt[n:n+neg]>0).mean()),by_schema={},by_style={})
    for s in set(d['schema'][:n]):
        ix=d['schema'][:n]==s;r['by_schema'][s]=dict(recall=float(rec[ix].mean()),mean_candidates=float(cnt[:n][ix].mean()),top1=float((rank[ix]<=1).mean()))
    for s in set(d['style']):
        ix=d['style']==s;r['by_style'][str(s)]=dict(recall=float(rec[ix].mean()),mean_candidates=float(cnt[:n][ix].mean()),top1=float((rank[ix]<=1).mean()))
    return r

def tfidf(data,local=False):
    v1=TfidfVectorizer(analyzer='word',token_pattern=r'(?u)\b\w+\b|[^\w\s]',ngram_range=(1,2),sublinear_tf=True,dtype=np.float32);v2=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True,dtype=np.float32);tr=[numeric(t).lower() for t in data['train']['anchors']+data['train']['docs']];v1.fit(tr);v2.fit(tr)
    def z(s):
        s=[numeric(t).lower() for t in s];return normalize(hstack([v1.transform(s),v2.transform(s)]).tocsr())
    out={}
    for k,d in data.items():
        if k=='train':continue
        az=z(d['anchors']);out[k]={}
        for mode in ('short','wrapped'):
            docs=d['docs'] if mode=='short' else d['wrapped'];docs=docs+d['background'];out[k][mode]=(z(docs)@az.T).toarray()
    return out

def main():
    raw,ds=data();res={'dataset_sha256':hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest(),'counts':{k:{x:v[x] for x in ('positive','negative')}|{'anchors':len(v['anchors']),'background':len(v['background'])} for k,v in ds.items()},'methods':{}}
    def report(name,m):
        r={}
        # One threshold calibrated on short positives, unchanged on wrapped.
        d=ds['calibration'];n=d['positive']; t=threshold(m['calibration']['short'][np.arange(n),d['origin'][:n]]);r={k:{mode:measure(x,ds[k],t) for mode,x in v.items()} for k,v in m.items()};res['methods'][name]=r;Path('lexical_results.json').write_text(json.dumps(res,indent=2));print(name, {k:{z:round(v[z],4) for z in ('recall','recall_cap16','top1','mean_positive','mean_hard_negative','background_any','background_mean')} for k,v in r['development'].items()},flush=True)
    report('normalized_tfidf',tfidf(ds))
    for kind in ('unigram','skip','hybrid'):
        for local in (True,False) if kind=='hybrid' else (True,):
            m={}
            for k in ('calibration','development'):
                d=ds[k];idx=Index(d['anchors'],kind);m[k]={};print('INDEX',kind,local,k,len(idx.vocab),idx.mat.nnz,flush=True)
                for mode in ('short','wrapped'):
                    docs=d['docs'] if mode=='short' else d['wrapped'];t=time.perf_counter();m[k][mode]=idx.scores(docs+d['background'],local=local);print('SCORE',kind,local,k,mode,round(time.perf_counter()-t,2),flush=True)
            report(kind+('_local' if local else '_global'),m)
    print('DONE',flush=True)
if __name__=='__main__':main()
