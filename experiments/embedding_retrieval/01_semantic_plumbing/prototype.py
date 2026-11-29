#!/usr/bin/env python3
"""Standalone synthetic-only retrieval development harness. No project data or network.
Requires Python >=3.10 and NumPy. Fixed toy concept aliases are NOT learned embeddings.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import ast, collections, hashlib, json, math, random, re, time, sys, platform, argparse
from pathlib import Path
from dataclasses import dataclass
import numpy as np

D=128; P=32; TAU=.82; EPS=1e-10
ALIASES=[('bought','purchased','acquired'),('sold','vend','disposed'),('apples','pomes','fruit'),('books','volumes','texts'),('bicycles','cycles','bikes'),('tickets','passes','admissions'),('earned','received','gained'),('spent','paid','expended'),('total','aggregate','sum'),('remaining','leftover','residual'),('students','pupils','learners'),('workers','staff','employees'),('divide','split','partition'),('boxes','crates','containers'),('equal','identical','uniform'),('calculate','determine','compute'),('difference','gap','delta'),('before','prior','earlier'),('after','following','later'),('increase','raise','grow'),('decrease','reduce','lower'),('factory','plant','mill'),('library','archive','collection'),('garden','orchard','plot'),('train','railcar','carriage'),('meters','metres','units'),('hours','periods','intervals'),('distance','length','extent'),('speed','velocity','rate'),('deliver','transport','convey'),(' packages','parcels','shipments'),('red','scarlet','crimson'),('blue','azure','cobalt'),('green','emerald','jade'),('yellow','golden','amber'),('north','northern','upstream'),('south','southern','downstream'),('east','eastern','sunrise'),('west','western','sunset')]
ALIASES=[tuple(w.strip() for w in group) for group in ALIASES]
CANON={word:group[0] for group in ALIASES for word in group}
VAR={group[0]:group for group in ALIASES}
STOP=set('a an the of to and in for is are was were how many much what does did then please by on at it they their which if with from'.split())
TOKEN=re.compile(r"[a-z]+\d*|\d+|[+\-*/=<>]",re.I)
FILL='The municipal committee recorded an unrelated discussion concerning weather insurance tourism infrastructure policy rainfall markets and historical regulations.'
TOPICS=['ocean geology coral reefs basalt erosion tides','astronomy telescopes galaxies orbit radiation nebula','music orchestras rhythm harmony chords violins','medicine clinics vaccines proteins enzymes anatomy','history archives manuscripts monarchs treaties battles','cooking garlic pepper oil skillet kitchen','forest moss ferns mushrooms birds insects','architecture arches pillars marble concrete facades']

def tokens(s): return TOKEN.findall(s.lower())
def chunks(s):
    # All sentences plus deterministic overlapping 24-token windows for long sentences.
    out=[]
    for part in re.split(r'[.!?;\n]+',s):
        ts=tokens(part)
        if not ts: continue
        if len(ts)<=24: out.append(ts)
        else:
            starts=list(range(0,len(ts)-24+1,12))
            if starts[-1]!=len(ts)-24: starts.append(len(ts)-24)
            out.extend(ts[i:i+24] for i in starts)
    return out

class Encoder:
    def __init__(self, concept=True): self.concept=concept; self.cache={}
    def feature(self,key):
        if key not in self.cache:
            j=14695981039346656037
            for byte in key.encode(): j=((j^byte)*1099511628211)&((1<<64)-1)
            self.cache[key]=(j%D, 1. if j>>63 else -1.)
        return self.cache[key]
    def encode(self,ts):
        ts=[CANON.get(t,t) if self.concept else t for t in ts if t not in STOP]
        v=np.zeros(D,dtype=np.float64)
        for t in ts:
            i,sign=self.feature('u:'+t); v[i]+=sign*(1.3 if t.isdigit() else 1.)
        for t,u in zip(ts,ts[1:]):
            i,sign=self.feature('b:'+t+' '+u); v[i]+=.25*sign
        norm=np.linalg.norm(v)
        return v/norm if norm else v
    def document(self,s,whole=False):
        cs=[tokens(s)] if whole else chunks(s)
        return np.stack([self.encode(t) for t in cs]) if cs else np.zeros((1,D))

def paraphrase(text,rng):
    return re.sub(r'\b[a-z]+\b',lambda m:rng.choice(VAR[m.group()][1:]) if m.group() in VAR else m.group(),text)

def fixture(seed=2711,n=512):
    rng=random.Random(seed); items=[]; docs=[]; labels=[]
    # Separate families; every generated item is unique. Same-template negatives are
    # counterfactuals relative to their originating item, not globally adjudicated.
    for i in range(n):
        a=1000+7*i; b=2000+11*i; c=3+i%17
        obj=['apples','books','bicycles','tickets'][i%4]; place=['factory','library','garden','train'][(i//4)%4]; color=['red','blue','green','yellow'][(i//16)%4]
        if i%3==0:
            s=f'students bought {a} {color} {obj} and sold {b} at the {place}. calculate the remaining total after dividing by {c}.'
            negative=s.replace(str(b),str(b+1),1)
        elif i%3==1:
            s=f'workers deliver {a} {color} packages from the {place} to {b} boxes. calculate equal shipments after {c} hours.'
            negative=s.replace('from the','to the').replace('to '+str(b),'from '+str(b))
        else:
            s=f'the {color} train has speed {a} meters per hour before an increase of {b}. calculate distance after {c} hours.'
            negative=s.replace('increase','decrease')
        items.append(s)
        para=paraphrase(s,rng)
        filler=' '.join(' '.join(rng.choice(TOPICS).split())+'.' for _ in range(10))
        # The alias substitution is an intentionally easy positive for the toy encoder.
        # Add a development-only reordered-clause stress case (no change in meaning here).
        reordered='. '.join(reversed(para.rstrip('.').split('. ')))+'.'
        for kind,doc,positive in [('verbatim',s,True),('paraphrase',para,True),('embedded',filler+' '+para+' '+filler,True),('reordered',reordered,True),('template_negative',negative,False)]:
            docs.append(doc); labels.append((kind,i,positive))
    for i in range(n):
        docs.append(FILL+' '+rng.choice(TOPICS)+f' {90000+i}.'); labels.append(('background',-1,False))
    return items,docs,labels

def flatten(enc,strings,whole=False):
    arrs=[enc.document(s,whole) for s in strings]; sizes=np.array([len(a) for a in arrs]);
    return np.concatenate(arrs),np.repeat(np.arange(len(arrs)),sizes),np.r_[0,np.cumsum(sizes)]

def pairmask(a,aid,b,bid,nd,nb,tau=TAU):
    out=np.zeros((nd,nb),bool)
    for start in range(0,len(a),512):
        u,v=np.where(a[start:start+512]@b.T>=tau)
        out[aid[start+u],bid[v]]=True
    return out

def prefixmask(a,aid,b,bid,nd,nb):
    out=np.zeros((nd,nb),bool); kept=0; span_pairs=0
    bn=np.linalg.norm(b[:,P:],axis=1)
    for start in range(0,len(a),512):
        aa=a[start:start+512]; an=np.linalg.norm(aa[:,P:],axis=1)
        upper=aa[:,:P]@b[:,:P].T+an[:,None]*bn[None,:]
        i,j=np.where(upper>=TAU-EPS); kept+=len(i)
        expected=(aa@b.T>=TAU); actual=np.zeros_like(expected)
        for k in range(0,len(i),65536):
            ii,jj=i[k:k+65536],j[k:k+65536]
            good=np.einsum('ij,ij->i',aa[ii],b[jj])>=TAU
            out[aid[start+ii[good]],bid[jj[good]]]=True
            actual[ii[good],jj[good]]=True
        assert np.array_equal(expected,actual),"prefix bound span parity"
        span_pairs+=int(actual.sum())
    return out,kept/(len(a)*len(b)),span_pairs

def coverage_mask(a,ai,b,bi,nd,nb):
    """Require every benchmark span to have a local counterpart. Diagnostic only;
    no order/one-to-one constraints, not a contamination verdict."""
    out=np.zeros((nd,nb),bool)
    for i in range(nd):
        hit=(a[ai[i]:ai[i+1]]@b.T>=TAU).any(axis=0)
        out[i]=np.add.reduceat(hit.astype(int),bi[:-1])==np.diff(bi)
    return out

class HashIndex:
    def __init__(self,b,bid,tables=16,bits=8):
        self.planes=np.random.default_rng(2026).normal(size=(D,tables*bits))
        self.tables=tables; self.bits=bits; self.b=b; self.bid=bid
        self.buckets=[collections.defaultdict(list) for _ in range(tables)]
        for i,keys in enumerate(self.keys(b)):
            for j,k in enumerate(keys): self.buckets[j][int(k)].append(i)
        self.buckets=[{k:np.array(v,dtype=int) for k,v in t.items()} for t in self.buckets]
    def keys(self,a):
        signs=(a@self.planes>=0).reshape(len(a),self.tables,self.bits)
        return signs@(1<<np.arange(self.bits))
    def query(self,a,aid,nd,nb):
        retrieved=np.zeros((nd,nb),bool); confirmed=np.zeros_like(retrieved); work=0
        for i,keys in enumerate(self.keys(a)):
            hits=[self.buckets[j].get(int(k)) for j,k in enumerate(keys)]
            hits=[h for h in hits if h is not None]
            if not hits: continue
            idx=np.unique(np.concatenate(hits)); work+=len(idx)
            retrieved[aid[i],self.bid[idx]]=True
            good=self.b[idx]@a[i]>=TAU
            confirmed[aid[i],self.bid[idx[good]]]=True
        return retrieved,confirmed,work

@dataclass
class Node:
    indices:np.ndarray; center:np.ndarray; radius:float; left:object=None; right:object=None

def tree(x,idx=None,leaf=8):
    if idx is None: idx=np.arange(len(x))
    vals=x[idx]; c=vals.mean(axis=0); r=float(np.linalg.norm(vals-c,axis=1).max()); n=Node(idx,c,r)
    if len(idx)>leaf:
        axis=np.argmax(vals.var(axis=0)); order=idx[np.argsort(vals[:,axis],kind='stable')]; mid=len(order)//2
        n.left=tree(x,order[:mid],leaf); n.right=tree(x,order[mid:],leaf)
    return n

def dual(a,b,at,bt):
    found=[]; stats=[0,0,0]; todo=[(at,bt)]
    while todo:
        u,v=todo.pop(); stats[0]+=1
        # General dot upper bound works even for zero vectors.
        bound=u.center@v.center+u.radius*np.linalg.norm(v.center)+v.radius*np.linalg.norm(u.center)+u.radius*v.radius
        if bound<TAU-EPS: stats[1]+=1; continue
        if u.left is None and v.left is None:
            stats[2]+=len(u.indices)*len(v.indices)
            i,j=np.where(a[u.indices]@b[v.indices].T>=TAU)
            found.extend(zip(u.indices[i].tolist(),v.indices[j].tolist()))
        elif v.left is None or (u.left is not None and u.radius>=v.radius):
            todo.extend([(u.left,v),(u.right,v)])
        else: todo.extend([(u,v.left),(u,v.right)])
    return set(found),stats

def metrics(mask,labels):
    out={}
    for kind in sorted({k for k,_,_ in labels}):
        idx=[i for i,(k,_,_) in enumerate(labels) if k==kind]
        correct=[bool(mask[i,labels[i][1]]) for i in idx if labels[i][1]>=0]
        out[kind]={'n':len(idx),'origin_pair_rate':float(np.mean(correct)) if correct else None,'any_candidate_rate':float(mask[idx].any(axis=1).mean()),'mean_candidate_items':float(mask[idx].sum(axis=1).mean())}
    counts=mask.sum(axis=1)
    out['all_candidate_items']={'mean':float(counts.mean()),'p95':float(np.quantile(counts,.95)),'p99':float(np.quantile(counts,.99)),'max':int(counts.max())}
    return out

# Deliberately limited AST example: a single non-nested function, positional args,
# no globals/nonlocals, no reflection, no comprehensions/classes/lambdas/imports.
# Preserve attribute names, external names, operators and constant values.
def code_fingerprint(src):
    root=ast.parse(src)
    if len(root.body)!=1 or not isinstance(root.body[0],ast.FunctionDef): raise ValueError('single function only')
    fn=root.body[0]
    forbidden=(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda,ast.Global,ast.Nonlocal,ast.Import,ast.ImportFrom,ast.ListComp,ast.DictComp,ast.SetComp,ast.GeneratorExp,ast.Try,ast.With,ast.Match,ast.NamedExpr,ast.ExceptHandler)
    if any(isinstance(n,forbidden) for n in ast.walk(fn) if n is not fn): raise ValueError('unsupported scope or binding')
    if fn.decorator_list or fn.args.defaults or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg or fn.args.posonlyargs or fn.returns or any(a.annotation for a in fn.args.args): raise ValueError('unsupported signature')
    if any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in {'eval','exec','locals','globals','vars','getattr','setattr','compile','__import__'} for n in ast.walk(fn)): raise ValueError('unsupported reflection')
    local={a.arg for a in fn.args.args}|{n.id for n in ast.walk(fn) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
    if fn.name in local or any(isinstance(n,ast.Name) and n.id==fn.name for n in ast.walk(fn)): raise ValueError('unsupported recursive/name reference')
    if any(n.startswith('__') for n in local|{fn.name}): raise ValueError('unsupported magic name')
    mapping={a.arg:f'local_{i}' for i,a in enumerate(fn.args.args)}
    # Use tagged AST representations, not executable rewritten Python. Distinguish
    # external names from locals even when their spelling resembles a canonical id.
    def serialize(n):
        if isinstance(n,ast.Name):
            if n.id in local:
                if n.id not in mapping: mapping[n.id]=f'local_{len(mapping)}'
                return ['Name','local',mapping[n.id],type(n.ctx).__name__]
            return ['Name','external',n.id,type(n.ctx).__name__]
        if isinstance(n,ast.arg): return ['arg',mapping[n.arg]]
        if isinstance(n,ast.AST):
            return [type(n).__name__,[(k,'function' if n is fn and k=='name' else serialize(v)) for k,v in ast.iter_fields(n)]]
        if isinstance(n,list): return [serialize(v) for v in n]
        return repr(n)
    return hashlib.sha256(repr(serialize(root)).encode()).hexdigest()

def code_checks():
    cases={
      'base':'def f(values):\n    result = 0\n    for v in values:\n        result += v * 2\n    return result\n',
      'rename':'def renamed(xs):\n    total = 0 # accumulator\n    for x in xs:\n        total += x * 2\n    return total\n',
      'changed_constant':'def f(values):\n    result = 0\n    for v in values:\n        result += v * 3\n    return result\n',
      'changed_operator':'def f(values):\n    result = 0\n    for v in values:\n        result -= v * 2\n    return result\n',
      'different_structure':'def f(values):\n    return 2 * sum(values)\n',
      'generic_independent_same_structure':'def independently_written(numbers):\n    tally = 0\n    for number in numbers:\n        tally += number * 2\n    return tally\n',
    }
    base=code_fingerprint(cases['base']); out={k:code_fingerprint(s)==base for k,s in cases.items()}
    assert out['rename'] and not out['changed_constant'] and not out['changed_operator'] and not out['different_structure']
    # Intentional ambiguity: identical normalized structure is not evidence of provenance.
    assert out['generic_independent_same_structure']
    return out

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--export-native-fixture",type=Path); args=parser.parse_args()
    items,docs,labels=fixture(); nd,nb=len(docs),len(items)
    result={'protocol':'generated synthetic fixtures only; no external or held-out inputs','seed':2711,'n_items':nb,'n_docs':nd,'input_bytes':sum(len(s.encode()) for s in docs),'dim':D,'prefix':P,'threshold':TAU,'python':sys.version.split()[0],'platform':platform.platform(),'threads':1}
    for concept in (False,True):
        enc=Encoder(concept); b,bid,bi=flatten(enc,items); a,aid,ai=flatten(enc,docs)
        oracle=pairmask(a,aid,b,bid,nd,nb)
        name='toy_concept' if concept else 'lexical_hash'
        result[name]={'span_threshold':metrics(oracle,labels)}
        if not concept: continue
        aw,awid,_=flatten(enc,docs,True); bw,bwid,_=flatten(enc,items,True)
        result[name]['whole_threshold']=metrics(pairmask(aw,awid,bw,bwid,nd,nb),labels)
        pref,frac,npairs=prefixmask(a,aid,b,bid,nd,nb); assert np.array_equal(pref,oracle)
        result['prefix']={'exact_item_pair_parity':True,'exact_span_pair_parity':True,'threshold_span_pairs':npairs,'full_span_dot_fraction':frac}
        coverage=coverage_mask(a,ai,b,bi,nd,nb); assert np.all(~coverage|oracle)
        result[name]['all_benchmark_spans_threshold']=metrics(coverage,labels)
        if args.export_native_fixture:
            dest=args.export_native_fixture; dest.mkdir(parents=True,exist_ok=True)
            (dest/'SYNTHETIC_ONLY').write_text('corpus-assay-semantic-dev-fixture-v1\n')
            (dest/'items.txt').write_text('\n'.join(items)+'\n')
            (dest/'docs.txt').write_text('\n'.join(docs)+'\n')
            (dest/'aliases.tsv').write_text(''.join(f'{k}\t{v}\n' for k,v in sorted(CANON.items())))
            (dest/'stop.txt').write_text('\n'.join(sorted(STOP))+'\n')
            (dest/'candidates.txt').write_text(''.join(' '.join(map(str,np.flatnonzero(row)))+'\n' for row in oracle))
            scale_items,_,_=fixture(n=8192)
            for n in (2048,8192): (dest/f'items_{n}.txt').write_text('\n'.join(scale_items[:n])+'\n')
        ix=HashIndex(b,bid); cand,verified,work=ix.query(a,aid,nd,nb)
        assert np.all(~verified|oracle)
        result['lsh']={'tables':ix.tables,'bits':ix.bits,'candidate':metrics(cand,labels),'verified_threshold':metrics(verified,labels),'exact_threshold_doc_item_pair_recall':float((oracle&verified).sum()/oracle.sum()),'mean_span_comparisons_per_doc':work/nd,'full_span_dot_fraction':work/(len(a)*len(b))}
        # Audit exact dual-tree search on a deterministic mixed subset, each entire doc.
        bt=tree(b); total=[0,0,0]; dense=0; sample_rng=random.Random(2712); sample=sorted(i for kind in sorted({x[0] for x in labels}) for i in sample_rng.sample([j for j,x in enumerate(labels) if x[0]==kind],12))
        for i in sample:
            x=a[ai[i]:ai[i+1]]; at=tree(x,leaf=4)
            got,st=dual(x,b,at,bt); exp=set(zip(*np.where(x@b.T>=TAU)))
            assert got==exp,(i,len(got),len(exp))
            total=[a+b for a,b in zip(total,st)]; dense+=len(x)*len(b)
        result['dual_tree']={'docs_audited':len(sample),'exact_span_pair_parity':True,'node_pairs':total[0],'pruned_node_pairs':total[1],'full_span_dot_fraction':total[2]/dense}
        # Warm-cache, single-process wall time, raw text through encoder and retrieval.
        # No IO, exact scanner, index construction, or final verifier.
        for method in ('dense','lsh'):
            trials=[]
            for _ in range(3):
                t=time.perf_counter(); xx,xid,_=flatten(enc,docs)
                if method=='dense': pairmask(xx,xid,b,bid,nd,nb)
                else: ix.query(xx,xid,nd,nb)
                trials.append(time.perf_counter()-t)
            sec=float(np.median(trials)); result[method+'_timing']={'seconds':sec,'docs_per_second':nd/sec,'MB_per_second':result['input_bytes']/1e6/sec,'trials_seconds':trials}
        t=time.perf_counter(); flatten(enc,docs); sec=time.perf_counter()-t
        result['encoding_only']={'seconds':sec,'docs_per_second':nd/sec,'spans':len(a),'benchmark_spans':len(b)}
    result['code_fingerprint']=code_checks()
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
