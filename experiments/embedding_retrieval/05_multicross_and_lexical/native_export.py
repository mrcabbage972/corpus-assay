"""Export rare-unigram and skip-pair reference fixtures for native parity."""
import json, numpy as np
import lexical as lx, synth as gen
from pathlib import Path

def main():
    raw,ds=lx.data();d=ds['development'];res=json.loads(Path('lexical_results.json').read_text());rng=np.random.default_rng(917);n=d['positive'];p=rng.choice(n,300,replace=False);ne=rng.choice(np.arange(n,n+d['negative']),300,replace=False);docs=[d['docs'][i] for i in np.r_[p,ne]]+[d['wrapped'][i] for i in np.r_[p,ne]]+d['background'][:600];big,_=gen.generate(73117,nt=4,nd=200); large=list(dict.fromkeys(d['anchors']+[r['anchor'] for r in big['development']]))
    for kind in ('unigram','skip','hybrid'):
        t=res['methods'][kind+'_local']['calibration']['short']['threshold']
        for anchors in (d['anchors'],large):
            ix=lx.Index(anchors,kind);stem=f'native_{kind}_{ix.n}';
            if Path(stem+'.index.tsv').exists():continue
            scores=ix.scores(docs)
            with open(stem+'.index.tsv','w') as f:
                f.write(f'{ix.n}\t{t:.10g}\n')
                for key,i in ix.vocab.items():
                    postings=zip(ix.mat.indices[ix.mat.indptr[i]:ix.mat.indptr[i+1]],ix.mat.data[ix.mat.indptr[i]:ix.mat.indptr[i+1]])
                    f.write(key+'\t'+' '.join(f'{j}:{w:.10g}' for j,w in postings)+'\n')
            with open(stem+'.docs.tsv','w') as f:
                for doc,row in zip(docs,scores):f.write(','.join(map(str,np.where(row>=t)[0]))+'\t'+doc.replace('\n',' ').replace('\t',' ')+'\n')
            print('EXPORTED',stem,flush=True)
if __name__=='__main__':main()
