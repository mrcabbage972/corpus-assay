"""Calibration-only decision thresholds and scattering stress test."""
import json,random,hashlib
from pathlib import Path
import numpy as np
import lexical as lx

def cutoff(ns,alpha=.005):
    # Strict tie-safe threshold at most alpha calibration flags.
    ns=np.sort(ns)[::-1];k=int(alpha*len(ns));return float(np.nextafter(np.float32(ns[k]),np.float32(np.inf)))
def main():
    raw,ds=lx.data();lr=json.loads(Path('lexical_results.json').read_text());rng=random.Random(7123);d=ds['development'];scattered=[];p=[]
    # Every indexed token survives, but no local passage contains the whole item.
    # Partition shuffled distinct words into 4 groups, separated by long unrelated prose.
    # This is an adversarial synthetic negative, not a natural web document.
    for j,s in enumerate(d['anchors']):
        t=list(dict.fromkeys(lx.tokens(s)));rng.shuffle(t);chunks=[t[i::4] for i in range(4)];parts=[]
        for group in chunks:parts.append(' '.join(group));parts.extend(lx.background(rng,8))
        scattered.append('\n\n'.join(parts))
    result={}
    for kind,loc in [('unigram',True),('unigram',False),('skip',True),('hybrid',True),('hybrid',False)]:
        name=kind+('_local' if loc else '_global');key=name if name in lr['methods'] else 'unigram_local';ret=lr['methods'][key]['calibration']['short']['threshold'];ixc=lx.Index(ds['calibration']['anchors'],kind);ixd=lx.Index(d['anchors'],kind);c=ds['calibration'];pc=c['positive'];pd=d['positive'];scores_c=ixc.scores(c['docs'],local=loc);t=cutoff(scores_c[pc:].max(1));scores=ixd.scores(d['docs'],local=loc);own=scores[np.arange(len(d['origin'])),d['origin']];m=ixd.scores(scattered,local=loc);r=dict(retrieval_threshold=ret,detection_threshold=t,calibration_detection_fpr=float((scores_c[pc:].max(1)>=t).mean()),detection_recall=float((own[:pd]>=t).mean()),detection_fpr=float((scores[pd:].max(1)>=t).mean()),candidate_scatter_origin=float((m[np.arange(len(m)),np.arange(len(m))]>=ret).mean()),candidate_scatter_any=float((m.max(1)>=ret).mean()),candidate_scatter_mean=float((m>=ret).sum(1).mean()),detection_scatter_any=float((m.max(1)>=t).mean()))
        result[name]=r;Path('stress_results.json').write_text(json.dumps(result,indent=2));print(name,r,flush=True)
if __name__=='__main__':main()
