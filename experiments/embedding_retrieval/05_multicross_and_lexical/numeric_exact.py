"""Digit/number-word normalization as an independent exact-match evidence channel.
Only synthetic inputs, no production scanner parity claim.
"""
import re,random,collections,json
from pathlib import Path
import synth,lexical

def rawtok(s):return tuple(lexical.TOKEN.findall(s.lower()))
def canon(s):return rawtok(lexical.numeric(s))
def grams(t,n=13):return set(zip(*(t[i:] for i in range(n))))
def main():
    data,_=synth.generate(); rows=[r for r in data['development'] if not r['schema'].startswith('code') and re.search(r'\b\d+\b',r['anchor'])]; anchors=[r['anchor'] for r in rows];rng=random.Random(711);raw=[rawtok(s) for s in anchors];normalized=[canon(s) for s in anchors];rg=list(map(grams,raw));ng=list(map(grams,normalized));counts=collections.defaultdict(collections.Counter)
    for i,a in enumerate(anchors):
        p=re.sub(r'\b\d+\b',lambda m:synth.words(int(m[0])).replace(' ','-' if rng.random()<.5 else ' '),a);matches=list(re.finditer(r'\b\d+\b',a));m=rng.choice(matches);v=int(m[0]);mut=a[:m.start()]+str(v+1 if v<99 else v-1)+a[m.end():];h=re.sub(r'\b\d+\b',lambda m:synth.words(int(m[0])),mut)
        for k,s in [('digit_to_words',p),('changed_number',h)]:
            r=rawtok(s);n=canon(s);c=counts[k];c['n']+=1;c['raw_whole_origin']+=int(r==raw[i]);c['numeric_whole_origin']+=int(n==normalized[i]);c['raw_whole_any']+=int(r in raw);c['numeric_whole_any']+=int(n in normalized);c['raw_13_origin']+=int(len(grams(r)&rg[i])>=3);c['numeric_13_origin']+=int(len(grams(n)&ng[i])>=3)
    res={'counts':dict(counts),'note':'Toy digit-to-word rewriting only. Whole-item equality is a candidate evidence signal, not provenance. 13-gram control uses prototype tokenization, not corpus-assay normalization.'};Path('numeric_results.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
if __name__=='__main__':main()
