"""Fresh synthetic-only families. Each record has a semantic frame and matched mutations.
Code equivalence is an artificial positive label, not evidence of provenance.
"""
import random, re, json, hashlib, itertools
import numpy as np
NAMES='Avery Blake Casey Dana Ellis Finley Gale Harper Indigo Jules Kai Lane Morgan Noel Oakley Parker Quinn Reese Sage Taylor Umber Vale Wynn Zion Arden Briar Cedar Drew Emery Flynn Gray Hollis Iris Jordan Kelly Lennon'.split()
# Distinct domain lexicons; each tuple gives anchor wording and paraphrase wording.
F={
 'transfer':[('stock','warehouse','crates','boxes'),('cash','bank','dollars','bucks'),('garden','nursery','plants','seedlings'),('library','archive','books','volumes'),('bikes','garage','bicycles','bikes'),('grain','silo','sacks','bags')],
 'route':[('flight','plane','airport','airfield'),('rail','train','station','terminal'),('cargo','truck','depot','hub'),('water','ferry','port','harbor'),('hike','walker','camp','shelter'),('space','probe','base','outpost')],
 'relation':[('loan','lent','borrowed','a camera','a picture-taking device'),('gift','gave','received','a scarf','a neck warmer'),('trade','sold','bought','a bicycle','a two-wheeler'),('send','mailed','got','a letter','a written message'),('teach','taught','learned','a tune','a melody'),('rent','leased','rented','a cabin','a cottage')],
 'policy':[('park','permit','parking pass','authorization to park'),('lab','badge','lab access','entry to the laboratory'),('club','membership','gym access','use of exercise facilities'),('travel','visa','entry permit','permission to enter'),('media','subscription','streaming access','ability to watch'),('store','receipt','refund','money back')],
 'code_filter':[(x,) for x in ['temperature','inventory','balance','duration','rating','distance']],
 'code_map':[(x,) for x in ['speed','weight','pressure','volume','height','score']],
}
SMALL='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(); TENS='zero ten twenty thirty forty fifty sixty seventy eighty ninety'.split()
def words(x): return SMALL[x] if x<20 else TENS[x//10]+(' '+SMALL[x%10] if x%10 else '')
def sample(r,s):
 a,b,c=r.sample(NAMES,3); x,y,z=r.sample(range(12,90),3)
 if s.startswith('code'): return (r.randrange(11,90),r.randrange(2,21),r.randrange(2,21),r.randrange(2),r.randrange(2))
 return a,b,c,x,y,z,r.randrange(2),r.randrange(2)
def key(s,v):
 if s.startswith('code'): return v
 a,b,c,x,y,z,i,p=v
 if s=='transfer':return a,b,c,x,y,z,i,p
 if s=='route':return a,b,c,x,y,z,i,p
 if s=='relation':return a,b,c,i,p # quantities unused
 if s=='policy':return a,b,c,x,y,i,p # z unused

def mutate(r,s,v,k):
 if s.startswith('code'):
  x,y,z,i,p=v
  if k=='number': x=r.choice([j for j in range(11,90) if j!=x])
  elif k=='binding':
   if y==z:return None
   y,z=z,y
  elif k=='operator': i=1-i
  elif k=='intent':p=1-p
  return x,y,z,i,p
 a,b,c,x,y,z,i,p=v
 if k=='entity':a=r.choice([n for n in NAMES if n not in (a,b,c)])
 elif k=='binding':
  if s=='relation':a,b=b,a
  elif s=='policy':x,y=y,x
  else:x,y=y,x
 elif k=='number':
  if s=='relation':return None
  x=r.choice([j for j in range(12,90) if j not in (x,y,z)])
 elif k=='intent':i=1-i
 elif k=='operator':p=1-p
 return a,b,c,x,y,z,i,p

def render(s,f,v,style,split):
 # style 0 canonical; 1 reordering + synonyms; 2 more aggressive wording/number words;
 # style 3 independent held-out phrasing (never used in training).
 if s.startswith('code'):
  x,y,z,i,p=v; op='>' if i else '<'; inv='<=' if i else '>='; sign='+' if p else '-'; unit=f[0]
  if s=='code_filter':
   if style==0:return f'def filter_{unit}(values):\n    return [v {sign} {y} - {z} for v in values if v {op} {x}]'
   if style==1:return f'def process(seq):\n    result = []\n    for item in seq:\n        if item {op} {x}:\n            result.append((item {sign} {y}) - {z})\n    return result'
   if style==2:return f'def run(items):\n    selected = filter(lambda n: {x} {"<" if i else ">"} n, items)\n    return list(map(lambda n: (n {sign} {y}) - {z}, selected))'
   return f'def solve(data):\n    out = []\n    for num in data:\n        if num {inv} {x}:\n            continue\n        delta = {"-" if not p else ""}{y}\n        out.append(num + delta - {z})\n    return out'
  if style==0:return f'def adjust_{unit}(values):\n    return [v {sign} {y} if v {op} {x} else v - {z} for v in values]'
  if style==1:return f'def process(seq):\n    result = []\n    for item in seq:\n        if item {op} {x}:\n            result.append(item {sign} {y})\n        else:\n            result.append(item - {z})\n    return result'
  if style==2:return f'def run(items):\n    return list(map(lambda n: (n - {z}) if n {inv} {x} else (n {sign} {y}), items))'
  return f'def solve(data):\n    out = []\n    for num in data:\n        delta = -{z}\n        if {x} {"<" if i else ">"} num:\n            delta = {"-" if not p else ""}{y}\n        out.append(num + delta)\n    return out'
 a,b,c,x,y,z,i,p=v; X,Y,Z=(x,y,z) if style<2 else tuple(map(words,(x,y,z))); Yminus=y-1 if style<2 else words(y-1)
 if s=='transfer':
  _,place,u,alt=f; verb='received' if p else 'sent'; pre='from' if p else 'to'; reverse='sent' if p else 'received'; revpre='to' if p else 'from'
  bodies=[f'{a} has {X} {u} at the {place}. {b} {reverse} {Y} {u} {revpre} {a}. {a} also received {Z} {u} from {c}.',f'{c} delivered {Z} {alt} to {a}. Starting with {X}, {a} {verb} {Y} {alt} {pre} {b}.',f'At first {a} held {X} {alt}. A transfer of {Y} {alt} went '+(f'from {b} into {a}' if p else f'from {a} into {b}')+f'; another {Z} arrived from {c}.',f'From an opening inventory of {X} {alt}, {a} '+(f'took delivery of {Y} from {b}' if p else f'dispatched {Y} to {b}')+f' and accepted {Z} from {c}.']
  qs=[('What is the final amount held by '+a+'?','What is the net transfer to '+a+'?'),('Find the ending total.','Find the overall change.'),('Give the amount remaining with '+a+'.','Give the difference from the initial amount.'),('Report the closing inventory.','Report the movement relative to the opening inventory.')]
 elif s=='route':
  _,vehicle,u,alt=f; direction='east' if p else 'west'; opposite='west' if p else 'east'
  bodies=[f'A {vehicle} goes {X} kilometers from {a} {u} to {b} {u} heading {direction}. It then goes {Y} kilometers {opposite} to {c} and {Z} kilometers {direction} beyond {c}.',f'Leaving {a}, a {vehicle} travels toward the {direction} for {X} km to {b}; it turns back {Y} km to {c}, then resumes the first heading for {Z} km.',f'A {vehicle} covers {X} km in the {direction}ward direction, between {a} and {b}, reverses for {Y} to {c}, then continues {Z} in the original direction.',f'The {vehicle} itinerary starts at {a}: {X} km {direction}bound to {b}, a {Y} km return leg to {c}, then {Z} km toward the {direction}.']
  qs=[('What is the total distance traveled?','What is the signed eastward displacement?'),('Compute the path length.','Compute the net displacement, taking east as positive.'),('Give the length of the whole journey.','Give the position relative to the start, with east positive.'),('Report the cumulative mileage in kilometers.','Report the final offset on an east-positive axis.')]
 elif s=='relation':
  _,act,inv,obj,alt=f
  # p switches the secondary source/destination, never contradicts first relation.
  bodies=[f'{a} {act} {obj} to {b}. {c} {act} {obj} to {a}.' if p else f'{a} {act} {obj} to {b}. {a} {act} {obj} to {c}.',f'{b} {inv} {alt} from {a}; '+(f'{a} {inv} {alt} from {c}.' if p else f'{c} {inv} {alt} from {a}.'),f'One exchange of {alt} had {a} as source and {b} as recipient. The other ran '+(f'from {c} to {a}.' if p else f'from {a} to {c}.'),f'The first {alt} went from {a} to {b}. In the second transaction, '+(f'{c} was the provider and {a} the recipient.' if p else f'{a} was the provider and {c} the recipient.')]
  qs=[(f'Who was the source for {b}?',f'Who was the source for the second exchange?'),(f'Name the provider to {b}.','Identify the giver in the later transaction.'),(f'From whom did {b} obtain it?','Who supplied the other item?'),(f'Identify the party who furnished it to {b}.','Identify the supplier for exchange two.')]
 elif s=='policy':
  _,req,u,alt=f; join='and' if p else 'or'; gate='both' if p else 'at least one of'
  bodies=[f'{a} grants {u} when an applicant has a {req} valid for at least {X} days {join} has paid at least {Y} dollars. {b} has a {req} for {X} days and paid {y-1} dollars. {c} has no {req} and paid {Y} dollars.',f'Under {a} rules, {gate} these criteria must hold: fee of {Y} dollars or more; {req} lasting {X} days or more. {b} has a {req} valid for {X} days and paid {Yminus}; {c} paid {Y} but has no {req}.',f'To obtain {alt} from {a}, one must satisfy {gate} two requirements: a payment no smaller than {Y} and a {req} good for {X} days or longer. {b} has a {req} lasting {X} days and paid {Yminus} dollars; {c} paid {Y} but lacks a {req}.',f'The policy at {a} for {alt} requires '+('the conjunction' if p else 'the inclusive disjunction')+f' of minimum fee {Y} dollars and minimum {req} term {X} days. {b} holds the {req} for exactly {X} days and has a payment of {Yminus} dollars; {c} has no {req} and paid {Y} dollars.']
  qs=[(f'Is {b} eligible?',f'Is {c} eligible?'),(f'Does {b} qualify?',f'Does {c} qualify?'),(f'Should the request from {b} be approved?',f'Should the request from {c} be approved?'),(f'Determine authorization for {b}.',f'Determine authorization for {c}.')]
 else:raise ValueError(s)
 return bodies[style]+' '+qs[style][i]

# Ensure code keys identify functions, even where two syntactic parameter sets give
# identical behavior. Filter combines offsets, map ignores sign distinction at equality.
def semkey(s,v):
 if s=='code_filter':
  x,y,z,i,p=v;return x,(y if p else -y)-z,i
 if s=='code_map':
  x,y,z,i,p=v;return x,(y if p else -y),-z,i
 return key(s,v)

def generate(seed=9301,nt=100,nd=50):
 rng=random.Random(seed); splits={p:[] for p in ('train','calibration','development')}; assignment={}
 for s,fams in F.items():
  fs=list(fams); rng.shuffle(fs); entries=[]; used=set(); blocked=set()
  for fi,f in enumerate(fs):
   split='train' if fi<3 else 'calibration' if fi==3 else 'development'; assignment[f[0]]=split
   for j in range(nt if split=='train' else nd):
    while True:
     v=sample(rng,s); ky=semkey(s,v)
     if ky not in blocked and (s!='code_map' or v[1]!=v[2]) and (s!='transfer' or v[7] or v[3]+v[5]>=v[4]):break
    used.add(ky); blocked.add(ky)
    for k in ('binding','intent','operator'):
     w=mutate(rng,s,v,k)
     if w is not None:blocked.add(semkey(s,w))
    entries.append((f,split,j,v))
  for f,split,j,v in entries:
   vs=[]
   for style in ([1,2] if split=='train' else [1,2,3]):
    neg={}; kinds=['number','binding','intent','operator']+([] if s.startswith('code') else ['entity'])
    for k in kinds:
     for _ in range(50):
      w=mutate(rng,s,v,k)
      if w is None:break
      if semkey(s,w)==semkey(s,v) or semkey(s,w) in used:continue
      if s=='code_map' and w[1]==w[2]:continue
      if s=='transfer' and not w[7] and w[3]+w[5]<w[4]:continue
      neg[k]=render(s,f,w,style,split);break
    # Same-style negatives; code additionally checked against execution over a complete small input range.
    a=render(s,f,v,0,split); pos=render(s,f,v,style,split)
    if s.startswith('code'):
     def output(code):
      env={};exec(code,env);fn=next(v for k,v in env.items() if k!='__builtins__');return fn(list(range(-100,201)))
     assert output(a)==output(pos),(s,a,pos)
     neg={k:n for k,n in neg.items() if output(n)!=output(a)}
    assert len(neg)>=2,(s,v,neg)
    vs.append(dict(style=style,positive=pos,negative=neg))
   splits[split].append(dict(id=f'{f[0]}-{j}',family=f[0],schema=s,anchor=render(s,f,v,0,split),variants=vs))
 return splits,assignment

# Preserve case in code only through word features? lexical baseline uses lower case as prior run.
TOK=re.compile(r'[a-z]+|\d+|[^\w\s]',re.I)
def flatten(records):
 texts=[]; aidx=[]; pos=[]; neg=[]
 for r in records:
  a=len(texts);texts.append(r['anchor']);aidx.append(a)
  for v in r['variants']:
   p=len(texts);texts.append(v['positive']);pos.append((a,p,v['style'],r['family'],r['schema']))
   for k,t in v['negative'].items():
    n=len(texts);texts.append(t);neg.append((a,n,k,r['family'],r['schema'],p))
 return texts,np.array(aidx),pos,neg
if __name__=='__main__':
 d,a=generate();print({k:(len(v),len(flatten(v)[2]),len(flatten(v)[3])) for k,v in d.items()}); print(json.dumps(a,indent=2)); print(json.dumps(d['development'][:1],indent=2))
