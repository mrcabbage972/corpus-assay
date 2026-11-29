#!/usr/bin/env python3
"""Synthetic-only development experiment; no external data or weights."""
import os
os.environ['OMP_NUM_THREADS']='4'; os.environ['MKL_NUM_THREADS']='4'; os.environ['OPENBLAS_NUM_THREADS']='4'
import argparse, json, math, random, re, time, hashlib
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction import FeatureHasher
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize
import torch
from torch import nn
import torch.nn.functional as F

# Independently authored surfaces, separated by |. All facts preserved across surfaces.
# Domain families are split; broad logical schemas and generic question stems are shared.
F={
'count':[
('orchard','apples','{a} collected {x} apples. {b} collected {y}.|{a} picked up {x} pieces of fruit, while {b} gathered {y}.|From the orchard, {b} brought back {y} apples; {a} brought back {x}.|The apple harvest yielded {x} for {a} and {y} for {b}.'),
('library','books','{a} borrowed {x} books and {b} borrowed {y}.|The library lent {x} volumes to {a}, as well as {y} to {b}.|{b} checked out {y} titles. Another borrower, {a}, checked out {x}.|The number of books on loan to {a} is {x}; for {b} it is {y}.'),
('tickets','tickets','{a} sold {x} admission tickets. {b} sold {y}.|At the gate, {x} passes were purchased from {a} and {y} from {b}.|Sales credited to {b} came to {y} tickets; those credited to {a} came to {x}.|{a} handled {x} ticket purchases compared with {y} handled by {b}.'),
('rain','millimeters','At {a} station rainfall was {x} millimeters. At {b} it was {y}.|The rain gauge at {a} recorded {x} mm, compared with {y} mm at {b}.|Precipitation reached {y} millimeters in {b}; the reading for {a} was {x}.|{x} millimeters of rain fell at {a} station and {y} at {b} station.'),
('swimming','laps','{a} completed {x} laps of the pool, and {b} completed {y}.|{a} swam the length of the course {x} times; {b} did so {y} times.|In the pool {b} logged {y} laps. {a} logged {x} laps.|Lap counts for swimmers {a} and {b} were respectively {x} and {y}.'),
('voting','votes','Candidate {a} received {x} votes. Candidate {b} received {y}.|Ballots cast for {a} numbered {x}, while {b} was chosen on {y} ballots.|The tally for {b} stood at {y} votes and the tally for {a} at {x}.|Election officials counted {x} supporters of {a} and {y} supporters of {b}.'),
('repair','bicycles','{a} fixed {x} bicycles this week. {b} fixed {y}.|This week {x} bikes were restored by {a} and {y} by {b}.|{b} completed repairs on {y} bicycles; {a} serviced {x}.|The mechanics closed {x} bike repair jobs for {a} and {y} for {b}.'),
('shipping','parcels','Depot {a} dispatched {x} parcels. Depot {b} dispatched {y}.|There were {x} packages sent from {a} and {y} sent from {b}.|Outbound shipments numbered {y} at depot {b}, compared with {x} at {a}.|The two depots shipped {x} ({a}) and {y} ({b}) packages.'),
('gardening','seedlings','{a} planted {x} seedlings. {b} planted {y}.|{x} young plants were put into the ground by {a}; {y} were put in by {b}.|The planting effort of {b} amounted to {y} seedlings, against {x} from {a}.|New plants in the garden numbered {x} from {a} and {y} from {b}.'),
('energy','energy units','The freezer at {a} uses {x} units of energy. The one at {b} uses {y}.|{a} freezer consumes {x} energy units, versus {y} for {b}.|Energy consumption is {y} units for the freezer at {b} and {x} for that at {a}.|Meter readings for freezers {a} and {b} correspond to {x} and {y} energy units.'),
],
'change':[
('wallet','dollars','{a} had {x} dollars and then {sign} {y} dollars.|{a} started with ${x}; a later transaction {verb} ${y} {prep} the balance.|After a {direction} of {y} dollars, {a} had to update a starting balance of {x}.|The initial cash holding of {a} was {x} dollars, followed by a {y} dollar {direction}.'),
('warehouse','crates','Warehouse {a} held {x} crates before it {sign} {y} crates.|Stock at {a} began at {x} boxes; a shipment {verb} {y} boxes {prep} the inventory.|Following the {direction} of {y} crates, depot {a} updates its original count of {x}.|The inventory of {a} of {x} crates experienced a {y}-crate {direction}.'),
('game','points','Player {a} had {x} points and then {sign} {y} points.|The score for {a} was initially {x}. A play {verb} {y} points {prep} the score.|{a} experienced a {y}-point {direction} on a prior score of {x}.|A score {direction} of {y} followed the initial tally of {a}, which was {x}.'),
('reservoir','liters','Tank {a} contained {x} liters and then {sign} {y} liters.|The starting volume at {a} was {x} L; a transfer {verb} {y} L {prep} the tank.|A {direction} of {y} liters occurred at {a}, which previously held {x} liters.|The original {x} liters of liquid in {a} underwent a volume {direction} of {y} liters.'),
('subscribers','subscribers','Channel {a} had {x} subscribers and then {sign} {y} subscribers.|An audience of {x} followers at {a} later had a {direction} of {y}.|After a {direction} of {y} subscribers, channel {a} revises its initial count of {x}.|The original follower tally of {a} was {x}, before a {direction} of {y}.'),
('elevation','meters','Hiker {a} was at {x} meters elevation and then {sign} {y} meters.|Starting altitude for {a} was {x} m; the next segment {verb} {y} m {prep} the altitude.|After an altitude {direction} of {y} meters, {a} is no longer at the initial height of {x}.|From an original altitude of {x} meters, {a} had a vertical {direction} of {y} meters.'),
('clinic','patients','Clinic {a} had {x} patients waiting and then {sign} {y} patients.|At the start the waiting list at {a} contained {x} names; an update {verb} {y} patients {prep} the list.|Following a {direction} of {y} patients, clinic {a} updates a queue that began with {x}.|The initial queue for clinic {a} was {x}; the number of waiting patients saw a {y}-person {direction}.'),
('battery','charge units','Device {a} had {x} units of charge and then {sign} {y} units.|At first battery {a} stored {x} charge units; a process {verb} {y} units {prep} the charge.|Charge in {a} underwent a {direction} of {y} units from a starting value of {x}.|The charge reading of {a} began at {x} units, followed by a {y}-unit {direction}.'),
('club','members','Club {a} had {x} members and then {sign} {y} members.|Membership at {a} initially stood at {x}; a subsequent {direction} involved {y} people.|After a {direction} of {y} members, {a} must revise its original membership count of {x}.|An enrollment total of {x} for {a} was followed by a {direction} of {y} members.'),
('farm','chickens','Farm {a} had {x} chickens and then {sign} {y} chickens.|The flock at {a} started at {x} birds; a later change {verb} {y} chickens {prep} the flock.|After the {direction} of {y} birds at farm {a}, its former headcount of {x} is outdated.|The chicken population at {a} began at {x} and experienced a {y}-bird {direction}.'),
],
'rate':[
('printer','pages','Printer {a} produces {x} pages per minute for {y} minutes.|{a} runs for {y} minutes at a steady output of {x} sheets each minute.|For a duration of {y} minutes, machine {a} delivers {x} printed pages every minute.|At {x} pages/minute, the printing session on {a} lasts {y} minutes.'),
('pump','liters','Pump {a} moves {x} liters per second for {y} seconds.|{a} operates for {y} seconds, with {x} L transferred each second.|During the {y}-second run, the flow through {a} is {x} liters every second.|The constant flow of {a} is {x} liters/second and the operating time is {y} seconds.'),
('factory','parts','Machine {a} makes {x} parts per hour for {y} hours.|Over a {y}-hour shift, {a} turns out {x} components each hour.|The shift lasts {y} hours; equipment {a} yields {x} parts every hour.|{a} has an hourly production rate of {x} parts and runs for {y} hours.'),
('bus','miles','Bus {a} travels {x} miles per hour for {y} hours.|A journey of {y} hours on bus {a} proceeds at a constant {x} mph.|For {y} hours the vehicle {a} covers {x} miles every hour.|Speed and elapsed time for bus {a} are {x} miles/hour and {y} hours.'),
('bakery','loaves','Oven {a} bakes {x} loaves per hour for {y} hours.|{a} is used for {y} hours at a production pace of {x} breads an hour.|Throughout the {y}-hour baking period, {a} yields {x} loaves each hour.|The hourly bread output of {a} is {x} and its run length is {y} hours.'),
('transcription','words','Worker {a} transcribes {x} words per minute for {y} minutes.|During {y} minutes, {a} types at a steady pace of {x} words each minute.|A session lasting {y} minutes has {a} recording {x} words every minute.|Typing speed for {a} is {x} words/minute; work continues for {y} minutes.'),
('power','energy units','Generator {a} supplies {x} energy units per hour for {y} hours.|{a} delivers {x} units of energy each hour across a period of {y} hours.|For {y} hours, the supply from {a} is maintained at {x} units per hour.|The energy delivery rate at {a} is {x} units/hour with an elapsed time of {y} hours.'),
('download','megabytes','Server {a} sends {x} megabytes per second for {y} seconds.|A transfer lasting {y} seconds from {a} proceeds at {x} MB each second.|Over {y} seconds the server {a} delivers {x} megabytes every second.|The data rate on {a} is {x} MB/s and the transmission lasts {y} seconds.'),
('irrigation','gallons','Sprinkler {a} sprays {x} gallons per minute for {y} minutes.|Water from {a} is dispensed for {y} minutes at a rate of {x} gallons each minute.|Throughout {y} minutes, sprinkler {a} releases {x} gallons every minute.|Irrigation device {a} operates at {x} gallons/minute for a duration of {y} minutes.'),
('packing','cartons','Worker {a} packs {x} cartons per hour for {y} hours.|The packing shift for {a} lasts {y} hours with {x} boxes completed every hour.|For {y} hours, {a} fills cartons at the rate of {x} per hour.|Hourly carton output from {a} is {x}; the shift length is {y} hours.'),
]}
Q={
'count':[('How many {u} altogether?','What is the absolute difference in {u}?'),('Find the combined number of {u}.','By how much do the two counts differ, in {u}?'),('What is the sum of these quantities, in {u}?','Calculate the gap between those amounts, in {u}.'),('Give the aggregate amount in {u}.','Give the magnitude of the difference in {u}.')],
'change':[('How many {u} remain afterward?','How many {u} were there before the change?'),('Determine the updated amount in {u}.','Determine the starting amount in {u}.'),('What is the final level in {u}?','What was the original level in {u}?'),('Find the new total in {u}.','Find the pre-change total in {u}.')],
'rate':[('What is the total in {u} in that time?','What is the total in {u} in twice that time?'),('Compute the total quantity in {u} during the stated interval.','Compute the quantity in {u} over an interval twice as long.'),('Find the amount in {u} for the given duration.','Find the amount in {u} if the duration is doubled.'),('What is the accumulated output in {u} over that period?','What would the output in {u} be over double that period?')],
}

Q_CAL={
'count':[('Report the joint count in {u}.','Report the discrepancy between the counts in {u}.'),('What amount of {u} results from pooling both amounts?','What amount of {u} separates the two counts?'),('State their combined tally in {u}.','State the distance between their tallies in {u}.'),('Calculate the whole quantity in {u}.','Calculate how far apart the values are in {u}.')],
'change':[('Report the resulting quantity in {u}.','Report the quantity in {u} at the outset.'),('How much is present in {u} once the event is over?','How much was present in {u} prior to the event?'),('State the post-event count in {u}.','State the pre-event count in {u}.'),('Calculate the amount of {u} at the end.','Calculate the amount of {u} at the beginning.')],
'rate':[('Report the accumulated amount in {u}.','Report the accumulated amount in {u} over two such intervals.'),('How much in {u} results from one interval?','How much in {u} results from two intervals?'),('State the delivered quantity in {u} at the specified time.','State the delivered quantity in {u} after extending the interval by its original length.'),('Calculate the output in {u} for the specified run.','Calculate the output in {u} if the run is repeated once.')],
}
Q_DEV={
'count':[('Combine these figures into one tally in {u}.','Subtract the smaller figure from the larger, in {u}.'),('What would pooling the two amounts yield in {u}?','What excess does the larger amount have over the smaller in {u}?'),('Report the overall count in {u}.','Report how far one count exceeds the other in {u}.'),('If the amounts were put together, how many {u} would there be?','If the smaller amount were taken away from the larger, how many {u} would be left?')],
'change':[('Calculate the resulting balance in {u}.','Calculate the balance in {u} immediately prior to the event.'),('How much is present in {u} once the event has occurred?','How much was present in {u} at the outset?'),('Report the post-event quantity in {u}.','Report the pre-event quantity in {u}.'),('Give the amount of {u} at the end of the sequence.','Give the amount of {u} at the beginning of the sequence.')],
'rate':[('What quantity in {u} accumulates by the end of the interval?','What quantity in {u} accumulates over two consecutive intervals of that length?'),('Determine the delivered amount in {u} for this run.','Determine the delivered amount in {u} for this run plus another equally long run.'),('How much in {u} will result when the described period elapses?','How much in {u} will result when two such periods elapse?'),('Give the production in {u} over one such interval.','Give the production in {u} over a pair of such intervals.')],
}
NAMES='Avery Blake Casey Dana Ellis Finley Gale Harper Indigo Jules Kai Lane Morgan Noel Oakley Parker Quinn Reese Sage Taylor Umber Vale Wynn Zion Arden Briar Cedar Drew Emery Flynn Gray Hollis Iris Jordan Kelly Lennon'.split()
KINDS=['number','role_swap','entity','intent','polarity']
def render(sc,f,s,v,questions=Q):
    a,b,x,y,i,sg=s; args=dict(a=a,b=b,x=x,y=y,sign='gained' if sg else 'lost',verb='added' if sg else 'removed',prep='to' if sg else 'from',direction='increase' if sg else 'decrease',u=f[1]); return f[2].split('|')[v].format(**args)+' '+questions[sc][v][i].format(**args)
def key(sc,s):
    a,b,x,y,i,sg=s
    return tuple(sorted(((a,x),(b,y))))+(i,) if sc=='count' else (a,x,y,i,sg if sc=='change' else 1)
def sample(r,sc):
    a,b=r.sample(NAMES,2); x,y=r.sample(range(11,99),2)
    sg=r.randrange(2) if sc=='change' else 1
    if sc=='change' and not sg: x,y=max(x,y),min(x,y)
    return a,b,x,y,r.randrange(2),sg
def mutate(r,sc,s,k):
    a,b,x,y,i,sg=s
    if k=='number':
        valid=[(v,y) for v in range(11,99) if v not in (x,y) and (sc!='change' or sg or v>y)]+[(x,v) for v in range(11,99) if v not in (x,y) and (sc!='change' or sg or v<x)]
        x,y=r.choice(valid)
    elif k=='role_swap':
        if sc=='change' and not sg: return None # avoid impossible negative inventories
        x,y=y,x
    elif k=='entity':
        if sc=='count' and r.randrange(2): b=r.choice([n for n in NAMES if n not in (a,b)])
        else: a=r.choice([n for n in NAMES if n not in (a,b)])
    elif k=='intent': i=1-i
    elif k=='polarity':
        if sc!='change' or (sg and x<y): return None
        sg=1-sg
    return a,b,x,y,i,sg

def generate(seed,nt,nd,stress=False):
    rng=random.Random(seed); splits={k:[] for k in ['train','calibration','development']}; assignment={}
    for sc,fs in F.items():
        fs=list(fs); rng.shuffle(fs)
        for fi,f in enumerate(fs):
            part='train' if fi<6 else 'calibration' if fi<8 else 'development'; assignment[f[0]]=part
            questions=(Q_CAL if part=='calibration' else Q_DEV if part=='development' else Q) if stress else Q
            slots=[]; used=set(); n=nt if part=='train' else nd
            # Reserve one-edit neighbors (intent/polarity/swap) to prevent labeled
            # counterfactuals colliding with another actual indexed item.
            blocked=set()
            while len(slots)<n:
                s=sample(rng,sc); ky=key(sc,s)
                if ky in blocked: continue
                used.add(ky); blocked.add(ky); slots.append(s)
                for k in ['intent','polarity','role_swap']:
                    m=mutate(rng,sc,s,k)
                    if m is not None: blocked.add(key(sc,m))
            for j,s in enumerate(slots):
                variants=[]
                for v in ([rng.randint(1,3)] if part=='train' else [1,2,3]):
                    neg={}
                    for k in KINDS:
                        for _ in range(100):
                            m=mutate(rng,sc,s,k)
                            if m is None: break
                            if key(sc,m) not in used: neg[k]=render(sc,f,m,v,questions); break
                        if m is not None and k not in neg: raise ValueError('negative collision')
                    variants.append(dict(style=v,positive=render(sc,f,s,v,questions),negative=neg))
                splits[part].append(dict(id=f'{f[0]}-{j}',family=f[0],schema=sc,anchor=render(sc,f,s,0,questions),variants=variants))
    return splits,assignment

TOK=re.compile(r'[a-z]+|\d+|[^\w\s]',re.I)
def feats(s):
    t=TOK.findall(s.lower()); out=['w:'+x for x in t]+['b:'+x+'_'+y for x,y in zip(t,t[1:])]
    for v in t:
        if v.isalnum():
            v='^'+v+'$'; out.extend('c:'+v[i:i+n] for n in (3,4) for i in range(len(v)-n+1))
    return out

def flatten(records):
    texts=[]; aidx=[]; pos=[]; neg=[]
    for r in records:
        a=len(texts); texts.append(r['anchor']); aidx.append(a)
        for v in r['variants']:
            p=len(texts); texts.append(v['positive']); pos.append((a,p,v['style'],r['family'],r['schema']))
            for k,t in v['negative'].items():
                n=len(texts); texts.append(t); neg.append((a,n,k,r['family'],r['schema'],p))
    return texts,np.array(aidx),pos,neg

class Encoder(nn.Module):
    def __init__(self,h,d,k):
        super().__init__(); self.table=nn.EmbeddingBag(h,d,mode='sum',include_last_offset=True); nn.init.normal_(self.table.weight,std=.03); self.k=k
    def forward(self,idx,off,w):
        z=self.table(idx,off,per_sample_weights=w)
        if self.k:
            ix=z.abs().topk(self.k,dim=-1).indices; z=torch.zeros_like(z).scatter(-1,ix,z.gather(-1,ix))
        return Fnn.normalize(z,dim=-1,eps=1e-8)
# Separate name: family dictionary F is intentional.
Fnn=torch.nn.functional

def tensors(x): return torch.from_numpy(x.indices.astype(np.int64)),torch.from_numpy(x.indptr.astype(np.int64)),torch.from_numpy(x.data.astype(np.float32))
def train(x,pos,neg,name,seed,args):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); model=Encoder(args.hashdim,args.dim,args.sparse_k if name=='sparse_hard' else 0); opt=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.001); hard=name!='dense_random'; pairs=np.array([(p[0],p[1]) for p in pos]); nm={}
    for a,n,k,f,s,p in neg: nm.setdefault(p,[]).append(n)
    hist=[]; start=time.perf_counter()
    for ep in range(args.epochs):
        losses=[]; margins=[]; model.train()
        for batch in np.array_split(rng.permutation(len(pairs)),math.ceil(len(pairs)/args.batch)):
            a,p=pairs[batch].T; n=np.array([rng.choice(nm[i]) for i in p]); b=len(a); z=model(*tensors(x[np.r_[a,p,n] if hard else np.r_[a,p]])); za,zp=z[:b],z[b:2*b]; sim=zp@za.T; labels=torch.arange(b)
            if hard:
                nh=(za*z[2*b:]).sum(-1); ph=(za*zp).sum(-1); logits=torch.cat((sim,nh[:,None]),dim=1)/.07
                loss=.5*(Fnn.cross_entropy(logits,labels)+Fnn.cross_entropy(sim.T/.07,labels))+.8*Fnn.softplus((nh-ph+.15)/.07).mean(); margins.append((ph-nh).detach().mean().item())
            else: loss=.5*(Fnn.cross_entropy(sim/.07,labels)+Fnn.cross_entropy(sim.T/.07,labels))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.item())
        hist.append(dict(epoch=ep+1,loss=float(np.mean(losses)),hard_margin=float(np.mean(margins)) if margins else None)); print(name,seed,hist[-1],flush=True)
    return model,hist,time.perf_counter()-start
@torch.no_grad()
def encode(model,x):
    model.eval(); return np.concatenate([model(*tensors(x[i:i+512])).numpy() for i in range(0,x.shape[0],512)])
def paired(z,p):
    a=[v[0] for v in p]; b=[v[1] for v in p]
    return np.asarray(z[a].multiply(z[b]).sum(1)).ravel() if sp.issparse(z) else np.einsum('ij,ij->i',z[a],z[b])
def cutoff(ns,alpha): return float(np.nextafter(np.sort(ns)[::-1][int(alpha*len(ns))],np.float32(np.inf),dtype=np.float32))
def measure(zc,zd,cal,dev):
    ps=paired(zc,cal[2]); ns=paired(zc,cal[3]); th={'fpr_0.5pct':cutoff(ns,.005),'fpr_5pct':cutoff(ns,.05),'recall_98pct':float(np.sort(ps)[int(.02*len(ps))])}
    return {'calibration':metrics(zc,cal,th),'development':metrics(zd,dev,th)}
def metrics(z,data,th):
    texts,anchors,pos,neg=data; ps=paired(z,pos); ns=paired(z,neg); pf=np.array([p[3] for p in pos]); nf=np.array([p[3] for p in neg]); nk=np.array([p[2] for p in neg]); pv=np.array([p[2] for p in pos]); out=dict(pair_auc=float(roc_auc_score(np.r_[np.ones(len(ps)),np.zeros(len(ns))],np.r_[ps,ns])),positive_mean=float(ps.mean()),negative_mean=float(ns.mean()),n_positive=len(ps),n_negative=len(ns),thresholds={})
    pm={p[1]:v for p,v in zip(pos,ps)}; margins=np.array([pm[n[-1]]-v for n,v in zip(neg,ns)]); out['matched_accuracy']={k:float(np.mean(margins[nk==k]>1e-7)) for k in sorted(set(nk))}; out['matched_margin']={k:float(np.mean(margins[nk==k])) for k in sorted(set(nk))}
    for name,t in th.items():
        out['thresholds'][name]=dict(threshold=t,recall=float(np.mean(ps>=t)),hard_fpr=float(np.mean(ns>=t)),negative_fpr_by_kind={k:float(np.mean(ns[nk==k]>=t)) for k in sorted(set(nk))},recall_by_style={str(k):float(np.mean(ps[pv==k]>=t)) for k in sorted(set(pv))},family={k:dict(recall=float(np.mean(ps[pf==k]>=t)),hard_fpr=float(np.mean(ns[nf==k]>=t))) for k in sorted(set(pf))})
    amap={a:i for i,a in enumerate(anchors)}; ranks=[]; ret={k:[[],[],[]] for k in th}; pairs=[(p,True) for p in pos]+[(p,False) for p in neg]; idx=z[anchors]
    for i in range(0,len(pairs),256):
        batch=pairs[i:i+256]; q=z[[p[1] for p,_ in batch]]; scores=q@idx.T; scores=scores.toarray() if sp.issparse(scores) else scores; origin=np.array([amap[p[0]] for p,_ in batch]); own=scores[np.arange(len(batch)),origin]; mask=np.array([b for _,b in batch]); ranks.extend((scores>=own[:,None]-1e-7).sum(1)[mask].tolist())
        for k,t in th.items():
            nc=(scores>=t).sum(1); ret[k][0]+=nc[mask].tolist(); ret[k][1]+=nc[~mask].tolist(); ret[k][2]+=(own[mask]>=t).tolist()
    r=np.array(ranks); out['retrieval']=dict(indexed_items=len(anchors),recall_at_1=float(np.mean(r<=1)),recall_at_10=float(np.mean(r<=10)),recall_at_50=float(np.mean(r<=50)),mrr=float(np.mean(1/r)))
    for name,(p,n,h) in ret.items():
        p=np.array(p); n=np.array(n); out['thresholds'][name].update(dict(retrieval_recall=float(np.mean(h)),mean_candidates_positive=float(p.mean()),p95_candidates_positive=float(np.percentile(p,95)),mean_candidates_negative=float(n.mean()),negative_any_candidate=float(np.mean(n>0))))
    return out
@torch.no_grad()
def timing(model,texts,hasher,weights):
    torch.set_num_threads(1); times=[]; parts=[]; ss=texts[:2048]
    for _ in range(3):
        start=time.perf_counter(); enc=0
        for i in range(0,len(ss),256):
            x=hasher.transform(feats(s) for s in ss[i:i+256]).multiply(weights).tocsr().astype(np.float32); x.eliminate_zeros(); t=time.perf_counter(); model(*tensors(x)); enc+=time.perf_counter()-t
        times.append((time.perf_counter()-start)*1e6/len(ss)); parts.append(enc*1e6/len(ss))
    torch.set_num_threads(4); return dict(docs=len(ss),batch=256,threads=1,median_total_us_doc=float(np.median(times)),median_embedding_and_pack_us_doc=float(np.median(parts)))
def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='results.json'); p.add_argument('--seed',type=int,default=2711); p.add_argument('--train-per-family',type=int,default=250); p.add_argument('--dev-per-family',type=int,default=120); p.add_argument('--hashdim',type=int,default=16384); p.add_argument('--dim',type=int,default=128); p.add_argument('--sparse-k',type=int,default=16); p.add_argument('--epochs',type=int,default=8); p.add_argument('--batch',type=int,default=192); p.add_argument('--models',nargs='+',default=['dense_random','dense_hard','sparse_hard']); p.add_argument('--model-seeds',nargs='+',type=int,default=[17,29]); p.add_argument('--save-data',action='store_true'); p.add_argument('--stress',action='store_true'); a=p.parse_args(); torch.set_num_threads(4); torch.set_num_interop_threads(1)
    data,assignment=generate(a.seed,a.train_per_family,a.dev_per_family,a.stress); ds={k:flatten(v) for k,v in data.items()}; out=Path(a.out); res=dict(config=vars(a),family_split=assignment,dataset_sha256=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest(),counts={k:dict(items=len(v[1]),positive_pairs=len(v[2]),negative_pairs=len(v[3]),texts=len(v[0])) for k,v in ds.items()},results={}); print('dataset',res['counts'],flush=True)
    if a.save_data: out.with_suffix('.dataset.json').write_text(json.dumps(data))
    hasher=FeatureHasher(n_features=a.hashdim,input_type='string',alternate_sign=False,dtype=np.float32); xs={k:hasher.transform(feats(t) for t in v[0]).tocsr() for k,v in ds.items()}; df=np.bincount(xs['train'].indices,minlength=a.hashdim); w=((np.log((1+xs['train'].shape[0])/(1+df))+1)*(df>0)).astype(np.float32); xs={k:x.multiply(w).tocsr().astype(np.float32) for k,x in xs.items()}
    for x in xs.values(): x.eliminate_zeros()
    cal=ds['calibration']; dev=ds['development']; res['results']['tfidf']=measure(normalize(xs['calibration']),normalize(xs['development']),cal,dev); out.write_text(json.dumps(res,indent=2)); print('tfidf done',flush=True)
    for name in a.models:
        for seed in a.model_seeds:
            m,h,sec=train(xs['train'],ds['train'][2],ds['train'][3],name,seed,a); r=measure(encode(m,xs['calibration']),encode(m,xs['development']),cal,dev); r.update(training_history=h,training_seconds=sec,encoding_timing=timing(m,dev[0],hasher,w)); res['results'][f'{name}_{seed}']=r; out.write_text(json.dumps(res,indent=2)); print('completed',name,seed,sec,flush=True)
    print('done',out,flush=True)
if __name__=='__main__': main()
