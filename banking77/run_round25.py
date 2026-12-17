"""Offline Round 25. Share the prompt prefix and score only candidate tokens."""
import copy
import json
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import torch
import yaml
from .audit_round25 import OUT, design, digest, mapping, masks, write_json
from .teacher_inference import IntentScorer, build_prompt
from .rule_learning import learn, worlds, OLD

START=time.time()
CFG=yaml.safe_load(Path('banking77/config_round25.yaml').read_text())
CACHE=OUT/'cache'
stats={'gpu_seconds':0.,'oom':0,'prompts':0,'batch':CFG['batch']}


def save(status,**extra):
    write_json(OUT/'progress.json',dict(status=status, elapsed=time.time()-START,**stats,**extra))


def render(engine,text,examples,labels,lines):
    return engine.render(build_prompt(text,examples,labels,'natural',lines))


@torch.inference_mode()
def score(engine,texts,examples,labels,lines=None,check=False):
    """One prefix KV cache. Each suffix has 10 mutually invisible causal branches."""
    model=engine.model
    enc=lambda s:engine.tokenizer.encode(s,add_special_tokens=False)
    prompts=[render(engine,x,examples,labels,lines) for x in texts]
    ids=[enc(p) for p in prompts]
    prefix=enc(render(engine,'R25SPLIT',examples,labels,lines).split('R25SPLIT')[0])[:-2]
    assert all(row[:len(prefix)]==prefix for row in ids)
    lab=[enc(l) for l in labels]
    for name,t in zip(labels,lab):
        assert enc(prompts[0]+name)==ids[0]+t
    tensor=lambda x:torch.as_tensor(x,device='cuda')
    past=model.model(input_ids=tensor([prefix]),use_cache=True).past_key_values
    offset=len(prefix)
    targets=tensor(sum(lab,[]))
    which=tensor(np.repeat(np.arange(10),list(map(len,lab))))
    def batch(rows):
        n=len(rows)
        tails=[r[offset:] for r in rows]
        size=max(map(len,tails))+sum(len(t)-1 for t in lab)
        assert size+offset<4096
        x=np.zeros((n,size),dtype=np.int64)
        positions=x.copy()
        allow=np.zeros((n,1,size,offset+size),dtype=bool)
        allow[:,:,:,:offset]=True
        gather=[]
        for i,tail in enumerate(tails):
            q=len(tail)
            x[i,:q]=tail
            positions[i,:q]=np.arange(q)+offset
            allow[i,0,:q,offset:offset+q]=np.tri(q,dtype=bool)
            allow[i,0,q:,offset:offset+q]=True
            a=q
            ix=[]
            for t in lab:
                b=a+len(t)-1
                ix.extend([q-1,*range(a,b)])
                x[i,a:b]=t[:-1]
                positions[i,a:b]=np.arange(b-a)+q+offset
                allow[i,0,a:b,offset+a:offset+b]=np.tri(b-a,dtype=bool)
                a=b
            gather.append(ix)
        cache=copy.copy(past)
        cache.layers=[copy.copy(l) for l in past.layers]
        for l in cache.layers:
            l.keys=l.keys.expand(n,-1,-1,-1)
            l.values=l.values.expand(n,-1,-1,-1)
        mask=torch.zeros(allow.shape,dtype=model.dtype,device='cuda').masked_fill_(~tensor(allow),-torch.inf)
        hidden=model.model(input_ids=tensor(x),position_ids=tensor(positions),attention_mask=mask,
                           past_key_values=cache,use_cache=True).last_hidden_state
        h=hidden[torch.arange(n,device='cuda')[:,None],tensor(gather)]
        values=[]
        for chunk,t in zip(h.flatten(0,1).split(512),targets.repeat(n).split(512)):
            values.append(-torch.nn.functional.cross_entropy(model.lm_head(chunk).float(),t,reduction='none'))
        lp=torch.cat(values).reshape(n,-1)
        return torch.stack([lp[:,which==j].mean(1) for j in range(10)],1).cpu().numpy()
    start=0
    out=[]
    while start<len(ids):
        try:
            arr=batch(ids[start:start+stats['batch']])
        except torch.cuda.OutOfMemoryError:
            if stats['batch']==1:
                raise
            stats['batch']//=2
            stats['oom']+=1
            torch.cuda.empty_cache()
            continue
        assert np.isfinite(arr).all()
        out.extend(arr)
        start+=len(arr)
    if check:
        for j in {0,len(ids)-1}:
            baseline=[]
            for t in lab:
                logits=model(input_ids=tensor([ids[j]+t]),use_cache=False,
                             logits_to_keep=len(t)+1).logits[0,:-1].float()
                baseline.append(-torch.nn.functional.cross_entropy(logits,tensor(t)).item())
            err=float(np.max(abs(out[j]-baseline)))
            print('reference error',err,'top',np.argmax(out[j]),np.argmax(baseline),flush=True)
            assert err<.20 and (np.argmax(out[j])==np.argmax(baseline) or np.ptp(sorted(baseline)[-2:])<.15)
    return np.array(out)


def run():
    rows,names,groups,shards,capacity,hist=design(CFG)
    CACHE.mkdir(parents=True,exist_ok=True)
    cfg=dict(CFG,capacity=capacity)
    write_json(OUT/'config.json',cfg)
    write_json(OUT/'historical_replay.json',hist)
    write_json(OUT/'split.json',dict(groups=groups,shards=shards))
    # CPU identity and balanced replacement checks before model loading.
    test=mapping(1001)
    assert np.array_equal(learn(np.eye(10),test),test)
    for k,count in zip(range(0,9,2),[1,28,70,28,1]):
        assert len(masks(k))==count and np.allclose(masks(k).mean(0),k/8)
    assert (worlds(np.tile(OLD,(8,1)),np.tile(test,(8,1)),masks(4))[:,test!=OLD]==-1).all()
    files=sorted(f for f in Path(CFG['model']).iterdir() if f.is_file())
    fp=digest([cfg,names,[(f.name,f.stat().st_size,f.stat().st_mtime_ns) for f in files],
               Path(__file__).read_text().split('def run():')[0],Path('banking77/teacher_inference.py').read_text(),
               torch.__version__,__import__('transformers').__version__])
    print('capacity',capacity,'fingerprint',fp)
    codes=[f'A{i+1:02}' for i in range(10)]
    ids=sorted(set(sum(groups.values(),[])+sum([sum(s,[]) for s in shards.values()],[])))
    queries=groups['dev']+groups['validation']
    jobs=[('natural',ids,[],names,None)]
    for m in CFG['mapping_seeds']:
        rule=mapping(m)
        jobs.append((f'B4_{m}',queries,[],names,[f'{names[i]} -> {names[j]}' for i,j in enumerate(rule)]))
        for s,slots in shards.items():
            for t,slot in enumerate(slots[8:]):
                for tag,labels in [('B2',names),('B3',codes)]:
                    demos=[dict(text=rows[i][0],display_label=labels[rule[rows[i][1]]]) for i in slot[:10]]
                    jobs.append((f'{tag}_{m}_{s}_{t}',queries,demos,labels,None))
    engine=None
    todo={}
    for key,indices,demos,labels,lines in jobs:
        texts=[rows[i][0] for i in indices]
        sig=digest([fp,key,indices,texts,demos,labels,lines])
        path=CACHE/(key+'.json')
        if path.exists():
            data=json.loads(path.read_text())
            if data['signature']==sig and data['checksum']==digest(data['scores']) and data['ids']==indices:
                continue
        todo[key]=(indices,texts,demos,labels,lines,sig,path)
    if not todo and (OUT/"compute_cost.json").exists() and json.loads((OUT/"compute_cost.json").read_text())["fingerprint"]==fp:
        print("Verified existing predictions",fp)
        return
    def remaining():
        write_json(OUT/'remaining_tasks.json',list(todo)+['analysis'])
    remaining()
    if todo:
        save('loading')
        engine=IntentScorer(CFG['model'])
        print('GPU',torch.cuda.get_device_name(),torch.cuda.mem_get_info())
    for key in list(todo):
        indices,texts,demos,labels,lines,sig,path=todo[key]
        if time.time()-START>10.5*3600:
            raise TimeoutError('analysis reserve')
        save('inference',job=key,remaining=len(todo))
        begin=time.time()
        check=key in ('natural','B2_1001_101_0','B3_1001_101_0','B4_1001')
        if check:
            score(engine,texts[:3],demos,labels,lines,check=True)
        scores=score(engine,texts,demos,labels,lines)
        delta=time.time()-begin
        stats['gpu_seconds']+=delta
        stats['prompts']+=len(indices)
        stats['peak_bytes']=torch.cuda.max_memory_allocated()
        p=torch.tensor(scores).softmax(-1).numpy()
        write_json(path,dict(signature=sig,fingerprint=fp,ids=indices,scores=scores.tolist(),
                             checksum=digest(scores.tolist()),pred=p.argmax(1).tolist(),
                             confidence=p.max(1).tolist(),probs=p.tolist(),seconds=delta))
        del todo[key]
        remaining()
        print(key,round(delta,2),stats['peak_bytes'],len(todo),'left')
        if key=='B3_1001_101_0':
            print('pilot estimate seconds',stats['gpu_seconds']+120*(delta+json.loads((CACHE/'B2_1001_101_0.json').read_text())['seconds']))
    stats['fingerprint']=fp
    stats['elapsed_seconds']=time.time()-START
    write_json(OUT/'compute_cost.json',stats)
    save('predictions_ready')


if __name__=='__main__':
    try:
        run()
    except Exception:
        save('error')
        with (OUT/'errors.log').open('a') as f:
            traceback.print_exc(file=f)
        raise
