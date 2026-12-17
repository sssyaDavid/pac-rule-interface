"""Exploratory only. Re-score the exact R24 private prompts and reconstruct left-pad bias."""
from .audit_round25 import ROOT,OUT,train,digest,write_json,mapping
from .run_round25 import CFG,IntentScorer,render
import numpy as np
import torch,json,time


@torch.inference_mode()
def score(engine, prompts, names):
    enc=lambda x:engine.tokenizer.encode(x,add_special_tokens=False)
    lab=[enc(l) for l in names]
    lengths=list(map(len,lab))
    pad=[max(lengths[j//4*4:j//4*4+4])-k for j,k in enumerate(lengths)]
    p=max(pad)
    queries=[enc(x) for x in prompts]
    n=len(queries)
    size=max(map(len,queries))+sum(lengths)-10
    x=np.zeros((n,size),dtype=np.int64)
    positions=x.copy()
    mask=np.zeros((n,1,size,size),bool)
    gather,targets=[],[]
    for i,r in enumerate(queries):
        q=len(r)
        x[i,:q]=r
        positions[i,:q]=np.arange(q)
        mask[i,0,:q,:q]=np.tri(q,dtype=bool)
        mask[i,0,q:,:q]=True
        ix=list(range(q-p-1,q-1))
        a=q
        for t in lab:
            b=a+len(t)-1
            ix.extend([q-1,*range(a,b)])
            x[i,a:b]=t[:-1]
            positions[i,a:b]=np.arange(b-a)+q
            mask[i,0,a:b,a:b]=np.tri(b-a,dtype=bool)
            a=b
        gather.append(ix)
        targets.append(r[-p:]+sum(lab,[]))
    gpu=lambda a:torch.as_tensor(a,device='cuda')
    model=engine.model
    m=torch.zeros(mask.shape,dtype=model.dtype,device='cuda').masked_fill_(~gpu(mask),-torch.inf)
    h=model.model(input_ids=gpu(x),position_ids=gpu(positions),attention_mask=m,use_cache=False).last_hidden_state
    h=h[torch.arange(n,device='cuda')[:,None],gpu(gather)]
    lp=-torch.nn.functional.cross_entropy(model.lm_head(h).float().flatten(0,1),gpu(targets).flatten(),reduction='none').reshape(n,-1)
    a=p
    correct,bad=[],[]
    for k,d in zip(lengths,pad):
        correct.append(lp[:,a:a+k].mean(1))
        bad.append((lp[:,a:a+k].sum(1)+lp[:,p-d:p].sum(1))/(k+d))
        a+=k
    return torch.stack([torch.stack(correct,1),torch.stack(bad,1)],1).cpu().numpy()


def main():
    rows,names=train()
    engine=None
    for seed in (101,202,303):
        paths=sorted((ROOT/f'round24/teacher_predictions/seed{seed}/D_rule_0.5').glob('*.json'))
        records=[json.loads(p.read_text()) for p in paths]
        out=OUT/f'legacy_{seed}.json'
        fp=digest([records,CFG,names,rows])
        if out.exists() and json.loads(out.read_text())['signature']==fp:
            continue
        if engine is None:
            engine=IntentScorer(CFG['model'])
        start=time.time()
        prompts=[]
        y=[]
        history=[]
        for r in records:
            rule=mapping(r['mapping_seed'])
            y.append(r['gold_label_original'])
            for t in r['private_teachers']:
                demos=[dict(text=rows[i][0],display_label=names[rule[rows[i][1]]]) for i in t['demo_ids']]
                prompts.append(render(engine,r['query_text'],demos,names,None))
                history.append(t['label_id'])
        preds=[]
        batch=12
        while len(preds)<len(prompts):
            try:
                preds.extend(score(engine,prompts[len(preds):len(preds)+batch],names))
            except torch.cuda.OutOfMemoryError:
                if batch==1:
                    raise
                batch//=2
                torch.cuda.empty_cache()
        scores=np.array(preds)
        pred=scores.argmax(2)
        vote=np.eye(10)[pred.reshape(-1,8,2)].sum(1).argmax(-1)
        g=rule[y]
        hit=vote==g[:,None]
        data=dict(signature=fp,seconds=time.time()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                  correct_vs_reconstructed=hit.mean(0).tolist(),updated=hit[g!=y].mean(0).tolist(),
                  historical_top1_match=float((pred[:,1]==history).mean()),scores=scores.tolist())
        print(seed,{k:v for k,v in data.items() if k!='scores'},flush=True)
        write_json(out,data)


if __name__=='__main__':
    main()
