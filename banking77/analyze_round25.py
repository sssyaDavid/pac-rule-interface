"""Paired evaluation with exact balanced worlds."""
import json,time,traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .audit_round25 import OUT,design,mapping,masks,digest,write_json
from .rule_learning import OLD,decide,learn,aggregate,execute,worlds

def read(name):
    return json.loads((OUT/name).read_text())

def caches(cfg,groups,shards):
    data={}
    expected={'natural'}|{f'B4_{m}' for m in cfg['mapping_seeds']}
    expected.update(f'{b}_{m}_{s}_{t}' for b in ('B2','B3') for m in cfg['mapping_seeds']
                    for s in shards for t in range(8))
    allq=groups['dev']+groups['validation']
    fp=read('compute_cost.json')['fingerprint']
    for key in sorted(expected):
        r=read('cache/'+key+'.json')
        a=np.array(r['scores'])
        assert r['fingerprint']==fp and digest(r['scores'])==r['checksum']
        assert a.shape==(len(r['ids']),10) and np.isfinite(a).all()
        p=np.exp(a-a.max(1,keepdims=True))
        p/=p.sum(1,keepdims=True)
        assert np.allclose(p,r['probs']) and np.allclose(p.max(1),r['confidence'])
        assert np.array_equal(a.argmax(1),r['pred'])
        if key=='natural':
            assert r['ids']==sorted(set(allq+sum([sum(s,[]) for s in shards.values()],[])))
            natural=dict(zip(r['ids'],p))
        else:
            assert r['ids']==allq
            data[key]=a.argmax(1)
    return natural,data

def rule_stats(tag,rules,target):
    rules=np.atleast_2d(rules)
    hit=rules==target
    coverage=(rules>=0).mean()
    return dict(tag,recovery=hit.mean(),updated_recovery=hit[:,target!=OLD].mean(),
                coverage=coverage,incorrect=((rules>=0)&~hit).mean(),abstention=1-coverage,
                **{f'class_{i}':hit[:,i].mean() for i in OLD})

def utility(tag,b,pred,gold,base,oracle,changed):
    pred=np.atleast_2d(pred)
    c=pred==gold
    count=np.eye(10)[pred].sum(1)
    tp=np.eye(10)[pred]*c[:,:,None]
    f1=(2*tp.sum(1)/(count+np.bincount(gold,minlength=10))).mean()
    return dict(tag,baseline=b,accuracy=c.mean(),macro_f1=f1,updated=c[:,changed].mean(),
                unchanged=c[:,~changed].mean(),gain_pp=100*(c.mean()-base.mean()),
                oracle_gap_pp=100*(oracle.mean()-c.mean()),corrections=(c&~base).sum(1).mean(),
                regressions=(~c&base).sum(1).mean())

def vote(data,b,m,s,idx):
    arr=np.stack([data[f'{b}_{m}_{s}_{t}'][idx] for t in range(8)])
    return np.eye(10)[arr].sum(0).argmax(1)

def evaluate(cfg,rows,groups,shards,nat,data):
    tables={k:[] for k in ['classification_utility','mapping_recovery','replacement_worlds',
                           'mechanism_headroom','disputed_analysis','semantic','query_effects']}
    primary={}
    for split,ids in groups.items():
        ix=slice(0,len(ids)) if split=='dev' else slice(len(groups['dev']),None)
        y=np.array([rows[i][1] for i in ids])
        q=np.array([nat[i].argmax() for i in ids])
        for a in OLD:
            tables['semantic'].append(dict(split=split,role='query',intent=a,accuracy=(q[y==a]==a).mean()))
        for s,slots in shards.items():
            for side,subset in [('public',slots[:8]),('private',slots[8:])]:
                for a in OLD:
                    samples=[nat[i].argmax() for slot in subset for i in slot if rows[i][1]==a]
                    tables['semantic'].append(dict(split=split,role=side,intent=a,shard=s,
                                                   accuracy=(np.array(samples)==a).mean()))
        for m in cfg['mapping_seeds']:
            truth=mapping(m)
            gold=truth[y]
            changed=y!=gold
            base=q==gold
            oracle=truth[q]==gold
            assert np.array_equal(oracle,q==y)
            for s,slots in shards.items():
                public,private=slots[:8],slots[8:]
                old={i:rows[i][1] for i in sum(slots,[])}
                updated={i:truth[a] for i,a in old.items()}
                tag=dict(split=split,mapping=m,shard=s)
                common=dict(B0=q,B1=truth[q],B2=vote(data,'B2',m,s,ix),B3=vote(data,'B3',m,s,ix),
                            B4=data[f'B4_{m}'][ix],B10=np.random.default_rng(250000+m).permutation(10)[q])
                for b,v in common.items():
                    key=dict(tag,setting='B',method='majority',size=10)
                    tables['classification_utility'].append(utility(key,b,v,gold,base,oracle,changed))
                cases=[('B',n,method) for n in (10,20,40) for method in ('majority','confidence','soft','hungarian')]
                cases += [('A',10,'majority'),('C',10,'majority'),('D',5,'majority')]
                for setting,n,method in cases:
                    key=dict(tag,setting=setting,size=n,method=method)
                    main=setting=='B' and n==10 and method=='majority'
                    def fit(group,labels):
                        out=[]
                        for slot in group:
                            p=[nat[i] for i in slot[:n]]
                            if setting=='A':
                                p=np.eye(10)[[old[i] for i in slot[:n]]]
                            obs=[labels[i] for i in slot[:n]]
                            if setting=='C':
                                codes=[f'A{i+1:02}' for i in OLD]
                                obs=[codes.index(codes[j]) for j in obs]
                            out.append(learn(p,obs,method,bijective=True))
                        return np.stack(out)
                    priv=fit(private,updated)
                    pub=fit(public,old)
                    matched=fit(public,updated)
                    rules={k:worlds(pub,priv,masks(k)) for k in range(0,9,2)}
                    b5=execute(rules[8],q)[0]
                    if main:
                        ref=priv.copy()
                    if setting=='C':
                        assert np.array_equal(priv,ref)
                    b9=execute(rules[0],q)[0]
                    b6=execute(rules[4],q)
                    d=(b6!=b6[0]).any(0)
                    b8=np.where(d,b9,b6[0])
                    prior=decide(np.eye(10)[b6].sum(0))
                    prior=np.where(prior<0,q,prior)
                    methods=dict(B5=b5,B6=b6,B7=execute(aggregate(matched),q),B8=b8,B9=b9,
                                 prior=prior,fallback0=np.where(d,q,b6[0]),
                                 private_old=execute(aggregate(fit(private,old)),q))
                    for b,v in methods.items():
                        tables['classification_utility'].append(utility(key,b,v,gold,base,oracle,changed))
                    if split=='dev':
                        freq=np.eye(11)[priv].mean(0)
                        agree=freq.max(1).mean()
                        entropy=-(freq*np.log2(freq.clip(1e-12))).sum(1).mean()
                        for label,r in [('teacher',priv),('B5',rules[8]),('B6',rules[4]),
                                        ('B7',aggregate(matched)),('B9',rules[0])]:
                            tables['mapping_recovery'].append(rule_stats(dict(key,source=label,
                                private_teacher_agreement=agree,private_rule_entropy=entropy),r,truth))
                    for k,r in rules.items():
                        acc=(execute(r,q)==gold).mean(1)
                        for j,x in enumerate(acc):
                            tables['replacement_worlds'].append(dict(key,ratio=k/8,world=j,accuracy=x))
                    wc=b6==gold
                    e=wc.mean(0)
                    tables['mechanism_headroom'].append(dict(key,consensus=1-d.mean(),disputed=d.mean(),
                        world_dependent=d.mean(),utility=e.mean(),fallback=(b8==gold).mean(),
                        gain_fallback_pp=100*(e.mean()-(b8==gold).mean()),prior_only=(prior==gold).mean(),
                        best_fixed_world=wc.mean(1).max(),reachable_oracle=wc.any(0).mean(),
                        pairwise_disagreement=(1-(np.eye(10)[b6].mean(0)**2).sum(1)).mean()))
                    def sub(x):
                        return x[d].mean() if d.any() else np.nan
                    tables['disputed_analysis'].append(dict(key,n=d.sum(),disputed_accuracy=sub(e),
                        fallback=sub(b8==gold),prior=sub(prior==gold),gain_pp=100*sub(e-(b8==gold))))
                    if main:
                        hits={b:np.atleast_2d(v==gold).mean(0) for b,v in {**common,**methods}.items()}
                        hits['updated_gain']=2*changed*(hits['B5']-hits['B0'])
                        primary[split,m,s]=hits
                        for i,id_ in enumerate(ids):
                            tables['query_effects'].append(dict(tag,id=id_,updated=changed[i],disputed=d[i],
                                                               **{b:v[i] for b,v in hits.items()}))
    return {k:pd.DataFrame(v) for k,v in tables.items()},primary


def weights(rng,classes,repeats):
    def sample(n):
        return rng.multinomial(n,np.ones(n)/n,size=repeats)/n
    query=np.zeros((repeats,len(classes)))
    for a in OLD:
        query[:,classes==a]=sample((classes==a).sum())/10
    return query,sample(5),sample(3)

def interval(x,w):
    query,m,s=w
    fixed=query@x.mean((0,1))
    means=(query@x.reshape(15,-1).T).reshape(-1,5,3)
    crossed=np.einsum('ijk,ij,ik->i',means,m,s)
    return [float(v) for v in [x.mean(),*np.quantile(crossed,[.025,.975]),*np.quantile(fixed,[.025,.975])]]

def subset(df):
    return df.query("setting=='B' and size==10 and method=='majority'")

def statistics(cfg,rows,groups,tables,primary):
    stats,seeds,summary=[],[],{}
    pairs=['B5-B0','B6-B0','updated_gain','B6-B8','B5-B2','B5-B3','B3-B2','B6-prior',
           'B5-B9','B7-B9','B5-B7','B5-private_old','B6-fallback0','B6-B5','B4-B2']
    for split,ids in groups.items():
        ms,ss=cfg['mapping_seeds'],cfg['shard_seeds']
        w=weights(np.random.default_rng(cfg['bootstrap_seed']),np.array([rows[i][1] for i in ids]),cfg['bootstrap'])
        intervals={}
        for pair in pairs:
            def effect(h):
                if '-' not in pair:
                    return h[pair]
                a,b=pair.split('-')
                return h[a]-h[b]
            x=np.array([[effect(primary[split,m,s]) for s in ss] for m in ms])*100
            val=interval(x,w)
            intervals[pair]=val
            mat=x.mean(-1)
            stats.append(dict(split=split,comparison=pair,pp=val[0],low=val[1],high=val[2],
                              query_low=val[3],query_high=val[4],mapping_sd=mat.mean(1).std(ddof=1),
                              shard_sd=mat.mean(0).std(ddof=1)))
            for i,m in enumerate(ms+['all']):
                for j,s in enumerate(ss+['all']):
                    take=x if m=='all' else x[i:i+1]
                    if s!='all':
                        take=take[:,j:j+1]
                    delta=take.mean((0,1))
                    lo,hi=np.quantile(w[0]@delta,[.025,.975])
                    seeds.append(dict(split=split,mapping=m,shard=s,comparison=pair,
                                      pp=delta.mean(),query_low=lo,query_high=hi))
        def gate(pair,threshold):
            value,lo,hi,*_=intervals[pair]
            if lo>0 and value>=threshold:
                return 'PASS'
            return 'FAIL' if hi<threshold or hi<=0 else 'INCONCLUSIVE'
        g={'G1':gate('B5-B0',5),'G2':gate('B6-B0',3),
           'G3':'PASS' if intervals['updated_gain'][0]>=10 else 'FAIL','G4':gate('B6-B8',0)}
        pos=sum(a['pp']>0 for a in seeds if a['split']==split and a['comparison']=='B5-B0'
                and a['mapping']!='all' and a['shard']=='all')
        controls=all(intervals[p][1]>0 for p in ['B5-B9','B7-B9','B5-private_old'])
        g['G5']='FAIL' if pos<4 else ('PASS' if controls else 'INCONCLUSIVE')
        query=tables['query_effects'].query('split==@split')
        d=query[query.disputed]
        gap=100*(d.B6-d.B8).mean() if len(d) else 0.
        g['G6']='PASS' if query.disputed.mean()>=.05 and gap>=3 else 'FAIL'
        g['G7']='PASS'
        summary[split]=dict(gates=g,positive_mappings=int(pos),disputed_gain_pp=gap,
            headroom=subset(tables['mechanism_headroom']).query('split==@split').mean(numeric_only=True).to_dict(),
            accuracy=query[list(primary[split,ms[0],ss[0]])[:-1]].mean().to_dict(),intervals_pp=intervals)
    tables['seed_analysis']=pd.DataFrame(seeds)
    tables['statistical_results']=pd.DataFrame(stats)
    tables['matched_controls']=subset(tables['classification_utility']).copy()
    return summary


def fixed_diagnostic(cfg,rows,groups,shards,nat,n):
    # Exploratory. Only private slots present in the current world vote.
    # Also freeze one predetermined world for comparison without gold selection.
    records=[]
    for m in cfg['mapping_seeds']:
        truth=mapping(m)
        for s,slots in shards.items():
            demos={i:truth[rows[i][1]] for i in sum(slots[8:],[])}
            a=np.stack([learn([nat[i] for i in slot[:n]],[demos[i] for i in slot[:n]]) for slot in slots[8:]])
            r=worlds(np.full_like(a,-1),a,masks(4))
            old_obs={i:rows[i][1] for i in sum(slots[:8],[])}
            pub=np.stack([learn([nat[i] for i in slot[:n]],[old_obs[i] for i in slot[:n]]) for slot in slots[:8]])
            mixed=np.where(masks(4)[:,:,None],a,pub)
            # Blind to slot identity and true mapping. Discard votes for the old rule.
            delta=aggregate(np.where(mixed==OLD,-1,mixed))
            for split,ids in groups.items():
                q=np.array([nat[i].argmax() for i in ids])
                g=truth[[rows[i][1] for i in ids]]
                preds=execute(r,q)
                blind=execute(delta,q)
                hit=preds==g
                records.append(dict(split=split,mapping=m,shard=s,size=n,active_private_only=hit.mean(),
                    blind_changes=(blind==g).mean(),blind_dependent=(blind!=blind[0]).any(0).mean(),
                    blind_consensus_fallback=(np.where((blind==blind[0]).all(0),blind[0],q)==g).mean(),
                    world_dependent=(preds!=preds[0]).any(0).mean(),first_world=hit[0].mean(),
                    all_candidate_private=(execute(aggregate(a),q)==g).mean()))
    return pd.DataFrame(records)


def plots(tables):
    out=OUT/'figures'
    out.mkdir(exist_ok=True)
    def finish(name,title,y='Accuracy (%)'):
        plt.title(title,loc='left',fontweight='bold')
        plt.ylabel(y)
        plt.tight_layout()
        plt.savefig(out/(name+'.png'),dpi=155)
        plt.close()
    plt.rcParams.update({'figure.figsize':(9,4.6),'axes.spines.top':False,'axes.spines.right':False,
                         'axes.prop_cycle':plt.cycler(color=['#115e75','#e17a39','#35794b','#8765a0'])})
    u=subset(tables['classification_utility'])
    order=[f'B{i}' for i in range(11)]
    (u.groupby(['baseline','split']).accuracy.mean().unstack().loc[order]*100).plot.bar(rot=0)
    finish('accuracy','Ten-class utility by baseline')
    (u.query("split=='dev'").groupby('baseline')[['updated','unchanged']].mean().loc[order]*100).plot.bar(rot=0)
    finish('updated','Updated and unchanged intents · development')
    r=tables['mapping_recovery'].query("method=='majority'")
    mat=r.groupby(['setting','size','source'])[[f'class_{i}' for i in OLD]].mean()
    mat=mat.loc[mat.index.get_level_values(2).isin(['teacher','B5','B6'])]
    plt.figure(figsize=(8,7))
    plt.imshow(mat,aspect='auto',cmap='GnBu',vmin=0,vmax=1)
    plt.colorbar(label='Recovery')
    plt.yticks(range(len(mat)),[' '.join(map(str,i)) for i in mat.index])
    plt.xticks(OLD)
    finish('recovery','Rule recovery by original intent','Setting / examples / source')
    v=tables['replacement_worlds'].query("split=='dev' and method=='majority' and setting=='B'")
    (v.groupby(['ratio','size']).accuracy.mean().unstack()*100).plot(marker='o')
    plt.xlabel('Private slot fraction')
    finish('curve','Balanced replacement worlds · development')
    seed=tables['seed_analysis']
    seed=seed.query("split=='dev' and mapping!='all' and shard!='all' and comparison=='B6-B0'")
    seed.pivot(index='mapping',columns='shard',values='pp').plot.bar(rot=0)
    finish('seeds','Half-private gain by mapping and shard','Gain (pp)')
    head=subset(tables['mechanism_headroom'])
    p=head.groupby('split')[['fallback','prior_only','utility','best_fixed_world','reachable_oracle']].mean()
    p.columns=['B8','Prior mode','B6','Best fixed*','Reachable*']
    (p.T*100).plot.bar(rot=0)
    finish('headroom','World dependence · * hindsight diagnostics')


def main():
    start=time.time()
    cfg=read('config.json')
    rows,names,groups,shards,cap,hist=design(cfg)
    assert not cfg['pac_dp'] and cfg['official_test']=='CLOSED' and cfg['bootstrap']==10000
    assert read('split.json')==dict(groups=groups,shards={str(s):v for s,v in shards.items()})
    assert len(set(tuple(mapping(m)) for m in cfg['mapping_seeds']))==5
    assert all(len(masks(k))==n and (masks(k).sum(1)==k).all() for k,n in zip(range(0,9,2),[1,28,70,28,1]))
    nat,data=caches(cfg,groups,shards)
    tables,primary=evaluate(cfg,rows,groups,shards,nat,data)
    tables['private_only_diagnostic']=pd.concat([fixed_diagnostic(cfg,rows,groups,shards,nat,n) for n in cfg['sizes']])
    summary=statistics(cfg,rows,groups,tables,primary)
    for split in groups:
        diag=tables['private_only_diagnostic'].query("split==@split")
        summary[split]['blind_exploratory']=diag.groupby('size').mean(numeric_only=True).to_dict('index')
    tables['world_masks']=pd.DataFrame([dict(ratio=k/8,world=i,private=''.join(map(str,mask.astype(int))))
                                        for k in range(0,9,2) for i,mask in enumerate(masks(k))])
    tables['intents']=pd.DataFrame(dict(intent=OLD,name=names))
    for key,df in tables.items():
        df.to_csv(OUT/(key+'.csv'),index=False)
    plots(tables)
    lines=['# Round 25','', '|Baseline|Dev (%)|Validation (%)|','|---|---:|---:|']
    for b,v in summary['dev']['accuracy'].items():
        lines.append(f"|{b}|{100*v:.2f}|{100*summary['validation']['accuracy'][b]:.2f}|")
    for split,record in summary.items():
        lines+=['',split+' '+str(record['gates']),'','|Contrast|pp|95% crossed CI|95% query CI|',
                '|---|---:|---:|---:|']
        for pair,(v,l,h,a,b) in record['intervals_pp'].items():
            lines.append(f'|{pair}|{v:.2f}|[{l:.2f}, {h:.2f}]|[{a:.2f}, {b:.2f}]|')
    (OUT/'table.md').write_text('\n'.join(lines)+'\n')
    cost=read('compute_cost.json')
    logs=[]
    for seed in (101,202,303):
        r=read(f'legacy_{seed}.json')
        logs.append({k:v for k,v in r.items() if k!='scores'})
    cost['historical_rescore_seconds']=sum(r['seconds'] for r in logs)
    cost['analysis_seconds']=time.time()-start
    cost['total_inference_seconds']=cost['gpu_seconds']+cost['historical_rescore_seconds']
    summary['historical_corrected']=logs
    write_json(OUT/'compute_cost.json',cost)
    write_json(OUT/'summary.json',summary)
    write_json(OUT/'remaining_tasks.json',[])
    write_json(OUT/'progress.json',dict(status='complete',predictions=246,**cost))
    (OUT/'COMPLETED').write_text(cost['fingerprint']+'\n')

if __name__=='__main__':
    try:
        main()
    except Exception:
        write_json(OUT/'progress.json',{'status':'analysis_error'})
        with (OUT/'errors.log').open('a') as f:
            traceback.print_exc(file=f)
        raise
