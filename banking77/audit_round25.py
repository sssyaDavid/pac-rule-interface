"""Train-only input, historical replay and fixed-split checks."""
from pathlib import Path
from itertools import combinations
import json, hashlib
import numpy as np
import pyarrow as pa
from .data import sample_classes, text_key, write_json
from .label_mapping import business_rule_remap

ROOT = Path('outputs/banking77')
OUT = ROOT/'round25'
OLD = ROOT/'round23'


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def train():
    path, = (Path.home()/'.cache/huggingface/datasets/PolyAI___banking77').glob('default/*/*/banking77-train.arrow')
    raw = pa.ipc.open_stream(str(path)).read_all()
    names = json.loads(raw.schema.metadata[b'huggingface'])['info']['features']['label']['names']
    classes = sample_classes(names, 10, 42)
    labels = [names[i] for i in classes]
    assert labels == json.loads((OLD/'label_view.json').read_text())['names']
    rows, seen = {}, set()
    for i, r in enumerate(raw.to_pylist()):
        key = text_key(r['text'])
        if not key or key in seen:
            continue
        seen.add(key)
        if r['label'] in classes:
            rows[f'train_{i}'] = [r['text'].strip(), classes.index(r['label'])]
    return rows, labels


def masks(n):
    return np.array([[i in subset for i in range(8)] for subset in combinations(range(8), n)])


def replay(rows):
    used, queries, results = set(), set(), {}
    for seed in [42, 101, 202, 303]:
        root = OLD/'teacher_predictions' if seed == 42 else ROOT/'round24/teacher_predictions'/f'seed{seed}'
        files = sorted(root.glob('**/D_rule_0.5/*.json'))
        assert len(files) == (100 if seed == 42 else 150)
        records = [json.loads(f.read_text()) for f in files]
        ids = {r['query_id'] for r in records}
        assert len(ids) == len(files)
        m = np.array(business_rule_remap(10, .5, 42 if seed == 42 else 1001*(seed//101))['new_from_old'])
        # Independent pairs were 101/1001, 202/2002, 303/3003.
        pub, priv, natural, y, fs = [], [], [], [], []
        for r in records:
            text, a = rows[r['query_id']]
            assert text == r['query_text'] and a == r['gold_label_original']
            assert m.tolist() == r['remap']['new_from_old'] and m[a] == r['gold_label']
            y.append(a)
            d = r['d_baselines']
            natural.append(d['D1_zero_shot_natural']['label_id'])
            fs.append(d['D6_natural_plus_updated_lookup']['mapped_label_id'])
            for side, dest in [('public',pub),('private',priv)]:
                teachers = r[side+'_teachers']
                dest.append([t['label_id'] for t in teachers])
                for t in teachers:
                    assert t['label_id'] == np.argmax(t['scores'])
                    assert not ids.intersection(t['demo_ids'])
                    used.update(t['demo_ids'])
            for t in d['D7_updated_public_matched_volume']+[d['D6_natural_plus_updated_lookup']]:
                used.update(t.get('demo_ids',[]))
        y = np.array(y)
        gold = m[y]
        def vote(x):
            return np.eye(10)[x].sum(-2).argmax(-1)
        old = vote(np.array(pub)) == gold
        new = vote(np.array(priv)) == gold
        w = vote(np.where(masks(4)[:, None, :], priv, pub))
        e = (w == gold).mean(0)
        results[seed] = dict(n=len(y), M1=(m[natural]==gold).mean(), M2=old.mean(), M5=new.mean(),
                             M6=e.mean(), M7=(fs==gold).mean(), private_pp=100*(new.mean()-old.mean()),
                             replacement_pp=100*(e.mean()-old.mean()), updated=new[y!=gold].mean(),
                             unchanged=new[y==gold].mean(), overlap_previous=len(ids & queries))
        queries.update(ids)
    for p in (OLD/'teacher_predictions').glob('*/*/*.json'):
        r=json.loads(p.read_text())
        for side in r['demo_ids'].values():
            for group in side:
                used.update(group)
    return results,queries,used


if __name__=='__main__':
    rows,names=train()
    results,q,u=replay(rows)
    print(results)
    for excluded in [set(),q,q|u]:
        print(np.bincount([a for i,(_,a) in rows.items() if i not in excluded], minlength=10))


def design(cfg):
    rows, names = train()
    history, prior, used = replay(rows)
    for file in (ROOT/'round24'/'checkpoints').glob('*_bundle.json'):
        prior.update(json.loads(file.read_text())['query_ids'])
    rng = np.random.default_rng(cfg['split_seed'])
    pools, groups, cap = [], {'dev':[], 'validation':[]}, []
    for a in range(10):
        ids = [i for i in sorted(rows) if rows[i][1]==a]
        fresh = rng.permutation([i for i in ids if i not in prior]).tolist()
        cap.append([len(ids),len(fresh),len(set(fresh)-used)])
        for key,n in cfg['queries_per_class'].items():
            assert len(fresh)>=n
            groups[key].extend(fresh[:n])
            fresh=fresh[n:]
        pools.append(sorted(set(ids)-set(groups['dev']+groups['validation'])))
    for v in groups.values():
        rng.shuffle(v)
    eval_ids = groups['dev']+groups['validation']
    assert len(set(eval_ids))==len(eval_ids) and not prior.intersection(eval_ids)
    shards = {}
    for seed in cfg['shard_seeds']:
        rng = np.random.default_rng(seed)
        by_class = [rng.permutation(p)[:64].reshape(16,4) for p in pools]
        slots = []
        for t in range(16):
            slots.append([str(by_class[a][t,j]) for j in range(4) for a in rng.permutation(10)])
        flat = sum(slots,[])
        assert len(set(flat+eval_ids))==640+len(eval_ids)
        shards[seed]=slots
    return rows,names,groups,shards,cap,history


def mapping(seed):
    info=business_rule_remap(10,.5,seed)
    assert info['bijective'] and info['n_classes_changed']==5
    return np.array(info['new_from_old'])
