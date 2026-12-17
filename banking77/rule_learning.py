"""Only observable evidence enters local learners. -1 denotes abstention."""
import numpy as np
from scipy.optimize import linear_sum_assignment

K = 10
OLD = np.arange(K)


def decide(count):
    top = count.max(-1,keepdims=True)
    unique = np.isclose(count,top,atol=1e-12,rtol=0).sum(-1)==1
    return np.where(unique & (top[...,0]>0),count.argmax(-1),-1)


def learn(probs, observed, method='majority', *, bijective=False):
    p = np.asarray(probs)
    hard = np.eye(K)[p.argmax(1)]
    if method=='confidence':
        hard *= p.max(1,keepdims=True)
    elif method=='soft':
        hard=p
    elif method not in ('majority','hungarian'):
        raise ValueError(method)
    count = hard.T @ np.eye(K)[observed]
    if method!='hungarian':
        return decide(count)
    if not bijective:
        raise ValueError('assignment requires a bijective task')
    def optimum(c):
        a,b=linear_sum_assignment(c,maximize=True)
        return b,c[a,b].sum()
    best,score=optimum(count)
    # Only retain supported edges present in every optimal matching.
    out=np.full(K,-1)
    for a,b in enumerate(best):
        if count[a,b]>0:
            alt=count.copy()
            alt[a,b]=-1
            if optimum(alt)[1]<score:
                out[a]=b
    return out


def aggregate(teachers):
    return decide(np.eye(K+1)[teachers].sum(axis=-3)[...,:K])


def execute(rule, natural):
    return np.where(rule<0,OLD,rule)[...,natural]


def worlds(public,private,mask):
    return aggregate(np.where(mask[:,:,None],private,public))
