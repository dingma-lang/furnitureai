"""Fixed CPU ridge estimators and paired source-group assessment."""
from collections import Counter
import numpy as np
from scipy.stats import rankdata
from spatial_e import PLAN,check

ARMS=('constant','individual','spatial')


def grouped_folds(keys):
    sizes=Counter(keys[:,0])
    ranked=sorted(sizes,key=lambda g:(-sizes[g],g))
    k=PLAN['folds']
    fold={}
    for i,g in enumerate(ranked):
        block,r=divmod(i,k)
        fold[g]=k-1-r if block%2 else r
    return np.array([fold[g] for g in keys[:,0]])


def weights(keys,grouped=True):
    counts=Counter(tuple(row[:3]) for row in keys)
    groups=Counter(k[0] for k in counts)
    w=np.array([1/(counts[tuple(r[:3])]*(groups[r[0]] if grouped else 1)) for r in keys])
    return w/w.sum()


def median(y,w):
    order=np.argsort(y,kind='stable')
    c=np.cumsum(w[order])
    i=int(np.searchsorted(c,.5-1e-12))
    return float(y[order[i:i+2]].mean() if abs(c[i]-.5)<1e-12 else y[order[i]])


def transform(X,model):
    return np.clip((X-model['center'])*model['scale'],-4,4)*model['block_scale']


def fit(X,y,w):
    blocks=PLAN['blocks'] if X.shape[1]==sum(PLAN['blocks']) else PLAN['blocks'][:-1]
    check(X.shape==(len(y),sum(blocks)) and np.isfinite(X).all() and np.all((y>=0)&(y<=1))
          and np.all(w>0) and np.isclose(w.sum(),1),'Training array')
    center=w@X
    sd=np.sqrt(w@(X-center)**2)
    model=dict(center=center,scale=np.divide(1.,sd,out=np.zeros_like(sd),where=sd>1e-10),
               block_scale=np.repeat(1/np.sqrt(blocks),blocks))
    design=transform(X,model)
    bias=w@design
    A=np.sqrt(w[:,None])*(design-bias)
    b=np.sqrt(w)*(y-w@y)
    # Dual form solves at most 164 rows. Intercept is unpenalized.
    coefficient=A.T@np.linalg.solve(A@A.T+PLAN['ridge']*np.eye(len(A)),b)
    intercept=w@y-bias@coefficient
    residual=A@coefficient-b
    objective=residual@residual+PLAN['ridge']*(coefficient@coefficient)
    stationarity=np.linalg.norm(A.T@residual+PLAN['ridge']*coefficient)
    check(np.isfinite(objective) and np.isfinite(intercept) and stationarity<1e-8,'Ridge optimality')
    return dict(model,coef=coefficient,intercept=intercept,objective=objective,stationarity=stationarity)


def predict(X,model):
    y=transform(X,model)@model['coef']+model['intercept']
    check(np.isfinite(y).all(),'Nonfinite prediction')
    return np.clip(y,0,1)


def corr(y,p):
    if np.ptp(y)==0 or np.ptp(p)==0:
        return None
    return float(np.corrcoef(y,p)[0,1])


def metrics(y,p,keys):
    def errors(mask):
        e=(p-y)[mask]
        if not len(e):
            return dict(n=0)
        return dict(n=len(e),mae=float(abs(e).mean()),bias=float(e.mean()),target=float(y[mask].mean()),
                    predicted=float(p[mask].mean()),instance_mae=float(weights(keys[mask],False)@abs(e)),
                    group_mae=float(weights(keys[mask])@abs(e)))
    return dict(**errors(np.ones(len(y),bool)),pearson=corr(y,p),spearman=corr(rankdata(y),rankdata(p)),
                moderate=errors(y<PLAN['high_iou']),high=errors(y>=PLAN['high_iou']))


def summarize(y,pred,keys,folds):
    measures={arm:metrics(y,pred[arm],keys) for arm in ARMS}
    groups=[]
    for g in sorted(set(keys[:,0])):
        sub=keys[:,0]==g
        groupkeys=keys[sub]
        w=weights(groupkeys)
        scores={k:float(w@abs(pred[k][sub]-y[sub])) for k in ARMS}
        groups.append(dict(group=str(g),fold=int(folds[sub][0]),queries=len(groupkeys),
                      instances=len(set(map(tuple,groupkeys[:,:3]))),**scores,
                      vs_constant=scores['constant']-scores['spatial'],
                      vs_individual=scores['individual']-scores['spatial']))
    for arm in ARMS:
        check(abs(np.mean([r[arm] for r in groups])-measures[arm]['group_mae'])<1e-12,'Group weights')
    return measures,groups


def paired(groups):
    rng=np.random.default_rng(PLAN['seed'])
    n=len(groups)
    # Resample fixed paired OOF errors, never refit. Does not include fold-fit variability.
    indices=rng.integers(0,n,size=(PLAN['bootstrap'],n))
    result={}
    for k in ('constant','individual'):
        delta=np.array([r['vs_'+k] for r in groups])
        leave=(delta.sum()-delta)/(n-1)
        result[k]=dict(wins=int((delta>0).sum()),losses=int((delta<0).sum()),mean_gain=float(delta.mean()),
            median_gain=float(np.median(delta)),drop_one_min=float(leave.min()),drop_one_max=float(leave.max()),
            bootstrap95=np.quantile(delta[indices].mean(1),[.025,.975]).tolist())
    return result


def gate(measures,uncertainty):
    a,b,c=[measures[k] for k in ARMS]
    gain=1-c['group_mae']/a['group_mae'] if a['group_mae'] else 0.
    flags=dict(constant_gain=gain>=PLAN['min_relative_gain'],
               individual_gain=c['group_mae']<b['group_mae'],
               high_quality=c['high']['mae']<=min(a['high']['mae'],b['high']['mae'])+PLAN['high_mae_tolerance'],
               distributed=uncertainty['constant']['drop_one_min']>0)
    return dict(relative_gain=gain,checks=flags,passed=all(flags.values()))


def cross_validate(X,y,keys):
    folds=grouped_folds(keys)
    predictions={k:np.full(len(y),np.nan) for k in ARMS}
    info=[]
    for fold in range(PLAN['folds']):
        test=folds==fold
        train=~test
        for col in range(3):
            check(not set(keys[train,col])&set(keys[test,col]),'Source, photo or object overlap')
        w=weights(keys[train])
        reference=median(y[train],w)
        predictions['constant'][test]=reference
        info.append(dict(fold=fold,train=int(train.sum()),test=int(test.sum()),
                         constant=reference,groups=sorted(set(keys[test,0].tolist()))))
        for arm,n in [('individual',526),('spatial',sum(PLAN['blocks']))]:
            model=fit(X[train,:n],y[train],w)
            predictions[arm][test]=predict(X[test,:n],model)
            info[-1][arm]=dict(objective=float(model['objective']),stationarity=float(model['stationarity']))
    check(all(np.isfinite(v).all() for v in predictions.values()),'Out-of-fold coverage')
    measures,groups=summarize(y,predictions,keys,folds)
    uncertainty=paired(groups)
    return dict(folds=info,measures=measures,groups=groups,paired=uncertainty,gate=gate(measures,uncertainty)),predictions
