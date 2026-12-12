"""Recompute C73 development choices and independent rank-sum AUC without loading models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from benchmarks.campaign.mle_pizza_trial import SPEC, REPORT, ID, LABEL, row
from ml_system import submission, views
from ml_system.campaign.blind import digest
from ml_system.campaign.mle_replay import verify
from ml_system.fit_budget import FitBudget, sha
from ml_system.sealed import read
from ml_system.sealed_search import manifest


def auc(y,v):
    y,v = np.asarray(y),np.asarray(v)
    if (y.ndim!=1 or v.shape!=y.shape or set(y)!={0,1}
            or not np.isfinite(v).all() or np.any((v<0)|(v>1))):
        raise ValueError('Require binary labels and aligned probabilities')
    n = int(y.sum())
    return float((rankdata(v,method='average')[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def replay(reg, folds, y, cache):
    oof = {}
    indices = np.concatenate([b for _,b in folds])
    if not np.array_equal(np.sort(indices),np.arange(len(y))):
        raise ValueError('Incomplete training coverage')
    for k in reg['candidates']:
        oof[k] = np.concatenate([cache[k,i] for i in range(len(folds))])
    scores = {k:auc(y[indices],p) for k,p in oof.items()}
    ranked = sorted(scores,key=scores.get,reverse=True)
    top = ranked[0]
    ensemble = ranked[:3]
    average = np.mean([oof[k] for k in ensemble],axis=0)
    candidate = auc(y[indices],average)
    gains = []
    for i,(_,b) in enumerate(folds):
        mean = np.mean([cache[k,i] for k in ensemble],axis=0)
        gains.append(auc(y[b],mean)-auc(y[b],cache[top,i]))
    use = candidate-scores[top]>reg['minimum_gain'] and sum(d>0 for d in gains)>len(folds)//2
    return (ensemble if use else [top]),scores


def check(root):
    spec = read(SPEC)
    saved = read(REPORT)
    task = spec['contract']
    for part in ('public','private'):
        if verify(root/part,spec['prepared_md5'][part])!=saved['preparation']['files'][part]:
            raise ValueError('Invalid evaluation population')
    for role in ('train','test'):
        encoded = pd.DataFrame([row(r,role=='train') for r in read(root/'public'/(role+'.json'))])
        if encoded.to_csv(index=False).encode()!=(root/'inputs'/(role+'.csv')).read_bytes():
            raise ValueError('Feature reconstruction failed')
    truth = pd.read_csv(root/'private/test.csv')
    y = truth[LABEL].to_numpy()
    scores = {}
    for seed in spec['seeds']:
        p = root/'fits'/str(seed)/'run'
        r = saved['results'][str(seed)]
        cfg = dict(task,seed=seed,protocol=sha(SPEC))
        train = submission.table(root/'inputs/train.csv',cfg,'train')
        folds = views.blocks(train,views.validate(cfg),cfg)
        receipt = read(p/'result.json')
        if (receipt!=read(root/'grades/report.json')['results'][str(seed)]['receipt']
                or sha(p/'result.json')!=read(root/'frozen.json')[str(seed)]
                or manifest(folds)!=read(p/'plan.json')['splits']):
            raise ValueError('Changed registration')
        records = FitBudget(p/'attempts',cfg['max_fits']).records()
        if digest(records)!=receipt['refit']['ledger'] or len(records)>cfg['max_fits']:
            raise ValueError('Invalid attempt records')
        cache = {}
        for record in records:
            if record['status']!='ok':
                raise ValueError('Incomplete fit')
            f = p/'attempts'/record['artifact']
            if f.resolve().parent!=(p/'attempts').resolve() or sha(f)!=record['artifact_sha256']:
                raise ValueError('Changed training artifact')
            if record['phase']=='development':
                cache[record['recipe'],record['fold']] = np.load(f,allow_pickle=False)[:,1]
        chosen,dev = replay(cfg,folds,train[LABEL].to_numpy(),cache)
        if chosen!=receipt['refit']['members'] or chosen!=r['receipt']['refit']['members']:
            raise ValueError('Invalid held selection')
        for k,v in dev.items():
            if abs(v-r['receipt']['selection']['pooled_oof'][k])>1e-12:
                raise ValueError('Inconsistent out-of-fold AUC')
        scores[seed] = {}
        outputs = {}
        for k in [*cfg['candidates'],'selected']:
            f = p/'export'/(k+'.csv')
            if sha(f)!=r['receipt']['export']['files'][k]:
                raise ValueError('Changed prediction bytes')
            frame = pd.read_csv(f,float_precision='round_trip')
            if not truth[ID].equals(frame[ID]):
                raise ValueError('Wrong prediction order')
            outputs[k] = frame[LABEL].to_numpy()
            value = auc(y,outputs[k])
            if round(value,5)!=r['auc'][k]:
                raise ValueError('Official and independent AUC disagree')
            scores[seed][k] = value
        if not np.array_equal(outputs['selected'],np.mean([outputs[k] for k in chosen],axis=0)):
            raise ValueError('Submission differs from selected predictors')
    return scores


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    print(json.dumps(check(parser.parse_args().root.resolve()),indent=2))
