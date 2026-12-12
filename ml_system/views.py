"""Fixed matched comparisons on structured and optional text features."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .recipes import vectorizer
from .task import Task


# The ancestry of each comparison also defines its minimum available inputs.
BANK = {
    'metadata': (None, 'Standardize historical numeric features inside each fold.'),
    'style': ('metadata', 'Add the specified row-local numeric descriptors.'),
    'word': ('style', 'Add sparse word and phrase signals while keeping numeric descriptors.'),
    'mixed': ('word', 'Add character n-grams to the joint word and numeric representation.'),
    'trees': ('style', 'Model nonlinear interactions on the same structured descriptors.'),
}


def validate(spec):
    names = spec['candidates']
    if (not isinstance(names,list) or not names or names[0] != 'metadata'
            or len(set(names)) != len(names) or not set(names) <= set(BANK)
            or any(BANK[k][0] not in names[:i] for i,k in enumerate(names) if i)):
        raise ValueError('List each candidate after its matched control')
    folds, limit, seed = spec['folds'],spec['max_fits'],spec['seed']
    if (any(type(x) is not int for x in (folds,limit,seed)) or folds<2 or seed<0 or seed+folds>=2**32
            or limit < len(names)*(folds+1) or not np.isfinite(spec['minimum_gain'])
            or spec['minimum_gain']<0):
        raise ValueError('Invalid seed, gain or fit budget')
    task = Task(spec['name'],spec['target'],spec['metric'],spec['split'],
                group=spec.get('group'),time=spec.get('time'),gap=spec.get('gap',0))
    if (task.metric not in ('auc','average_precision','log_loss','rmse')
            or task.split not in ('iid','group','time')
            or (task.split=='group') != bool(task.group)
            or (task.split=='time') != bool(task.time)
            or type(task.gap) is not int or task.gap<0 or task.gap and not task.time
            or task.classification != ('positive_label' in spec)):
        raise ValueError('Use binary probability scoring with a positive label or single-output RMSE')
    if (not isinstance(spec['numeric'],list) or not spec['numeric']
            or not isinstance(spec.get('extra',[]),list)
            or bool(spec.get('extra')) != ('style' in names)
            or bool(spec.get('text')) != ('word' in names)):
        raise ValueError('Expected exactly the feature blocks used by the candidates')
    cols = [spec['id'],task.target,*fields(spec),*[x for x in (task.time,task.group) if x]]
    if any(not isinstance(x,str) or not x.strip() for x in cols) or len(cols)!=len(set(cols)):
        raise ValueError('Features, ID, split column and target must have distinct names')
    return task


def fields(spec):
    return [*spec['numeric'], *spec.get('extra',[]), *([spec['text']] if spec.get('text') else [])]


def blocks(frame, task, spec):
    y = task.target_values(frame)
    rows = np.arange(len(y))
    n = spec['folds']
    opts = dict(n_splits=n,shuffle=True,random_state=spec['seed'])
    if task.time:
        times = frame[task.time]
        if not pd.api.types.is_numeric_dtype(times):
            times = pd.to_datetime(times,utc=True,format='ISO8601')
        if times.isna().any():
            raise ValueError('Invalid timestamp')
        levels, codes = np.unique(times,return_inverse=True)
        folds = [(rows[np.isin(codes,a)],rows[np.isin(codes,b)])
                 for a,b in TimeSeriesSplit(n_splits=n,gap=task.gap).split(levels)]
    elif task.group:
        groups = frame[task.group].to_numpy()
        cv = (StratifiedGroupKFold if task.classification else GroupKFold)(**opts)
        folds = list(cv.split(rows,y,groups))
    else:
        cv = (StratifiedKFold if task.classification else KFold)(**opts)
        folds = list(cv.split(rows,y))
    seen = np.concatenate([b for _,b in folds])
    if len(np.unique(seen))!=len(seen) or not task.time and len(seen)!=len(rows):
        raise ValueError('Unexpected validation coverage')
    for a,b in folds:
        if (not len(a) or not len(b) or np.intersect1d(a,b).size
                or task.time and codes[a].max()+task.gap>=codes[b].min()
                or task.group and np.intersect1d(groups[a],groups[b]).size
                or task.classification and any(len(np.unique(y[z]))!=2 for z in (a,b))):
            raise ValueError('Invalid development boundary or class coverage')
    return folds


def build(spec, task, name, seed):
    numeric = spec['numeric'] + ([] if name=='metadata' else spec['extra'])
    num = make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),
                        StandardScaler())
    parts = [('numeric',num,numeric)]
    if name in ('word','mixed'):
        parts.append(('word',vectorizer('word'),spec['text']))
    if name=='mixed':
        parts.append(('char',vectorizer('char'),spec['text']))
    if name=='trees':
        cls = HistGradientBoostingClassifier if task.classification else HistGradientBoostingRegressor
        estimator = cls(max_iter=120,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1.,
                        early_stopping=False,random_state=seed)
    else:
        estimator = (LogisticRegression(C=1.,max_iter=1000,random_state=seed)
                     if task.classification else Ridge(alpha=10,solver='lsqr'))
    return make_pipeline(ColumnTransformer(parts,sparse_threshold=1.),estimator)
