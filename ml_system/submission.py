"""Select on training folds, refit on all allowed rows, then serve unlabeled test IDs."""
import argparse
from contextlib import closing
import csv
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import sealed, views, workflow
from .campaign.blind import digest
from .fit_budget import FitBudget, sha
from .runner import select_policy, predictions, write_json
from .sealed import read
from .sealed_search import implementation_sha256, manifest
from .task import score


def pin(path, obj):
    if not path.exists():
        write_json(path,obj)
    if read(path)!=obj:
        raise ValueError('Frozen record changed: '+path.name)


def versions():
    return dict(pipeline=implementation_sha256(), entrypoint=sha(Path(__file__)),
                views=sha(Path(views.__file__)), isolation=sha(Path(workflow.__file__)),
                packages={p:version(p) for p in ('numpy','pandas','scikit-learn','scipy','joblib','threadpoolctl')})


def table(file, spec, role):
    task = views.validate(spec)
    key, label = spec['id'],task.target
    with file.open(newline='',encoding='utf-8-sig') as stream:
        header = next(csv.reader(stream))
    if len(set(header))!=len(header) or key not in header:
        raise ValueError('Duplicate column names or absent ID')
    dtypes = {k:'string' for k in (key,task.group,spec.get('text')) if k}
    data = pd.read_csv(file,dtype=dtypes, float_precision='round_trip',keep_default_na=False)
    if not len(data) or data[key].duplicated().any() or data[key].str.strip().eq('').any():
        raise ValueError('Require unique nonempty IDs')
    if role=='sample':
        if header!=[key,label]:
            raise ValueError('Wrong submission template columns')
        return data
    columns = views.fields(spec)
    if role=='train':
        columns += [label]+[k for k in (task.group,task.time) if k]
    elif label in data:
        raise ValueError('Test data contain the target')
    if not set(columns)<=set(data):
        raise ValueError('Missing required input')
    for col in spec['numeric']+spec.get('extra',[]):
        values = pd.to_numeric(data[col].replace('',np.nan),errors='raise').astype(float)
        if np.isinf(values).any():
            raise ValueError('Infinite value in numeric feature')
        data[col] = values
    if role=='train':
        for k in [label,task.group,task.time]:
            if k and data[k].astype(str).str.strip().eq('').any():
                raise ValueError('Missing training label or split key')
        if task.classification:
            if data[label].nunique()!=2 or spec['positive_label'] not in data[label].unique():
                raise ValueError('Expected two classes including the declared positive label')
            data[label] = (data[label]==spec['positive_label']).astype(int)
        task.validate(data)
    return data[[key,*columns]]


def learn(folder, train_path, spec, training):
    task = views.validate(spec)
    data = table(train_path,spec,'train')
    x = data[views.fields(spec)]
    y = task.target_values(data)
    labels = np.array([0,1]) if task.classification else None
    folds = views.blocks(data,task,spec)
    traits = set(spec['research'].get('traits',[])) | {'tabular-input'}
    traits.update(['binary-target','supervised-classification'] if task.classification else ['supervised-regression'])
    if spec.get('text'):
        traits.add('text-input')
    if task.metric=='auc':
        traits.add('auc-ranking-metric')
    if task.time:
        traits.add('time-order')
    if task.group:
        traits.add('repeated-entities')
    if training:
        evidence = sealed.link_profile(spec['research'],task.name,traits,None,None,[])
        pin(folder/'research.json',json.loads(json.dumps(evidence)))
    names = spec['candidates']
    profile = dict(rows=len(data),missing=x.isna().sum().to_dict(),unique=x.nunique().to_dict(),
                   fit_rate=float(y.mean()) if task.classification else None)
    if spec.get('text'):
        profile['median_characters'] = float(data[spec['text']].str.len().median())
    plan = dict(profile=profile,contract=digest(spec),source=sha(train_path),research=sha(folder/'research.json'),
                versions=versions(),splits=manifest(folds),hypotheses={
                    k:dict(control=views.BANK[k][0],mechanism=views.BANK[k][1]) for k in names})
    if training:
        pin(folder/'plan.json',plan)
    if read(folder/'plan.json')!=plan:
        raise ValueError('Training data, split, versions or plan changed')
    budget = FitBudget(folder/'attempts',spec['max_fits'])
    if not training and digest(budget.records())!=read(folder/'freeze.json')['ledger']:
        raise ValueError('Fit ledger changed')
    def require(name, i, suffix, produce):
        if not training:
            records = [r for r in budget.records() if r['recipe']==name and r['fold']==i and r['status']=='ok']
            if len(records)!=1:
                raise ValueError('Incomplete training artifacts')
        path = budget.attempt(phase='development' if i is not None else 'refit',
                              recipe=name,fold=i,suffix=suffix,produce=produce)
        if path is None:
            raise RuntimeError('Fit failed for '+name)
        return path
    def oof(name,i):
        a,b = folds[i]
        def fit(path):
            model = views.build(spec,task,name,spec['seed']+i).fit(x.iloc[a],y[a])
            np.save(path,predictions(model,x.iloc[b],task,labels),allow_pickle=False)
        return np.load(require(name,i,'.npy',fit),allow_pickle=False)
    decision = select_policy(names,oof,folds,task,y,labels,len(names),spec['minimum_gain'])
    fold_scores = [{k:score(task,y[b],oof(k,i),labels) for k in names} for i,(_,b) in enumerate(folds)]
    direction = 1 if task.higher else -1
    decision['paired_fold_gains'] = {
        k:[direction*(v[k]-v[views.BANK[k][0]]) for v in fold_scores] for k in names[1:]}
    decision['plan'] = sha(folder/'plan.json')
    if training:
        pin(folder/'selection.json',decision)
    if read(folder/'selection.json')!=decision:
        raise ValueError('Development selection did not reproduce')
    models = {}
    for k in names:
        def fit(path,name=k):
            model = views.build(spec,task,name,spec['seed']).fit(x,y)
            joblib.dump(model,path,compress=3)
        path = require(k,None,'.joblib',fit)
        models[k] = dict(file=path.name,sha256=sha(path))
    freeze = dict(selection=sha(folder/'selection.json'),members=decision['selected'],models=models,
                  ledger=digest(budget.records()),budget=budget.summary(),refit_rows=len(data),
                  train_ids=digest(data[spec['id']].tolist()))
    if training:
        pin(folder/'freeze.json',freeze)
    if read(folder/'freeze.json')!=freeze:
        raise ValueError('Full training export changed')


def serve(folder, train_path, test_path, template, spec, replay):
    task = views.validate(spec)
    frozen = read(folder/'freeze.json')
    key, label = spec['id'],task.target
    test = table(test_path,spec,'test')
    sample = table(template,spec,'sample')
    train = table(train_path,spec,'train')
    if set(test[key])!=set(sample[key]) or set(test[key]) & set(train[key]):
        raise ValueError('Test IDs must match the sample and be disjoint from training')
    if task.time:
        def stamps(values):
            return values if pd.api.types.is_numeric_dtype(values) else pd.to_datetime(values,utc=True,format='ISO8601')
        dates = pd.read_csv(test_path,usecols=[task.time])[task.time]
        if dates.isna().any() or stamps(dates).min()<=stamps(train[task.time]).max():
            raise ValueError('Scoring dates must follow training')
    frame = test.set_index(key).loc[sample[key],views.fields(spec)]
    labels = np.array([0,1]) if task.classification else None
    matrix = {}
    for name,row in frozen['models'].items():
        path = folder/'attempts'/row['file']
        if path.resolve().parent!=(folder/'attempts').resolve() or sha(path)!=row['sha256']:
            raise ValueError('Unverified model file')
        values = predictions(joblib.load(path),frame,task,labels)
        matrix[name] = values[:,1] if task.classification else values
    matrix['selected'] = np.mean([matrix[n] for n in frozen['members']],axis=0)
    output = folder/'export'
    if not replay and not output.exists():
        def save(tmp):
            tmp.mkdir()
            for k,values in matrix.items():
                sample.assign(**{label:values}).to_csv(tmp/(k+'.csv'),index=False)
        sealed.stage_directory(folder,'export',save)
    hashes = {}
    for k,values in matrix.items():
        path = output/(k+'.csv')
        saved = table(path,spec,'sample')
        if (not saved[key].equals(sample[key]) or not np.array_equal(saved[label],values)
                or not np.isfinite(values).all() or task.classification and ((values<0)|(values>1)).any()):
            raise ValueError('Invalid prediction export '+k)
        hashes[k] = sha(path)
    record = dict(files=hashes, rows=len(sample), ordered_ids=digest(sample[key].tolist()),
                  training=sha(folder/'freeze.json'),test=sha(test_path),template=sha(template))
    if not replay:
        pin(folder/'predictions.json',record)
    if read(folder/'predictions.json')!=record:
        raise ValueError('Changed prediction receipt')


def run(contract, train, test, template, folder, *, hide=()):
    contract,train,test,template,folder = [Path(p).resolve() for p in (contract,train,test,template,folder)]
    hide = sorted(set(Path(p).resolve(strict=True) for p in hide))
    spec = read(contract)
    views.validate(spec)
    files = [contract,train,test,template]
    if (len(set(files))!=4 or any(p.is_relative_to(folder) or folder.is_relative_to(p) for p in [*files,*hide])
            or any(p.is_relative_to(q) for p in files for q in hide)):
        raise ValueError('Use distinct paths outside hidden inputs and output')
    mode = workflow.isolation_mode('macos' if workflow.MACOS_SANDBOX.is_file() else 'linux')
    folder.parent.mkdir(exist_ok=True,parents=True)
    with closing(sqlite3.connect(folder.parent/('.'+folder.name+'.lock'),timeout=0)) as lock:
        lock.execute('begin immediate')
        folder.mkdir(exist_ok=True)
        inputs = dict(spec=spec,train=sha(train),test=sha(test),template=sha(template),
                      versions=versions(),isolation=mode,masked=digest(list(map(str,hide))))
        pin(folder/'inputs.json',inputs)
        timings = {}
        for step in (['check','replay'] if (folder/'result.json').exists() else ['fit','check','predict','replay']):
            training = step in ('fit','check')
            blocked = [*hide,*([test,template] if training else [])]
            if mode=='macos':
                prefix = workflow.sandbox_command([*blocked, folder/'result.json',
                                                   *([folder/'export',folder/'predictions.json'] if training else [])])
                probe = ['-c',workflow.ISOLATION_PROBE,*blocked]
            else:
                import os
                if any(p.is_dir() for p in blocked):
                    raise ValueError('Supply file masks on Linux')
                import tempfile
                with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                    mask = Path(tmp)/'denied'
                    mask.touch(mode=0o000)
                    prefix = ['bwrap','--ro-bind','/','/','--proc','/proc','--dev','/dev','--unshare-net',
                              '--unshare-pid','--die-with-parent','--bind',str(folder),str(folder)]
                    for file in [*blocked,folder/'result.json',*([folder/'predictions.json'] if training else [])]:
                        if file.is_file():
                            prefix.extend(['--ro-bind',str(mask),str(file)])
                    if training and (folder/'export').exists():
                        prefix.extend(['--tmpfs',str(folder/'export')])
                    prefix.extend(['--setenv','TMPDIR',str(folder),'--'])
                    probe = ['-c',workflow.LINUX_PROBE,os.readlink('/proc/self/ns/net'),*blocked]
                    workflow.command(probe,prefix=prefix)
                    timings[step] = workflow.command(['-m','ml_system.submission',step,folder,train,test,template],prefix=prefix)
                continue
            workflow.command(probe,prefix=prefix)
            timings[step] = workflow.command(['-m','ml_system.submission',step,folder,train,test,template],prefix=prefix)
        if (inputs['train']!=sha(train) or inputs['test']!=sha(test) or inputs['template']!=sha(template)
                or read(contract)!=spec):
            raise ValueError('Changed source during run')
        out = folder/'result.json'
        report = dict(inputs=sha(folder/'inputs.json'), selection=read(folder/'selection.json'),
                      refit=read(folder/'freeze.json'),export=read(folder/'predictions.json'),
                      phase_seconds=read(out)['phase_seconds'] if out.exists() else timings,
                      replay='exact',external_grade=None)
        pin(out,report)
        return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','fit','check','predict','replay'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('train',type=Path)
    parser.add_argument('test',type=Path)
    parser.add_argument('template',type=Path)
    parser.add_argument('--contract',type=Path)
    parser.add_argument('--hide',action='append',type=Path,default=[])
    args = parser.parse_args()
    if args.action=='run':
        if not args.contract:
            parser.error('Supply --contract')
        result = run(args.contract,args.train,args.test,args.template,args.folder,hide=args.hide)
        print(json.dumps(dict(selected=result['selection']['selected'],output=str(args.folder/'export/selected.csv'))))
    else:
        config = read(args.folder/'inputs.json')['spec']
        with threadpool_limits(limits=1):
            if args.action in ('fit','check'):
                learn(args.folder,args.train,config,args.action=='fit')
            else:
                serve(args.folder,args.train,args.test,args.template,config,args.action=='replay')
