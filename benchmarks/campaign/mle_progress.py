"""Audit measured coverage and threshold outcomes against a pinned MLE-bench checkout."""
import argparse
import json
from pathlib import Path
import math
from statistics import mean, stdev

import pandas as pd

from ml_system.campaign.blind import digest
from ml_system.campaign.mle_replay import official
from ml_system.fit_budget import sha
from ml_system.sealed import read
from benchmarks.campaign.mle_spooky_trial import verified_board

ROOT = Path(__file__).parent
INVENTORY = ROOT/'reports/mle-suite-inventory-c38.json'
OUTPUT = ROOT/'reports/mle-progress-c74.json'
CASES = ('spooky-research-c38','leaf-c39','nomad-c45','insults-c48','cactus-c49','pizza-c73')
SEEDS = [41,42,43]


def extract(tag, spec, report, seed):
    s = str(seed)
    if tag in CASES[:2]:
        r = report['seeds'][s]
        if r['protocol_sha256']!=digest(spec) or r['seed']!=seed:
            raise ValueError('Mismatched seed or protocol')
        return (r['selected'], r['log_loss'], r['submission_sha256'], r['held_rows'],
                r.get('fit_recipe_count',r.get('fits')), r)
    if tag=='nomad-c45':
        r = report['results'][s]
        choice = r['evaluations']['mlebench']['targetwise']
        return (r['choices']['targetwise'],choice['rmsle'],r['exports']['mlebench-targetwise.csv'],
                report['held_rows']['mlebench'],r['budget']['attempts'],choice['mlebench_thresholds'])
    if tag=='insults-c48':
        r = report['results'][s]
        name = r['selection']
        return (name,r['held'][name]['auc'],r['exports'][name],report['held']['rows'],
                r['budget']['attempts'],r['selected_mlebench_thresholds'])
    if tag=='cactus-c49':
        r = report['results']['run-'+s]
        name = r['development']['selected']
        seal = r['workflow']['evaluation']['sealed']
        if name!=seal['recipe']:
            raise ValueError('Development recipe and export differ')
        return (name,r['official_auc'][name],seal['files'][name+'.csv'],r['workflow']['export']['rows'],
                seal['fit_budget']['attempts'],r['selected_thresholds'])
    if tag!='pizza-c73':
        raise ValueError('Unregistered trial')
    r = report['results'][s]
    result = r['receipt']
    file = result['export']['files']
    members = result['selection']['selected']
    if (members!=result['refit']['members'] or result['replay']!='exact'
            or len(members)==1 and (file['selected']!=file[members[0]] or r['auc']['selected']!=r['auc'][members[0]])):
        raise ValueError('Inconsistent public selection')
    return (members,r['auc']['selected'],file['selected'],report['held'],
            result['refit']['budget']['attempts'],r['benchmark'])


def sources(tag):
    config = ROOT/'tasks'/('mle-'+tag+'.json')
    receipt = ROOT/'reports'/('pizza-c73/results.json' if tag=='pizza-c73' else 'mle-'+tag+'.json')
    spec,report = read(config),read(receipt)
    if spec['seeds']!=SEEDS or spec['split']!='low':
        raise ValueError('Seed panel or split changed')
    if tag=='pizza-c73':
        if report['design']['protocol']!=sha(config):
            raise ValueError('Changed C73 protocol')
    elif (report.get('task',report.get('competition'))!=spec['task']
          or tag not in CASES[:2] and report['protocol_sha256']!=sha(config)):
        raise ValueError('Task identity or protocol mismatch')
    return spec, report, {str(p.relative_to(ROOT)):sha(p) for p in (config,receipt)}


def panel(tag,inventory,reference=None,boards=None):
    spec, report, hashes = sources(tag)
    task = spec['task']
    info = inventory['cases'][task]
    if (info['split']!='low' or inventory['mlebench_commit']!=spec['mlebench_commit']
            or report.get('mlebench_commit',report.get('benchmark'))!=spec['mlebench_commit']):
        raise ValueError('Benchmark revision mismatch')
    board_hash = report.get('board_sha256',report.get('leaderboard_sha256',report.get('leaderboard')))
    evaluator = report['grader_sha256'] if tag!='pizza-c73' else report['grading'][f'competitions/{task}/grade.py']
    if reference:
        module = official(reference,spec,'grade')
        from mlebench.grade_helpers import Grader
        if evaluator!=sha(Path(module.__file__)):
            raise ValueError('Changed grading implementation')
        path = verified_board(reference,spec,boards/(task+'.csv'))
        if sha(path)!=board_hash:
            raise ValueError('Leaderboard differs from run')
        leaderboard = pd.read_csv(path)
        grader = Grader(info['metric'],f'mlebench.competitions.{task}.grade:grade')
    records = []
    lower = info['metric']!='auc-roc'
    for seed in SEEDS:
        choice,value,pred,n,fits,medals = extract(tag,spec,report,seed)
        if not math.isfinite(value) or n<=0 or fits<=0 or len(pred)!=64:
            raise ValueError('Incomplete evaluation')
        if reference:
            expected = grader.rank_score(value,leaderboard)
            if lower!=grader.is_lower_better(leaderboard) or any(medals[k]!=v for k,v in expected.items()):
                raise ValueError('Threshold mismatch')
        levels = ('gold','silver','bronze')
        tier = next((k for k in levels if ((value<=medals[k+'_threshold']) if lower
                                           else (value>=medals[k+'_threshold']))),None)
        if any(medals[k+'_medal']!=(k==tier) for k in levels):
            raise ValueError('Incorrect medal tier')
        records.append(dict(seed=seed,selected=choice,score=value,reference_tier=tier,rows=n,
                            forecast_sha256=pred,fits=fits))
    if len({r['rows'] for r in records})!=1:
        raise ValueError('Seeds use different populations')
    scores = [r['score'] for r in records]
    return dict(task=task,experiment=tag,metric=info['metric'],seeds=records,
                distinct_exports=len({r['forecast_sha256'] for r in records}),
                mean=mean(scores),sem=stdev(scores)/math.sqrt(len(scores)),
                reference_passes=sum(r['reference_tier'] is not None for r in records),
                board=board_hash,grader=evaluator,sources=hashes)


def build(reference=None,boards=None):
    inventory = read(INVENTORY)
    if reference:
        for name,value in inventory['split_sha256'].items():
            if sha(reference/'experiments/splits'/(name+'.txt'))!=value:
                raise ValueError('Membership snapshot changed')
            if name!='split75':
                expected = {k for k,v in inventory['cases'].items() if v['split']==name}
                if expected!=set((reference/'experiments/splits'/(name+'.txt')).read_text().splitlines()):
                    raise ValueError('Incorrect task membership')
    measured = [panel(tag,inventory,reference,boards) for tag in CASES]
    names = {r['task'] for r in measured}
    if len(names)!=len(measured):
        raise ValueError('Duplicate task')
    missing = {split:sorted(k for k,v in inventory['cases'].items() if k not in names and v['split']==split)
               for split in ('low','medium','high')}
    return dict(revision=inventory['mlebench_commit'],inventory=sha(INVENTORY),measured=measured,
                denominator=inventory['split_sizes'],unmeasured=missing,
                tasks_passing_every_seed=sum(r['reference_passes']==len(SEEDS) for r in measured),
                scope='Heterogeneous pilot runs only. No suite-wide rate, external Kaggle rank or agent comparison.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--boards',type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    if bool(args.reference)!=bool(args.boards) or args.write and not args.reference:
        parser.error('Supply --reference and --boards together for upstream checks and publication')
    summary = build(args.reference,args.boards)
    if args.write:
        from ml_system.submission import pin
        pin(OUTPUT,summary)
    if summary!=read(OUTPUT):
        raise ValueError('Archived MLE-bench coverage changed')
    print(json.dumps(dict(measured=len(summary['measured']),passes=summary['tasks_passing_every_seed'],
                          missing={k:len(v) for k,v in summary['unmeasured'].items()},
                          upstream_boards_checked=bool(args.reference))))
