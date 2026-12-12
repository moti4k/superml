"""C73 competition adapter for posting-time and lexical views on MLE-bench."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pandas as pd

from ml_system import submission, workflow
from ml_system.campaign.blind import digest
from ml_system.campaign.mle_replay import official, verify
from ml_system.fit_budget import sha
from ml_system.sealed import read
from benchmarks.campaign.mle_spooky_trial import verified_board

SPEC = Path(__file__).with_name('tasks')/'mle-pizza-c73.json'
REPORT = Path(__file__).with_name('reports')/'pizza-c73'/'results.json'
ID = 'request_id'
LABEL = 'requester_received_pizza'
NUMERIC = ('account_age_in_days','days_since_first_post_on_raop','number_of_comments',
           'number_of_comments_in_raop','number_of_posts','number_of_posts_on_raop',
           'number_of_subreddits','upvotes_minus_downvotes','upvotes_plus_downvotes')


def row(request, training):
    title = request['request_title']
    body = request['request_text_edit_aware']
    text = title+'\n'+body
    low = text.casefold()
    out = {ID:request[ID],'document':text}
    for key in NUMERIC:
        v = float(request['requester_'+key+'_at_request'])
        out[key] = np.sign(v)*np.log1p(abs(v))
    when = pd.Timestamp(request['unix_timestamp_of_request_utc'],unit='s',tz='UTC')
    angle = when.hour*np.pi/12
    out.update(elapsed_days=when.timestamp()/86400,hour_sin=np.sin(angle),hour_cos=np.cos(angle),
               weekday=when.weekday(),seen_community=int(out['number_of_comments_in_raop']>0
                                                        or out['number_of_posts_on_raop']>0))
    def count(pattern):
        return np.log1p(len(re.findall(pattern,low)))
    out.update(title_words=np.log1p(len(title.split())),body_words=np.log1p(len(body.split())),
               links=count(r'https?://|www\.'),gratitude=count(r'\b(?:thanks?|appreciate|grateful)\b'),
               reciprocity=count(r'\b(?:pay (?:it )?forward|return the favor|give back|repay)\b'),
               need=count(r'\b(?:broke|hungry|job|lost|money|paycheck|rent|food|unemployed|struggling)\b'),
               exclamation=count('!'),question=count(r'\?'),digits=count(r'\d+'),newlines=count('\n'),
               uppercase=sum(x.isupper() for x in text)/max(len(text),1),
               first_person=count(r'\b(?:i|my|me|we|our)\b'))
    if training:
        out[LABEL] = int(request[LABEL])
        out['text_group'] = sha256(' '.join(low.split()).encode()).hexdigest()
    return out


def prepare(root,spec):
    for k,v in spec['raw_sha256'].items():
        if sha(root/'raw'/k)!=v:
            raise ValueError('Historical data digest mismatch')
    adapter = official(root/'upstream',spec,'prepare')
    if not (root/'public').exists() and not (root/'private').exists():
        for name in ('public','private'):
            (root/name).mkdir()
        adapter.prepare(root/'raw',root/'public',root/'private')
    files = {k:verify(root/k,v) for k,v in spec['prepared_md5'].items()}
    public = root/'public'
    clean = root/'inputs'
    clean.mkdir(exist_ok=True)
    for role in ('train','test'):
        records = read(public/(role+'.json'))
        table = pd.DataFrame([row(r,role=='train') for r in records])
        path = clean/(role+'.csv')
        data = table.to_csv(index=False).encode()
        if not path.exists():
            path.write_bytes(data)
        if path.read_bytes()!=data:
            raise ValueError('Changed posting-time input')
    submission.pin(root/'preparation.json',dict(protocol=sha(SPEC),files=files,prepare=sha(Path(adapter.__file__)),
                    csv={r:sha(clean/(r+'.csv')) for r in ('train','test')}))


def fit(root,spec):
    if not workflow.MACOS_SANDBOX.is_file():
        raise ValueError('Use macOS directory restrictions for the C73 batch')
    verify(root/'public',spec['prepared_md5']['public'])
    for k,v in read(root/'preparation.json')['csv'].items():
        if sha(root/'inputs'/(k+'.csv'))!=v:
            raise ValueError('Changed public feature file')
    grades = root/'grades'
    grades.mkdir(exist_ok=True)
    REPORT.parent.mkdir(exist_ok=True)
    runs = {s:root/'fits'/str(s) for s in spec['seeds']}
    for p in runs.values():
        p.mkdir(exist_ok=True,parents=True)
    submission.pin(root/'design.json',dict(protocol=sha(SPEC),preparation=sha(root/'preparation.json'),
                                         adapter=sha(Path(__file__)),implementation=submission.versions()))
    for seed, p in runs.items():
        submission.pin(p/'contract.json',dict(spec['contract'],seed=seed,protocol=sha(SPEC)))
        blocked = [root/'raw',root/'private',root/'public/train.json',root/'public/test.json',
                   root/'public/test.zip',root/'public/train.zip',root/'leaderboard.csv',grades,REPORT.parent,
                   *(q for q in runs.values() if q!=p)]
        report = submission.run(p/'contract.json',root/'inputs/train.csv',root/'inputs/test.csv',
                                root/'public/sampleSubmission.csv',p/'run',hide=blocked)
        print(seed,report['selection']['selected'],report['refit']['budget']['attempts'],flush=True)
    submission.pin(root/'frozen.json',{str(k):sha(p/'run/result.json') for k,p in runs.items()})


def grade(root,spec):
    from ml_system.task import Task
    from ml_system.runner import paired_interval
    adapter = official(root/'upstream',spec,'grade')
    from mlebench.grade_helpers import Grader
    from mlebench.utils import load_answers, read_csv
    grader = Grader('auc-roc',f"mlebench.competitions.{spec['task']}.grade:grade")
    board = verified_board(root/'upstream',spec,root/'leaderboard.csv')
    if sha(board)!=spec['board_sha256']:
        raise ValueError('Wrong leaderboard')
    design = read(root/'design.json')
    if design!=dict(protocol=sha(SPEC),preparation=sha(root/'preparation.json'),adapter=sha(Path(__file__)),
                    implementation=submission.versions()):
        raise ValueError('Changed registration')
    preparation = read(root/'preparation.json')
    if preparation['files']!={k:verify(root/k,v) for k,v in spec['prepared_md5'].items()}:
        raise ValueError('Population changed')
    seals = read(root/'frozen.json')
    reports, tables = {},{}
    for seed in spec['seeds']:
        p = root/'fits'/str(seed)/'run'
        r = read(p/'result.json')
        plan, frozen = read(p/'plan.json'),r['refit']
        cfg = read(p/'inputs.json')
        if (sha(p/'result.json')!=seals[str(seed)] or sha(p/'inputs.json')!=r['inputs']
                or cfg['spec']!=dict(spec['contract'],seed=seed,protocol=sha(SPEC))
                or cfg['test']!=preparation['csv']['test'] or cfg['train']!=preparation['csv']['train']
                or sha(p/'research.json')!=plan['research'] or sha(p/'plan.json')!=r['selection']['plan']
                or r['selection']['selected']!=frozen['members'] or sha(p/'selection.json')!=frozen['selection']
                or read(p/'selection.json')!=r['selection'] or frozen!=read(p/'freeze.json')
                or sha(p/'freeze.json')!=r['export']['training'] or r['replay']!='exact'
                or frozen['budget']['attempts']>spec['budget']['max_fits_per_seed']):
            raise ValueError('Invalid experiment freeze')
        tables[seed] = {}
        for k in [*spec['contract']['candidates'],'selected']:
            file = p/'export'/(k+'.csv')
            if sha(file)!=r['export']['files'][k]:
                raise ValueError('Submission modified')
            tables[seed][k] = read_csv(file)
        research = read(p/'research.json')
        reports[str(seed)] = dict(receipt=r,profile=plan['profile'],research_sha256=plan['research'],
                                  index_sha256=research['research_index']['sha256'],
                                  references=[x['id'] for x in research['research_index']['references']])
    answers = load_answers(root/'private/test.csv')
    scores = pd.read_csv(board)
    task = Task(spec['task'],LABEL,'auc','iid')
    for seed,frames in tables.items():
        auc = {}
        for k,frame in frames.items():
            if not frame[ID].equals(answers[ID]):
                raise ValueError('Inconsistent held ID order')
            value = grader(frame,answers)
            if value is None or not np.isfinite(value):
                raise ValueError('Rejected submission')
            auc[k] = float(value)
        def proba(name):
            p = frames[name][LABEL].to_numpy()
            return np.column_stack([1-p,p])
        interval = paired_interval(task,answers[LABEL].to_numpy(),proba('selected'),proba('metadata'),
                                   np.array([0,1]),answers[ID].to_numpy(),743,trials=1000)
        medals = grader.rank_score(auc['selected'],scores)
        reports[str(seed)].update(auc=auc,paired_95=interval,benchmark=medals,
            any_medal=any(medals[k+'_medal'] for k in ('gold','silver','bronze')))
        print(seed,auc,interval,medals,flush=True)
    evidence = dict(design=design,preparation=preparation,freeze=seals,results=reports,
                    benchmark=spec['mlebench_commit'],leaderboard=sha(board),held=len(answers),
                    grading={n:sha(root/'upstream/mlebench'/n) for n in
                             ('grade_helpers.py','competitions/utils.py','competitions/random-acts-of-pizza/grade.py')},
                    primary_pass=all(v['paired_95'][0]>0 for v in reports.values()),
                    scope='One MLE-bench Lite task with repeated seeds on one held population. No Kaggle rank.')
    submission.pin(root/'grades/report.json',evidence)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','fit','grade'])
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    {'prepare':prepare,'fit':fit,'grade':grade}[args.action](args.root.resolve(),read(SPEC))
