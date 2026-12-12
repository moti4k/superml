"""Join a task brief to indexed methods and scope-checked transfer outcomes."""
import argparse
import ast
from contextlib import closing
import json
from pathlib import Path

from . import ideas, research_index, temporal_cards
from ..fit_budget import sha
from ..sealed import read


ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT/'benchmarks/campaign/reports/context-c75.json'


def anchor(file, function):
    path = ROOT/file
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==function]
    if len(nodes)!=1:
        raise ValueError('Missing or ambiguous source location')
    return dict(file=file,sha256=sha(path),function=function,lines=[nodes[0].lineno,nodes[0].end_lineno])


def artifact(path):
    return dict(path=str(path.relative_to(ROOT)),sha256=sha(path))


def build():
    from benchmarks.campaign import mle_pizza_trial as pizza
    from benchmarks.system import anchor_transfer as transfer
    from benchmarks.system import anchor_trial as pilot
    from benchmarks.system import origins_audit as origins
    reports = []
    data = read(pizza.REPORT)
    spec = read(pizza.SPEC)
    if data['design']['protocol']!=sha(pizza.SPEC):
        raise ValueError('Mismatched experiment')
    arms = [('style','metadata','Add posting-time narrative and length descriptors.'),
            ('word','style','Add sparse word and phrase weights.'),
            ('mixed','word','Add character features to the word and numeric model.'),
            ('trees','style','Replace the linear learner with boosted trees on numeric descriptors.')]
    for treatment,control,mechanism in arms:
        results = []
        for seed in spec['seeds']:
            r = data['results'][str(seed)]
            result = r['receipt']
            gain = r['auc'][treatment]-r['auc'][control]
            results.append(dict(seed=seed,control=r['auc'][control],candidate=r['auc'][treatment],
                                gain=round(gain,6),development_gains=result['selection']['paired_fold_gains'][treatment],
                                predictions=[result['export']['files'][x] for x in (control,treatment)]))
        reports.append(dict(id='C73-'+treatment,topic='idea:mixed-word-character-features',
                            relation='direct' if treatment=='mixed' else 'matched component comparison in the same pipeline',
                            requires=['short-text-variation','binary-target','tabular-input','text-input'],
                            terms='request metadata narrative style text binary TFIDF character word просьба текст',
                            sources=[spec['task']],study='C73',evidence=[artifact(pizza.SPEC),artifact(pizza.REPORT)],
                            code=[anchor('benchmarks/campaign/mle_pizza_trial.py','row'),anchor('ml_system/views.py','build')],
                            research=spec['paper'],mechanism=mechanism,control=control,candidate=treatment,
                            observations=results,rows=data['held'],metric='auc',seed_fit_budget=20,
                            scope='One shared held panel. These component effects are descriptive. The registered primary contrast was selected versus metadata.',
                            decision='test_only'))
    base = read(origins.REPORT)
    summary = origins.summarize(base)
    reports.append(dict(id='C70-season',topic='idea:direct-horizon',relation='validation comparison',
                        requires=['multi-step-forecast','target-history','time-order','daily-frequency'],
                        terms='direct horizon forecasting validation window seasonal time series прогноз сезон',
                        sources=sorted(summary['datasets']),study='C70',evidence=[artifact(origins.SPEC),artifact(origins.REPORT)],
                        code=[anchor('ml_system/origins.py','make')],metric='rmse',
                        mechanism='Validate at target weekday and annual phase on 28-day horizons.',
                        control='recent',candidate='season',observations={
                            k:v['contrasts']['season-recent'] for k,v in summary['datasets'].items()},
                        scope='Four dependent origins per dataset. Matching selected the seasonal schedule every time.',
                        fits=summary['fits'],decision='failed_transfer_gate'))
    both = [(pilot, pilot.summarize(read(pilot.REPORT))), (transfer,transfer.summarize(read(transfer.REPORT))['results'])]
    for module,stats in both:
        study = 'C71' if module==pilot else 'C72'
        reports.append(dict(id=study+'-annual',topic='idea:lag-features',relation='postprocessing of lag and direct forecasts',
            requires=['multi-step-forecast','target-history','historical-fold-predictions','daily-frequency'],
            terms='annual weight seasonal naive 364 lag RMSE blend forecast прогноз год вес',
            sources=sorted(stats),study=study,evidence=[artifact(module.SPEC),artifact(module.REPORT)],
            code=[anchor('ml_system/anchor.py','weight'),anchor('benchmarks/system/anchor_trial.py','build')],
            metric='rmse',control='model',candidate='recent_weight',
            mechanism='Fit a convex weight between a recent model and lag 364 on three historical forecast windows.',
            observations={k:dict(control=v['rmse']['model'],candidate=v['rmse']['recent_weight'],
                                 gain=v['rmse']['model']-v['rmse']['recent_weight'],
                                 interval=v['intervals']['recent_weight-model']) for k,v in stats.items()},
            fits=0 if module==pilot else 480,scope='Reused C70 data.' if module==pilot else 'Four further sources.',
            decision='exploratory' if module==pilot else 'failed_transfer_gate'))
    return dict(version=1,gain='positive means improvement',trials=reports)


def context(query,available=(),unavailable=(),exclude=(),limit=6):
    available,unavailable = ideas.tags(available),ideas.tags(unavailable)
    if available & unavailable or not query.strip() or limit<1:
        raise ValueError('Supply a task and non-conflicting capabilities')
    db_path = research_index.profile_index({'description':query})
    if db_path is None:
        raise ValueError('No research index')
    with research_index.materialize(db_path) as db,closing(research_index.connect(db)) as conn:
        methods = research_index.lookup(conn,query,available=available,unavailable=unavailable,
                                        exclude=exclude,limit=limit)
        checksum = sha(db)
        known = {x['id'] for x in methods}
        matches = []
        temporal = [item for item in read(temporal_cards.RECORD)['trials']
                    if temporal_cards.relevant(item, query, available, unavailable, exclude)]
        for item in read(STORE)['trials'] + temporal:
            if not set(exclude).isdisjoint(item['sources']):
                continue
            overlap = ideas.terms(query)&ideas.terms(item['terms'])
            if item not in temporal and item['topic'] not in known and len(overlap)<2:
                continue
            required = set(item['requires'])
            if item not in temporal and not available & required and item['topic'] not in known:
                continue
            for source in item['evidence']:
                if sha(ROOT/source['path'])!=source['sha256']:
                    raise ValueError('Trial receipt changed')
            for code in item['code']:
                if anchor(code['file'],code['function'])!=code:
                    raise ValueError('Trial implementation changed')
            matches.append(dict(**item,missing=sorted(required-available-unavailable),
                                blocked_by=sorted(required&unavailable),matched_terms=sorted(overlap)))
    return dict(methods=methods,trials=matches,index_sha256=checksum,trial_sha256=sha(STORE),
                temporal_sha256=sha(temporal_cards.RECORD), reviewed_sources_sha256=sha(temporal_cards.PAPERS),
                reviews=temporal_cards.references(query,exclude),
                policy='Review matched controls and failed transfers. No automatic recipe promotion.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text',nargs='?')
    parser.add_argument('--available',action='append',default=[])
    parser.add_argument('--unavailable',action='append',default=[])
    parser.add_argument('--exclude',action='append',default=[])
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    if args.verify:
        if build()!=read(STORE):
            raise ValueError('The experiment evidence did not reproduce')
        if temporal_cards.build() != read(temporal_cards.RECORD):
            raise ValueError('Temporal evidence did not reproduce')
        print(sha(STORE),sha(temporal_cards.RECORD))
    elif args.text:
        print(json.dumps(context(args.text,args.available,args.unavailable,args.exclude),indent=2,ensure_ascii=False))
    else:
        parser.error('Supply a task brief or --verify')
