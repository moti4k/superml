"""Join the submission-deadline cohort with audited measurements and access receipts."""

import argparse
import csv
import json
import math
from pathlib import Path

from . import cohort_review
from ..fit_budget import sha


ROOT = Path(__file__).resolve().parents[2] / 'benchmarks/campaign'
LEDGER = 'cohort-status-20261210.json'
SEALS = 'cohort-submission-deadline-receipts.json'
EVIDENCE = 'reports/cohort-evidence-c62.json'
read = cohort_review.read


def verify_csv(path, expected, target):
    if sha(path) != expected['sha256']:
        raise ValueError('Unmatched prediction CSV')
    with path.open(newline='') as stream:
        rows = csv.reader(stream)
        if next(rows) != ['id', target]:
            raise ValueError('Wrong prediction columns')
        count = 0
        for i, (identifier, value) in enumerate(rows):
            if int(identifier) != expected['fit_rows'] + i or not 0 <= float(value) <= 1:
                raise ValueError('Invalid test ID order or probability')
            count += 1
        if count != expected['rows']:
            raise ValueError('Incomplete prediction file')


def measurements(case, documents):
    def report(prefix):
        names = [name for name in documents if Path(name).name.startswith(prefix)]
        if len(names) != 1:
            raise ValueError('Missing or ambiguous source: ' + prefix)
        return names[0], documents[names[0]]

    def panel(source, population, n, metric, scores):
        if n <= 0 or not scores or not all(math.isfinite(x) and 0 <= x <= 1 for x in scores.values()):
            raise ValueError('Invalid population or bounded metric')
        return dict(source=source, population=population, count=n, metric=metric, scores=scores)

    def lookup(family):
        source, r = report('source-lookups-c50')
        return [panel(source, f'held rows in source lookup test, seed {seed}',
                      item['panel']['panels']['held']['rows'], 'ROC AUC', item['auc'])
                for seed in (425,731) for item in [r['cases'][f'{family}-{seed}']]]

    if case == 'case-01':
        name, r = report('gemma-localization-c32')
        return [panel(name, 'external issues', r['registration']['issues'], 'file recall@8',
                      {k:v['recall'] for k,v in r['scores'].items()})]
    if case == 'case-02':
        name, r = report('s6e11-scale-42')
        return [panel(name, 'held train rows', r['holdout_rows'], 'ROC AUC',
                      {'capped':r['capped_auc'], 'scaled':r['scaled_auc']})] + lookup('fraud-s6e11')
    if case == 'case-03':
        name, r = report('tour-expression-c30')
        return [panel(name, 'external chromosomes', r['scorable_chromosomes'], 'macro AUC', r['macro_chromosome_auc'])]
    if case == 'case-04':
        name, r = report('robotics-occupancy-c25-20')
        external, transfer = report('cdnet-occupancy-transfer')
        return [panel(path, label, values['baseline']['scorable'], 'macro F1',
                      {key:item['macro_f1'] for key,item in values.items()})
                for path,label,values in [(name,'synthetic clips',r['evaluation']['held']['all']),
                                          (external,'external clips',transfer['pooled'])]]
    if case == 'case-05':
        name, r = report('gemma-trace-audit')
        policy = r['leave_one_repository_out']['policies']['working_tree_pass']
        return [panel(name, 'logged tasks', r['tasks'], 'working-tree pass fraction',
                      {'fixed':policy['control']['working_tree_pass']/r['tasks'],
                       'repository-held choice':policy['score']['working_tree_pass']/r['tasks']})]
    if case == 'case-06':
        name, r = report('arc-agi-2-c17')
        comparison, ref = report('arc-agi-2-c18')
        chosen = r['panels']['confirmation']['comparisons'][r['selected']]['variant']
        public = ref['comparison']
        if public['control'] != r['panels']['public_evaluation']['comparisons'][r['selected']]['variant']:
            raise ValueError('ARC comparison control changed')
        return [panel(name, 'confirmation queries', chosen['queries'], 'pass@2', {r['selected']:chosen['pass_at_2']}),
                panel(comparison, 'organizer-public queries', public['control']['queries'], 'pass@2',
                      {r['selected']:public['control']['pass_at_2'], 'external reference':public['variant']['pass_at_2']})]
    if case == 'case-07':
        name, r = report('arc-agi-3-c13')
        return [panel(name, 'held public games', r['held_games'], 'local game score',
                      {key:item['score'] for key,item in r['confirmation'].items()})]
    if case == 'case-08':
        name, r = report('airline-c40-20')
        selected = r['frozen']['selected']
        if selected != r['unlabeled_export']['selected']:
            raise ValueError('Export inconsistent with development selection')
        return [panel(name, 'mirror train rows', r['held']['rows'], 'ROC AUC',
                      {k+(' (selected)' if k==selected else ''):v for k,v in r['held']['auc'].items()})] + lookup('airline-s6e10')
    if case == 'case-09':
        name, r = report('rsna-kneemri-c31')
        return [panel(name, 'external exams', r['registration']['exams'], 'single-label AUC', r['auc'])]
    if case == 'case-10':
        name, r = report('kaggriculture-dispatch-c60')
        selected = r['selected']
        return [panel(name, 'games per policy', r['confirmation'][selected]['games'], 'win equivalent',
                      {k+(' (selected)' if k==selected else ''):v['win_equivalent'] for k,v in r['confirmation'].items()})]
    raise ValueError('Unknown cohort case')


def build(root=ROOT, exports=None):
    ledger = read(root/LEDGER)
    evidence = cohort_review.audit(root/LEDGER, root/SEALS)
    if evidence != read(root/EVIDENCE):
        raise ValueError('Reconcile changed evidence before rebuilding the historical scorecard')
    proofs = {r['slug']:r for r in evidence['cases']}
    result = []
    for row in ledger['cases']:
        slug, case = row['slug'], row['case']
        proof = proofs[slug]
        documents = {a:read(root/a) for a in proof['artifacts_sha256'] if a.endswith('.json')}
        item = dict(case=case, slug=slug, scope=proof['scope'], limitation=proof['scope_note'],
                    plan=row['blind_receipt'], plan_sha256=proof['blind_plan_sha256'], rank=proof['rank'],
                    disabled=proof['submissions_disabled_at_snapshot'], measurements=measurements(case, documents))
        if 'access_artifact' in row:
            path = cohort_review.relative(root, row['access_artifact'])
            matches = [r for r in read(path)['cases'] if r['slug']==slug]
            if len(matches) != 1:
                raise ValueError('No unique access receipt for ' + slug)
            item['access'] = dict(path=row['access_artifact'], sha256=sha(path), record=matches[0])
        if case in ('case-02','case-08'):
            if case == 'case-02':
                # The earlier snapshot used different case numbers. Verify the slug before linking.
                prior = read(root/'cohort-20261210.json')['selected']
                if [x['case'] for x in prior if x['slug']==slug] != [case]:
                    raise ValueError('Unmatched early download receipt')
                path = root/'downloads-20261210.json'
                download, = [x for x in read(path) if x['case']==case]
                item['access'] = dict(path=path.name, sha256=sha(path), record=download)
                record = documents['reports/s6e11-scale-42.json']['local_prediction_artifact']
                target = 'is_fraud'
            else:
                r = documents['reports/airline-c40-20261210.json']['unlabeled_export']
                record = dict(rows=r['rows'], sha256=r['sha256'], fit_rows=r['refit_rows'])
                target = 'satisfaction'
            item['prediction_csv'] = dict(**record, target=target)
            if exports is not None:
                verify_csv(exports[case], record, target)
        result.append(item)
    return dict(snapshot=ledger['platform_flags_observed_utc'], ledger_sha256=sha(root/LEDGER),
                evidence_sha256=sha(root/EVIDENCE), official_ranks=evidence['verified_official_ranks'],
                verified_plans=evidence['verified_blind_plans'], cases=result)


def markdown(report):
    lines = ['# Deadline cohort · measured results and access', '',
             f"Verified blind plans **{report['verified_plans']}** · comparable official ranks **{report['official_ranks']}**.",
             '', f"Submission flags at {report['snapshot']}. An unset flag does not establish access to scoring.",
             'The local measurements below have different populations and metrics. Keep them separate.',
             'The [evidence ledger](reports/cohort-evidence-c62.json) binds the source files by digest.',
             'The [machine-readable table](reports/scorecard-c69.json) retains full precision.', '']
    for item in report['cases']:
        lines += [f"## {item['case']} · {item['slug']}", '',
                  f"[Blind plan]({item['plan']}) · [Submission flag]({LEDGER}) " +
                  ('disabled' if item['disabled'] else 'unset'), '', item['limitation'], '']
        if 'access' in item:
            record = item['access']['record']
            probes = record.get('download_probes', [])
            status = [p['file']+' HTTP '+str(p['http_status']) for p in probes]
            if 'download_probe' in record:
                p = record['download_probe']
                status.append(p['filename']+' HTTP '+str(p['http_error']))
            lines += [f"[File access]({item['access']['path']}) · " + (', '.join(status) or record.get('status','listing only')), '']
        for metric in item['measurements']:
            lines += [f"[{metric['metric']}]({metric['source']}) · {metric['count']:,} {metric['population']}", '',
                      '| Variant | Value |','|---|---:|',
                      *[f'| {key} | {value:.6f} |' for key,value in metric['scores'].items()], '']
        if 'prediction_csv' in item:
            lines += [f"Frozen test predictions · {item['prediction_csv']['rows']:,} rows · ungraded", '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fraud', type=Path)
    parser.add_argument('--airline', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    if bool(args.fraud) != bool(args.airline):
        parser.error('Supply both prediction files or omit both')
    verified = {'case-02':args.fraud,'case-08':args.airline} if args.fraud else None
    table = build(exports=verified)
    for path, content in [(ROOT/'reports/scorecard-c69.json', json.dumps(table, indent=2, ensure_ascii=False)+'\n'),
                          (ROOT/'SCORECARD.md', markdown(table))]:
        if args.write:
            path.write_text(content)
        elif path.read_text() != content:
            raise ValueError('Scorecard drift: '+path.name)
    print(json.dumps(dict(cases=len(table['cases']), plans=table['verified_plans'],
                          official_ranks=table['official_ranks'], verified_csv_files=len(verified or {}))))
