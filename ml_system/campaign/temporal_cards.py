"""Join the frozen task catalogue to temporal evidence without rewriting historical snapshots."""
import gzip
import json
from pathlib import Path

from ..fit_budget import sha
from ..sealed import read
from . import ideas

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'benchmarks/system/temporal-results.json'
PAPERS = ROOT/'benchmarks/campaign/temporal-sources.json'
RECORD = ROOT/'benchmarks/campaign/reports/context-c79.json'


def build():
    from .trial_lookup import anchor, artifact
    result = read(RESULTS)
    sources = read(PAPERS)
    errors = RESULTS.with_suffix('.errors.json.gz')
    if sha(errors) != result['errors'] or sha(RESULTS.with_name('temporal_audit.py')) != result['evaluator']:
        raise ValueError('Temporal audit mismatch')
    values = json.loads(gzip.decompress(errors.read_bytes()))
    for study in ('C77','C78'):
        for panel in result[study]['panels']:
            for method, v in values[study][panel].items():
                if abs(sum(v)/len(v)-result[study]['panels'][panel]['mase'][method]) > 1e-10:
                    raise ValueError('Changed MASE observations')
    records = []

    def add(study, key, topic, terms, requires, refs, code, contrast, description, scope, decision, suffix=''):
        group = result[study]
        receipt = group['receipt']
        cfg = {'C76':'quotes','C77':'panel','C78':'hourly','C79':'cross'}[study]
        spec = RESULTS.with_name(f'{cfg}-{study.lower()}.json')
        if read(spec) != receipt['contract']:
            raise ValueError('Changed temporal contract')
        for file,expected in receipt['code'].items():
            if sha(ROOT/'ml_system'/file) != expected:
                raise ValueError('Temporal source code changed')
        tags = ['m4','m4-forecasting'] if study in ('C77','C78') else ['binance-futures','btcusdt','ethusdt']
        if study == 'C78':
            tags += ['ett','etth1','etth2']
        if 'm5-' in refs:
            tags += ['m5-forecasting-accuracy','m5-forecasting-uncertainty']
        if 'crypto' in refs:
            tags.append('g-research-crypto-forecasting')
        if 'optiver-risk' in refs:
            tags.append('optiver-realized-volatility-prediction')
        obs = {}
        for label,p in group['panels'].items():
            if not label.endswith(suffix):
                continue
            if contrast == 'fee':
                chosen = p['decision']['selected']
                obs[label] = dict(model=chosen, main_signals=p['main'][chosen]['signals'],
                                  diagnostic=p['cost_audit'][chosen])
            else:
                obs[label] = p['gains'][contrast]
        if not obs:
            raise ValueError('Missing contrast')
        records.append(dict(id=study+'-'+key,study=study,topic='idea:'+topic,terms=terms,
            requires=requires.split(),sources=tags,mechanism=description,scope=scope,decision=decision,
            fits=receipt['fits']['attempts'],fit_scope='shared across all arms in this study',
            relation='offline matched comparison',metric=('MASE' if study in ('C77','C78') else
                'execution sensitivity, bps' if contrast == 'fee' else 'RMSE, bps'),
            control=contrast.split('-to-')[0] if contrast!='fee' else 'zero fee, same intentions',
            candidate=contrast.split('-to-')[-1] if contrast!='fee' else '2 bps per side',
            observations=obs,evidence=[artifact(p) for p in (spec,RESULTS,PAPERS)],
            code=[anchor('ml_system/'+f+'.py',fn) for f,fn in code],
            references=[dict(id=k,**sources[k]) for k in refs.split()]))

    common = 'time-order order-book-events receipt-clock'
    for study in ['C76','C79']:
        add(study,'queue','separate-prints-and-book-imbalance',
            'hft trading order book queue imbalance prices crypto quotes стакан дисбаланс котировки трейдинг',
            common,'queue ofi tardis', [('quote_features','features')],'price-to-queue',
            'Add normalized best sizes, depth and historical queue snapshots to price features.',
            'Two contracts on the same venue. Positive across dates for the feature block. '
            'C76 uses ridge and C79 uses trees on later dates. No conditional profit claim.',
            'replicated_forecast_only','move' if study=='C79' else '')
    add('C76','flow','separate-prints-and-book-imbalance',
        'hft order book events queue order flow ofi liquidity trades глубина поток заявок',common,'ofi queue explain',
        [('quote_features','event_flow')],'queue-to-flow',
        'Add trailing best-level event flow at four scales.',
        'Two-asset receipt-time experiment. Small effects depend on horizon and symbol.',
        'not_consistent')
    add('C77','recursive','recursive-rollout',
        'recursive direct blend pooled panels forecast demand multi step time series временные ряды прогноз рекурсия',
        'time-order target-history multi-step-forecast','m5-shift m5-direct m5-recur m5-blend nlinear linear blend',
        [('panel','examples'),('panel','predict')],'direct-to-pair',
        'Average a direct multi-output projection and an iterated one-step projection.',
        'The equal pair worsened pooled series MASE in each M4 subset. No conclusion on other learners.',
        'negative')
    add('C78','season','direct-horizon',
        'hourly forecasting hourly seasonality residual 24 168 energy load часовые ряды сезонность неделя прогноз',
        'time-order target-history hourly-frequency multi-step-forecast',
        'm4-eval m5-starter local-global esrnn patch nhits nhits-paper',
        [('hourly','design'),('hourly','paths')],'day-to-selected',
        'Predict 48 corrections to a daily repeat, choosing whether to include weekly analogues.',
        'M4 after prior exposure. Transfer measured on eight origins on two related ETT files. '
        'The comparison includes selection. Do not isolate a weekly effect from this row.',
        'test_on_new_family')
    add('C78','week','direct-horizon',
        'hourly weekly 168 336 correction demand load seasonality недельный сезонность временные ряды',
        'time-order target-history hourly-frequency multi-step-forecast','gift esrnn local-global',
        [('hourly','design')],'local-to-week',
        'Hold the histogram model fixed and add aligned prior-week and fortnight features.',
        'Intervals include zero for ETTh2. ETT channels and adjacent windows are dependent.',
        'conditional')
    for target in ['move','risk']:
        add('C79',target,'separate-prints-and-book-imbalance',
            'hft crypto btc eth cross asset lead lag price risk volatility фьючерсы волатильность риск прогноз',
            common+' synchronized-assets','crypto cross bitcoin pooled-lob har optiver-risk',
            [('cross_market','aligned'),('cross_market','views')],'own-to-cross',
            'Add peer book information on the same receipt cutoffs to forecast '+target+'.',
            'Eight later dates. Did not support a consistent benefit on both contracts.',
            'failed_transfer_gate',target)
    add('C79','risk-history','lag-features',
        'hft volatility trading risk forecast realized crypto har волатильность риск прогноз',
        common,'optiver-risk har',[('cross_market','realized')], 'base-to-own',
        'Predict one-minute realized volatility from trailing returns, book and 1/5/15 minute history.',
        'The entire input and model bundle changed. Both contracts improved on last-minute persistence. '
        'This measures risk prediction and does not establish a profitable strategy.',
        'forecast_only','risk')
    add('C79','cost','lagged-cost-market-replay',
        'hft trading algorithmic crypto cost latency execution slippage fee fill profit replay delay '
        'алготрейдинг крипта издержки спред задержка комиссия исполнение прибыль',
        common+' order-size','lob maker hft latency bitcoin pbo',
        [('quote_replay','account')],'fee',
        'Charge both legs of a fixed low-threshold action set after spread and delayed crossings.',
        'The fee-aware rule stayed flat. No realistic passive fills. Incomplete ETH exits invalidate full PnL.',
        'no_trade','move')
    return dict(version=1,trials=records)


def relevant(card, query, available, unavailable, exclude):
    if not set(exclude).isdisjoint(card['sources']):
        return False
    overlap = ideas.terms(card['terms']) & ideas.terms(query)
    specific = overlap - {'forecast','price','market','time','series','prediction','model','data','trading',
                          'прогноз','ряды','временные','hft','crypto'}
    domain = {'recursive','рекурсия','hft','стакан','волатильность','алготрейдинг','hourly','часовые','execution','slippage','ofi'}
    return bool(overlap & domain or len(overlap)>=2 and specific
                or {'time','series'} <= overlap or {'временные','ряды'} <= overlap
                or overlap and 'order-book-events' in (available|unavailable) and 'order-book-events' in card['requires'])


# Guides are research leads, including sources without a corresponding tested model.
GUIDES = [
    ('uncertainty', 'conformal uncertainty coverage interval calibration quantiles интервалы неопределенность калибровка',
     'aci adaptive proper m5-uncertainty', ['m5-forecasting-uncertainty'], 'Audit interval width and coverage on later origins.'),
    ('binary', 'kalshi polymarket prediction-market binary settlement payout twap полимаркет калши бинарный',
     'kalshi polymarket proper maker pbo', ['kalshi','polymarket'], 'Reconcile quantities and outcomes before attributing profit.'),
    ('architectures', 'chronos patchtst transformer nlinear nhits pretrained forecast forecasting временные прогноз',
     'patch patch-paper chronos chronos-paper nlinear linear gift nhits nhits-paper local-global esrnn',
     ['m4','m4-forecasting'], 'Match context and cutoffs. Screen foundation models for training overlap.'),
    ('market', 'hft trading latency slippage orderbook book execution microstructure трейдинг алготрейдинг стакан задержка',
     'latency maker-example hft queue ofi bitcoin cross lob pooled-lob explain pbo tardis',
     ['binance-futures','btcusdt','ethusdt'], 'Keep cost scenarios separate from predictive scores.'),
    ('online', 'online lagged delayed feedback kaggle jane optiver обратная дообучение',
     'jane-update jane-interface optiver-interface stock-schema optiver-risk',
     ['jane-street-real-time-market-data-forecasting','optiver-trading-at-the-close','optiver-realized-volatility-prediction'],
     'Check the first legal time at which every label is observable.'),
    ('m5', 'm5 demand hierarchy reconciliation sales recursive иерархия спрос продажи рекурсия',
     'm5-starter m5-shift m5-direct m5-recur m5-blend m5-nbeats m5-align blend',
     ['m5-forecasting-accuracy','m5-forecasting-uncertainty'], 'Separate sales hierarchy, rollout and blend effects.')
]


def references(query, exclude):
    sources = read(PAPERS)
    output = []
    for key, keywords, refs, scope, decision in GUIDES:
        if not (ideas.terms(query) & ideas.terms(keywords)) or not set(exclude).isdisjoint(scope):
            continue
        row = dict(topic=key, checkpoint=decision, scope=scope, evidence='source review only',
                   references=[dict(id=k,**sources[k]) for k in refs.split()])
        if key == 'binary':
            from .trial_lookup import anchor
            row['code'] = anchor('ml_system/binary_ledger.py','audit')
        output.append(row)
    return output
