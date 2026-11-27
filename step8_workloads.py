"""Prepare score-blind frozen workloads and recalculate fresh HTTP replay metrics."""

import csv
import json
import math
from datetime import timedelta
from itertools import groupby

import step5_registry as registry
import step6_fraud as features
from step4_preflight import canonical, require, sha
from step4_cpu import ndcg, ranking_inputs, fraud_references, recall_at_budget, p95


def prepare_inputs(config):
    frozen,cfg,paths,raw=registry.verify_evidence()
    plan=frozen['input_plan']
    rank_cfg=cfg['workloads']['reranker']
    pairs=ranking_inputs(paths,plan['reranker'],rank_cfg['top_k'])
    cpu={(r['query_id'],r['example_id']):r['cpu'] for r in frozen['reranker']['predictions']}
    rank=[]
    for qid in plan['reranker']['query_ids']:
        candidates,refs=pairs[qid]
        head=candidates[:rank_cfg['top_k']]
        rank.append({'query_id':qid,'request':{'query':head[0]['query'],'titles':[r['product_title'] for r in head]},
                     'candidate_ids':[r['example_id'] for r in candidates],
                     'gains':[dict(zip(rank_cfg['labels'],rank_cfg['gains']))[r['esci_label']] for r in candidates],
                     'cpu_scores':[cpu[(qid,r['example_id'])] for r in head],
                     'training_scores':[refs[r['example_id']]['reranker_score'] for r in head]})
    latency_rows,_=pairs[plan['reranker']['latency_query_id']]
    head=latency_rows[:rank_cfg['top_k']]
    rank_load={'query':head[0]['query'],'titles':[r['product_title'] for r in head]}
    require(len(rank)==128 and sum(len(r['cpu_scores']) for r in rank)==2550,'Frozen ranking population differs.')
    require(len(rank_load['titles'])==config['workloads']['reranker']['batch_size'],'Ranking load batch differs.')

    upstream,pins=features.verify_inputs()
    engine=features.shared_engine()
    columns=list(engine.FEATURE_COLUMNS)
    require(columns==cfg['workloads']['fraud']['feature_columns'],'Shared feature order differs.')
    with paths['fraud_features'].open(encoding='utf-8',newline='') as stream:
        export={int(r['transaction_id']):r for r in csv.DictReader(stream)}
    replay=engine.RawEventReplay(timedelta(days=7))
    raw_fields=('TRANSACTION_ID','CUSTOMER_ID','TERMINAL_ID','TX_DATETIME','TX_AMOUNT')
    raw_path=features.PROJECT/'data/step-2/handbook-120d/transactions.csv'
    actual={}
    raw_count=groups=matched=mismatches=0
    with raw_path.open(encoding='utf-8',newline='') as stream:
        for _,rows in groupby(csv.DictReader(stream),key=lambda r:r['TX_DATETIME']):
            batch=[{name:row[name] for name in raw_fields} for row in rows]
            vectors=replay.process_batch(batch)
            raw_count+=len(batch)
            groups+=1
            for identifier,vector in vectors.items():
                if identifier not in export:
                    continue
                expected=[int(export[identifier][k]) for k in columns]
                mismatches+=list(vector)!=expected
                matched+=1
                if export[identifier]['split']=='test':
                    actual[identifier]=dict(zip(columns,vector))
    require(mismatches==0 and matched==len(export)==32251,'Raw features differ from the training export.')
    from step4_preflight import fraud_test_inputs
    rows=fraud_test_inputs(paths,cfg['workloads']['fraud'])
    baseline,reference=fraud_references(paths,rows)
    cpu={r['transaction_id']:r['cpu'] for r in frozen['fraud']['predictions']}
    fraud=[{'id':key,'event_at':timestamp,'target':target,'features':actual[key],
            'cpu_score':cpu[key],'training_score':reference[key][2],'logistic_score':baseline[key][2]}
           for key,timestamp,target,vector in rows]
    require(len(fraud)==len(actual)==8472 and len({r['event_at'][:10] for r in fraud})==22,
            'Frozen fraud population differs.')
    require(all(list(r['features'].values())==list(row[3]) for r,row in zip(fraud,rows)),
            'Test feature matrix differs.')
    feature_parity={'source_pins':pins,'raw_events':raw_count,'timestamp_groups':groups,
                    'exported_rows_matched':matched,'feature_mismatches':mismatches,'test_rows':len(fraud),
                    'test_named_features_sha256':sha(canonical([r['features'] for r in fraud])),
                    'columns':columns,'history_window':'[t - 7 days, t); complete timestamp groups; replay starts at source start',
                    'http_scope':'Only named precomputed features cross HTTP. Raw event state is replayed by the host client before measurements.'}
    return {'reranker.json':rank,'fraud.json':fraud,'feature-parity.json':feature_parity,
            'load.json':{'reranker':{'query_id':plan['reranker']['latency_query_id'],'request':rank_load},
                         'fraud':{'transaction_id':fraud[0]['id'],'request':{'features':[fraud[0]['features']]}}}}


def valid_scores(output,count):
    return (type(output) is dict and set(output)=={'scores'} and type(output['scores']) is list
            and len(output['scores'])==count
            and all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in output['scores']))


def quality(role,inputs,observations,cfg):
    require(len(observations)>0 and all(r['status']==200 for r in observations),'A quality HTTP request failed.')
    if role=='reranker':
        require(len(inputs)==len(observations),'Ranking responses differ from requests.')
        base=[]
        fresh=[]
        cpu=[]
        training=[]
        scores=[]
        per_query=[]
        for row,result in zip(inputs,observations):
            count=len(row['request']['titles'])
            require(result['query_id']==row['query_id'] and valid_scores(result['data'],count),'Ranking output alignment differs.')
            predicted=result['data']['scores']
            order=sorted(range(count),key=lambda i:(-predicted[i],i))+list(range(count,len(row['gains'])))
            before=ndcg(row['gains'])
            after=ndcg([row['gains'][i] for i in order])
            base.append(before);fresh.append(after)
            cpu.extend(row['cpu_scores']);training.extend(row['training_scores']);scores.extend(predicted)
            per_query.append({'query_id':row['query_id'],'baseline_ndcg':before,'http_ndcg':after})
        baseline=math.fsum(base)/len(base)
        candidate=math.fsum(fresh)/len(fresh)
        coverage={'queries':len(inputs),'scored_pairs':len(scores),'candidate_rows':sum(len(r['gains']) for r in inputs)}
        extra={'per_query':per_query}
    else:
        scores=[]
        offset=0
        for result in observations:
            count=min(cfg['quality_batch_size'],len(inputs)-offset)
            require(result['offset']==offset and valid_scores(result['data'],count),'Fraud output alignment differs.')
            scores.extend(result['data']['scores']);offset+=count
        require(offset==len(inputs),'Fraud score population differs.')
        rows=[(r['id'],r['event_at'],r['target'],[]) for r in inputs]
        base=recall_at_budget(rows,{r['id']:r['logistic_score'] for r in inputs},cfg['daily_review_budget'])
        fresh=recall_at_budget(rows,{r['id']:score for r,score in zip(inputs,scores)},cfg['daily_review_budget'])
        baseline,candidate=base['recall'],fresh['recall']
        cpu=[r['cpu_score'] for r in inputs];training=[r['training_score'] for r in inputs]
        coverage={'rows':len(inputs),'days':fresh['days'],'positives':fresh['positives'],'reviewed':fresh['reviewed']}
        extra={'baseline_counts':base,'http_counts':fresh}
    return {'baseline':baseline,'candidate':candidate,'delta':candidate-baseline,
            'cpu_max_abs':max(abs(a-b) for a,b in zip(scores,cpu)),
            'training_max_abs':max(abs(a-b) for a,b in zip(scores,training)),
            'coverage':coverage,**extra}


def load_summary(record,count,cfg):
    require(len(record['warmup'])==cfg['warmup_requests'] and len(record['measured'])==cfg['measured_requests'],
            'Load request counts differ from the frozen plan.')
    require(all(r['status']==200 and valid_scores(r['data'],count) for r in record['warmup']),
            'Warmup did not return valid scores.')
    expected=record['warmup'][0]['data']['scores']
    good=[r['status']==200 and valid_scores(r['data'],count) and r['data']['scores']==expected for r in record['measured']]
    durations=[r['elapsed_ms'] for r in record['measured']]
    require(all(math.isfinite(v) and v>0 for v in durations),'Invalid client timings.')
    return {'requests':len(durations),'errors':len(good)-sum(good),'error_rate':(len(good)-sum(good))/len(good),
            'p50_ms':sorted(durations)[math.ceil(.5*len(durations))-1],'p95_ms':p95(durations),'max_ms':max(durations),
            'elapsed_seconds':record['elapsed_seconds'],'observed_rps':len(durations)/record['elapsed_seconds']}


def gate(config,metrics,strict=False):
    decisions={}
    for role,result in metrics.items():
        cfg=config['workloads'][role]
        q,t=result['quality'],result['load']
        minimum=config['rejecting_control']['minimum_delta'] if strict else cfg['min_quality_delta']
        checks={'quality':q['delta']>=minimum,'cpu_parity':q['cpu_max_abs']<=cfg['max_step4_cpu_drift'],
                'training_parity':q['training_max_abs']<=cfg['max_training_reference_drift'],
                'latency':t['p95_ms']<=cfg['max_p95_ms'],'errors':t['error_rate']<=cfg['max_error_rate']}
        decisions[role]={'checks':checks,'minimum_delta':minimum,'decision':'PASS' if all(checks.values()) else 'FAIL'}
    return {'policy':'step8-strict-quality-v1' if strict else config['version'],
            'workloads':decisions,'decision':'PASS' if all(d['decision']=='PASS' for d in decisions.values()) else 'FAIL'}
