"""Portable, standard-library review of the final portfolio evidence. No serving imports."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import unquote,urlsplit
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
PUBLIC=ROOT/'portfolio'
ARCHIVE=PUBLIC/'evidence.zip'
MANIFEST=PUBLIC/'evidence.json'
STORE=ROOT/'data-local/step-12'
ROLES=('reranker','fraud')
PINS={
 'step4':'f21b7a2673274af2f670978d9a4aabb01ae87276dbad518b887ac6006958cb2c',
 'step6':'738d5ad2cb3b21ad7ddf3abae1f4f0836d6425699211fd819a12f82dd51e8428',
 'step7':'666a93f60e8157707446fe25ac79db589d88f176de1e8e8445f73ce414b336bd',
 'step8':'e2cc6cdb03c4e28c8a55e84bcfe06fea8854ce51cc6a0539884544e670f93464',
 'step9':'28bcc35079dc37285e5b0baf18f26fde7fb895b8617f634ef364c238e9fe4a1f',
 'step10':'4f3330906c934d94d0d255742b317073357511bb8eafb889d03d2cfe05d3f8fd',
 'step11':'427a6f68b7def4508f6841f053bb5b154c7e2cc17d58ec52786171558826c3b2',
}
PATHS={
 'step4':f"data-local/step-4/run-{PINS['step4']}/report.json",
 'step6':f"data-local/step-6/{PINS['step6']}/report.json",
 'step7':f"data-local/step-7/suites/{PINS['step7']}/report.json",
 'step8':f"data-local/step-8/measurements/{PINS['step8']}/report.json",
 'step9':f"data-local/step-9/suites/{PINS['step9']}/report.json",
 'step10':f"data-local/step-10/reports/{PINS['step10']}/report.json",
 'step11':f"data-local/step-11/reports/{PINS['step11']}/report.json",
}


def require(value,message):
    if not value:raise ValueError(message)


def canonical(value):
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def p95(values):
    require(values and all(math.isfinite(v) and v>0 for v in values),'Invalid timing population.')
    return sorted(values)[math.ceil(.95*len(values))-1]


def valid_scores(data,count):
    return (type(data) is dict and set(data)=={'scores'} and type(data['scores']) is list and len(data['scores'])==count
            and all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in data['scores']))


def parity(scores,fixture):
    require(len(scores)==len(fixture['step4_cpu_scores']),'Smoke count differs.')
    cpu=max(abs(a-b) for a,b in zip(scores,fixture['step4_cpu_scores']))
    training=max(abs(a-b) for a,b in zip(scores,fixture['training_reference_scores']))
    require(cpu<=fixture['cpu_atol'] and training<=fixture['source_atol'],'Original smoke parity failed.')
    return cpu,training


def pack():
    """Authoring only: verify local originals and package selected final evidence, never execute models."""
    import sqlite3
    members={};origins={}
    def add(name,path,expected=None):
        raw=(ROOT/path).read_bytes()
        if expected:require(sha(raw)==expected,'Original source hash differs: '+str(path))
        members[name]=raw;origins[name]={'source_path':Path(path).as_posix(),'source_sha256':sha(raw),'kind':'original bytes'}
        return json.loads(raw) if str(path).endswith('.json') else None
    reports={name:add('reports/'+name+'.json',path,PINS[name]) for name,path in PATHS.items()}
    receipt=add('registry/registration.json','data-local/step-5/registration.json')
    for role in ROLES:
        model=next(m for m in receipt['models'] if m['role']==role)
        package=Path('data-local/step-5/artifacts')/model['run_id']/'artifacts/package'
        manifest=add(f'models/{role}/package.json',package/'package.json',model['package_sha256'])
        require(manifest['role']==role and manifest['model_name']==model['name'],'Package model differs.')
        for name,digest in manifest['files_sha256'].items():
            require(file_sha(ROOT/package/name)==digest,'Original registered artifact bytes differ: '+name)
        for name in ('smoke.json','provenance.json','schemas.json','adapter_config.json'):
            add(f'models/{role}/{name}',package/name,manifest['files_sha256'][name])
    add('config/step4.json','step4_config.json',reports['step4']['config_sha256'])
    for file,name in [('pipeline/config.json','pipeline'),('staging/config.json','staging'),('monitoring/config.json','monitoring'),('rollback/config.json','rollback')]:
        add('config/'+name+'.json',file)
    for file in ('step7_pipeline.py','rollback/proxy.py','staging/server.py','pipeline/requirements.lock'):
        add('source/'+file,file)
    for case in reports['step7']['cases']:
        add(f"pipeline/{case['role']}-{case['control']}.json",f"data-local/step-7/runs/{case['report_sha256']}/report.json",case['report_sha256'])
    stage_plan=Path('data-local/step-8/plans')/reports['step8']['plan_sha256']
    frozen=read_json(ROOT/stage_plan/'report.json');require(file_sha(ROOT/stage_plan/'report.json')==reports['step8']['plan_sha256'],'Step8 plan hash differs.')
    projected={}
    fields={'reranker':('query_id','candidate_ids','gains','cpu_scores','training_scores'),
            'fraud':('id','event_at','target','cpu_score','training_score','logistic_score')}
    projection_sources={}
    for role in ROLES:
        path=ROOT/stage_plan/(role+'.json');require(file_sha(path)==frozen['files_sha256'][role+'.json'],'Frozen replay inputs differ.')
        projected[role]=[{k:r[k] for k in fields[role]} for r in read_json(path)]
        projection_sources[role]={'source_path':path.relative_to(ROOT).as_posix(),'source_sha256':file_sha(path),'selected_fields':fields[role]}
    members['numeric/quality-inputs.json']=canonical(projected)
    origins['numeric/quality-inputs.json']={'kind':'numeric field projection from verified frozen inputs','sources':projection_sources}
    add('numeric/features.json',stage_plan/'feature-parity.json',frozen['files_sha256']['feature-parity.json'])
    build_path=Path('data-local/step-11/builds')/reports['step11']['build_sha256']/'report.json'
    build=add('rollback/build.json',build_path,reports['step11']['build_sha256'])
    for role,item in build['images'].items():
        add(f'rollback/{role}-manifest.json',Path('data-local/step-11/contexts')/item['recipe_sha256']/'manifest.json',item['recipe_sha256'])
        digest=reports['step11']['final_states'][role]['catalog']['candidate']['quarantine']['trigger_sha256']
        add(f'rollback/{role}-trigger.json',Path('data-local/step-11/triggers')/digest/'report.json',digest)
    db=ROOT/'data-local/step-5/registry.sqlite'
    with sqlite3.connect(f'file:{db.as_posix()}?mode=ro',uri=True) as conn:
        conn.execute('PRAGMA query_only=ON');conn.execute('BEGIN')
        tables={name:conn.execute('SELECT * FROM '+name+' ORDER BY 1,2').fetchall()
                for name in ('runs','model_versions','model_version_tags','registered_model_aliases')}
        versions=[{'name':r[0],'version':str(r[1]),'run_id':r[2]} for r in conn.execute('SELECT name,version,run_id FROM model_versions ORDER BY name,version')]
        aliases=conn.execute('SELECT * FROM registered_model_aliases').fetchall();conn.execute('COMMIT')
    registry={'model_versions':versions,'aliases':aliases,'logical_tables_sha256':sha(canonical(tables)),
              'source':'Read-only snapshot of local Step5 MLflow records; original training is linked through upstream artifact/report IDs.'}
    members['registry/snapshot.json']=canonical(registry)
    origins['registry/snapshot.json']={'kind':'read-only registry identity projection','source_path':'data-local/step-5/registry.sqlite','logical_tables_sha256':registry['logical_tables_sha256']}
    PUBLIC.mkdir(exist_ok=True)
    with ZipFile(ARCHIVE,'w',compression=ZIP_DEFLATED,compresslevel=9) as archive:
        for name in sorted(members):
            info=ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=ZIP_DEFLATED;info.external_attr=0o100644<<16
            archive.writestr(info,members[name],compress_type=ZIP_DEFLATED,compresslevel=9)
    manifest={'format':'portfolio-evidence-v1','archive':'evidence.zip','archive_sha256':file_sha(ARCHIVE),
              'members':{name:{'sha256':sha(raw),'bytes':len(raw),**origins[name]} for name,raw in sorted(members.items())},
              'scope':'Selected final accepted/rejected evidence and numerical replay inputs. No weights, datasets, environments or unrelated development runs.',
              'pack_checks':'Original selected report digests and all registered native artifact bytes checked; registry read only.'}
    MANIFEST.write_bytes(canonical(manifest))
    summary=review();print(json.dumps({'archive_sha256':summary['archive_sha256'],'archive_bytes':ARCHIVE.stat().st_size,'members':len(members)}))
    return summary


def load_bundle():
    manifest=read_json(MANIFEST);require(manifest['format']=='portfolio-evidence-v1','Unknown portable evidence format.')
    require(file_sha(ARCHIVE)==manifest['archive_sha256'],'Portable archive digest differs.')
    with ZipFile(ARCHIVE) as archive:
        require(len(archive.namelist())==len(set(archive.namelist())) and set(archive.namelist())==set(manifest['members']),'Archive inventory differs.')
        values={}
        for name,pin in manifest['members'].items():
            require(not name.startswith('/') and '..' not in Path(name).parts,'Unsafe member name.')
            raw=archive.read(name);require(len(raw)==pin['bytes'] and sha(raw)==pin['sha256'],'Archived member checksum differs: '+name)
            values[name]=json.loads(raw) if name.endswith('.json') else raw
    for step,digest in PINS.items():require(manifest['members']['reports/'+step+'.json']['sha256']==digest,'Accepted source pin differs.')
    return manifest,values


def ndcg(gains):
    weights=[1/math.log2(i+2) for i in range(10)]
    ideal=math.fsum(g*w for g,w in zip(sorted(gains,reverse=True),weights))
    return math.fsum(g*w for g,w in zip(gains,weights))/ideal if ideal else 0.0


def recall(inputs,scores,budget):
    days={}
    for row,score in zip(inputs,scores):days.setdefault(row['event_at'][:10],[]).append((row['id'],row['target'],score))
    caught=sum(sum(r[1] for r in sorted(rows,key=lambda r:(-r[2],r[0]))[:budget]) for rows in days.values())
    positives=sum(r['target'] for r in inputs);reviewed=sum(min(budget,len(rows)) for rows in days.values())
    return {'recall':caught/positives,'caught':caught,'positives':positives,'reviewed':reviewed,'days':len(days)}


def monitor_failure(response,fixture,identity=True):
    if not identity:return 'IDENTITY_UNVERIFIED'
    status=response['status']
    if not status:return 'TRANSPORT_ERROR'
    if not 200<=status<300:return 'HTTP_SERVER_ERROR' if status>=500 else 'HTTP_STATUS_ERROR'
    if response['error_kind']:return response['error_kind']
    data=response['json'];require(json.loads(response['raw_body'])==data,'Saved response body differs from parsed JSON.')
    if not valid_scores(data,len(fixture['step4_cpu_scores'])):return 'RESPONSE_CONTRACT_INVALID'
    cpu=max(abs(a-b) for a,b in zip(data['scores'],fixture['step4_cpu_scores']))
    training=max(abs(a-b) for a,b in zip(data['scores'],fixture['training_reference_scores']))
    return 'REFERENCE_PARITY_FAILED' if cpu>fixture['cpu_atol'] or training>fixture['source_atol'] else None


def monitor_summary(probes):
    good=[r['response']['elapsed_ms'] for r in probes if r['failure'] is None];failures={}
    for row in probes:
        if row['failure']:failures[row['failure']]=failures.get(row['failure'],0)+1
    failed=sum(failures.values());n=len(probes)
    return {'attempted':n,'successful':len(good),'failed':failed,'error_rate':failed/n if n else None,
            'success_only_p95_ms':p95(good) if good else None,'failure_counts':failures}


def review():
    manifest,v=load_bundle();reports={s:v['reports/'+s+'.json'] for s in PINS}
    s4,s7,s8,s9,s10,s11=(reports[s] for s in ('step4','step7','step8','step9','step10','step11'))
    models={m['role']:m for m in v['registry/registration.json']['models']};registry=v['registry/snapshot.json']
    features=v['numeric/features.json'];feature_replay=reports['step6']['replay']
    require(features['feature_mismatches']==feature_replay['feature_mismatches']==0
            and features['exported_rows_matched']==feature_replay['exported_rows_matched']
            and reports['step6']['registry']['package_sha256']==models['fraud']['package_sha256'],'Feature parity provenance differs.')
    require(not registry['aliases'],'Unexpected MLflow promotion aliases.')
    require(sorted(registry['model_versions'],key=lambda x:x['name'])==sorted([{'name':m['name'],'version':m['version'],'run_id':m['run_id']} for m in models.values()],key=lambda x:x['name']),
            'Registry/version/run lineage differs.')
    for role,m in models.items():
        package=v[f'models/{role}/package.json'];require(sha(canonical(package))==m['package_sha256'],'Native package identity differs.')
        weight='checkpoint/model.safetensors' if role=='reranker' else 'lightgbm.txt'
        require(package['files_sha256'][weight]==m['weight_sha256'],'Native weight digest differs.')
        provenance=v[f'models/{role}/provenance.json']
        require(provenance['training_artifact_id']==m['training_artifact_id'] and provenance['training_report_sha256']==m['training_report_sha256'],'Training provenance differs.')
    pipeline=[];accepted={};cfg7=v['config/pipeline.json']
    for case in s7['cases']:
        role,control=case['role'],case['control'];row=v[f'pipeline/{role}-{control}.json']
        require(sha(canonical(row))==case['report_sha256'] and row['exit_code']==case['process_exit_code'],'Actual pipeline result differs.')
        require(row['identity']['model_version']==models[role]['version'] and row['identity']['package_sha256']==models[role]['package_sha256'],'Pipeline/native identity differs.')
        if control in ('none','strict-policy'):
            evidence=s4[role];policy=dict(v['config/step4.json']['workloads'][role])
            if control=='strict-policy':policy['min_delta']=cfg7['negative_policy']['min_delta']
            base=evidence['baseline'];candidate=evidence['candidate']
            if role=='fraud':base,candidate=base['recall'],candidate['recall']
            drift=max(abs(r['cpu']-r['reference_fp16' if role=='reranker' else 'reference']) for r in evidence['predictions'])
            timing=p95(evidence['latency']['samples_ms'])
            checks={'quality':candidate-base>=policy['min_delta'],'parity':drift<=policy['max_abs_parity_error'],'latency':timing<=policy['max_p95_ms']}
            require(checks==row['frozen_gate']['checks'] and row['frozen_gate']['delta']==candidate-base
                    and row['frozen_gate']['p95_ms']==timing and row['frozen_gate']['max_abs_drift']==drift,'Frozen numeric gate differs.')
            require(row['frozen_gate']['evidence_sha256']==PINS['step4'],'Frozen gate provenance differs.')
            if control=='none':
                require(all(checks.values()) and row['exit_code']==0,'Accepted candidate failed its default policy.')
                accepted[role]=row
            else:
                require(not checks['quality'] and row['code']=='QUALITY_GATE_REJECTED' and row['exit_code']==3,'Strict-policy control did not reject.')
        else:
            require(row['status']=='BLOCKED' and row['exit_code']==2 and 'image_id' not in row,'Integrity rejection did not precede build.')
        pipeline.append({'role':role,'control':control,'exit_code':row['exit_code'],'outcome':row['code'],'report_sha256':case['report_sha256']})
    strict=v['pipeline/fraud-strict-policy.json']
    require(strict['image_id']==accepted['fraud']['image_id'],'Strict rejection must evaluate the unchanged fraud candidate image.')
    inputs=v['numeric/quality-inputs.json'];stage={};cfg8=v['config/staging.json']
    for role in ROLES:
        rows=inputs[role];observations=s8['observations'][role];cfg=cfg8['workloads'][role]
        if role=='reranker':
            before=[];after=[];scores=[];cpu=[];training=[]
            require(len(rows)==len(observations['replay']),'Ranking replay query alignment differs.')
            for row,actual in zip(rows,observations['replay']):
                n=len(row['cpu_scores']);require(row['query_id']==actual['query_id'] and actual['status']==200 and valid_scores(actual['data'],n),'Fresh ranking output differs.')
                result=actual['data']['scores'];order=sorted(range(n),key=lambda i:(-result[i],i))+list(range(n,len(row['gains'])))
                before.append(ndcg(row['gains']));after.append(ndcg([row['gains'][i] for i in order]))
                scores.extend(result);cpu.extend(row['cpu_scores']);training.extend(row['training_scores'])
            quality={'baseline':math.fsum(before)/len(before),'candidate':math.fsum(after)/len(after)}
            coverage={'queries':len(rows),'scored_pairs':len(scores),'candidate_rows':sum(len(r['gains']) for r in rows)}
        else:
            scores=[];offset=0
            for actual in observations['replay']:
                n=min(cfg['quality_batch_size'],len(rows)-offset)
                require(actual['offset']==offset and actual['status']==200 and valid_scores(actual['data'],n),'Fraud score alignment differs.')
                scores.extend(actual['data']['scores']);offset+=n
            require(offset==len(rows),'Fraud replay population differs.')
            base=recall(rows,[r['logistic_score'] for r in rows],cfg['daily_review_budget']);fresh=recall(rows,scores,cfg['daily_review_budget'])
            require(base==s8['metrics'][role]['quality']['baseline_counts'] and fresh==s8['metrics'][role]['quality']['http_counts'],'Recall counts differ.')
            quality={'baseline':base['recall'],'candidate':fresh['recall']};cpu=[r['cpu_score'] for r in rows];training=[r['training_score'] for r in rows]
            coverage={'rows':len(rows),'days':fresh['days'],'positives':fresh['positives'],'reviewed':fresh['reviewed']}
        quality.update(delta=quality['candidate']-quality['baseline'],cpu_max_abs=max(abs(a-b) for a,b in zip(scores,cpu)),
                       training_max_abs=max(abs(a-b) for a,b in zip(scores,training)),coverage=coverage)
        require(all(s8['metrics'][role]['quality'][key]==value for key,value in quality.items()),'Fresh HTTP quality metrics differ.')
        load=observations['load'];count=cfg['measured_requests'];expected=load['warmup'][0]['data']
        require(len(load['warmup'])==cfg['warmup_requests'] and len(load['measured'])==count,'Load denominator differs.')
        errors=sum(r['status']!=200 or r['data']!=expected for r in load['measured'])
        latency=p95([r['elapsed_ms'] for r in load['measured']]);recorded=s8['metrics'][role]['load']
        require(recorded['p95_ms']==latency and recorded['errors']==errors and recorded['error_rate']==errors/count,'Historical load metrics differ.')
        checks={'quality':quality['delta']>=cfg['min_quality_delta'],'cpu_parity':quality['cpu_max_abs']<=cfg['max_step4_cpu_drift'],
                'training_parity':quality['training_max_abs']<=cfg['max_training_reference_drift'],'latency':latency<=cfg['max_p95_ms'],'errors':errors/count<=cfg['max_error_rate']}
        require(checks==s8['gate']['workloads'][role]['checks'] and all(checks.values()),'Step8 gate predicates differ.')
        stage[role]={'quality':quality,'p95_ms':latency,'requests':count,'errors':errors,'batch_size':cfg['batch_size'],
                     'warmup':cfg['warmup_requests'],'concurrency':cfg8['measurement']['concurrency'],'gate':s8['gate']['workloads'][role]['decision']}
        if role=='fraud':stage[role]['recall_counts']=fresh
    promotion={};monitoring={};rollback={}
    for role in ROLES:
        m=models[role];fixture=v[f'models/{role}/smoke.json'];main=s9['final'][role]['output']['state'];active=main['active']
        require(active['candidate']['model']==m and active['candidate']['image_id']==s8['services'][role]['image_id'],'Promoted image/model lineage differs.')
        require(main['generation']==1 and main['previous'] is None and main['pending'] is None and len(main['history'])==1,'Bootstrap state differs.')
        require(main==s9['main'][role]['repeat']['output']['state'],'Idempotent promotion changed history.')
        parity(active['verification']['smoke']['data']['scores'],fixture)
        promotion[role]={'image_id':active['candidate']['image_id'],'release_id':active['candidate']['release_id'],'generation':main['generation'],
                         'previous':None,'history_rows':len(main['history']),'url':active['verification']['url']}
        current=s10['observations'][role];expected=active['candidate']['health_identity']
        for sample in current['measured']:
            h=sample['identity'];ok=h['status']==200 and h['error_kind'] is None and h['json']==expected
            require(sample['failure']==monitor_failure(sample['response'],fixture,ok),'Current probe classification differs.')
        require(len(current['warmup'])==v['config/monitoring.json']['warmup_requests']
                and len(current['measured'])==v['config/monitoring.json']['measured_requests'],'Current monitoring count differs.')
        metric=monitor_summary(current['measured']);require(metric==current['metrics'],'Current success-only p95/error rate differs.')
        life=s10['lifecycle'][role];require(not life['after']['running'] and not life['after']['port_open'],'Collector cleanup differs.')
        monitoring[role]={**metric,'started_at_utc':current['window_started_at_utc'],'completed_at_utc':current['window_completed_at_utc'],'stopped_after':True}
        state=s11['final_states'][role];baseline=state['catalog']['baseline']['descriptor'];candidate=state['catalog']['candidate']['descriptor'];case=s11['cases'][role]
        require(baseline['image_id']==promotion[role]['image_id'] and baseline['model']==candidate['model']==m
                and baseline['image_id']!=candidate['image_id'],'Serving rollback/model identity differs.')
        require(state['active']==baseline and state['generation']==3 and state['previous'] is None and state['pending'] is None
                and state['catalog']['candidate']['eligible'] is False and [h['action'] for h in state['history']]==['BOOTSTRAP','PROMOTE','ROLLBACK'],
                'Rollback/quarantine/history differs.')
        require(state==case['repeat_rollback']['output']['state']==case['final_read']['output']['state']
                and case['stale_promotion']['process_exit_code']==6 and case['stale_promotion']['output']['code']=='RELEASE_QUARANTINED',
                'Repeat rollback or known-bad promotion safety differs.')
        marker=case['fault']['output']['marker'];require(marker['enabled_at_utc']>state['history'][1]['at_utc'],'Fault preceded promotion.')
        trigger=v[f'rollback/{role}-trigger.json'];require(trigger['failed']==trigger['attempted']==3,'Detector denominator differs.')
        for row in trigger['requests']:
            require(row['response']['status']==503 and row['response']['json']=={'code':'CONTROLLED_SERVING_REGRESSION','demo':True,'serving_revision':candidate['recipe_sha256']}
                    and row['response']['started_at_utc']>marker['enabled_at_utc'],'Injected post-promotion HTTP evidence differs.')
        cpu_errors=[]
        for row in case['restored_predictions']:
            require(row['resolved']['release_id']==baseline['release_id'] and row['resolved']['image_id']==baseline['image_id']
                    and row['health']['json']==baseline['native_identity'] and row['response']['status']==200,'Restored active identity differs.')
            cpu_errors.append(parity(row['response']['json']['scores'],fixture)[0])
        require(len(cpu_errors)==3,'Restored smoke coverage differs.')
        image=v['rollback/build.json']['images'][role];parent=s8['services'][role]['rootfs_layers']
        require(image['image_id']==candidate['image_id'] and image['layers'][:len(parent)]==parent and len(image['layers'])>len(parent),'Actual serving image parent layers differ.')
        recipe=v[f'rollback/{role}-manifest.json'];require(recipe['parent_image_id']==baseline['image_id']
                and sha(v['source/rollback/proxy.py'])==recipe['proxy_sha256']==candidate['proxy_source_sha256']
                and sha(v['source/staging/server.py'])==recipe['native_source_sha256'],'Proxy/native source lineage differs.')
        rollback[role]={'baseline_image_id':baseline['image_id'],'candidate_image_id':candidate['image_id'],'model_version':m['version'],
                        'generation':state['generation'],'injected_503':trigger['failed'],'restored_successes':len(cpu_errors),
                        'cpu_max_abs':max(cpu_errors),'candidate_eligible':False,'controller_exit':case['detector']['process_exit_code'],
                        'known_bad_promotion_exit':case['stale_promotion']['process_exit_code']}
    require(s10['desired_before']['database_logical_sha256']==s10['desired_after']['database_logical_sha256'],'Monitoring changed directory.')
    controls=s10['controls'];fixture=v['models/fraud/smoke.json']
    for row in controls['probes']:require(row['failure']==monitor_failure(row['response'],fixture)==row['expected_failure'],'Parser control differs.')
    require(monitor_summary(controls['probes'])==controls['metrics'] and monitor_summary(controls['probes'][1:])==controls['all_failure_metrics']
            and controls['all_failure_metrics']['success_only_p95_ms'] is None,'Parser error accounting differs.')
    require(s11['cases']['reranker']['detector']['process_exit_code']==94
            and s11['cases']['reranker']['recovery']['output']['pid']!=s11['cases']['reranker']['detector']['output']['pid'],'Actual controller restart differs.')
    require(all(not r['running'] and not r['port_open'] for r in s11['cleanup']['containers']),'Demo cleanup differs.')
    return {'archive_sha256':manifest['archive_sha256'],'archive_members':len(manifest['members']),'models':models,'pipeline':pipeline,
            'strict_rejection':{'role':'fraud','required_delta':strict['frozen_gate']['thresholds']['min_delta'],
                                'observed_delta':strict['frozen_gate']['delta'],'exit_code':strict['exit_code'],'report_sha256':sha(canonical(strict)),
                                'scope':'Blocked pipeline invocation before promotion; unchanged image under a deliberately stricter policy.'},
            'stage8':stage,'stage8_window':[s8['started_at_utc'],s8['completed_at_utc']],'promotion':promotion,'monitoring':monitoring,'rollback':rollback,
            'feature_parity':v['numeric/features.json'],'sources':PINS,'historical_step4_scope':s7['gate_scope'],
            'cleanup_scope':'Stopped endpoints as recorded at the end of the accepted demonstrations; portable review does not observe live readiness.'}


def restore_frozen():
    """Explicit optional restoration of two archived JSON gate inputs; never overwrite differing bytes."""
    review()
    with ZipFile(ARCHIVE) as archive:
        for step in ('step4','step6'):
            raw=archive.read('reports/'+step+'.json');target=ROOT/PATHS[step]
            require(sha(raw)==PINS[step] and ROOT in target.resolve().parents,'Frozen input path/hash differs.')
            if target.exists():
                require(target.read_bytes()==raw,'Existing frozen input differs; refusing overwrite.')
            else:
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
            print('Verified frozen input:',target.relative_to(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('pack','review','restore-frozen'))
    args=parser.parse_args()
    if args.mode=='pack':pack()
    elif args.mode=='restore-frozen':restore_frozen()
    else:
        summary=review()
        print(json.dumps({'code':'VERIFIED','archive_sha256':summary['archive_sha256'],'members':summary['archive_members'],
                          'stage8':summary['stage8'],'strict_rejection':summary['strict_rejection'],'monitoring':summary['monitoring'],
                          'rollback':summary['rollback']},indent=2))


if __name__=='__main__':main()
