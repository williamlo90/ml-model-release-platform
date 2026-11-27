"""Bounded, read-only release monitoring with owned-container lifecycle restoration."""

import sys
sys.dont_write_bytecode=True

import argparse
from contextlib import ExitStack
from datetime import datetime,timezone
from http.client import HTTPConnection
import json
import logging
import math
from pathlib import Path
import socket
import sqlite3
from time import perf_counter_ns,sleep

import step9_promotion as release
import step9_proofs
from step4_preflight import ROOT,canonical,file_sha,require,sha

STORE=ROOT/'data-local/step-10'
CONFIG=ROOT/'monitoring/config.json'
SOURCES=('step10_monitor.py','step10_monitor_checks.py','monitoring/config.json')


def now():
    return datetime.now(timezone.utc).isoformat()


def store(kind,value):
    raw=canonical(value);key=sha(raw)
    release.staging.write_once(STORE/kind/key/'report.json',raw)
    return key


def read(kind,key):
    require(len(key)==64 and all(c in '0123456789abcdef' for c in key),'Expected a SHA-256.')
    raw=(STORE/kind/key/'report.json').read_bytes()
    require(sha(raw)==key,'Monitoring evidence hash differs.')
    return json.loads(raw)


def state_snapshot():
    """Read pointers and history for both roles within one read-only transaction."""
    observed=now()
    with release.connection(readonly=True) as conn:
        conn.execute('PRAGMA query_only=ON')
        conn.execute('BEGIN')
        services=conn.execute('SELECT target,role,generation,active_json,previous_json,pending_json FROM services ORDER BY target,role').fetchall()
        history=conn.execute('SELECT target,role,generation,release_id,descriptor_json,committed_at FROM history ORDER BY target,role,generation').fetchall()
        conn.execute('COMMIT')
    desired={}
    for target,role,generation,active,previous,pending in services:
        if target!='release':
            continue
        desired[role]={'target':target,'role':role,'generation':generation,
                       'active':json.loads(active) if active is not None else None,
                       'previous':json.loads(previous) if previous is not None else None,
                       'pending':json.loads(pending) if pending is not None else None,
                       'history':[{'generation':r[2],'release_id':r[3],'descriptor':json.loads(r[4]),'committed_at':r[5]}
                                  for r in history if r[0]==target and r[1]==role]}
    return {'observed_at_utc':observed,'services':desired,'database_logical_sha256':sha(canonical({'services':services,'history':history}))}


def owned_info(state):
    active=state['active'];require(active is not None and state['pending'] is None,'Expected an active release without a pending promotion.')
    intent=active['intent'];expected=active['candidate']
    info=release.owned_info(intent)
    require(info is not None and info['Id']==active['verification']['container_id']
            and info['Image']==expected['image_id'],'Owned active container ID/image differs.')
    resource=release_plan_resources()
    host=info['HostConfig']
    require(info['Config']['User']==resource['user'] and host['ReadonlyRootfs']
            and host['Memory']==resource['memory_bytes'] and host['NanoCpus']==resource['cpus']*10**9
            and host['PidsLimit']==resource['pids'],'Active resource criteria differ.')
    require(host['PortBindings']['8080/tcp']==[{'HostIp':'127.0.0.1','HostPort':str(intent['port'])}],
            'Owned endpoint binding differs.')
    return info


def release_plan_resources():
    # This file is immutable Step 9 configuration, checked by the plan preservation guard.
    return json.loads((ROOT/'promotion/config.json').read_bytes())['resources']


def port_open(port):
    with socket.socket() as connection:
        connection.settimeout(.3)
        return connection.connect_ex(('127.0.0.1',port))==0


def preserve():
    baseline=release.preserve()
    names=['09-durable-promotion.ipynb','step9_promotion.py','step9_proofs.py','promotion/config.json','promotion/RUNBOOK.md']
    config=json.loads(CONFIG.read_bytes())
    names.extend(str(p.relative_to(ROOT)) for p in (release.STORE/'plans'/config['step9_plan_sha256']).rglob('*') if p.is_file())
    names.append(str((release.STORE/'suites'/config['step9_suite_sha256']/'report.json').relative_to(ROOT)))
    baseline['files_sha256'].update({name:file_sha(ROOT/name) for name in names})
    return baseline


def prepare():
    config=json.loads(CONFIG.read_bytes())
    require(config['version']=='step10-bounded-monitor-v1' and config['concurrency']==1,'Unsupported monitoring protocol.')
    prior,promotion_plan=step9_proofs.review(config['step9_suite_sha256'])
    require(prior['plan_sha256']==config['step9_plan_sha256'],'Accepted promotion plan differs.')
    snapshot=state_snapshot()
    require(set(snapshot['services'])==set(config['roles']),'Expected both active services.')
    inventory={}
    for role in config['roles']:
        state=snapshot['services'][role]
        require(state['active']['candidate']==promotion_plan['candidates'][role],'Active release differs from accepted candidate.')
        info=owned_info(state)
        inventory[role]={'container_id':info['Id'],'image_id':info['Image'],'running':info['State']['Running'],
                         'port':state['active']['intent']['port'],'port_open':port_open(state['active']['intent']['port'])}
    suite,stage=release.staging.review(promotion_plan['config']['step8_suite_sha256'])
    historical={'source':'Accepted Step 8 HTTP quality replay and fixed-input two-client staging load',
                'suite_sha256':promotion_plan['config']['step8_suite_sha256'],'measurement_sha256':suite['measurement_sha256'],
                'started_at_utc':stage['started_at_utc'],'completed_at_utc':stage['completed_at_utc'],
                'metrics':release.staging.compact_metrics(stage['metrics']),'gate':stage['gate']}
    baseline=preserve()
    plan={'version':config['version'],'prepared_at_utc':now(),'config_sha256':file_sha(CONFIG),'config':config,
          'source_sha256':{name:file_sha(ROOT/name) for name in SOURCES},'desired_snapshot':snapshot,
          'release_database_sha256':file_sha(release.DB),'initial_inventory':inventory,
          'fixtures':promotion_plan['fixtures'],'historical':historical,'preservation':baseline}
    key=store('plans',plan)
    for name in SOURCES:
        release.staging.write_once(STORE/'plans'/key/'source'/name,(ROOT/name).read_bytes())
    print(json.dumps({'plan_sha256':key,'initial_inventory':inventory}),flush=True)
    return key


def load_plan(key):
    plan=read('plans',key)
    require(plan['config_sha256']==file_sha(CONFIG)
            and plan['source_sha256']=={name:file_sha(ROOT/name) for name in SOURCES},'Monitor source/config changed after freeze.')
    for name,digest in plan['source_sha256'].items():
        require(file_sha(STORE/'plans'/key/'source'/name)==digest,'Frozen monitor source differs.')
    release.staging.check_preservation(plan['preservation'])
    return plan


def unique_object(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError('Duplicate response key.')
        result[key]=value
    return result


def request(port,path,config,payload=None,method='POST'):
    started=now();timer=perf_counter_ns()
    connection=HTTPConnection('127.0.0.1',port,timeout=config['timeout_seconds'])
    status=0;raw=b'';data=None;error=None;detail=None;headers={}
    try:
        encoded=None if payload is None else json.dumps(payload,allow_nan=False,separators=(',',':')).encode()
        connection.request(method,path,body=encoded,headers={'Content-Type':'application/json','Connection':'close'})
        response=connection.getresponse();status=response.status
        headers={'content_type':response.getheader('Content-Type'),'content_length':response.getheader('Content-Length')}
        raw=response.read(config['max_response_bytes']+1)
        declared=int(headers['content_length']) if headers['content_length'] is not None else None
        if len(raw)>config['max_response_bytes']:
            error='RESPONSE_TOO_LARGE'
        elif declared is not None and declared!=len(raw):
            error='RESPONSE_INCOMPLETE'
        elif not (headers['content_type'] or '').lower().startswith('application/json'):
            error='RESPONSE_CONTENT_TYPE_INVALID'
        else:
            try:
                data=json.loads(raw,object_pairs_hook=unique_object,
                                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            except (ValueError,UnicodeError) as exc:
                error='RESPONSE_JSON_INVALID';detail=type(exc).__name__
    except Exception as exc:
        error='TRANSPORT_ERROR' if status==0 else 'RESPONSE_READ_FAILED'
        detail=type(exc).__name__+': '+str(exc)
    finally:
        connection.close()
    elapsed=(perf_counter_ns()-timer)/1e6
    return {'started_at_utc':started,'completed_at_utc':now(),'elapsed_ms':elapsed,'status':status,
            'json':data,'raw_body':raw.decode('utf-8',errors='replace'),'headers':headers,'error_kind':error,'error_detail':detail}


def classify(response,fixture,identity_ok=True):
    if not identity_ok:
        return 'IDENTITY_UNVERIFIED'
    if response['status']==0:
        return 'TRANSPORT_ERROR'
    if not 200<=response['status']<300:
        return 'HTTP_SERVER_ERROR' if response['status']>=500 else 'HTTP_STATUS_ERROR'
    if response['error_kind']:
        return response['error_kind']
    data=response['json']
    if not release.staging.workloads.valid_scores(data,len(fixture['step4_cpu_scores'])):
        return 'RESPONSE_CONTRACT_INVALID'
    cpu=max(abs(a-b) for a,b in zip(data['scores'],fixture['step4_cpu_scores']))
    training=max(abs(a-b) for a,b in zip(data['scores'],fixture['training_reference_scores']))
    if cpu>fixture['cpu_atol'] or training>fixture['source_atol']:
        return 'REFERENCE_PARITY_FAILED'
    return None


def summarize(probes):
    successful=[r['response']['elapsed_ms'] for r in probes if r['failure'] is None]
    require(all(math.isfinite(v) and v>0 for v in successful),'Invalid successful client duration.')
    failures={}
    for probe in probes:
        if probe['failure'] is not None:
            failures[probe['failure']]=failures.get(probe['failure'],0)+1
    count=len(probes);failed=sum(failures.values())
    return {'attempted':count,'successful':len(successful),'failed':failed,'error_rate':failed/count if count else None,
            'success_only_p95_ms':sorted(successful)[math.ceil(.95*len(successful))-1] if successful else None,
            'failure_counts':failures}


def health(port,config):
    return request(port,'/health',config,method='GET')


def probe(port,fixture,expected,config,index):
    observed=health(port,config)
    identity_ok=observed['status']==200 and observed['error_kind'] is None and observed['json']==expected
    response=request(port,'/predict',config,payload=fixture['input'])
    return {'index':index,'identity':observed,'response':response,'failure':classify(response,fixture,identity_ok)}


def collect(plan_key):
    plan=load_plan(plan_key);config=plan['config'];observations={};lifecycle={};started=[];fatal=None
    window_start=now()
    with ExitStack() as locks:
        for role in sorted(config['roles']):
            locks.enter_context(release.service_lock('release',role))
        initial=state_snapshot()
        require(initial['database_logical_sha256']==plan['desired_snapshot']['database_logical_sha256'],'Release directory changed after monitor freeze.')
        require(file_sha(release.DB)==plan['release_database_sha256'],'Release database bytes changed after freeze.')
        try:
            for role in config['roles']:
                state=initial['services'][role];info=owned_info(state);port=state['active']['intent']['port']
                lifecycle[role]={'before':{'observed_at_utc':now(),'running':info['State']['Running'],'container_id':info['Id'],
                                           'port_open':port_open(port)},'started_by_collector':False}
                if not info['State']['Running']:
                    require(not port_open(port),'Declared release port is occupied while its owned container is stopped.')
                    result=release.staging.parent.command(['start',info['Id']])
                    require(result.returncode==0,'Owned service start failed.')
                    started.append((role,info['Id'],port))
                    lifecycle[role]['started_by_collector']=True
                expected=state['active']['candidate']['health_identity'];ready=None
                for _ in range(80):
                    ready=health(port,config)
                    if ready['status']==200 and ready['error_kind'] is None and ready['json']==expected:
                        break
                    sleep(.25)
                require(ready['status']==200 and ready['json']==expected,'Endpoint did not become ready with the exact active identity.')
                live=owned_info(state)
                require(live['NetworkSettings']['Ports']['8080/tcp']==[{'HostIp':'127.0.0.1','HostPort':str(port)}],
                        'Live endpoint port binding differs.')
                lifecycle[role]['ready']=ready
            for role in config['roles']:
                state=initial['services'][role];port=state['active']['intent']['port']
                expected=state['active']['candidate']['health_identity'];fixture=plan['fixtures'][role]
                warmup=[probe(port,fixture,expected,config,i) for i in range(config['warmup_requests'])]
                began=now();measured=[]
                for i in range(config['measured_requests']):
                    measured.append(probe(port,fixture,expected,config,i))
                    if i+1<config['measured_requests']:
                        sleep(config['inter_probe_seconds'])
                ended=now();post=health(port,config)
                invalid=request(port,'/predict',config,payload={'__invalid':True})
                require(invalid['status']==422 and invalid['json']=={'code':'INPUT_CONTRACT_INVALID'},'Invalid-schema monitor control differs.')
                observations[role]={'window_started_at_utc':began,'window_completed_at_utc':ended,'warmup':warmup,'measured':measured,
                                    'post_window_health':post,'invalid_input_control':invalid,'metrics':summarize(measured)}
                print(role,'probes:',observations[role]['metrics'],flush=True)
        except Exception as exc:
            fatal=type(exc).__name__+': '+str(exc)
        finally:
            for role,container,port in reversed(started):
                try:
                    info=owned_info(initial['services'][role]);require(info['Id']==container,'Owned cleanup container changed.')
                    result=release.staging.parent.command(['stop',container])
                    require(result.returncode==0,'Owned service stop failed.')
                    for _ in range(40):
                        if not port_open(port):
                            break
                        sleep(.1)
                    after=owned_info(initial['services'][role])
                    require(not after['State']['Running'] and not port_open(port),'Owned service did not stop or its port remains open.')
                    lifecycle[role]['after']={'observed_at_utc':now(),'running':False,'port_open':False,'container_id':container}
                except Exception as exc:
                    fatal=(fatal+'; ' if fatal else '')+'Cleanup: '+str(exc)
            for role in lifecycle:
                if not lifecycle[role]['started_by_collector']:
                    state=initial['services'][role];info=owned_info(state)
                    lifecycle[role]['after']={'observed_at_utc':now(),'running':info['State']['Running'],
                                              'port_open':port_open(state['active']['intent']['port']),'container_id':info['Id']}
        final=state_snapshot()
        require(initial['database_logical_sha256']==final['database_logical_sha256'],'Read-only monitor changed release state.')
    from step10_monitor_checks import run_controls
    controls=run_controls(plan)
    release.staging.check_preservation(plan['preservation'],live=True)
    database_after=file_sha(release.DB)
    require(database_after==plan['release_database_sha256'],'Monitor changed release database bytes.')
    report={'version':config['version'],'plan_sha256':plan_key,'collection_started_at_utc':window_start,'collection_completed_at_utc':now(),
            'desired_before':initial,'desired_after':final,'observations':observations,'lifecycle':lifecycle,'controls':controls,
            'release_database_sha256_after':database_after,
            'execution_error':fatal,'historical':plan['historical'],'preservation':'Earlier sources/evidence, release SQLite bytes, MLflow records and pre-existing container state verified unchanged.'}
    key=store('reports',report)
    review(key)
    print(json.dumps({'report_sha256':key,'execution_error':fatal,'metrics':{role:o['metrics'] for role,o in observations.items()}}),flush=True)
    return key,report


def review(key):
    report=read('reports',key);plan=load_plan(report['plan_sha256']);config=plan['config']
    require(report['execution_error'] is None,'Collector execution or cleanup failed: '+str(report['execution_error']))
    require(report['desired_before']['database_logical_sha256']==report['desired_after']['database_logical_sha256']
            ==plan['desired_snapshot']['database_logical_sha256'],'Release state snapshot differs.')
    require(report['release_database_sha256_after']==plan['release_database_sha256'],'Recorded release database byte guard differs.')
    require(report['historical']==plan['historical'],'Historical gates were changed or pooled.')
    require(set(report['observations'])==set(config['roles']),'Missing service observations.')
    for role,o in report['observations'].items():
        require(len(o['warmup'])==config['warmup_requests'] and len(o['measured'])==config['measured_requests'],'Probe denominator differs.')
        state=report['desired_before']['services'][role];expected=state['active']['candidate']['health_identity']
        fixture=plan['fixtures'][role]
        for group in ('warmup','measured'):
            for index,row in enumerate(o[group]):
                identity=row['identity'];valid=identity['status']==200 and identity['error_kind'] is None and identity['json']==expected
                require(row['index']==index and row['failure']==classify(row['response'],fixture,valid),'Saved response classification differs.')
        require(o['metrics']==summarize(o['measured']),'Successful-only p95 or error denominator differs.')
        require(o['post_window_health']['status']==200 and o['post_window_health']['json']==expected,'Post-window identity differs.')
        require(o['invalid_input_control']['status']==422,'Invalid request control was not rejected.')
        life=report['lifecycle'][role]
        require(life['after']['running']==life['before']['running'],'Collector did not restore initial service state.')
        if life['started_by_collector']:
            require(not life['after']['running'] and not life['after']['port_open'],'An unused collector-started endpoint remains open.')
    controls=report['controls']
    for row in controls['probes']:
        require(row['failure']==classify(row['response'],plan['fixtures']['fraud'])==row['expected_failure'],'Control classification differs.')
    require(controls['metrics']==summarize(controls['probes']) and controls['metrics']['attempted']==7
            and controls['metrics']['successful']==1 and controls['metrics']['failed']==6,'Control denominators differ.')
    require(controls['all_failure_metrics']==summarize(controls['probes'][1:])
            and controls['all_failure_metrics']['success_only_p95_ms'] is None,'All-failure control should have null successful p95.')
    return report,plan


def main():
    logging.disable(logging.INFO)
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('prepare');sub.add_parser('state')
    collector=sub.add_parser('collect');collector.add_argument('--plan',required=True)
    saved=sub.add_parser('review');saved.add_argument('--report',required=True)
    args=parser.parse_args()
    if args.mode=='prepare':
        prepare()
    elif args.mode=='state':
        state=state_snapshot()
        print(json.dumps({'observed_at_utc':state['observed_at_utc'],'services':{r:{'generation':s['generation'],'previous':s['previous'],
                  'image_id':s['active']['candidate']['image_id'],'url':s['active']['verification']['url'],'readiness':'NOT_OBSERVED'} for r,s in state['services'].items()}}))
    elif args.mode=='collect':
        _,report=collect(args.plan)
        failed=report['execution_error'] is not None or any(o['metrics']['failed'] for o in report['observations'].values())
        raise SystemExit(3 if failed else 0)
    else:
        report,_=review(args.report)
        print(json.dumps({'report_sha256':args.report,'metrics':{r:o['metrics'] for r,o in report['observations'].items()},
                          'code':'VERIFIED','post_collection':{r:o['after'] for r,o in report['lifecycle'].items()}}))


if __name__=='__main__':
    main()
