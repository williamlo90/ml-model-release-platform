"""Versioned local HTTP staging for the two accepted Step 7 CPU candidates."""

import sys
sys.dont_write_bytecode=True

import argparse
import copy
from http.client import HTTPConnection
import json
import logging
import math
from pathlib import Path
import platform
import sqlite3
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Barrier
from time import perf_counter_ns, sleep
from uuid import uuid4

import step7_pipeline as parent
import step7_evidence
import step8_workloads as workloads
from step4_preflight import ROOT, canonical, file_sha, require, sha

STORE=ROOT/'data-local/step-8'
CONFIG=ROOT/'staging/config.json'
SOURCES=('step8_staging.py','step8_workloads.py','staging/config.json','staging/server.py','staging/Dockerfile')
TABLES=('runs','model_versions','model_version_tags','registered_model_aliases')


def write_once(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        require(path.read_bytes()==raw,f'Existing artifact changed: {path.name}.')
    else:
        path.write_bytes(raw)


def store_record(kind,record):
    raw=canonical(record)
    key=sha(raw)
    write_once(STORE/kind/key/'report.json',raw)
    return key


def read_record(kind,key):
    require(len(key)==64 and all(c in '0123456789abcdef' for c in key),'Expected a SHA-256.')
    raw=(STORE/kind/key/'report.json').read_bytes()
    require(sha(raw)==key,'Saved record hash differs.')
    return json.loads(raw)


def docker_json(args):
    result=parent.command(args)
    require(result.returncode==0,result.stderr.strip() or 'Docker command failed.')
    return json.loads(result.stdout)


def container_inventory():
    result=parent.command(['ps','-aq'])
    require(result.returncode==0,'Docker Linux engine is unavailable.')
    ids=result.stdout.split()
    info=docker_json(['inspect',*ids]) if ids else []
    return {r['Id']:{'name':r['Name'],'image':r['Image'],'running':r['State']['Running'],
                     'volumes':sorted(m['Name'] for m in r['Mounts'] if m['Type']=='volume')} for r in info}


def table_snapshot():
    with sqlite3.connect(f'file:{parent.registry.DB.as_posix()}?mode=ro',uri=True) as connection:
        return {name:[list(r) for r in connection.execute('SELECT * FROM '+name+' ORDER BY 1,2').fetchall()] for name in TABLES}


def preserve_before():
    old=json.loads((parent.STORE/'preservation-before.json').read_bytes())
    files={name:file_sha(ROOT/name) for name in old['files']}
    files.update({p.relative_to(ROOT).as_posix():file_sha(p) for p in ROOT.glob('0[1-7]-*.ipynb')})
    names=('step4_preflight.py','step4_cpu.py','step5_registry.py','step6_fraud.py','registry_adapter.py',
           'step7_pipeline.py','step7_evidence.py','pipeline/config.json','pipeline/container_check.py',
           'pipeline/requirements.lock','pipeline/dependencies.json','pipeline/Dockerfile','.github/workflows/candidate.yml')
    files.update({name:file_sha(ROOT/name) for name in names})
    config=json.loads(CONFIG.read_bytes())
    suite_path=parent.STORE/'suites'/config['step7_suite_sha256']/'report.json'
    files[suite_path.relative_to(ROOT).as_posix()]=file_sha(suite_path)
    for case in json.loads(suite_path.read_bytes())['cases']:
        for path in (parent.STORE/'runs'/case['report_sha256']).iterdir():
            if path.is_file():
                files[path.relative_to(ROOT).as_posix()]=file_sha(path)
    return {'files_sha256':files,'registry':table_snapshot(),'containers':container_inventory()}


def check_preservation(baseline,live=False):
    for name,expected in baseline['files_sha256'].items():
        require(file_sha(ROOT/name)==expected,f'An earlier artifact changed: {name}.')
    require(table_snapshot()==baseline['registry'],'MLflow runs, versions, tags or aliases changed.')
    if live:
        current=container_inventory()
        require(all(current.get(key)==value for key,value in baseline['containers'].items()),
                'A pre-existing container changed during staging; inspect the inventory.')


def prepare():
    config=json.loads(CONFIG.read_bytes())
    require(config['version']=='step8-http-staging-v1' and config['server']['workers']==1,'Unknown staging protocol.')
    baseline=preserve_before()
    _,accepted=step7_evidence.review(config['step7_suite_sha256'])
    by_role={r['role']:r for r in accepted[:2]}
    parents={}
    for role,record in by_role.items():
        inspected=docker_json(['image','inspect',record['image_id']])[0]
        require(inspected['Id']==record['image_id'],'Accepted parent image differs.')
        parents[role]={'image_id':record['image_id'],'step7_report_sha256':config_case(config,role),
                       'identity':record['identity'],'rootfs_layers':inspected['RootFS']['Layers']}
    feature_raw=(ROOT/'data-local/step-6'/config['step6_report_sha256']/'report.json').read_bytes()
    require(sha(feature_raw)==config['step6_report_sha256'],'Step 6 evidence hash differs.')
    require(json.loads(feature_raw)['registry']['package_sha256']==by_role['fraud']['identity']['package_sha256'],
            'Feature evidence model differs.')
    inputs=workloads.prepare_inputs(config)
    inputs['preservation.json']=baseline
    inputs['config.json']=config
    raw_files={name:canonical(value) for name,value in inputs.items()}
    raw_files.update({'source/'+name:(ROOT/name).read_bytes() for name in SOURCES})
    plan={'version':config['version'],'prepared_at_utc':datetime.now(timezone.utc).isoformat(),
          'config_sha256':file_sha(CONFIG),'source_sha256':{name:file_sha(ROOT/name) for name in SOURCES},
          'files_sha256':{name:sha(raw) for name,raw in raw_files.items()},'parents':parents,
          'frozen_step4_report_sha256':parent.registry.BENCHMARK,
          'client_runtime':{'os':platform.system(),'python':platform.python_version(),'cpu':__import__('step4_cpu').cpu_name()},
          'scope':'Local staging only; cached native CPU HTTP inference; no promotion or aliases.'}
    key=sha(canonical(plan))
    folder=STORE/'plans'/key
    for name,raw in raw_files.items():
        write_once(folder/name,raw)
    write_once(folder/'report.json',canonical(plan))
    check_preservation(baseline,live=True)
    print('Prepared plan:',key,flush=True)
    return key


def config_case(config,role):
    raw=(parent.STORE/'suites'/config['step7_suite_sha256']/'report.json').read_bytes()
    require(sha(raw)==config['step7_suite_sha256'],'Step 7 suite differs.')
    return next(r['report_sha256'] for r in json.loads(raw)['cases'] if r['role']==role and r['control']=='none')


def load_plan(key):
    plan=read_record('plans',key)
    require(plan['config_sha256']==file_sha(CONFIG),'Staging config changed after plan freeze.')
    require(plan['source_sha256']=={name:file_sha(ROOT/name) for name in SOURCES},'Staging code changed after plan freeze.')
    folder=STORE/'plans'/key
    for name,expected in plan['files_sha256'].items():
        require(file_sha(folder/name)==expected,f'Prepared input changed: {name}.')
    config=json.loads((folder/'config.json').read_bytes())
    check_preservation(json.loads((folder/'preservation.json').read_bytes()))
    return plan,config,folder


def build(role,plan_key,plan,config,attempt):
    record=plan['parents'][role]
    identity=record['identity']
    manifest={'version':config['version'],'plan_sha256':plan_key,
              'parent_identity':{key:identity[key] for key in ('role','candidate_sha256','package_sha256','model_name','model_version','run_id') if key in identity},
              'limits':config['server'],'files_sha256':{'server.py':file_sha(ROOT/'staging/server.py')}}
    # Candidate digest is the content hash of the Step 7 identity, not a registry version.
    manifest['parent_identity']['candidate_sha256']=sha(canonical(identity))
    manifest['parent_identity']['parent_image_id']=record['image_id']
    manifest['parent_identity']['step7_report_sha256']=record['step7_report_sha256']
    raw=canonical(manifest)
    key=sha(raw)
    context=STORE/'contexts'/key
    for name,payload in {'server.py':(ROOT/'staging/server.py').read_bytes(),
                         'Dockerfile':(ROOT/'staging/Dockerfile').read_bytes(),'manifest.json':raw}.items():
        write_once(context/name,payload)
    reference=f'p6-step8-parent-{role}:'+record['image_id'].split(':')[1]
    tagged=parent.command(['image','inspect',reference])
    if tagged.returncode==0:
        require(json.loads(tagged.stdout)[0]['Id']==record['image_id'],'Parent reference points at a different image.')
    else:
        result=parent.command(['image','tag',record['image_id'],reference])
        require(result.returncode==0,'Cannot create the local immutable-parent reference.')
    iid=attempt/(role+'-image-id.txt')
    result=parent.command(['build','--platform','linux/amd64','--network','none','--pull=false','--provenance=false',
                           '--build-arg','PARENT_IMAGE='+reference,'--build-arg','PARENT_IMAGE_ID='+record['image_id'],
                           '--build-arg','STAGING_SHA256='+key,'--iidfile',str(iid),'-t',f'p6-step8-{role}:{key}',str(context)])
    write_once(attempt/(role+'-build.log'),(result.stdout+result.stderr).encode('utf-8'))
    require(result.returncode==0,f'{role} derived image build failed; see the attempt build log.')
    image_id=iid.read_text().strip()
    image=docker_json(['image','inspect',image_id])[0]
    layers=image['RootFS']['Layers']
    require(layers[:len(record['rootfs_layers'])]==record['rootfs_layers']
            and len(layers)>len(record['rootfs_layers']),'Derived image lacks the exact accepted parent layers.')
    labels=image['Config']['Labels']
    require(labels['p6.step8.staging_sha256']==key and labels['p6.step8.parent_image_id']==record['image_id']
            and labels['p6.package_sha256']==identity['package_sha256'],'Derived image identity differs.')
    return {'staging_sha256':key,'image_id':image_id,'parent_image_id':record['image_id'],
            'parent_layers_verified':True,'rootfs_layers':layers,'labels':labels,
            'context_files_sha256':{p.name:file_sha(p) for p in context.iterdir() if p.is_file()}}


def network(config):
    result=parent.command(['network','inspect',config['network']])
    if result.returncode:
        args=['network','create','--label','p6.step8=staging']
        if config['network_internal']:
            args.append('--internal')
        created=parent.command([*args,config['network']])
        require(created.returncode==0,'Cannot create the isolated staging network.')
    info=docker_json(['network','inspect',config['network']])[0]
    require(info['Internal']==config['network_internal'] and info['Labels'].get('p6.step8')=='staging',
            'Staging network ownership or configuration differs.')
    return {'id':info['Id'],'name':info['Name'],'internal':info['Internal']}


def http(port,path='/predict',request=None,method='POST',raw=None,timeout=30):
    start=perf_counter_ns()
    connection=HTTPConnection('127.0.0.1',port,timeout=timeout)
    try:
        payload=raw if raw is not None else (None if request is None else json.dumps(request,allow_nan=False,separators=(',',':')).encode())
        connection.request(method,path,body=payload,headers={'Content-Type':'application/json','Connection':'close'})
        response=connection.getresponse()
        data=json.loads(response.read())
        status=response.status
    except Exception as error:
        status,data=0,{'error':type(error).__name__,'detail':str(error)}
    finally:
        connection.close()
    return {'status':status,'data':data,'elapsed_ms':(perf_counter_ns()-start)/1e6}


def deploy(role,built,config,plan):
    name=f'p6-step8-{role}-'+built['staging_sha256'][:12]
    port=config['workloads'][role]['host_port']
    inspected=parent.command(['container','inspect',name])
    if inspected.returncode:
        resource=config['resources']
        args=['run','-d','--name',name,'--label','p6.step8.staging_sha256='+built['staging_sha256'],
              '--network',config['network'],'--publish',f'127.0.0.1:{port}:8080','--read-only',
              '--cpus',str(resource['cpus']),'--memory',resource['memory'],'--pids-limit',str(resource['pids']),
              '--tmpfs',f"/tmp:rw,nosuid,noexec,size={resource['tmpfs_mb']}m",'--cap-drop','ALL',
              '--security-opt','no-new-privileges',built['image_id']]
        result=parent.command(args)
        require(result.returncode==0,'Staging container launch failed: '+result.stderr)
    else:
        previous=json.loads(inspected.stdout)[0]
        require(previous['Image']==built['image_id'] and previous['Config']['Labels'].get('p6.step8.staging_sha256')==built['staging_sha256'],
                'Existing staging name has a different owner or image.')
        if not previous['State']['Running']:
            result=parent.command(['start',name])
            require(result.returncode==0,'Could not start the owned staging container.')
    info=docker_json(['container','inspect',name])[0]
    require(info['Config']['User']=='65532:65532' and info['HostConfig']['ReadonlyRootfs']
            and info['HostConfig']['NanoCpus']==2_000_000_000 and info['HostConfig']['Memory']==2*1024**3,
            'Container resource or user limits differ.')
    require(info['NetworkSettings']['Ports']['8080/tcp']==[{'HostIp':'127.0.0.1','HostPort':str(port)}],
            'Container is not bound to the declared loopback port.')
    health=None
    for _ in range(120):
        health=http(port,'/health',method='GET',timeout=2)
        if health['status']==200:
            break
        sleep(.5)
    require(health['status']==200,f'{role} did not become ready; inspect its container logs.')
    observed=health['data']
    identity=plan['parents'][role]['identity']
    for key in ('role','model_name','model_version','run_id','package_sha256'):
        require(observed[key]==identity[key],f'HTTP health {key} differs.')
    require(observed['staging_sha256']==built['staging_sha256'] and observed['parent_image_id']==built['parent_image_id']
            and observed['candidate_sha256']==sha(canonical(identity)),'HTTP provenance differs.')
    versions=json.loads((ROOT/'pipeline/dependencies.json').read_bytes())['versions']
    require(observed['runtime_packages']==versions and observed['workers']==1 and observed['threads']==2,'Serving runtime differs.')
    require(role!='reranker' or observed['bert_mkldnn_enabled'] is False,'BERT CPU backend differs.')
    return {**built,'container_id':info['Id'],'container_name':name,'url':f'http://127.0.0.1:{port}',
            'health':health,'resources':{'cpus':2,'memory_bytes':2*1024**3,'read_only':True,'user':info['Config']['User']}}


def framing_control(port,payload,truncate):
    """Exercise real socket framing: premature EOF or a stalled incomplete body."""
    start=perf_counter_ns()
    connection=HTTPConnection('127.0.0.1',port,timeout=6)
    try:
        connection.putrequest('POST','/predict')
        connection.putheader('Content-Type','application/json')
        connection.putheader('Content-Length',str(len(payload)+1))
        connection.putheader('Connection','close')
        connection.endheaders()
        connection.send(payload)
        if truncate:
            connection.sock.shutdown(socket.SHUT_WR)
        response=connection.getresponse()
        result={'status':response.status,'data':json.loads(response.read())}
    finally:
        connection.close()
    return {**result,'elapsed_ms':(perf_counter_ns()-start)/1e6,
            'declared_bytes':len(payload)+1,'sent_bytes':len(payload),'write_half_closed':truncate}


def contracts(role,port,plan,config):
    identity=plan['parents'][role]['identity']
    candidate=sha(canonical(identity))
    fixture=json.loads((parent.STORE/'contexts'/candidate/'model/smoke.json').read_bytes())
    request=fixture['input']
    smoke=http(port,request=request)
    require(smoke['status']==200 and workloads.valid_scores(smoke['data'],2),'HTTP smoke contract failed.')
    scores=smoke['data']['scores']
    cpu=max(abs(a-b) for a,b in zip(scores,fixture['step4_cpu_scores']))
    training=max(abs(a-b) for a,b in zip(scores,fixture['training_reference_scores']))
    require(cpu<=fixture['cpu_atol'] and training<=fixture['source_atol'],'HTTP smoke reference parity failed.')
    if role=='reranker':
        invalid=[{'query':request['query'],'titles':[]},{'query':request['query'],'titles':[' ']},
                 {**request,'unexpected':True},{'query':'x','titles':['x']*(config['server']['max_titles']+1)}]
        reorder=None
    else:
        first=request['features'][0]
        key=next(iter(first))
        invalid=[{'features':[{k:v for k,v in first.items() if k!=key}]},{'features':[{**first,key:-1}]},
                 {'features':[{**first,key:True}]},{'features':[first]*(config['server']['max_feature_rows']+1)}]
        reorder=http(port,request={'features':[dict(reversed(list(r.items()))) for r in request['features']]})
        require(reorder['status']==200 and reorder['data']==smoke['data'],'Named feature key reordering changed predictions.')
    bad=[{'request':r,**http(port,request=r)} for r in invalid]
    require(all(r['status']==422 and r['data']=={'code':'INPUT_CONTRACT_INVALID'} for r in bad),'Invalid HTTP input was accepted.')
    malformed=http(port,raw=b'{"invalid":')
    duplicate=http(port,raw=b'{"duplicate":1,"duplicate":2}')
    require(all(r['status']==400 and r['data']=={'code':'INVALID_JSON'} for r in (malformed,duplicate)),
            'Malformed or duplicate-key JSON was accepted.')
    encoded=json.dumps(request,separators=(',',':')).encode()
    truncated=framing_control(port,encoded,truncate=True)
    stalled=framing_control(port,encoded,truncate=False)
    require(truncated['status']==400 and truncated['data']=={'code':'INVALID_JSON'},'Truncated valid JSON was accepted.')
    require(stalled['status']==408 and stalled['data']=={'code':'REQUEST_TIMEOUT'},'An incomplete body did not time out.')
    after=http(port,request=request)
    require(after['status']==200 and after['data']==smoke['data'],'Invalid requests changed subsequent inference.')
    return {'smoke':smoke,'cpu_max_abs':cpu,'training_max_abs':training,'cpu_atol':fixture['cpu_atol'],
            'source_atol':fixture['source_atol'],'invalid_inputs':bad,'malformed_json':malformed,
            'duplicate_keys':duplicate,'truncated_body':truncated,'stalled_body':stalled,
            'named_key_reorder':reorder,'after_invalid':after}


def replay(role,port,inputs,config):
    results=[]
    if role=='reranker':
        for i,row in enumerate(inputs):
            results.append({'query_id':row['query_id'],**http(port,request=row['request'])})
            if (i+1)%32==0:
                print(f'Ranking HTTP replay: {i+1}/{len(inputs)} queries',flush=True)
    else:
        batch=config['workloads']['fraud']['quality_batch_size']
        for offset in range(0,len(inputs),batch):
            results.append({'offset':offset,**http(port,request={'features':[r['features'] for r in inputs[offset:offset+batch]]})})
        print(f'Fraud HTTP replay: {len(inputs)} rows in {len(results)} requests',flush=True)
    return results


def load(role,port,request,config):
    cfg=config['workloads'][role]
    warmup=[http(port,request=request) for _ in range(cfg['warmup_requests'])]
    concurrency=config['measurement']['concurrency']
    barrier=Barrier(concurrency)
    start=perf_counter_ns()
    def client(client_id):
        barrier.wait(timeout=30)
        rows=[]
        for index in range(client_id,cfg['measured_requests'],concurrency):
            began=(perf_counter_ns()-start)/1e6
            rows.append({'index':index,'client':client_id,'start_offset_ms':began,**http(port,request=request)})
        return rows
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        batches=list(pool.map(client,range(concurrency)))
    elapsed=(perf_counter_ns()-start)/1e9
    rows=sorted([r for batch in batches for r in batch],key=lambda r:r['index'])
    return {'warmup':warmup,'measured':rows,'elapsed_seconds':elapsed,'concurrency':concurrency}


def calculate(plan_key,observations):
    plan,config,folder=load_plan(plan_key)
    result={}
    for role in ('reranker','fraud'):
        inputs=json.loads((folder/(role+'.json')).read_bytes())
        cfg=config['workloads'][role]
        measured=observations[role]['load']
        require(measured['concurrency']==config['measurement']['concurrency']
                and [r['index'] for r in measured['measured']]==list(range(cfg['measured_requests']))
                and all(r['client']==r['index']%measured['concurrency'] for r in measured['measured']),
                'Recorded load schedule differs from the frozen plan.')
        result[role]={'quality':workloads.quality(role,inputs,observations[role]['replay'],cfg),
                      'load':workloads.load_summary(observations[role]['load'],cfg['batch_size'],cfg)}
    return result,workloads.gate(config,result)


def compact_metrics(metrics):
    return {role:{'quality':{k:v for k,v in values['quality'].items() if k!='per_query'},'load':values['load']}
            for role,values in metrics.items()}


def run(plan_key):
    started=datetime.now(timezone.utc).isoformat()
    plan,config,folder=load_plan(plan_key)
    check_preservation(json.loads((folder/'preservation.json').read_bytes()),live=True)
    attempt=STORE/'attempts'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid4().hex[:8])
    attempt.mkdir(parents=True,exist_ok=False)
    net=network(config)
    deployed={}
    for role in ('reranker','fraud'):
        built=build(role,plan_key,plan,config,attempt)
        deployed[role]=deploy(role,built,config,plan)
        print(role,'ready:',deployed[role]['url'],'image',built['image_id'],flush=True)
    observations={}
    fixed=json.loads((folder/'load.json').read_bytes())
    for role in ('reranker','fraud'):
        port=config['workloads'][role]['host_port']
        inputs=json.loads((folder/(role+'.json')).read_bytes())
        contract=contracts(role,port,plan,config)
        quality=replay(role,port,inputs,config)
        measured=load(role,port,fixed[role]['request'],config)
        observations[role]={'contracts':contract,'replay':quality,'load':measured}
        write_once(attempt/(role+'-observations.json'),canonical(observations[role]))
        print(role,'measured HTTP requests:',len(measured['measured']),flush=True)
    metrics,decision=calculate(plan_key,observations)
    for role,service in deployed.items():
        logs=parent.command(['logs',service['container_id']])
        write_once(attempt/(role+'-server.log'),(logs.stdout+logs.stderr).encode('utf-8'))
    check_preservation(json.loads((folder/'preservation.json').read_bytes()),live=True)
    report={'version':config['version'],'plan_sha256':plan_key,'started_at_utc':started,
            'completed_at_utc':datetime.now(timezone.utc).isoformat(),'network':net,'services':deployed,
            'observations':observations,'metrics':metrics,'gate':decision,
            'attempt':attempt.relative_to(ROOT).as_posix(),
            'logs_sha256':{p.name:file_sha(p) for p in attempt.iterdir() if p.is_file()},
            'preservation':'Earlier files, MLflow records and pre-existing containers verified unchanged.'}
    key=store_record('measurements',report)
    control=subprocess.run([sys.executable,str(Path(__file__)),'gate','--report',key,'--strict-quality'],
                           cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
    require(control.returncode==3,'Strict quality policy did not produce a real nonzero CLI exit.')
    output=json.loads(control.stdout)
    require(output['gate']==workloads.gate(config,metrics,strict=True),'Strict quality outcome differs.')
    suite={'version':config['version'],'measurement_sha256':key,
           'strict_control':{'command':['python','step8_staging.py','gate','--report',key,'--strict-quality'],
                             'process_exit_code':control.returncode,'output':output},
           'decision':decision['decision']}
    suite_key=store_record('suites',suite)
    print(json.dumps({'suite_sha256':suite_key,'measurement_sha256':key,'gate':decision,'metrics':compact_metrics(metrics)},indent=2),flush=True)
    return suite_key,suite


def review_measurement(key):
    report=read_record('measurements',key)
    plan,config,folder=load_plan(report['plan_sha256'])
    metrics,decision=calculate(report['plan_sha256'],report['observations'])
    require(metrics==report['metrics'] and decision==report['gate'],'Recalculated fresh HTTP metrics or gate differ.')
    attempt=ROOT/report['attempt']
    for name,expected in report['logs_sha256'].items():
        require(file_sha(attempt/name)==expected,'Saved staging log changed.')
    for role,service in report['services'].items():
        context=STORE/'contexts'/service['staging_sha256']
        require({p.name:file_sha(p) for p in context.iterdir() if p.is_file()}==service['context_files_sha256'],
                'Derived image build context changed.')
        manifest=json.loads((context/'manifest.json').read_bytes())
        require(file_sha(context/'manifest.json')==service['staging_sha256'] and manifest['plan_sha256']==report['plan_sha256'],
                'Serving manifest differs.')
        require(service['parent_image_id']==plan['parents'][role]['image_id']
                and service['rootfs_layers'][:len(plan['parents'][role]['rootfs_layers'])]==plan['parents'][role]['rootfs_layers'],
                'Accepted parent lineage differs.')
        c=report['observations'][role]['contracts']
        require(c['smoke']['status']==200 and c['cpu_max_abs']<=c['cpu_atol'] and c['training_max_abs']<=c['source_atol'],
                'Saved smoke failed.')
        require(len(c['invalid_inputs'])==4 and all(r['status']==422 and r['data']['code']=='INPUT_CONTRACT_INVALID' for r in c['invalid_inputs']),
                'Saved schema controls differ.')
        require(c['after_invalid']['data']==c['smoke']['data'] and c['after_invalid']['status']==200,'Recovery after invalid input differs.')
        require(all(c[k]['status']==400 and c[k]['data']['code']=='INVALID_JSON' for k in ('malformed_json','duplicate_keys')),
                'Saved JSON controls differ.')
        require(c['truncated_body']['status']==400 and c['truncated_body']['data']['code']=='INVALID_JSON'
                and c['stalled_body']['status']==408 and c['stalled_body']['data']['code']=='REQUEST_TIMEOUT',
                'Saved request framing controls differ.')
        if role=='fraud':
            require(c['named_key_reorder']['status']==200 and c['named_key_reorder']['data']==c['smoke']['data'],
                    'Saved feature-name parity differs.')
    return report


def review(suite_key):
    suite=read_record('suites',suite_key)
    report=review_measurement(suite['measurement_sha256'])
    _,config,_=load_plan(report['plan_sha256'])
    control=suite['strict_control']
    require(control['process_exit_code']==3 and control['output']['measurement_sha256']==suite['measurement_sha256']
            and control['output']['gate']==workloads.gate(config,report['metrics'],strict=True),
            'Actual rejecting policy control differs.')
    require(suite['decision']==report['gate']['decision'],'Suite decision differs.')
    return suite,report


def main():
    logging.disable(logging.INFO)
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('prepare')
    runner=sub.add_parser('run');runner.add_argument('--plan',required=True)
    saved=sub.add_parser('review');saved.add_argument('--suite',required=True)
    gate=sub.add_parser('gate');gate.add_argument('--report',required=True);gate.add_argument('--strict-quality',action='store_true')
    args=parser.parse_args()
    if args.mode=='prepare':
        prepare()
    elif args.mode=='run':
        _,suite=run(args.plan)
        raise SystemExit(0 if suite['decision']=='PASS' else 3)
    elif args.mode=='review':
        suite,report=review(args.suite)
        print(json.dumps({'suite':args.suite,'decision':suite['decision'],'metrics':compact_metrics(report['metrics'])},indent=2))
    else:
        report=review_measurement(args.report)
        _,config,_=load_plan(report['plan_sha256'])
        decision=workloads.gate(config,report['metrics'],strict=args.strict_quality)
        print(json.dumps({'measurement_sha256':args.report,'gate':decision},indent=2))
        raise SystemExit(0 if decision['decision']=='PASS' else 3)


if __name__=='__main__':
    main()
