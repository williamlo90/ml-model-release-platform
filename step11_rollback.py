"""Isolated serving-release rollback with unchanged native model versions."""

import sys
sys.dont_write_bytecode=True

import argparse
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import sqlite3
from time import sleep
from uuid import uuid4

import step10_monitor as monitor
from step4_preflight import ROOT,canonical,file_sha,require,sha

STORE=ROOT/'data-local/step-11'
CONFIG=ROOT/'rollback/config.json'
SOURCES=('step11_rollback.py','step11_demo.py','rollback/config.json','rollback/proxy.py','rollback/Dockerfile')


class Blocked(ValueError):
    def __init__(self,code,detail,exit_code=6):
        super().__init__(detail);self.code,self.exit_code=code,exit_code


def now():
    return monitor.now()


def record(kind,value):
    raw=canonical(value);key=sha(raw)
    monitor.release.staging.write_once(STORE/kind/key/'report.json',raw)
    return key


def read(kind,key):
    require(len(key)==64 and all(c in '0123456789abcdef' for c in key),'Expected SHA-256.')
    raw=(STORE/kind/key/'report.json').read_bytes();require(sha(raw)==key,'Saved demo evidence changed.')
    return json.loads(raw)


def db_path(plan_key):
    require(len(plan_key)==64 and all(c in '0123456789abcdef' for c in plan_key),'Expected a plan hash.')
    return STORE/'state'/(plan_key+'.sqlite')


@contextmanager
def db(plan_key,readonly=False):
    path=db_path(plan_key)
    conn=sqlite3.connect(f'file:{path.as_posix()}?mode='+('ro' if readonly else 'rw'),uri=True,isolation_level=None,timeout=10)
    try:
        if readonly:
            conn.execute('PRAGMA query_only=ON')
        else:
            conn.execute('PRAGMA synchronous=FULL')
        yield conn
    finally:
        conn.close()


def initialize(plan_key):
    path=db_path(plan_key);path.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute('PRAGMA journal_mode=DELETE');conn.execute('PRAGMA synchronous=FULL')
        conn.executescript('''
        CREATE TABLE IF NOT EXISTS releases(role TEXT,kind TEXT,release_id TEXT,descriptor_json TEXT,
          eligible INTEGER NOT NULL DEFAULT 1,gate_json TEXT,quarantine_json TEXT,PRIMARY KEY(role,release_id),UNIQUE(role,kind));
        CREATE TABLE IF NOT EXISTS services(role TEXT PRIMARY KEY,generation INTEGER NOT NULL DEFAULT 0,
          active_id TEXT,previous_id TEXT,pending_json TEXT);
        CREATE TABLE IF NOT EXISTS history(role TEXT,generation INTEGER,action TEXT,from_id TEXT,to_id TEXT,
          at_utc TEXT,evidence_json TEXT,PRIMARY KEY(role,generation));
        CREATE TABLE IF NOT EXISTS faults(role TEXT PRIMARY KEY,at_utc TEXT,marker_json TEXT);
        ''')


@contextmanager
def lock(plan_key,role):
    path=STORE/'locks'/(plan_key+'-'+role+'.lock');path.parent.mkdir(parents=True,exist_ok=True)
    stream=path.open('a+b')
    try:
        if not path.stat().st_size:
            stream.write(b'0');stream.flush();os.fsync(stream.fileno())
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
    finally:
        stream.close()


def snapshot(plan_key,role):
    with db(plan_key,True) as conn:
        conn.execute('BEGIN')
        row=conn.execute('SELECT generation,active_id,previous_id,pending_json FROM services WHERE role=?',(role,)).fetchone() or (0,None,None,None)
        rows=conn.execute('SELECT kind,release_id,descriptor_json,eligible,gate_json,quarantine_json FROM releases WHERE role=? ORDER BY kind',(role,)).fetchall()
        history=conn.execute('SELECT generation,action,from_id,to_id,at_utc,evidence_json FROM history WHERE role=? ORDER BY generation',(role,)).fetchall()
        fault=conn.execute('SELECT at_utc,marker_json FROM faults WHERE role=?',(role,)).fetchone()
        conn.execute('COMMIT')
    catalog={r[0]:{'release_id':r[1],'descriptor':json.loads(r[2]),'eligible':bool(r[3]),
                   'gate':json.loads(r[4]) if r[4] else None,'quarantine':json.loads(r[5]) if r[5] else None} for r in rows}
    descriptors={r['release_id']:r['descriptor'] for r in catalog.values()}
    return {'role':role,'generation':row[0],'active':descriptors.get(row[1]),'previous':descriptors.get(row[2]),
            'pending':json.loads(row[3]) if row[3] else None,'catalog':catalog,
            'history':[dict(zip(('generation','action','from_id','to_id','at_utc','evidence'),[*h[:5],json.loads(h[5])])) for h in history],
            'fault':{'at_utc':fault[0],'marker':json.loads(fault[1])} if fault else None}


def prepare():
    config=json.loads(CONFIG.read_bytes());prior,prior_plan=monitor.step9_proofs.review(config['step9_suite_sha256'])
    require(prior['plan_sha256']==config['step9_plan_sha256'],'Step 9 provenance differs.')
    observed,monitor_plan=monitor.review(config['step10_report_sha256'])
    baseline=monitor.preserve()
    names=['10-release-monitoring.ipynb','step10_monitor.py','step10_monitor_checks.py','monitoring/config.json','monitoring/RUNBOOK.md',
           str(monitor.release.DB.relative_to(ROOT))]
    names.append(str((monitor.STORE/'reports'/config['step10_report_sha256']/'report.json').relative_to(ROOT)))
    names.extend(str(p.relative_to(ROOT)) for p in (monitor.STORE/'plans'/observed['plan_sha256']).rglob('*') if p.is_file())
    baseline['files_sha256'].update({name:file_sha(ROOT/name) for name in names})
    layers={}
    for role in config['roles']:
        require(prior_plan['candidates'][role]['image_id']==config['parents'][role],'Baseline image differs.')
        image=monitor.release.staging.docker_json(['image','inspect',config['parents'][role]])[0]
        layers[role]=image['RootFS']['Layers']
        for port in config['ports'][role].values():
            require(not monitor.port_open(port),'A proposed demo port is occupied.')
    namespace=uuid4().hex[:8]
    plan={'version':config['version'],'prepared_at_utc':now(),'namespace':namespace,'network':'p6-step11-'+namespace,
          'config':config,'config_sha256':file_sha(CONFIG),'source_sha256':{n:file_sha(ROOT/n) for n in SOURCES},
          'baseline_candidates':prior_plan['candidates'],'parent_layers':layers,'fixtures':prior_plan['fixtures'],
          'historical_model_quality':observed['historical'],'preservation':baseline}
    key=record('plans',plan)
    for name in SOURCES:
        monitor.release.staging.write_once(STORE/'plans'/key/'source'/name,(ROOT/name).read_bytes())
    initialize(key)
    print(json.dumps({'plan_sha256':key,'network':plan['network']}),flush=True);return key


def load_plan(key):
    plan=read('plans',key)
    require(plan['config_sha256']==file_sha(CONFIG) and plan['source_sha256']=={n:file_sha(ROOT/n) for n in SOURCES},'Demo source/config changed after freeze.')
    for name,digest in plan['source_sha256'].items():
        require(file_sha(STORE/'plans'/key/'source'/name)==digest,'Frozen source snapshot differs.')
    monitor.release.staging.check_preservation(plan['preservation'])
    return plan


def build(plan_key):
    plan=load_plan(plan_key);cfg=plan['config'];results={}
    logs=STORE/'build-logs'/uuid4().hex;logs.mkdir(parents=True)
    for role in cfg['roles']:
        native=plan['baseline_candidates'][role]['health_identity']
        manifest={'plan_sha256':plan_key,'role':role,'parent_image_id':cfg['parents'][role],
                  'proxy_sha256':file_sha(ROOT/'rollback/proxy.py'),'native_source_sha256':native['server_sha256'],
                  'native_identity':native,'proxy':cfg['proxy'],'fault':cfg['fault']}
        raw=canonical(manifest);recipe=sha(raw);context=STORE/'contexts'/recipe
        files={'manifest.json':raw,'proxy.py':(ROOT/'rollback/proxy.py').read_bytes(),'Dockerfile':(ROOT/'rollback/Dockerfile').read_bytes()}
        for name,payload in files.items():monitor.release.staging.write_once(context/name,payload)
        reference=f'p6-step11-parent-{role}:'+cfg['parents'][role].split(':')[1]
        tagged=monitor.release.staging.parent.command(['image','tag',cfg['parents'][role],reference]);require(tagged.returncode==0,'Cannot pin local parent reference.')
        iid=logs/(role+'-iid.txt')
        result=monitor.release.staging.parent.command(['build','--network','none','--platform','linux/amd64','--pull=false','--provenance=false',
               '--build-arg','PARENT_IMAGE='+reference,'--build-arg','PARENT_IMAGE_ID='+cfg['parents'][role],
               '--build-arg','RECIPE_SHA256='+recipe,'--iidfile',str(iid),'-t',f'p6-step11-{role}:{recipe}',str(context)])
        (logs/(role+'.log')).write_text(result.stdout+result.stderr,encoding='utf-8');require(result.returncode==0,'Offline candidate build failed.')
        image=monitor.release.staging.docker_json(['image','inspect',iid.read_text().strip()])[0]
        require(image['RootFS']['Layers'][:len(plan['parent_layers'][role])]==plan['parent_layers'][role]
                and len(image['RootFS']['Layers'])>len(plan['parent_layers'][role]),'Candidate parent layers differ.')
        require(image['Config']['Labels']['p6.step11.recipe_sha256']==recipe and image['Config']['Labels']['p6.step11.parent_image_id']==cfg['parents'][role],
                'Candidate image labels differ.')
        results[role]={'image_id':image['Id'],'recipe_sha256':recipe,'parent_layers_verified':True,
                       'layers':image['RootFS']['Layers'],'files_sha256':{n:sha(v) for n,v in files.items()}}
    receipt={'plan_sha256':plan_key,'images':results,'logs':{p.relative_to(ROOT).as_posix():file_sha(p) for p in logs.iterdir()}}
    key=record('builds',receipt);print(json.dumps({'build_sha256':key,'images':results}),flush=True);return key


def descriptor(plan,role,kind,built):
    original=plan['baseline_candidates'][role];candidate=built['images'][role]
    core={'role':role,'kind':kind,'image_id':original['image_id'] if kind=='baseline' else candidate['image_id'],
          'model':original['model'],'native_identity':original['health_identity'],'host_port':plan['config']['ports'][role][kind],
          'container_port':8080 if kind=='baseline' else 8081,'recipe_sha256':None if kind=='baseline' else candidate['recipe_sha256'],
          'accepted_parent_image_id':original['image_id'],'proxy_source_sha256':None if kind=='baseline' else plan['source_sha256']['rollback/proxy.py']}
    core['release_id']=sha(canonical(core));core['container_name']=f"p6-step11-{plan['namespace']}-{role}-{kind}-{core['release_id'][:10]}"
    return core


def info(plan_key,d):
    result=monitor.release.staging.parent.command(['container','inspect',d['container_name']])
    if result.returncode:return None
    value=json.loads(result.stdout)[0];labels=value['Config'].get('Labels',{})
    require(labels.get('p6.step11.plan_sha256')==plan_key and labels.get('p6.step11.release_id')==d['release_id']
            and labels.get('p6.step11.role')==d['role'] and value['Image']==d['image_id'],'Demo resource ownership/image differs.')
    if d.get('container_id'):require(value['Id']==d['container_id'],'Demo container ID changed.')
    return value


def deploy(plan_key,build_key):
    plan=load_plan(plan_key);built=read('builds',build_key);require(built['plan_sha256']==plan_key,'Build belongs to another plan.')
    found=monitor.release.staging.parent.command(['network','inspect',plan['network']])
    if found.returncode:
        result=monitor.release.staging.parent.command(['network','create','--label','p6.step11.plan_sha256='+plan_key,plan['network']])
        require(result.returncode==0,'Demo network creation failed.')
    network=monitor.release.staging.docker_json(['network','inspect',plan['network']])[0]
    require(network['Labels'].get('p6.step11.plan_sha256')==plan_key,'Demo network owner differs.')
    for role in plan['config']['roles']:
        for kind in ('baseline','candidate'):
            d=descriptor(plan,role,kind,built);existing=info(plan_key,d)
            if existing is None:
                r=plan['config']['resources']
                args=['run','-d','--init','--name',d['container_name'],'--label','p6.step11.plan_sha256='+plan_key,
                      '--label','p6.step11.release_id='+d['release_id'],'--label','p6.step11.role='+role,
                      '--network',plan['network'],'--publish',f"127.0.0.1:{d['host_port']}:{d['container_port']}",
                      '--read-only','--user',r['user'],'--cpus',str(r['cpus']),'--memory',str(r['memory_bytes']),
                      '--pids-limit',str(r['pids']),'--tmpfs',f"/tmp:rw,nosuid,noexec,size={r['tmpfs_mb']}m",'--cap-drop','ALL',
                      '--security-opt','no-new-privileges',d['image_id']]
                result=monitor.release.staging.parent.command(args);require(result.returncode==0,'Demo container creation failed: '+result.stderr)
                existing=info(plan_key,d)
            require(existing['State']['Running'],'Existing demo container is stopped; prepare a new demo plan.')
            d['container_id']=existing['Id']
            with db(plan_key) as conn:
                conn.execute('INSERT OR IGNORE INTO services(role) VALUES(?)',(role,))
                conn.execute('INSERT OR IGNORE INTO releases(role,kind,release_id,descriptor_json) VALUES(?,?,?,?)',(role,kind,d['release_id'],canonical(d).decode()))
            print(role,kind,'deployed',d['container_id'],flush=True)


def http_config():
    return {'timeout_seconds':3,'max_response_bytes':65536}


def identity_ok(response,d,healthy=True):
    if response['status']!=200 or response['error_kind'] is not None:return False
    data=response['json']
    if d['kind']=='baseline':return data==d['native_identity']
    return (isinstance(data,dict) and data.get('native')==d['native_identity'] and data.get('serving_revision')==d['recipe_sha256']
            and data.get('parent_image_id')==d['accepted_parent_image_id'] and data.get('proxy_source_sha256')==d['proxy_source_sha256']
            and data.get('child_running') is True and isinstance(data.get('child_pid'),int)
            and (not healthy or data.get('fault_enabled') is False))


def verify_resource(plan_key,d,plan):
    value=info(plan_key,d);r=plan['config']['resources'];h=value['HostConfig']
    require(value['State']['Running'] and h['ReadonlyRootfs'] and h['Init'] and value['Config']['User']==r['user']
            and h['Memory']==r['memory_bytes'] and h['NanoCpus']==r['cpus']*10**9 and h['PidsLimit']==r['pids'],
            'Demo runtime resources differ.')
    require(value['NetworkSettings']['Ports'][str(d['container_port'])+'/tcp']==[{'HostIp':'127.0.0.1','HostPort':str(d['host_port'])}],
            'Demo published port differs.')
    if d['kind']=='candidate':
        require(not value['HostConfig']['PortBindings'].get('8080/tcp'),'Candidate native port must not be host-published.')


def gate(plan_key,d):
    plan=load_plan(plan_key);verify_resource(plan_key,d,plan);health=None
    for _ in range(80):
        health=monitor.request(d['host_port'],'/health',http_config(),method='GET')
        if identity_ok(health,d):break
        sleep(.25)
    if not identity_ok(health,d):raise Blocked('TARGET_NOT_HEALTHY','Exact retained serving identity/fault-off state is required.',7)
    fixture=plan['fixtures'][d['role']];requests=[]
    for index in range(plan['config']['gate_requests']):
        response=monitor.request(d['host_port'],'/predict',http_config(),payload=fixture['input'])
        failure=monitor.classify(response,fixture);requests.append({'index':index,'response':response,'failure':failure})
        if failure is not None:raise Blocked('GOLDEN_GATE_FAILED','Actual native prediction/schema/reference parity failed.',7)
    invalid=monitor.request(d['host_port'],'/predict',http_config(),payload={'__invalid':True})
    require(invalid['status']==422 and invalid['json']=={'code':'INPUT_CONTRACT_INVALID'},'Native invalid-input contract differs.')
    result={'verified_at_utc':now(),'health':health,'predictions':requests,'invalid_input':invalid,'decision':'PASS'}
    with db(plan_key) as conn:conn.execute('UPDATE releases SET gate_json=? WHERE role=? AND release_id=?',(canonical(result).decode(),d['role'],d['release_id']))
    return result


def activate(plan_key,role,kind):
    plan=load_plan(plan_key)
    with lock(plan_key,role):
        state=snapshot(plan_key,role);entry=state['catalog'][kind];d=entry['descriptor']
        if not entry['eligible']:raise Blocked('RELEASE_QUARANTINED','Known failed serving candidate cannot be promoted.',6)
        if state['active'] and state['active']['release_id']==d['release_id']:
            return {'code':'ALREADY_ACTIVE','state':state}
        require(state['pending'] is None,'Rollback is pending; promotion is blocked.')
        require((kind=='baseline' and state['active'] is None) or (kind=='candidate' and state['active']['kind']=='baseline'),
                'Activation must bootstrap baseline before promoting a serving candidate.')
        verified=gate(plan_key,d);stamp=now();generation=state['generation']+1
        old=state['active']['release_id'] if state['active'] else None
        with db(plan_key) as conn:
            conn.execute('BEGIN IMMEDIATE')
            current=conn.execute('SELECT generation,active_id FROM services WHERE role=?',(role,)).fetchone()
            require(current==(state['generation'],old),'Concurrent state changed before activation.')
            conn.execute('INSERT INTO history VALUES(?,?,?,?,?,?,?)',(role,generation,'BOOTSTRAP' if kind=='baseline' else 'PROMOTE',old,d['release_id'],stamp,canonical(verified).decode()))
            conn.execute('UPDATE services SET generation=?,active_id=?,previous_id=? WHERE role=?',(generation,d['release_id'],old,role))
            conn.execute('COMMIT')
        return {'code':'BASELINE_ACTIVE' if kind=='baseline' else 'CANDIDATE_PROMOTED','gate':verified,'state':snapshot(plan_key,role)}


def observe_active(plan_key,role,count):
    plan=load_plan(plan_key);rows=[]
    for index in range(count):
        state=snapshot(plan_key,role);d=state['active'];require(d is not None,'No active demo release.')
        resolved={'at_utc':now(),'release_id':d['release_id'],'image_id':d['image_id'],'url':f"http://127.0.0.1:{d['host_port']}"}
        health=monitor.request(d['host_port'],'/health',http_config(),method='GET')
        response=monitor.request(d['host_port'],'/predict',http_config(),payload=plan['fixtures'][role]['input'])
        rows.append({'index':index,'resolved':resolved,'health':health,'response':response,
                     'failure':monitor.classify(response,plan['fixtures'][role],identity_ok(health,d,healthy=False))})
    return rows


def enable_fault(plan_key,role):
    plan=load_plan(plan_key)
    with lock(plan_key,role):
        state=snapshot(plan_key,role);d=state['active'];require(d['kind']=='candidate' and state['generation']==2,'Fault activation requires a promoted candidate.')
        require(state['fault'] is None,'Demo fault has already been activated.')
        stamp=now();require(stamp>state['history'][-1]['at_utc'],'Fault activation must follow promotion.')
        marker={'demo':True,'recipe_sha256':d['recipe_sha256'],'enabled_at_utc':stamp,'promoted_release_id':d['release_id'],'promoted_generation':state['generation']}
        value=info(plan_key,d);require(value['State']['Running'],'Candidate is not running.')
        code="import json,pathlib,sys; v=json.load(sys.stdin); p=pathlib.Path('/tmp/p6-step11-fault.json'); assert not p.exists(); p.write_text(json.dumps(v)); print(p.read_text())"
        result=monitor.release.staging.parent.command(['exec','-i',d['container_id'],'python','-c',code],json.dumps(marker))
        require(result.returncode==0 and json.loads(result.stdout)==marker,'Candidate-specific marker activation failed.')
        with db(plan_key) as conn:conn.execute('INSERT INTO faults VALUES(?,?,?)',(role,stamp,canonical(marker).decode()))
        return {'code':'DEMO_FAULT_ENABLED','marker':marker,'completed_at_utc':now(),'state':snapshot(plan_key,role)}


def _rollback(plan_key,role,crash=False):
    plan=load_plan(plan_key);state=snapshot(plan_key,role)
    if state['pending'] is None:
        if state['history'] and state['history'][-1]['action']=='ROLLBACK' and state['active']['kind']=='baseline':
            return {'code':'ALREADY_ROLLED_BACK','state':state}
        raise Blocked('NO_ROLLBACK_INTENT','Detector evidence is required before rollback.')
    pending=state['pending'];target=state['catalog']['baseline']
    require(target['eligible'] and target['descriptor']['release_id']==pending['target_id'],'Retained rollback target is ineligible.')
    verified=gate(plan_key,target['descriptor'])
    if crash:
        print(json.dumps({'pid':os.getpid(),'code':'CONTROLLED_ROLLBACK_PROCESS_EXIT','checkpoint':'target_verified_before_commit',
                          'generation':state['generation'],'intent_id':pending['intent_id']}),flush=True)
        os._exit(94)
    stamp=now();generation=state['generation']+1
    evidence={'trigger_sha256':pending['trigger_sha256'],'target_gate':verified,'failed_release_id':pending['failed_id'],'quarantined':True}
    with db(plan_key) as conn:
        conn.execute('BEGIN IMMEDIATE')
        row=conn.execute('SELECT generation,active_id,pending_json FROM services WHERE role=?',(role,)).fetchone()
        require(row[0]==state['generation'] and row[1]==pending['failed_id'] and json.loads(row[2])['intent_id']==pending['intent_id'],
                'Rollback state changed before atomic commit.')
        require(conn.execute('SELECT eligible FROM releases WHERE role=? AND release_id=?',(role,pending['target_id'])).fetchone()[0]==1,
                'Rollback target became ineligible.')
        conn.execute('INSERT INTO history VALUES(?,?,?,?,?,?,?)',(role,generation,'ROLLBACK',pending['failed_id'],pending['target_id'],stamp,canonical(evidence).decode()))
        # The failed candidate stays in quarantine/history, not as a healthy previous target.
        conn.execute('UPDATE services SET generation=?,active_id=?,previous_id=NULL,pending_json=NULL WHERE role=?',(generation,pending['target_id'],role))
        conn.execute('COMMIT')
    return {'code':'ROLLED_BACK','target_gate':verified,'state':snapshot(plan_key,role)}


def detect(plan_key,role,crash=False):
    plan=load_plan(plan_key)
    with lock(plan_key,role):
        state=snapshot(plan_key,role)
        if state['pending'] is not None:return _rollback(plan_key,role,crash)
        if state['active']['kind']=='baseline' and state['history'][-1]['action']=='ROLLBACK':return _rollback(plan_key,role)
        require(state['active']['kind']=='candidate' and state['fault'] is not None,'Post-promotion demo fault is not enabled.')
        rows=observe_active(plan_key,role,plan['config']['failure_requests']);rule=plan['config']['detector']
        expected={'code':rule['code'],'demo':True,'serving_revision':state['active']['recipe_sha256']}
        failures=sum(r['response']['status']==rule['http_status'] and r['response']['json']==expected for r in rows)
        require(failures>=rule['minimum_failures'] and failures/len(rows)>=rule['error_rate'],'Declared controlled-fault detector threshold was not met.')
        trigger={'plan_sha256':plan_key,'role':role,'observed_at_utc':now(),'failed_release_id':state['active']['release_id'],
                 'requests':rows,'failed':failures,'attempted':len(rows),'error_rate':failures/len(rows),'rule':rule}
        trigger_key=record('triggers',trigger);previous=state['previous']
        require(previous is not None and previous['kind']=='baseline','No retained baseline rollback target.')
        pending={'action':'ROLLBACK','failed_id':state['active']['release_id'],'target_id':previous['release_id'],
                 'trigger_sha256':trigger_key,'created_at_utc':now(),'base_generation':state['generation']}
        pending['intent_id']=sha(canonical(pending));quarantine={'at_utc':now(),'reason':'CONTROLLED_DEMO_503_THRESHOLD','trigger_sha256':trigger_key}
        with db(plan_key) as conn:
            conn.execute('BEGIN IMMEDIATE')
            require(conn.execute('SELECT generation,active_id FROM services WHERE role=?',(role,)).fetchone()==(state['generation'],pending['failed_id']),
                    'Detector release changed before intent.')
            conn.execute('UPDATE releases SET eligible=0,quarantine_json=? WHERE role=? AND release_id=?',(canonical(quarantine).decode(),role,pending['failed_id']))
            conn.execute('UPDATE services SET pending_json=? WHERE role=?',(canonical(pending).decode(),role));conn.execute('COMMIT')
        return _rollback(plan_key,role,crash)


def rollback(plan_key,role):
    load_plan(plan_key)
    with lock(plan_key,role):return _rollback(plan_key,role)


def cleanup(plan_key):
    plan=load_plan(plan_key);rows=[];logs={};folder=STORE/'runtime-logs'/uuid4().hex;folder.mkdir(parents=True)
    for role in plan['config']['roles']:
        for entry in snapshot(plan_key,role)['catalog'].values():
            d=entry['descriptor'];value=info(plan_key,d)
            if value is None:continue
            if value['State']['Running']:
                result=monitor.release.staging.parent.command(['stop',value['Id']]);require(result.returncode==0,'Demo stop failed.')
            value=info(plan_key,d)
            for _ in range(30):
                if not monitor.port_open(d['host_port']):break
                sleep(.1)
            require(not value['State']['Running'] and not monitor.port_open(d['host_port']),'Demo container/port remains active.')
            output=monitor.release.staging.parent.command(['logs',value['Id']]);path=folder/(role+'-'+d['kind']+'.log')
            path.write_text(output.stdout+output.stderr,encoding='utf-8');logs[path.relative_to(ROOT).as_posix()]=file_sha(path)
            if d['kind']=='candidate':require('"event": "native_child_stopped"' in path.read_text(encoding='utf-8'),'Proxy did not record child-server cleanup.')
            rows.append({'role':role,'kind':d['kind'],'container_id':value['Id'],'image_id':value['Image'],'running':False,'port':d['host_port'],'port_open':False})
    return {'observed_at_utc':now(),'containers':rows,'logs_sha256':logs}


def main():
    logging.disable(logging.INFO);parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('prepare')
    for mode in ('build','deploy','bootstrap','promote','fault','detect','rollback','status','cleanup'):
        command=sub.add_parser(mode);command.add_argument('--plan',required=True)
        if mode=='deploy':command.add_argument('--build',required=True)
        if mode in ('bootstrap','promote','fault','detect','rollback','status'):command.add_argument('--role',choices=('reranker','fraud'),required=True)
        if mode=='detect':command.add_argument('--proof-crash',action='store_true')
    try:
        args=parser.parse_args()
        if args.mode=='prepare':prepare();return
        if args.mode=='build':build(args.plan);return
        if args.mode=='deploy':deploy(args.plan,args.build);return
        if args.mode=='bootstrap':result=activate(args.plan,args.role,'baseline')
        elif args.mode=='promote':result=activate(args.plan,args.role,'candidate')
        elif args.mode=='fault':result=enable_fault(args.plan,args.role)
        elif args.mode=='detect':result=detect(args.plan,args.role,args.proof_crash)
        elif args.mode=='rollback':result=rollback(args.plan,args.role)
        elif args.mode=='status':load_plan(args.plan);result={'code':'STATE','state':snapshot(args.plan,args.role)}
        else:result=cleanup(args.plan)
        print(json.dumps({'pid':os.getpid(),**result}),flush=True)
    except Blocked as error:
        print(json.dumps({'pid':os.getpid(),'code':error.code,'detail':str(error)}),flush=True);raise SystemExit(error.exit_code)


if __name__=='__main__':main()
