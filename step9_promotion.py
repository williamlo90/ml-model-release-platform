"""Promote accepted images using durable intent, service locks and atomic release state."""

import sys
sys.dont_write_bytecode=True

import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
from time import monotonic,sleep
from uuid import uuid4

import step8_staging as staging
from step4_preflight import ROOT,canonical,file_sha,require,sha

STORE=ROOT/'data-local/step-9'
CONFIG=ROOT/'promotion/config.json'
DB=STORE/'release-state.sqlite'
SOURCES=('step9_promotion.py','step9_proofs.py','promotion/config.json')
FAULTS=('none','crash-intent','crash-created','crash-committed','hold-commit-crash','wrong-image')


class Blocked(ValueError):
    def __init__(self,code,detail,exit_code=5):
        super().__init__(detail)
        self.code,self.exit_code=code,exit_code


def now():
    return datetime.now(timezone.utc).isoformat()


def record(kind,value):
    raw=canonical(value);key=sha(raw)
    staging.write_once(STORE/kind/key/'report.json',raw)
    return key


def read_record(kind,key):
    require(len(key)==64 and all(c in '0123456789abcdef' for c in key),'Expected a SHA-256.')
    raw=(STORE/kind/key/'report.json').read_bytes()
    require(sha(raw)==key,'Saved evidence hash differs.')
    return json.loads(raw)


def preserve():
    baseline=staging.preserve_before()
    names=['08-http-staging.ipynb','step8_staging.py','step8_workloads.py','staging/config.json','staging/server.py','staging/Dockerfile','data-local/step-5/registration.json']
    config=json.loads(CONFIG.read_bytes())
    suite=staging.read_record('suites',config['step8_suite_sha256'])
    measurement=staging.read_record('measurements',suite['measurement_sha256'])
    plan,_,folder=staging.load_plan(measurement['plan_sha256'])
    names.extend([str((staging.STORE/'suites'/config['step8_suite_sha256']/'report.json').relative_to(ROOT)),
                  str((staging.STORE/'measurements'/suite['measurement_sha256']/'report.json').relative_to(ROOT)),
                  str((folder/'report.json').relative_to(ROOT))])
    names.extend(str((folder/name).relative_to(ROOT)) for name in plan['files_sha256'])
    names.extend(str((ROOT/measurement['attempt']/name).relative_to(ROOT)) for name in measurement['logs_sha256'])
    baseline['files_sha256'].update({name:file_sha(ROOT/name) for name in names})
    return baseline


@contextmanager
def connection(readonly=False):
    uri=f'file:{DB.as_posix()}?mode='+('ro' if readonly else 'rw')
    conn=sqlite3.connect(uri,uri=True,timeout=10,isolation_level=None)
    try:
        conn.execute('PRAGMA busy_timeout=10000')
        if not readonly:
            conn.execute('PRAGMA synchronous=FULL')
        yield conn
    finally:
        conn.close()


def initialize():
    STORE.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(DB,timeout=10) as conn:
        conn.execute('PRAGMA journal_mode=DELETE')
        conn.execute('PRAGMA synchronous=FULL')
        conn.executescript('''
        CREATE TABLE IF NOT EXISTS services (
          target TEXT NOT NULL, role TEXT NOT NULL, generation INTEGER NOT NULL DEFAULT 0,
          active_json TEXT, previous_json TEXT, pending_json TEXT, PRIMARY KEY(target,role));
        CREATE TABLE IF NOT EXISTS history (
          target TEXT NOT NULL, role TEXT NOT NULL, generation INTEGER NOT NULL,
          release_id TEXT NOT NULL, descriptor_json TEXT NOT NULL, committed_at TEXT NOT NULL,
          PRIMARY KEY(target,role,generation));
        ''')


def encode(value):
    return None if value is None else canonical(value).decode()


def snapshot(target,role):
    with connection(readonly=True) as conn:
        conn.execute('BEGIN')
        row=conn.execute('SELECT generation,active_json,previous_json,pending_json FROM services WHERE target=? AND role=?',(target,role)).fetchone()
        history=conn.execute('SELECT generation,release_id,descriptor_json,committed_at FROM history WHERE target=? AND role=? ORDER BY generation',(target,role)).fetchall()
        conn.execute('COMMIT')
    row=row or (0,None,None,None)
    return {'target':target,'role':role,'generation':row[0],
            **{key:json.loads(value) if value is not None else None for key,value in zip(('active','previous','pending'),row[1:])},
            'history':[{'generation':r[0],'release_id':r[1],'descriptor':json.loads(r[2]),'committed_at':r[3]} for r in history]}


@contextmanager
def service_lock(target,role):
    path=STORE/'locks'/(sha((target+'\n'+role).encode())+'.lock')
    path.parent.mkdir(parents=True,exist_ok=True)
    stream=path.open('a+b')
    try:
        if path.stat().st_size==0:
            stream.write(b'0');stream.flush();os.fsync(stream.fileno())
        stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            raise Blocked('LOCK_BUSY','Another writer holds this target/service lock.',4) from None
        try:
            yield
        finally:
            stream.seek(0)
            if os.name=='nt':
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
    finally:
        stream.close()


def prepare():
    config=json.loads(CONFIG.read_bytes())
    baseline=preserve()
    suite,stage=staging.review(config['step8_suite_sha256'])
    require(suite['decision']=='PASS' and suite['measurement_sha256']==config['step8_measurement_sha256'],'Accepted staging evidence differs.')
    receipt=json.loads(staging.parent.registry.RECEIPT.read_bytes())
    candidates={}
    for role,service in stage['services'].items():
        require(service['image_id']==config['accepted_images'][role],'Promotion image differs from accepted staging.')
        inspected=staging.docker_json(['image','inspect',service['image_id']])[0]
        require(inspected['Id']==service['image_id'] and inspected['RootFS']['Layers']==service['rootfs_layers'],'Accepted image bytes/layers differ.')
        health=service['health']['data']
        native=next(r for r in receipt['models'] if r['role']==role)
        require(health['run_id']==native['run_id'] and health['package_sha256']==native['package_sha256']
                and health['model_version']==native['version'],'Native model provenance differs.')
        candidate={'role':role,'image_id':service['image_id'],'parent_image_id':service['parent_image_id'],
                   'staging_sha256':service['staging_sha256'],'step8_suite_sha256':config['step8_suite_sha256'],
                   'step8_measurement_sha256':config['step8_measurement_sha256'],
                   'model':native,'health_identity':health}
        candidate['release_id']=sha(canonical(candidate))
        candidates[role]=candidate
    namespace=uuid4().hex[:8]
    targets={name:{'state_target':name if name=='release' else name+'-'+namespace,'ports':ports} for name,ports in config['targets'].items()}
    fixtures={}
    for role,candidate in candidates.items():
        original=candidate['health_identity']['candidate_sha256']
        fixtures[role]=json.loads((staging.parent.STORE/'contexts'/original/'model/smoke.json').read_bytes())
    plan={'version':config['version'],'prepared_at_utc':now(),'config_sha256':file_sha(CONFIG),
          'source_sha256':{name:file_sha(ROOT/name) for name in SOURCES},'targets':targets,'candidates':candidates,
          'fixtures':fixtures,'config':config,'preservation':baseline}
    key=record('plans',plan)
    for name in SOURCES:
        staging.write_once(STORE/'plans'/key/'source'/name,(ROOT/name).read_bytes())
    initialize()
    staging.check_preservation(baseline,live=True)
    print(json.dumps({'plan_sha256':key,'targets':targets}),flush=True)
    return key


def load_plan(key):
    plan=read_record('plans',key)
    require(plan['source_sha256']=={name:file_sha(ROOT/name) for name in SOURCES}
            and plan['config_sha256']==file_sha(CONFIG),'Promotion source/config changed after freeze.')
    for name,expected in plan['source_sha256'].items():
        require(file_sha(STORE/'plans'/key/'source'/name)==expected,'Frozen source snapshot differs.')
    staging.check_preservation(plan['preservation'])
    return plan


def resolve(plan,target,role):
    require(target in plan['targets'] and role in plan['targets'][target]['ports'],'Target/service is outside the frozen plan.')
    entry=plan['targets'][target]
    return entry['state_target'],entry['ports'][role]


def checkpoint(intent,point,fault,config):
    path=STORE/'checkpoints'/intent['intent_id']/point
    path.parent.mkdir(parents=True,exist_ok=True)
    payload={'pid':os.getpid(),'intent_id':intent['intent_id'],'checkpoint':point,'time_utc':now()}
    path.write_bytes(canonical(payload))
    if point=='intent' and fault=='hold-commit-crash':
        print(json.dumps(payload),flush=True)
        release=path.with_name('continue')
        end=monotonic()+config['proofs']['hold_timeout_seconds']
        while monotonic()<end:
            if release.exists() and release.read_text().strip()==intent['intent_id']:
                return
            sleep(.1)
        raise Blocked('CHECKPOINT_TIMEOUT','Proof writer was not released.',7)
    exits={('intent','crash-intent'):91,('created','crash-created'):92,
           ('committed','crash-committed'):93,('committed','hold-commit-crash'):93}
    if (point,fault) in exits:
        print(json.dumps(payload),flush=True)
        os._exit(exits[(point,fault)])


def save_pending(target,role,pending):
    with connection() as conn:
        conn.execute('BEGIN IMMEDIATE')
        conn.execute('UPDATE services SET pending_json=? WHERE target=? AND role=?',(encode(pending),target,role))
        conn.execute('COMMIT')


def ensure_network(config):
    found=staging.parent.command(['network','inspect',config['network']])
    if found.returncode:
        result=staging.parent.command(['network','create','--label','p6.step9=release',config['network']])
        require(result.returncode==0,'Release network creation failed.')
    info=staging.docker_json(['network','inspect',config['network']])[0]
    require(not info['Internal'] and info['Labels'].get('p6.step9')=='release','Release network ownership differs.')


def owned_info(intent):
    result=staging.parent.command(['container','inspect',intent['container_name']])
    if result.returncode:
        return None
    info=json.loads(result.stdout)[0]
    labels=info['Config'].get('Labels',{})
    if labels.get('p6.step9.intent_id')!=intent['intent_id'] or labels.get('p6.step9.target')!=intent['target']:
        raise Blocked('RESOURCE_COLLISION','Container name is occupied by a different owner.')
    return info


def ensure_container(intent,config,wrong_image=None):
    info=owned_info(intent)
    if info is None:
        resource=config['resources']
        args=['run','-d','--name',intent['container_name'],'--label','p6.step9.intent_id='+intent['intent_id'],
              '--label','p6.step9.target='+intent['target'],'--label','p6.step9.release_id='+intent['candidate']['release_id'],
              '--network',config['network'],'--publish',f"127.0.0.1:{intent['port']}:8080",'--read-only',
              '--user',resource['user'],'--cpus',str(resource['cpus']),'--memory',str(resource['memory_bytes']),
              '--pids-limit',str(resource['pids']),'--tmpfs',f"/tmp:rw,nosuid,noexec,size={resource['tmpfs_mb']}m",
              '--cap-drop','ALL','--security-opt','no-new-privileges',wrong_image or intent['candidate']['image_id']]
        result=staging.parent.command(args)
        if result.returncode:
            raise Blocked('CONTAINER_START_FAILED',result.stderr.strip())
        info=owned_info(intent)
    if info['Image']!=intent['candidate']['image_id']:
        raise Blocked('OWNED_IMAGE_MISMATCH','Owned candidate container uses a different image; active state was not committed.')
    if not info['State']['Running']:
        result=staging.parent.command(['start',info['Id']])
        require(result.returncode==0,'Could not start the owned candidate container.')
        info=owned_info(intent)
    return info


def verify(intent,plan):
    info=owned_info(intent)
    if info is None or info['Image']!=intent['candidate']['image_id']:
        raise Blocked('OWNED_IMAGE_MISMATCH','Exact owned candidate image is required.')
    resource=plan['config']['resources']
    host=info['HostConfig']
    require(info['State']['Running'] and info['Config']['User']==resource['user']
            and host['ReadonlyRootfs'] and host['Memory']==resource['memory_bytes']
            and host['NanoCpus']==resource['cpus']*10**9 and host['PidsLimit']==resource['pids']
            and host['NetworkMode']==plan['config']['network'],'Release resources differ.')
    require(info['NetworkSettings']['Ports']['8080/tcp']==[{'HostIp':'127.0.0.1','HostPort':str(intent['port'])}],
            'Release endpoint is not bound to the declared loopback port.')
    cfg=plan['config']['verification']
    health=None
    for _ in range(cfg['health_attempts']):
        health=staging.http(intent['port'],'/health',method='GET',timeout=cfg['http_timeout_seconds'])
        if health['status']==200:
            break
        sleep(cfg['retry_seconds'])
    if health['status']!=200 or health['data']!=intent['candidate']['health_identity']:
        raise Blocked('HTTP_IDENTITY_MISMATCH','HTTP identity differs from the exact accepted serving image.')
    fixture=plan['fixtures'][intent['role']]
    smoke=staging.http(intent['port'],request=fixture['input'],timeout=cfg['http_timeout_seconds'])
    if smoke['status']!=200 or not staging.workloads.valid_scores(smoke['data'],len(fixture['step4_cpu_scores'])):
        raise Blocked('HTTP_SMOKE_FAILED','Candidate smoke schema or HTTP status failed.',6)
    scores=smoke['data']['scores']
    cpu=max(abs(a-b) for a,b in zip(scores,fixture['step4_cpu_scores']))
    training=max(abs(a-b) for a,b in zip(scores,fixture['training_reference_scores']))
    if cpu>fixture['cpu_atol'] or training>fixture['source_atol']:
        raise Blocked('HTTP_SMOKE_FAILED','Candidate reference parity failed.',6)
    return {'container_id':info['Id'],'container_name':info['Name'].lstrip('/'),'port':intent['port'],
            'url':f"http://127.0.0.1:{intent['port']}",'health':health,'smoke':smoke,
            'cpu_max_abs':cpu,'training_max_abs':training,'verified_at_utc':now()}


def promote(plan_key,target,role,fault='none'):
    plan=load_plan(plan_key)
    state_target,port=resolve(plan,target,role)
    require(fault in FAULTS and (fault=='none' or target.startswith('proof-')),'Faults are permitted only on isolated proof targets.')
    candidate=plan['candidates'][role]
    with service_lock(state_target,role):
        current=snapshot(state_target,role)
        if current['active'] and current['active']['candidate']['release_id']==candidate['release_id']:
            active=current['active']
            require(active['intent']['port']==port and current['pending'] is None,'Active release conflicts with this promotion request.')
            # Revalidate the existing endpoint without changing history or previous pointers.
            live=verify(active['intent'],plan)
            require(live['container_id']==active['verification']['container_id'],'Active container identity changed.')
            return {'code':'ALREADY_ACTIVE','state':snapshot(state_target,role),'verification':live}
        pending=current['pending']
        if pending:
            require(pending['plan_sha256']==plan_key and pending['candidate']==candidate,'A different pending intent requires operator review.')
        else:
            pending={'plan_sha256':plan_key,'target':state_target,'role':role,'port':port,'candidate':candidate,
                     'base_generation':current['generation'],'created_at_utc':now(),'phase':'INTENT'}
            pending['intent_id']=sha(canonical(pending))
            pending['container_name']=f"p6-step9-{state_target}-{role}-{candidate['release_id'][:12]}"
            with connection() as conn:
                conn.execute('BEGIN IMMEDIATE')
                conn.execute('INSERT OR IGNORE INTO services(target,role) VALUES(?,?)',(state_target,role))
                conn.execute('UPDATE services SET pending_json=? WHERE target=? AND role=?',(encode(pending),state_target,role))
                conn.execute('COMMIT')
        checkpoint(pending,'intent',fault,plan['config'])
        try:
            ensure_network(plan['config'])
            other='fraud' if role=='reranker' else 'reranker'
            ensure_container(pending,plan['config'],plan['candidates'][other]['image_id'] if fault=='wrong-image' else None)
            checkpoint(pending,'created',fault,plan['config'])
            verified=verify(pending,plan)
            verified_intent={**pending,'phase':'VERIFIED'}
            verified_intent.pop('error',None)
            committed={'candidate':candidate,'intent':verified_intent,'verification':verified,'committed_at_utc':now()}
            with connection() as conn:
                conn.execute('BEGIN IMMEDIATE')
                row=conn.execute('SELECT generation,active_json,pending_json FROM services WHERE target=? AND role=?',(state_target,role)).fetchone()
                require(row[0]==pending['base_generation'] and json.loads(row[2])['intent_id']==pending['intent_id'],
                        'Concurrent release state changed before commit.')
                generation=row[0]+1
                conn.execute('INSERT INTO history VALUES(?,?,?,?,?,?)',(state_target,role,generation,candidate['release_id'],encode(committed),committed['committed_at_utc']))
                conn.execute('UPDATE services SET generation=?,previous_json=?,active_json=?,pending_json=NULL WHERE target=? AND role=?',
                             (generation,row[1],encode(committed),state_target,role))
                conn.execute('COMMIT')
        except Exception as error:
            pending['phase']='BLOCKED'
            pending['error']=getattr(error,'code',type(error).__name__)
            save_pending(state_target,role,pending)
            raise
        checkpoint(pending,'committed',fault,plan['config'])
        return {'code':'PROMOTED','state':snapshot(state_target,role),'verification':verified}


def main():
    logging.disable(logging.INFO)
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('prepare')
    for mode in ('promote','status'):
        command=sub.add_parser(mode)
        command.add_argument('--plan',required=True);command.add_argument('--target',default='release')
        command.add_argument('--role',choices=('reranker','fraud'),required=True)
        if mode=='promote':
            command.add_argument('--fault',choices=FAULTS,default='none')
    try:
        args=parser.parse_args()
        if args.mode=='prepare':
            prepare()
        elif args.mode=='status':
            plan=load_plan(args.plan);target,_=resolve(plan,args.target,args.role)
            print(json.dumps({'pid':os.getpid(),'state':snapshot(target,args.role)}),flush=True)
        else:
            result=promote(args.plan,args.target,args.role,args.fault)
            print(json.dumps({'pid':os.getpid(),**result}),flush=True)
    except Blocked as error:
        print(json.dumps({'pid':os.getpid(),'code':error.code,'detail':str(error)}),flush=True)
        raise SystemExit(error.exit_code)


if __name__=='__main__':
    main()
