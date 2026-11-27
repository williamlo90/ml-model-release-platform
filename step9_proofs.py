"""Real CLI/process-failure proofs and saved review for local release promotion."""

import sys
sys.dont_write_bytecode=True

import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
from time import monotonic,sleep

import step9_promotion as p
from step4_preflight import canonical,require,sha


def arguments(plan,target,role,fault='none',mode='promote'):
    args=[sys.executable,str(Path(p.__file__)),mode,'--plan',plan,'--target',target,'--role',role]
    return args+(['--fault',fault] if mode=='promote' else [])


def observed(args,result):
    values=[]
    for line in result.stdout.splitlines():
        try:
            values.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    require(values,'CLI did not return JSON: '+result.stdout+result.stderr)
    return {'command':['python','step9_promotion.py',*args[2:]],'process_exit_code':result.returncode,
            'stdout':result.stdout,'stderr':result.stderr,'output':values[-1]}


def invoke(plan,target,role,fault='none',mode='promote',expected=0):
    args=arguments(plan,target,role,fault,mode)
    result=subprocess.run(args,cwd=p.ROOT,capture_output=True,text=True,encoding='utf-8',timeout=120)
    record=observed(args,result)
    require(result.returncode==expected,f'Unexpected CLI exit {result.returncode}: '+result.stdout+result.stderr)
    print(f'{target}/{role}: {mode} {fault}; exit {result.returncode}',flush=True)
    return record


def assert_committed(state,candidate):
    require(state['active'] is not None and state['pending'] is None,'Expected a committed active release.')
    require(state['active']['candidate']==candidate,'Active candidate differs from accepted staging.')
    require(state['active']['verification']['health']['data']==candidate['health_identity'],'Active HTTP identity differs.')
    require(state['history'][-1]['descriptor']==state['active'],'History and active pointer were not committed atomically.')


def cleanup_proof(plan,target,role,remove=False):
    require(target.startswith('proof-'),'Cleanup is restricted to isolated proof targets.')
    state_target,_=p.resolve(plan,target,role)
    state=p.snapshot(state_target,role)
    intent=state['pending'] or state['active']['intent']
    info=p.owned_info(intent)
    require(info is not None,'Owned proof resource is missing.')
    require(all(m['Type']=='tmpfs' for m in info['Mounts']),
            'Proof cleanup must not remove a data volume or bind mount.')
    command=['rm','-f',info['Id']] if remove else ['stop',info['Id']]
    result=p.staging.parent.command(command)
    require(result.returncode==0,'Owned proof resource cleanup failed.')
    return {'container_id':info['Id'],'target':state_target,'action':'remove_wrong_image' if remove else 'stop_proof_only'}


def run_suite(plan_key):
    pointer=p.STORE/'completed'/(plan_key+'.json')
    if pointer.exists():
        key=json.loads(pointer.read_bytes())['suite_sha256']
        review(key)
        print(json.dumps({'suite_sha256':key,'code':'ALREADY_VERIFIED'}),flush=True)
        return key
    plan=p.load_plan(plan_key)
    p.staging.check_preservation(plan['preservation'],live=True)
    initial={role:p.snapshot('release',role) for role in ('reranker','fraud')}
    main={}
    for role in ('reranker','fraud'):
        first=invoke(plan_key,'release',role)
        fresh=invoke(plan_key,'release',role,mode='status')
        repeat=invoke(plan_key,'release',role)
        require(first['output']['state']==fresh['output']['state']==repeat['output']['state'],'Idempotent promotion changed persisted state.')
        require(repeat['output']['code']=='ALREADY_ACTIVE' and first['output']['pid']!=fresh['output']['pid'],
                'Expected a fresh-process read and an idempotent repeat.')
        main[role]={'initial':initial[role],'promotion':first,'fresh_process_read':fresh,'repeat':repeat}

    restarts={}
    for role,fault,exit_code in (('reranker','crash-intent',91),('fraud','crash-created',92)):
        before=invoke(plan_key,'proof-restart',role,fault=fault,expected=exit_code)
        interrupted=invoke(plan_key,'proof-restart',role,mode='status')
        state=interrupted['output']['state']
        require(state['active'] is None and state['generation']==0 and state['pending'] is not None,
                'Interrupted unverified intent became active.')
        info=p.owned_info(state['pending'])
        container_before=info['Id'] if info else None
        require((container_before is None)==(fault=='crash-intent'),'Crash boundary did not match the controlled phase.')
        recovered=invoke(plan_key,'proof-restart',role)
        recovered_state=recovered['output']['state']
        assert_committed(recovered_state,plan['candidates'][role])
        require(recovered['output']['pid']!=before['output']['pid'],'Recovery did not use a new process.')
        if container_before:
            require(container_before==recovered_state['active']['verification']['container_id'],'Recovery duplicated the already-owned container.')
        restarts[role]={'interruption':before,'pending_read':interrupted,'container_before':container_before,'recovery':recovered,
                        'cleanup':cleanup_proof(plan,'proof-restart',role)}

    rejected=invoke(plan_key,'proof-identity','reranker',fault='wrong-image',expected=5)
    require(rejected['output']['code']=='OWNED_IMAGE_MISMATCH','Identity rejection reason differs.')
    blocked=invoke(plan_key,'proof-identity','reranker',mode='status')
    require(blocked['output']['state']['active'] is None and blocked['output']['state']['pending']['phase']=='BLOCKED',
            'Wrong-image control changed active state.')
    removed=cleanup_proof(plan,'proof-identity','reranker',remove=True)
    repaired=invoke(plan_key,'proof-identity','reranker')
    identity={'rejection':rejected,'blocked_read':blocked,'remove_wrong':removed,'recovery':repaired,
              'cleanup':cleanup_proof(plan,'proof-identity','reranker')}

    args=arguments(plan_key,'proof-lock','reranker','hold-commit-crash')
    holder=subprocess.Popen(args,cwd=p.ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8')
    target,_=p.resolve(plan,'proof-lock','reranker')
    pending=None
    deadline=monotonic()+30
    try:
        while monotonic()<deadline:
            pending=p.snapshot(target,'reranker')['pending']
            if pending and (p.STORE/'checkpoints'/pending['intent_id']/'intent').exists():
                break
            require(holder.poll() is None,'Lock holder exited before its proof checkpoint.')
            sleep(.1)
        require(pending is not None and holder.poll() is None,'Lock holder did not reach its checkpoint.')
        contender=invoke(plan_key,'proof-lock','reranker',expected=4)
        require(contender['output']['code']=='LOCK_BUSY','Concurrent same-service writer was not rejected.')
        independent=invoke(plan_key,'proof-lock','fraud')
        require(holder.poll() is None,'Other service promotion did not overlap the held service lock.')
        release=p.STORE/'checkpoints'/pending['intent_id']/'continue'
        release.write_text(pending['intent_id'],encoding='utf-8')
        stdout,stderr=holder.communicate(timeout=90)
        result=subprocess.CompletedProcess(args,holder.returncode,stdout,stderr)
        terminated=observed(args,result)
        require(holder.returncode==93,'Expected actual process termination after durable commit.')
    finally:
        if holder.poll() is None:
            holder.kill();holder.wait(timeout=10)
    committed=invoke(plan_key,'proof-lock','reranker',mode='status')
    repeated=invoke(plan_key,'proof-lock','reranker')
    require(committed['output']['state']==repeated['output']['state'] and repeated['output']['code']=='ALREADY_ACTIVE',
            'Lost acknowledgement caused duplicate history or previous-pointer churn.')
    lock={'holder':terminated,'contender':contender,'other_service':independent,'fresh_process_read':committed,'retry':repeated,
          'cleanup':[cleanup_proof(plan,'proof-lock',role) for role in ('reranker','fraud')]}

    final={role:invoke(plan_key,'release',role,mode='status') for role in ('reranker','fraud')}
    require(all(final[role]['output']['state']==main[role]['promotion']['output']['state'] for role in final),
            'Proof targets disturbed the actual promoted state.')
    p.staging.check_preservation(plan['preservation'],live=True)
    with p.connection(readonly=True) as conn:
        sqlite={'journal_mode':conn.execute('PRAGMA journal_mode').fetchone()[0],
                'synchronous':conn.execute('PRAGMA synchronous').fetchone()[0],
                'integrity_check':conn.execute('PRAGMA integrity_check').fetchone()[0]}
    report={'version':plan['version'],'plan_sha256':plan_key,'completed_at_utc':p.now(),'main':main,'restarts':restarts,
            'identity_control':identity,'locks':lock,'final':final,'sqlite':sqlite,
            'preservation':'Earlier artifacts, read-only MLflow records, Step 8 staging and pre-existing containers verified unchanged.',
            'durability_scope':plan['config']['proofs']['scope']}
    key=p.record('suites',report)
    review(key)
    p.staging.write_once(pointer,canonical({'suite_sha256':key}))
    print(json.dumps({'suite_sha256':key,'plan_sha256':plan_key,'active_urls':{r:v['output']['state']['active']['verification']['url'] for r,v in final.items()}}),flush=True)
    return key


def review(key):
    report=p.read_record('suites',key)
    plan=p.load_plan(report['plan_sha256'])
    require(report['sqlite']=={'journal_mode':'delete','synchronous':2,'integrity_check':'ok'},'Own release state settings or integrity differ.')
    for role,case in report['main'].items():
        state=case['promotion']['output']['state']
        assert_committed(state,plan['candidates'][role])
        require(state==case['fresh_process_read']['output']['state']==case['repeat']['output']['state']==report['final'][role]['output']['state'],
                'Persisted/idempotent/isolated state checks differ.')
        require(case['repeat']['output']['code']=='ALREADY_ACTIVE' and all(case[x]['process_exit_code']==0 for x in ('promotion','fresh_process_read','repeat')),
                'Actual successful process outcomes differ.')
        initial=case['initial']
        if initial['active'] is None:
            require(state['generation']==1 and state['previous'] is None and len(state['history'])==1,'First release must bootstrap with previous=null.')
        else:
            require(state==initial,'Same-candidate repeat changed an existing release.')
        fixture=plan['fixtures'][role]
        scores=state['active']['verification']['smoke']['data']['scores']
        cpu=max(abs(a-b) for a,b in zip(scores,fixture['step4_cpu_scores']))
        training=max(abs(a-b) for a,b in zip(scores,fixture['training_reference_scores']))
        require(cpu<=fixture['cpu_atol'] and training<=fixture['source_atol'],'Saved promoted reference parity failed.')
    for role,case in report['restarts'].items():
        require(case['interruption']['process_exit_code']==(91 if role=='reranker' else 92),'Crash process exit differs.')
        before=case['pending_read']['output']['state']
        require(before['active'] is None and before['pending'] is not None and before['history']==[],'Interrupted intent became active.')
        assert_committed(case['recovery']['output']['state'],plan['candidates'][role])
        require(case['recovery']['process_exit_code']==0 and case['interruption']['output']['pid']!=case['recovery']['output']['pid'],
                'Recovery was not demonstrated by a new successful process.')
        if case['container_before']:
            require(case['container_before']==case['recovery']['output']['state']['active']['verification']['container_id'],'Owned container was duplicated.')
    identity=report['identity_control']
    require(identity['rejection']['process_exit_code']==5 and identity['rejection']['output']['code']=='OWNED_IMAGE_MISMATCH'
            and identity['blocked_read']['output']['state']['active'] is None,'Wrong-image rejection changed active state.')
    lock=report['locks']
    require(lock['contender']['process_exit_code']==4 and lock['contender']['output']['code']=='LOCK_BUSY'
            and lock['other_service']['process_exit_code']==0 and lock['holder']['process_exit_code']==93,'Lock or post-commit process proof differs.')
    require(lock['fresh_process_read']['output']['state']==lock['retry']['output']['state']
            and lock['retry']['output']['code']=='ALREADY_ACTIVE','Commit acknowledgement loss was not idempotent.')
    return report,plan


def main():
    logging.disable(logging.INFO)
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    runner=sub.add_parser('run');runner.add_argument('--plan',required=True)
    saved=sub.add_parser('review');saved.add_argument('--suite',required=True)
    args=parser.parse_args()
    if args.mode=='run':
        run_suite(args.plan)
    else:
        report,_=review(args.suite)
        print(json.dumps({'suite_sha256':args.suite,'code':'VERIFIED','plan_sha256':report['plan_sha256'],
                          'active':{r:v['output']['state']['active']['candidate']['release_id'] for r,v in report['final'].items()}}))


if __name__=='__main__':
    main()
