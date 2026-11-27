"""Execute and review the isolated two-service serving rollback demonstration."""

import sys
sys.dont_write_bytecode=True

import argparse
import json
import logging
from pathlib import Path
import subprocess

import step11_rollback as r
from step4_preflight import canonical,file_sha,require,sha


def invoke(plan,role,mode,expected=0,crash=False):
    args=[sys.executable,str(Path(r.__file__)),mode,'--plan',plan,'--role',role]
    if crash:args.append('--proof-crash')
    result=subprocess.run(args,cwd=r.ROOT,capture_output=True,text=True,encoding='utf-8',timeout=180)
    values=[]
    for line in result.stdout.splitlines():
        try:values.append(json.loads(line))
        except json.JSONDecodeError:pass
    require(values and result.returncode==expected,'Unexpected controller result: '+result.stdout+result.stderr)
    print(role,mode,'exit',result.returncode,values[-1].get('code'),flush=True)
    return {'command':['python','step11_rollback.py',*args[2:]],'process_exit_code':result.returncode,
            'stdout':result.stdout,'stderr':result.stderr,'output':values[-1]}


def assert_predictions(rows,plan,role,kind,state):
    d=state['catalog'][kind]['descriptor']
    for index,row in enumerate(rows):
        require(row['index']==index and row['resolved']['release_id']==d['release_id'] and row['resolved']['image_id']==d['image_id'],
                'Request was not resolved from the expected active directory entry.')
        require(r.identity_ok(row['health'],d,healthy=True) and row['failure'] is None
                and r.monitor.classify(row['response'],plan['fixtures'][role]) is None,'Fresh active HTTP smoke/parity failed.')


def run(plan_key):
    pointer=r.STORE/'completed'/(plan_key+'.json')
    if pointer.exists():
        key=json.loads(pointer.read_bytes())['report_sha256'];review(key)
        print(json.dumps({'report_sha256':key,'code':'ALREADY_VERIFIED'}));return key
    plan=r.load_plan(plan_key);r.monitor.release.staging.check_preservation(plan['preservation'],live=True)
    build_key=r.build(plan_key);cases={};cleanup=None;error=None
    try:
        r.deploy(plan_key,build_key)
        for role in plan['config']['roles']:
            bootstrap=invoke(plan_key,role,'bootstrap')
            promoted=invoke(plan_key,role,'promote')
            state=promoted['output']['state']
            require(state['generation']==2 and state['active']['kind']=='candidate' and state['previous']['kind']=='baseline',
                    'Candidate promotion did not retain a real previous release.')
            require(state['active']['image_id']!=state['previous']['image_id'] and state['active']['model']==state['previous']['model'],
                    'Serving revisions must differ while native model identity remains unchanged.')
            healthy=r.observe_active(plan_key,role,plan['config']['post_promotion_requests'])
            assert_predictions(healthy,plan,role,'candidate',state)
            fault=invoke(plan_key,role,'fault')
            crash=role=='reranker'
            detector=invoke(plan_key,role,'detect',expected=94 if crash else 0,crash=crash)
            pending_read=invoke(plan_key,role,'status') if crash else None
            if crash:
                pending=pending_read['output']['state']
                require(pending['generation']==2 and pending['active']['kind']=='candidate' and pending['pending'] is not None
                        and pending['catalog']['candidate']['eligible'] is False,'Controller crash partially committed rollback.')
                recovered=invoke(plan_key,role,'rollback')
                require(recovered['output']['pid']!=detector['output']['pid'],'Rollback recovery did not use a new process.')
            else:recovered=detector
            restored_state=recovered['output']['state']
            restored=r.observe_active(plan_key,role,plan['config']['restored_requests'])
            assert_predictions(restored,plan,role,'baseline',restored_state)
            repeated=invoke(plan_key,role,'rollback')
            stale=invoke(plan_key,role,'promote',expected=6)
            final=invoke(plan_key,role,'status')
            require(restored_state==repeated['output']['state']==final['output']['state']
                    and repeated['output']['code']=='ALREADY_ROLLED_BACK' and stale['output']['code']=='RELEASE_QUARANTINED',
                    'Rollback repeat or stale promotion changed restored state.')
            cases[role]={'bootstrap':bootstrap,'promotion':promoted,'healthy_after_promotion':healthy,'fault':fault,
                         'detector':detector,'pending_after_process_exit':pending_read,'recovery':recovered,
                         'restored_predictions':restored,'repeat_rollback':repeated,'stale_promotion':stale,'final_read':final}
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc)
        raise
    finally:
        cleanup=r.cleanup(plan_key)
        r.record('cleanup',{'plan_sha256':plan_key,'cleanup':cleanup,'execution_error':error})
    r.monitor.release.staging.check_preservation(plan['preservation'],live=True)
    final={role:r.snapshot(plan_key,role) for role in plan['config']['roles']}
    with r.db(plan_key,True) as conn:
        integrity=conn.execute('PRAGMA integrity_check').fetchone()[0]
    report={'version':plan['version'],'plan_sha256':plan_key,'build_sha256':build_key,'completed_at_utc':r.now(),
            'cases':cases,'final_states':final,'cleanup':cleanup,'sqlite_integrity':integrity,
            'historical_model_quality':plan['historical_model_quality'],
            'preservation':'Main Step9 release directory, old sources/evidence/models, MLflow records and pre-existing containers unchanged.',
            'scope':plan['config']['scope']}
    key=r.record('reports',report);review(key)
    r.monitor.release.staging.write_once(pointer,canonical({'report_sha256':key}))
    print(json.dumps({'report_sha256':key,'plan_sha256':plan_key,'restored':{role:s['active']['image_id'] for role,s in final.items()}}),flush=True)
    return key


def check_gate(gate,plan,role,d):
    require(gate['decision']=='PASS' and r.identity_ok(gate['health'],d,healthy=True),'Native identity/gate differs.')
    require(len(gate['predictions'])==plan['config']['gate_requests'],'Golden gate count differs.')
    for row in gate['predictions']:
        require(row['failure'] is None and r.monitor.classify(row['response'],plan['fixtures'][role]) is None,'Golden native scores differ.')
    require(gate['invalid_input']['status']==422 and gate['invalid_input']['json']=={'code':'INPUT_CONTRACT_INVALID'},'Native schema delegation differs.')


def review(key):
    report=r.read('reports',key);plan=r.load_plan(report['plan_sha256']);built=r.read('builds',report['build_sha256'])
    require(built['plan_sha256']==report['plan_sha256'] and report['sqlite_integrity']=='ok','Build lineage/integrity differs.')
    require(report['historical_model_quality']==plan['historical_model_quality'],'Historical model quality was altered.')
    for name,digest in built['logs'].items():require(file_sha(r.ROOT/name)==digest,'Build log changed.')
    for role,image in built['images'].items():
        context=r.STORE/'contexts'/image['recipe_sha256']
        require({p.name:file_sha(p) for p in context.iterdir() if p.is_file()}==image['files_sha256']
                and file_sha(context/'manifest.json')==image['recipe_sha256'],'Frozen proxy context differs.')
        require(image['layers'][:len(plan['parent_layers'][role])]==plan['parent_layers'][role]
                and len(image['layers'])>len(plan['parent_layers'][role]),'Actual derived-image parent layers differ.')
    for role,case in report['cases'].items():
        final=report['final_states'][role];baseline=final['catalog']['baseline']['descriptor'];candidate=final['catalog']['candidate']['descriptor']
        require(final==case['final_read']['output']['state']==case['repeat_rollback']['output']['state']
                and final['generation']==3 and final['active']==baseline and final['previous'] is None and final['pending'] is None,
                'Restored durable state differs.')
        require(final['catalog']['candidate']['eligible'] is False and final['catalog']['candidate']['quarantine'] is not None
                and [h['action'] for h in final['history']]==['BOOTSTRAP','PROMOTE','ROLLBACK'],'Candidate quarantine/history differs.')
        require(baseline['image_id']==plan['config']['parents'][role] and candidate['image_id']==built['images'][role]['image_id']
                and baseline['image_id']!=candidate['image_id'] and baseline['model']==candidate['model']
                and baseline['model']['version']=='1','Serving/model version distinction differs.')
        for h,d in zip(final['history'][:2],(baseline,candidate)):check_gate(h['evidence'],plan,role,d)
        check_gate(final['history'][2]['evidence']['target_gate'],plan,role,baseline)
        marker=case['fault']['output']['marker'];promoted_at=final['history'][1]['at_utc']
        require(marker['demo'] is True and marker['recipe_sha256']==candidate['recipe_sha256']
                and marker['enabled_at_utc']>promoted_at and marker['promoted_release_id']==candidate['release_id'],
                'Fault marker was not enabled after real promotion.')
        trigger_key=final['catalog']['candidate']['quarantine']['trigger_sha256'];trigger=r.read('triggers',trigger_key)
        require(trigger['plan_sha256']==report['plan_sha256'] and trigger['failed']==trigger['attempted']==3
                and trigger['error_rate']==1.0 and trigger['failed_release_id']==candidate['release_id'],'Detector evidence differs.')
        expected={'code':'CONTROLLED_SERVING_REGRESSION','demo':True,'serving_revision':candidate['recipe_sha256']}
        for row in trigger['requests']:
            require(row['resolved']['release_id']==candidate['release_id'] and row['response']['status']==503
                    and row['response']['json']==expected and row['response']['started_at_utc']>marker['enabled_at_utc'],
                    'Actual post-promotion failing requests differ.')
        assert_predictions(case['healthy_after_promotion'],plan,role,'candidate',final)
        assert_predictions(case['restored_predictions'],plan,role,'baseline',final)
        require(len(case['restored_predictions'])==plan['config']['restored_requests']
                and case['repeat_rollback']['output']['code']=='ALREADY_ROLLED_BACK'
                and case['stale_promotion']['process_exit_code']==6 and case['stale_promotion']['output']['code']=='RELEASE_QUARANTINED',
                'Repeat rollback/stale promotion proof differs.')
        if role=='reranker':
            pending=case['pending_after_process_exit']['output']['state']
            require(case['detector']['process_exit_code']==94 and pending['generation']==2 and pending['pending'] is not None
                    and len(pending['history'])==2 and case['recovery']['process_exit_code']==0
                    and case['recovery']['output']['pid']!=case['detector']['output']['pid'],'Real controller restart proof differs.')
        else:require(case['detector']['process_exit_code']==0 and case['detector']['output']['code']=='ROLLED_BACK','Detector did not invoke rollback.')
    cleanup=report['cleanup'];require(len(cleanup['containers'])==4 and all(not c['running'] and not c['port_open'] for c in cleanup['containers']),
                                     'Owned demo cleanup differs.')
    for name,digest in cleanup['logs_sha256'].items():require(file_sha(r.ROOT/name)==digest,'Native/proxy runtime log changed.')
    return report,plan


def main():
    logging.disable(logging.INFO);parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    runner=sub.add_parser('run');runner.add_argument('--plan',required=True)
    saved=sub.add_parser('review');saved.add_argument('--report',required=True);args=parser.parse_args()
    if args.mode=='run':run(args.plan)
    else:
        report,_=review(args.report)
        print(json.dumps({'report_sha256':args.report,'code':'VERIFIED','restored':{role:{'generation':s['generation'],'image_id':s['active']['image_id'],
                          'model_version':s['active']['model']['version'],'candidate_eligible':s['catalog']['candidate']['eligible']} for role,s in report['final_states'].items()}}))


if __name__=='__main__':main()
