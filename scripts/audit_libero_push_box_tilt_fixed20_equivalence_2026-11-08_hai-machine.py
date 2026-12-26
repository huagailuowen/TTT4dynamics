#!/usr/bin/env python3
"""Exact-friction counterfactual rollouts and synchronous tilt-equivalence audit."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

REPO=Path(__file__).resolve().parents[1]
CONFIG=REPO/'configs/libero_push_box_tilt_fixed20_equivalence_audit_2026-11-08_hai-machine.json'


def read(path):return json.loads(path.read_text())


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False));temporary.replace(path)


def key(mu,aid):return f'{mu:.12g}_a{aid:02d}'


def base_module():
    spec=importlib.util.spec_from_file_location('tilt_equiv_fixed_base',REPO/'scripts/collect_libero_event80_fixed_actions_main120_mjpeg_2026-11-08_hai-machine.py')
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);return module


def launch(config,tilt,root,actual):
    root.mkdir(parents=True,exist_ok=False);write(root/'config_used.json',config)
    envs=read(actual/'environments.json');rows=read(actual/'episodes.json');lookup={};references=[]
    flat={env['equivalent_friction_mu']:env['environment_id'] for env in envs if abs(env['tilt_angle_deg'])<1e-12}
    for mu in sorted({env['equivalent_friction_mu'] for env in envs}):
        for aid in range(10):
            if mu in flat:
                index=flat[mu]*10+aid
                lookup[key(mu,aid)]={'kind':'existing_zero_tilt','episode_index':index}
            else:
                reference={'reference_id':len(references),'mu':mu,'action_id':aid}
                references.append(reference);lookup[key(mu,aid)]={'kind':'fresh_flat','reference_id':reference['reference_id']}
    jobs=[{'worker_id':i,'references':references[i::config['workers']],'session':f'pushbox_tilt20_audit_1108_w{i}'} for i in range(config['workers'])]
    write(root/'plan.json',{'references':references,'lookup':lookup,'workers':jobs,'actual_cases':len(rows),'started_at':time.time()})
    for job in jobs:
        command=shlex.join([str(REPO/'.venv/bin/python'),'-u',str(Path(__file__).resolve()),'--worker',str(job['worker_id'])])
        command='env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LIBERO_CONFIG_PATH='+shlex.quote(str(REPO/'configs/libero_runtime_2026-07-18_hai-machine'))+' '+command+' > '+shlex.quote(str(root/f"worker_{job['worker_id']}.log"))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',job['session'],'-c',str(REPO),command],check=True)
    status(root)


def status(root):
    plan=read(root/'plan.json');states=[]
    for job in plan['workers']:
        path=root/f"worker_{job['worker_id']}"
        state=read(path/'progress.json') if (path/'progress.json').is_file() else {'stage':'starting','episodes':0}
        state.update(worker_id=job['worker_id'],expected=len(job['references']))
        if (path/'failure.json').is_file():state['failure']=read(path/'failure.json')
        states.append(state)
    result={'stage':'ready_for_report' if all(s['stage']=='reference_complete' for s in states) else 'collecting_exact_flat_references',
            'references':sum(s.get('episodes',0) for s in states),'expected':len(plan['references']),'workers':states,'monitor_process':False}
    write(root/'progress.json',result);print(json.dumps(result),flush=True)


def worker(config,root,actual,wid):
    import numpy as np
    import pyarrow.parquet as pq
    module=base_module();job=next(w for w in read(root/'plan.json')['workers'] if w['worker_id']==wid)
    path=root/f'worker_{wid}';path.mkdir()
    settings=read(REPO/config['base_config'])

    class References(module.Collection):
        def __init__(self):
            self.settings,self.root=settings,path;self.started=time.time()
            self.source=module.driver.load(REPO/settings['source_collector']);self.base=self.source.base
            source=REPO/settings['source_dataset'];manifest=read(source/'manifest.json')
            self.config,self.old_rows=manifest['config'],manifest['episodes'];self.old_dataset=source/'hidden_straight_lerobot'
            self.push_start=int(self.config['prepare_config']['approach_steps'])+int(self.config['prepare_config']['descend_steps'])
            self.bddl=self.base.write_hidden_bddl(self.config,bddl_dir=path/'bddl',geometry_id='tilt_equivalence_flat_reference')
            self.templates=self.make_templates();self.rows=[];self.native=[];self.current_env=self.current_frame=None
            self.prepare_snapshot();self.install_native_contact_observer()
            self.prefix=read(actual/'prefix_reference.json')['raw_rgb_sha256']
            features={k:v for k,v in self.base.build_features(224).items() if v['dtype']!='video'}
            self.dataset=self.base.LeRobotDataset.create(repo_id=f'tilt_exact_flat_reference_worker{wid}',root=path/'flat_reference_lerobot',
                fps=20,features=features,use_videos=False,is_compute_episode_stats_image=False)

        def run(self):
            for reference in job['references']:
                packet=self.templates[reference['action_id']]
                env=self.base.LiberoPushBoxEnv(self.case(reference['mu'],packet),repo_root=REPO,seed=0)
                records=[];prefix_mismatch=[];self.native=[];index=int(self.dataset.meta.total_episodes)
                try:
                    env.reset();self.restore(env)
                    model=env.inner_env.sim.model
                    if not np.array_equal(model.opt.gravity,np.array([0.,0.,-9.81])):raise RuntimeError('The flat reference is not under vertical gravity')
                    self.target_ids={i for i in range(model.ngeom) if (model.geom_id2name(i) or '').startswith(env.case.box_name+'_')}
                    self.current_env=env
                    for frame,command in enumerate(packet['commands']):
                        obs=env._last_obs;state=self.base._obs_to_state(obs)
                        if frame<=65 and module.driver.digest(self.base._obs_to_images(obs)[0])!=self.prefix[frame]:prefix_mismatch.append(frame)
                        self.current_frame=frame
                        _,_,_,info=env.step(command)
                        row=copy.deepcopy(info['push_box']);row['frame_index']=frame;records.append(row)
                        action=self.base._env_action_to_fastwam_action(np.asarray(row['action'],dtype=np.float32))
                        if not np.array_equal(action,packet['recorded'][frame]):raise RuntimeError('Flat reference action differs')
                        self.dataset.add_frame({'observation.state':state,'action':action},task=self.base.prompt_for_case('observation','straight'),timestamp=frame/20.)
                    self.dataset.save_episode()
                finally:self.current_env=self.current_frame=None;env.close()
                stored=np.asarray(pq.read_table(self.dataset.root/self.dataset.meta.get_data_file_path(index),columns=['action'])['action'].to_pylist(),dtype=np.float32)
                if not np.array_equal(stored,packet['recorded']):raise RuntimeError('Stored reference action differs')
                hits=[hit for hit in self.native if hit['robot_contact']];bursts=[]
                for hit in hits:
                    if not bursts or hit['time_s']-bursts[-1][-1]['time_s']>.02:bursts.append([hit])
                    else:bursts[-1].append(hit)
                result={**reference,'episode_index':index,'A':packet['action']['A'],'recorded_action_sha256':module.driver.digest(stored),
                    'first_contact_frame':hits[0]['frame'] if hits else None,'contact_bursts':len(bursts),
                    'raw_prefix_mismatch_frames':prefix_mismatch,'initial_xyz':self.initial_box.tolist()}
                self.rows.append(result);write(path/f'diagnostics/episode_{index:06d}.json',records);write(path/'episodes.json',self.rows)
                self.base.write_dataset_metadata(self.dataset.root,{'purpose':'Exact equivalent-friction flat physics references; no duplicated videos','episodes':self.rows},self.rows)
                write(path/'progress.json',{'stage':'collecting_references','episodes':len(self.rows),'expected':len(job['references'])})
                print('FLAT_REFERENCE '+json.dumps(result),flush=True)
            write(path/'progress.json',{'stage':'reference_complete','episodes':len(self.rows),'expected':len(job['references'])})

    try:References().run()
    except BaseException as error:
        write(path/'failure.json',{'error':str(error),'traceback':traceback.format_exc()});write(path/'progress.json',{'stage':'failed','error':str(error)});raise


def report(config,root,actual):
    import csv
    import hashlib
    import numpy as np
    import pyarrow.parquet as pq
    from scipy.spatial.transform import Rotation
    plan=read(root/'plan.json');actual_rows=read(actual/'episodes.json');fresh={}
    for job in plan['workers']:
        path=root/f"worker_{job['worker_id']}"
        if read(path/'progress.json')['stage']!='reference_complete':raise RuntimeError('An exact flat-reference shard is incomplete')
        for row in read(path/'episodes.json'):fresh[row['reference_id']]=(path,row)
    initial=np.asarray(read(actual/'original_initial_pose.json')['xyz']);comparisons=[]
    def load(dataset,diagnostic,index):
        table=pq.read_table(dataset/f'data/chunk-000/episode_{index:06d}.parquet',columns=['observation.state','action'])
        return (np.asarray(table['observation.state'].to_pylist(),dtype=np.float64),
                np.asarray(table['action'].to_pylist(),dtype=np.float32),read(diagnostic))
    def fields(records):
        xyz=np.asarray([row['box_xyz'] for row in records]);vx=np.asarray([row['box_vxy'][0] for row in records]);n=len(vx)
        safe=(xyz[:,0]>-.45)&(xyz[:,0]<.45)&(np.abs(xyz[:,2]-initial[2])<.02)
        exits=np.flatnonzero(~safe);end=int(exits[0]) if len(exits) else n
        return xyz,vx,end
    def free_fit(xyz,vx,end,start,bursts):
        if bursts!=1:return None
        index=np.arange(len(vx)-1);vm=(vx[:-1]+vx[1:])/2;acc=np.diff(vx)/.05
        mask=(index>=start)&(index+1<end)&(index+1<105)&(vm>.05)&((xyz[1:,0]-initial[0])<=.5)
        if int(mask.sum())<config['free_decay_min_samples']:return None
        coefficient,intercept=np.polyfit(vm[mask],acc[mask],1)
        return {'velocity_coefficient':float(coefficient),'intercept':float(intercept),'vmin':float(vm[mask].min()),'vmax':float(vm[mask].max()),'samples':int(mask.sum())}
    for row in actual_rows:
        index=row['episode_index'];aid=row['action_id'];mu=row['equivalent_friction_mu'];lookup=plan['lookup'][key(mu,aid)]
        ast,actions,ar=load(actual/'main_camera_lerobot',actual/f'diagnostics/episode_{index:06d}.json',index)
        if lookup['kind']=='existing_zero_tilt':
            rid=lookup['episode_index'];reference=actual_rows[rid]
            rst,raction,rr=load(actual/'main_camera_lerobot',actual/f'diagnostics/episode_{rid:06d}.json',rid)
            prefix_match=True
        else:
            path,reference=fresh[lookup['reference_id']];rid=reference['episode_index']
            rst,raction,rr=load(path/'flat_reference_lerobot',path/f'diagnostics/episode_{rid:06d}.json',rid)
            prefix_match=not reference['raw_prefix_mismatch_frames']
        ax,av,aend=fields(ar);rx,rv,rend=fields(rr);n=min(len(ax),len(rx));indices=np.arange(n)
        mask=(indices>=config['window_start'])&(indices<config['window_end_exclusive'])&(indices<min(aend,rend))
        mask &= ((ax[:n,0]-initial[0])<=config['motion_window_m'])&((rx[:n,0]-initial[0])<=config['motion_window_m'])
        moving=mask&(np.maximum(np.abs(av[:n]),np.abs(rv[:n]))>.01)
        if not mask.any() or not moving.any():raise RuntimeError('There is no common visible moving interval')
        xerror=float(np.max(np.abs(ax[:n,0][mask]-rx[:n,0][mask])))
        vrmse=float(np.sqrt(np.mean((av[:n][moving]-rv[:n][moving])**2)))
        peak_a=float(np.max(av[:max(1,aend)]));peak_r=float(np.max(rv[:max(1,rend)]));peak_delta=abs(peak_a-peak_r)
        begin,end=config['window_start'],config['window_end_exclusive']
        eef=float(np.max(np.linalg.norm(ast[begin:end,:3]-rst[begin:end,:3],axis=1)))
        rotation=float(np.max((Rotation.from_rotvec(ast[begin:end,3:6]).inv()*Rotation.from_rotvec(rst[begin:end,3:6])).magnitude())*180/np.pi)
        contact_error=abs(row['first_contact_frame']-reference['first_contact_frame']) if row['first_contact_frame'] is not None and reference['first_contact_frame'] is not None else 999
        at_rest=bool(aend==120 and max(abs(v) for v in av[-10:])<.005)
        rt_rest=bool(rend==120 and max(abs(v) for v in rv[-10:])<.005)
        stop_error=abs(float(np.mean(ax[-5:,0])-np.mean(rx[-5:,0]))) if at_rest and rt_rest else None
        release=70+row['fixed_stop_offset']+1
        afit=free_fit(ax,av,aend,release,row['contact_bursts']);rfit=free_fit(rx,rv,rend,release,reference['contact_bursts'])
        decay_gap=None;decay_relative=None
        if afit and rfit:
            low=max(afit['vmin'],rfit['vmin']);high=min(afit['vmax'],rfit['vmax'])
            if high-low>.02:
                grid=np.linspace(low,high,8);aa=afit['intercept']+afit['velocity_coefficient']*grid;ra=rfit['intercept']+rfit['velocity_coefficient']*grid
                decay_gap=float(np.mean(np.abs(aa-ra)));decay_relative=decay_gap/max(.05,float(np.mean(np.abs(ra))))
        checks={'actions_exact':bool(np.array_equal(actions,raction)),'first65_raw_images_exact':prefix_match,
            'visible_position_within2cm':xerror<=config['strict_visible_x_error_m'],
            'moving_velocity_close':vrmse<=max(config['moving_velocity_rmse_abs_mps'],config['moving_velocity_rmse_relative']*peak_r),
            'launch_peak_close':peak_delta<=max(config['peak_velocity_error_abs_mps'],config['peak_velocity_error_relative']*peak_r),
            'eef_close':eef<=config['eef_error_max_m'],'eef_rotation_close':rotation<=config['eef_rotation_error_max_deg'],
            'contact_frame_close':contact_error<=config['contact_frame_error_max'],
            'same_contact_bursts':row['contact_bursts']==reference['contact_bursts']}
        legacy=dict(checks,visible_position_within2cm=xerror<=config['legacy_visible_x_error_m'])
        result={'episode_index':index,'environment_id':row['environment_id'],'action_id':aid,'A':row['A'],
            'base_mu':row['base_friction_mu'],'equivalent_mu':mu,'tilt_deg':row['tilt_angle_deg'],'reference_kind':lookup['kind'],
            'visible_x_max_error_m':xerror,'moving_velocity_rmse_mps':vrmse,'peak_actual_mps':peak_a,'peak_reference_mps':peak_r,
            'peak_error_mps':peak_delta,'eef_xyz_max_error_m':eef,'eef_rotation_max_error_deg':rotation,'contact_frame_error':contact_error,
            'actual_contact_bursts':row['contact_bursts'],'reference_contact_bursts':reference['contact_bursts'],
            'common_visible_frames':int(mask.sum()),'common_moving_frames':int(moving.sum()),'both_stopped_on_table':at_rest and rt_rest,
            'stopping_distance_error_m':stop_error,'same_speed_free_deceleration_gap_mps2':decay_gap,'same_speed_free_deceleration_relative_gap':decay_relative,
            'free_fit_actual':afit,'free_fit_reference':rfit,'checks':checks,'strict_pass':all(checks.values()),'legacy5cm_pass':all(legacy.values()),
            'failed_checks':[name for name,passed in checks.items() if not passed]}
        comparisons.append(result)
    write(root/'comparisons.json',comparisons)
    simple=[{k:v for k,v in row.items() if k not in ('checks','free_fit_actual','free_fit_reference')} for row in comparisons]
    with (root/'comparisons.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(simple[0]));writer.writeheader();writer.writerows(simple)
    tilted=[row for row in comparisons if abs(row['tilt_deg'])>1e-12]
    per_env=[]
    for eid in range(20):
        cases=[row for row in comparisons if row['environment_id']==eid]
        per_env.append({'environment_id':eid,'base_mu':cases[0]['base_mu'],'equivalent_mu':cases[0]['equivalent_mu'],'tilt_deg':cases[0]['tilt_deg'],
            'strict_pass':sum(row['strict_pass'] for row in cases),'legacy5cm_pass':sum(row['legacy5cm_pass'] for row in cases),
            'max_visible_x_error_cm':100*max(row['visible_x_max_error_m'] for row in cases),
            'max_moving_velocity_rmse_mps':max(row['moving_velocity_rmse_mps'] for row in cases)})
    worst=sorted(tilted,key=lambda r:r['visible_x_max_error_m'],reverse=True)[:10]
    summary={'actual_cases_audited':len(comparisons),'nonzero_tilt_cases':len(tilted),'fresh_exact_flat_references':len(plan['references']),
        'strict_pass_all':sum(row['strict_pass'] for row in comparisons),'strict_pass_nonzero_tilt':sum(row['strict_pass'] for row in tilted),
        'legacy5cm_pass_nonzero_tilt':sum(row['legacy5cm_pass'] for row in tilted),
        'nonzero_tilt_position_within2cm':sum(row['visible_x_max_error_m']<=.02 for row in tilted),
        'max_visible_x_error_cm':100*max(row['visible_x_max_error_m'] for row in tilted),
        'median_visible_x_error_cm':100*float(np.median([row['visible_x_max_error_m'] for row in tilted])),
        'max_moving_velocity_rmse_mps':max(row['moving_velocity_rmse_mps'] for row in tilted),
        'all_actions_exact':all(row['checks']['actions_exact'] for row in comparisons),'all_first65_raw_images_exact':all(row['checks']['first65_raw_images_exact'] for row in comparisons),
        'per_environment':per_env,'worst_cases':worst,'elapsed_seconds':time.time()-plan['started_at'],
        'claim':'Approximate forward sliding equivalence only. Exact actions and prefixes do not guarantee matching collision launch dynamics; inspect failed checks.'}
    write(root/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(1,2,figsize=(14,8))
    for axis,field,title,scale in ((axes[0],'visible_x_max_error_m','Visible displacement error (cm)',100),(axes[1],'moving_velocity_rmse_mps','Moving velocity RMSE (m/s)',1)):
        matrix=np.asarray([[next(row[field]*scale for row in comparisons if row['environment_id']==eid and row['action_id']==aid) for aid in range(10)] for eid in range(20)])
        image=axis.imshow(matrix,aspect='auto',cmap='YlOrRd');figure.colorbar(image,ax=axis);axis.set_title(title)
        axis.set_xticks(range(10),labels=['.08','.11','.14','.17','.21','.26','.32','.34','.36','.50']);axis.set_xlabel('Fixed action amplitude A');axis.set_ylabel('Tilt environment id')
    figure.tight_layout();figure.savefig(root/'equivalence_errors.png',dpi=150);plt.close(figure)
    # Annotate only metadata, never alter or filter the collected physics/videos.
    meta_path=actual/'main_camera_lerobot/meta/episodes.jsonl'
    with meta_path.open() as stream:metadata=[json.loads(line) for line in stream if line.strip()]
    audit_by_index={row['episode_index']:row for row in comparisons}
    for row in metadata:
        audit=audit_by_index[row['episode_index']]
        row.update(equivalence_strict_pass=audit['strict_pass'],equivalence_legacy5cm_pass=audit['legacy5cm_pass'],
                   equivalence_visible_x_error_m=audit['visible_x_max_error_m'],equivalence_moving_velocity_rmse_mps=audit['moving_velocity_rmse_mps'],
                   equivalence_failed_checks=audit['failed_checks'])
    temporary=meta_path.with_suffix('.jsonl.tmp')
    with temporary.open('w') as stream:
        for row in metadata:stream.write(json.dumps(row)+'\n')
    temporary.replace(meta_path)
    write(actual/'equivalence_audit.json',summary);write(actual/'main_camera_lerobot/meta/equivalence_audit.json',summary)
    collection=read(actual/'summary.json');collection['equivalence_audit']={k:v for k,v in summary.items() if k not in ('per_environment','worst_cases')};write(actual/'summary.json',collection)
    write(root/'progress.json',{'stage':'audit_complete','actual_cases_audited':len(comparisons)})
    print(json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--launch',action='store_true');choice.add_argument('--status',action='store_true');choice.add_argument('--report',action='store_true');choice.add_argument('--worker',type=int)
    args=parser.parse_args();config=read(CONFIG);tilt=read(REPO/config['tilt_config']);actual=REPO/tilt['output_root'];root=REPO/tilt['artifact_root']/'equivalence_audit'
    if args.launch:launch(config,tilt,root,actual)
    elif args.status:status(root)
    elif args.report:report(config,root,actual)
    else:worker(config,root,actual,args.worker)


if __name__=='__main__':main()
