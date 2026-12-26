#!/usr/bin/env python3
"""Resolve strong-action tilt differences at native contact steps and test interventions."""
from __future__ import annotations

import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')

import mujoco
import numpy as np
import pyarrow.parquet as pq

REPO=Path(__file__).resolve().parents[1]
CONFIG=REPO/'configs/libero_tilt_contact_consistency_2026-11-08_hai-machine.json'
SOURCE=REPO/'scripts/collect_libero_event80_fixed_actions_main120_mjpeg_2026-11-08_hai-machine.py'
spec=importlib.util.spec_from_file_location('contact_consistency_fixed_base',SOURCE)
fixed=importlib.util.module_from_spec(spec);sys.modules[spec.name]=fixed;spec.loader.exec_module(fixed)
write=fixed.driver.write


class Study(fixed.Collection):
    def __init__(self,settings,root,study):
        self.settings,self.root,self.study=settings,root,study;self.started=time.time()
        self.source=fixed.driver.load(REPO/settings['source_collector']);self.base=self.source.base
        source=REPO/settings['source_dataset'];manifest=json.loads((source/'manifest.json').read_text())
        self.config,self.old_rows=manifest['config'],manifest['episodes'];self.old_dataset=source/'hidden_straight_lerobot'
        self.push_start=int(self.config['prepare_config']['approach_steps'])+int(self.config['prepare_config']['descend_steps'])
        self.bddl=self.base.write_hidden_bddl(self.config,bddl_dir=root/'bddl',geometry_id='native_contact_consistency')
        self.templates=self.make_templates();self.rows=[];self.current_env=self.current_frame=None
        self.prepare_snapshot()
        features={k:v for k,v in self.base.build_features(224).items() if v['dtype']!='video'}
        self.dataset=self.base.LeRobotDataset.create(repo_id='tilt_collision_consistency_experiment_hai_machine',root=root/'experiment_trace_lerobot',
            fps=20,features=features,use_videos=False,is_compute_episode_stats_image=False)
        self.active=None;self.native=[];self.native_index=0;self.results=[];self.captures={};self.interventions=[]
        self.actual_root=REPO/study['tilt_dataset'];self.actual_rows=json.loads((self.actual_root/'episodes.json').read_text())
        self.envs=json.loads((self.actual_root/'environments.json').read_text())
        self.audit=json.loads((REPO/study['tilt_audit']/'comparisons.json').read_text())
        self.install_hooks()

    def install_hooks(self):
        from robosuite.utils.binding_utils import MjSim
        owner=self;original=MjSim.step

        def observed(sim,with_udd=True):
            if owner.current_env is None or owner.current_env.inner_env.sim is not sim or owner.current_frame is None:
                return original(sim,with_udd)
            env=owner.current_env;mode=owner.active['protocol'];k=owner.native_index;frame=owner.current_frame
            reference=owner.active.get('reference');switch=owner.active.get('switch_index')
            if mode=='matched_contact_then_tilt' and k==switch:
                before_qpos,before_qvel=sim.data.qpos.copy(),sim.data.qvel.copy()
                ids=sorted(owner.target_ids|owner.table_ids)
                sim.model.geom_friction[ids,0]=owner.environment['base_friction_mu']
                env.case=env.case.with_friction(owner.environment['base_friction_mu'],case_id=env.case.case_id)
                owner.interventions.append({'kind':mode,'native_index':k,'time_s':float(sim.data.time),'state_overwritten':False})
                if not np.array_equal(before_qpos,sim.data.qpos) or not np.array_equal(before_qvel,sim.data.qvel):raise RuntimeError('Parameter-only intervention changed state')
            if mode=='precontact_state_match' and k==switch:
                target=reference[k];old_qpos=sim.data.qpos[owner.qpos_slice].copy();old_qvel=sim.data.qvel[owner.qvel_slice].copy()
                sim.data.qpos[owner.qpos_slice]=target['pre_qpos']
                sim.data.qvel[owner.qvel_slice]=target['pre_qvel']
                sim.data.qacc_warmstart[owner.qvel_slice]=target['pre_warmstart']
                owner.interventions.append({'kind':mode,'native_index':k,'position_state_delta':(sim.data.qpos[owner.qpos_slice]-old_qpos).tolist(),
                    'velocity_state_delta':(sim.data.qvel[owner.qvel_slice]-old_qvel).tolist(),'state_overwritten':True})
            if mode=='release_velocity_match' and k==switch:
                target=np.asarray(reference[k]['pre_qvel']);old=sim.data.qvel[owner.qvel_slice].copy()
                sim.data.qvel[owner.qvel_slice]=target
                owner.interventions.append({'kind':mode,'native_index':k,'velocity_delta':(target-old).tolist(),
                    'equivalent_linear_impulse_Ns':(owner.mass*(target[:3]-old[:3])).tolist(),
                    'translational_energy_change_J':float(.5*owner.mass*(target[:3]@target[:3]-old[:3]@old[:3])),
                    'pose_overwritten':False,'state_overwritten':True})
            tilted=mode in ('native_tilt','precontact_state_match','release_velocity_match') or (mode=='matched_contact_then_tilt' and k>=switch)
            force=owner.mass*(np.asarray(owner.environment['gravity_vector_mps2'])-np.array([0.,0.,-9.81])) if tilted and frame>=owner.study['gravity_activation_frame'] else np.zeros(3)
            sim.data.xfrc_applied[owner.body,:3]=force;sim.data.xfrc_applied[owner.body,3:]=0.
            capture=owner.study['native_capture_first_frame']<=frame<=owner.study['native_capture_last_frame']
            if capture:
                pre_qpos=sim.data.qpos[owner.qpos_slice].copy();pre_qvel=sim.data.qvel[owner.qvel_slice].copy()
                pre_warm=sim.data.qacc_warmstart[owner.qvel_slice].copy();pre_time=float(sim.data.time)
                eef_xyz=np.asarray(sim.data.site_xpos[owner.eef_site]).copy()
                jac=np.zeros((3,sim.model.nv));mujoco.mj_jacSite(sim.model._model,sim.data._data,jac,None,owner.eef_site)
                eef_velocity=jac@sim.data.qvel
            result=original(sim,with_udd)
            if capture:
                contacts=[];table_force=np.zeros(3);robot_force=np.zeros(3);table_normal=0.;robot_active=False
                for i in range(int(sim.data.ncon)):
                    c=sim.data.contact[i];g1,g2=int(c.geom1),int(c.geom2)
                    if not ({g1,g2}&owner.target_ids):continue
                    names=[sim.model.geom_id2name(g) or '' for g in (g1,g2)]
                    table=any(g in owner.table_ids for g in (g1,g2));robot=any(any(word in n.lower() for word in ('robot','gripper','finger')) for n in names)
                    f=np.zeros(6);mujoco.mj_contactForce(sim.model._model,sim.data._data,i,f)
                    # MuJoCo's contact force points geom1 -> geom2. Convert to
                    # world coordinates and take the force on the target geom.
                    world=np.asarray(c.frame).reshape(3,3).T@f[:3]
                    if g1 in owner.target_ids:world=-world
                    active=float(f[0])>=owner.study['active_robot_contact_normal_force_threshold_N']
                    if table:table_force+=world;table_normal+=float(f[0])
                    if robot:robot_force+=world;robot_active=robot_active or active
                    if table or robot:
                        contacts.append({'names':names,'table':table,'robot':robot,'force_world_on_target_N':world.tolist(),
                            'normal_force_N':float(f[0]),'friction':np.asarray(c.friction).tolist(),
                            'position_world':np.asarray(c.pos).tolist(),'normal_world':np.asarray(c.frame).reshape(3,3)[0].tolist(),
                            'distance_m':float(c.dist),'condim':int(c.dim),'active_normal_force':active})
                owner.native.append({'native_index':k,'frame':frame,'pre_time_s':pre_time,'time_s':float(sim.data.time),
                    'pre_qpos':pre_qpos.tolist(),'pre_qvel':pre_qvel.tolist(),'pre_warmstart':pre_warm.tolist(),
                    'post_qpos':sim.data.qpos[owner.qpos_slice].copy().tolist(),'post_qvel':sim.data.qvel[owner.qvel_slice].copy().tolist(),
                    'eef_xyz':eef_xyz.tolist(),'eef_velocity_mps':eef_velocity.tolist(),'table_force_world_N':table_force.tolist(),
                    'table_normal_N':table_normal,'robot_force_world_N':robot_force.tolist(),'external_force_world_N':force.tolist(),
                    'passive_x_N':float(sim.data.qfrc_passive[owner.qvel_slice.start]),'robot_active':robot_active,'contacts':contacts})
            owner.native_index+=1
            return result

        MjSim.step=observed;self.original_native_step=original;self.simulator_class=MjSim

    def rollout(self,environment,aid,protocol,reference=None,switch_index=None):
        packet=self.templates[aid];mu=environment['equivalent_friction_mu'] if protocol in ('flat_reference','matched_contact_then_tilt') else environment['base_friction_mu']
        env=self.base.LiberoPushBoxEnv(self.case(mu,packet),repo_root=REPO,seed=0)
        self.environment=environment;self.active={'protocol':protocol,'reference':reference,'switch_index':switch_index}
        self.native=[];self.native_index=0;self.interventions=[];records=[];index=int(self.dataset.meta.total_episodes)
        try:
            env.reset();self.restore(env);sim=env.inner_env.sim;model=sim.model
            obj=env.inner_env.get_object(env.case.box_name);joint=model.joint_name2id(obj.joints[-1])
            qadr=int(model.jnt_qposadr[joint]);vadr=int(model.jnt_dofadr[joint]);self.qpos_slice=slice(qadr,qadr+7);self.qvel_slice=slice(vadr,vadr+6)
            self.body=model.body_name2id(obj.root_body);self.mass=float(model.body_mass[self.body]);self.dt=float(model.opt.timestep)
            self.target_ids={i for i in range(model.ngeom) if (model.geom_id2name(i) or '').startswith(env.case.box_name+'_')}
            self.table_ids={i for i in range(model.ngeom) if model.geom_id2name(i) in ('table_collision','main_table_collision')}
            site=env.inner_env.robots[0].eef_site_id;self.eef_site=int(next(iter(site.values())) if isinstance(site,dict) else site)
            self.current_env=env
            physical={'mass_kg':self.mass,'native_dt_s':self.dt,'integrator':int(model.opt.integrator),'body_ipos':np.asarray(model.body_ipos[self.body]).tolist(),
                      'body_inertia':np.asarray(model.body_inertia[self.body]).tolist(),'dof_damping':np.asarray(model.dof_damping[self.qvel_slice]).tolist()}
            for frame,command in enumerate(packet['commands']):
                obs=env._last_obs;state=self.base._obs_to_state(obs);self.current_frame=frame
                _,_,_,info=env.step(command);record=copy.deepcopy(info['push_box']);record['frame_index']=frame;records.append(record)
                action=self.base._env_action_to_fastwam_action(np.asarray(record['action'],dtype=np.float32))
                if not np.array_equal(action,packet['recorded'][frame]):raise RuntimeError('Action program changed')
                self.dataset.add_frame({'observation.state':state,'action':action},task=self.base.prompt_for_case('observation','straight'),timestamp=frame/20.)
            self.dataset.save_episode()
        finally:self.current_env=self.current_frame=None;env.close()
        active=[r for r in self.native if r['robot_active']]
        if not active:raise RuntimeError('No active-force collision was measured')
        first=active[0]['native_index'];primary=[active[0]]
        for row in active[1:]:
            if row['native_index']-primary[-1]['native_index']>3:break
            primary.append(row)
        last=primary[-1]['native_index'];quiet=max(1,int(np.ceil(self.study['release_confirmation_s']/self.dt)))
        result={'episode_index':index,'environment_id':environment['environment_id'],'action_id':aid,'A':packet['action']['A'],
            'protocol':protocol,'physical':physical,'first_contact_native_index':first,'last_primary_contact_native_index':last,
            'release_switch_native_index':last+quiet+1,'native_first_contact_time_s':active[0]['pre_time_s'],
            'primary_contact_duration_s':(last-first+1)*self.dt,'post_primary_active_contact_samples':sum(r['native_index']>last+quiet for r in active),
            'interventions':self.interventions,'native':self.native,'records':records,'recorded_action_sha256':packet['recorded_action_sha256']}
        if protocol=='native_tilt':
            existing=json.loads((self.actual_root/f"diagnostics/episode_{environment['environment_id']*10+aid:06d}.json").read_text())
            error=max(float(np.max(np.abs(np.asarray([r['box_xyz'] for r in records])-np.asarray([r['box_xyz'] for r in existing])))),
                      float(np.max(np.abs(np.asarray([r['box_vxy'] for r in records])-np.asarray([r['box_vxy'] for r in existing])))))
            result['existing_rollout_fidelity_max_error']=error
            if error>1e-7:raise RuntimeError(f'Native instrumentation changed the original rollout: {error}')
        self.rows.append({k:v for k,v in result.items() if k not in ('native','records')})
        self.base.write_dataset_metadata(self.dataset.root,{'purpose':self.study['purpose'],'config':self.study,'episodes':self.rows},self.rows)
        write(self.root/f'rollouts/env{environment["environment_id"]:02d}_a{aid:02d}_{protocol}.json',result)
        write(self.root/'episodes.json',self.rows);write(self.root/'progress.json',{'stage':'running_contact_experiments','episodes':len(self.rows),'expected':20})
        print('CONTACT_ROLLOUT '+json.dumps({k:result[k] for k in ('environment_id','A','protocol','first_contact_native_index','last_primary_contact_native_index','primary_contact_duration_s')}),flush=True)
        return result

    def comparison(self,reference,actual):
        a=np.asarray([r['box_xyz'] for r in actual['records']]);b=np.asarray([r['box_xyz'] for r in reference['records']])
        av=np.asarray([r['box_vxy'][0] for r in actual['records']]);bv=np.asarray([r['box_vxy'][0] for r in reference['records']]);indices=np.arange(120)
        def safe_end(x):
            ok=(x[:,0]>-.45)&(x[:,0]<.45)&(np.abs(x[:,2]-self.initial_box[2])<.02);bad=np.flatnonzero(~ok)
            return int(bad[0]) if len(bad) else 120
        ae,be=safe_end(a),safe_end(b)
        visible=(indices>=65)&(indices<105)&(indices<min(ae,be))&((a[:,0]-self.initial_box[0])<=.5)&((b[:,0]-self.initial_box[0])<=.5)
        moving=visible&(np.maximum(np.abs(av),np.abs(bv))>.01)
        both_stopped=ae==120 and be==120 and max(abs(v) for v in av[-10:])<.005 and max(abs(v) for v in bv[-10:])<.005
        return {'environment_id':actual['environment_id'],'A':actual['A'],'protocol':actual['protocol'],
            'visible_x_error_cm':100*float(np.max(np.abs(a[visible,0]-b[visible,0]))),
            'moving_velocity_rmse_mps':float(np.sqrt(np.mean((av[moving]-bv[moving])**2))),
            'sampled_peak_vx_mps':float(av[:ae].max()),'reference_sampled_peak_vx_mps':float(bv[:be].max()),
            'stopping_distance_signed_error_cm':100*float(a[-5:,0].mean()-b[-5:,0].mean()) if both_stopped else None,
            'has_state_override':bool(actual['interventions'] and any(x.get('state_overwritten') for x in actual['interventions'])),
            'post_primary_active_contact_samples':actual['post_primary_active_contact_samples']}

    def impulse_comparison(self,reference,actual):
        start=min(reference['first_contact_native_index'],actual['first_contact_native_index'])
        end=max(reference['release_switch_native_index'],actual['release_switch_native_index'])
        results=[]
        for value in (reference,actual):
            rows=[r for r in value['native'] if start<=r['native_index']<end];dt=value['physical']['native_dt_s'];mass=value['physical']['mass_kg']
            first=next(r for r in rows if r['robot_active'])
            normals=[c for c in first['contacts'] if c['robot'] and c['active_normal_force']]
            robot=np.sum([r['robot_force_world_N'] for r in rows],axis=0)*dt
            table=np.sum([r['table_force_world_N'] for r in rows],axis=0)*dt
            external=np.sum([r['external_force_world_N'] for r in rows],axis=0)*dt
            passive=dt*sum(r['passive_x_N'] for r in rows)
            momentum=mass*(rows[-1]['post_qvel'][0]-rows[0]['pre_qvel'][0])
            results.append({'protocol':value['protocol'],'mass_kg':mass,'native_dt_s':dt,'common_window_native_steps':len(rows),
                'first_contact_native_index':value['first_contact_native_index'],'contact_duration_ms':1000*value['primary_contact_duration_s'],
                'incoming_eef_velocity_mps':first['eef_velocity_mps'],'incoming_object_velocity_mps':first['pre_qvel'][:3],
                'contact_points':normals,'robot_impulse_world_Ns':robot.tolist(),'table_impulse_world_Ns':table.tolist(),
                'tilt_impulse_world_Ns':external.tolist(),'passive_x_impulse_Ns':passive,'measured_delta_px_Ns':momentum,
                'longitudinal_impulse_balance_residual_Ns':float(momentum-robot[0]-table[0]-external[0]-passive),
                'table_normal_peak_over_mg':max(r['table_normal_N'] for r in rows)/(mass*9.81),
                'native_peak_vx_mps':max(r['post_qvel'][0] for r in rows),'common_window_release_vx_mps':rows[-1]['post_qvel'][0]})
        return {'environment_id':actual['environment_id'],'A':actual['A'],'reference':results[0],'native_tilt':results[1]}

    def run(self):
        comparisons=[];impulses=[]
        try:
            for case in self.study['cases']:
                env=self.envs[case['environment_id']];aid=case['action_id']
                flat=self.rollout(env,aid,'flat_reference');native=self.rollout(env,aid,'native_tilt')
                by_index={r['native_index']:r for r in flat['native']}
                matched=self.rollout(env,aid,'matched_contact_then_tilt',by_index,flat['release_switch_native_index'])
                comparisons.extend((self.comparison(flat,native),self.comparison(flat,matched)))
                impulses.append(self.impulse_comparison(flat,native))
                if case==self.study['extra_intervention_case']:
                    pre=self.rollout(env,aid,'precontact_state_match',by_index,flat['first_contact_native_index'])
                    common_release=max(flat['release_switch_native_index'],native['release_switch_native_index'])
                    velocity=self.rollout(env,aid,'release_velocity_match',by_index,common_release)
                    comparisons.extend((self.comparison(flat,pre),self.comparison(flat,velocity)))
                write(self.root/'comparisons.json',comparisons);write(self.root/'impulse_comparisons.json',impulses)
            if len(self.rows)!=self.study['expected_rollouts']:raise RuntimeError('Incomplete collision experiment')
            self.distributions()
            summary={'experiment_only':True,'formal_collection_authorized':False,'rollouts':len(self.rows),'cases':len(self.study['cases']),
                'all_action_arrays_unchanged':True,'all_original_native_tilt_rollouts_reproduced':True,
                'comparisons':comparisons,'impulse_comparisons':impulses,'elapsed_seconds':time.time()-self.started}
            write(self.root/'summary.json',summary);write(self.root/'progress.json',{'stage':'complete','episodes':len(self.rows)})
            print('CONTACT_STUDY_COMPLETE '+json.dumps(summary),flush=True)
        finally:self.simulator_class.step=self.original_native_step

    def distributions(self):
        rows=[r for r in self.audit if abs(r['tilt_deg'])>1e-12];bad=[r for r in rows if not r['strict_pass']]
        bins=[0,.5,1,2,3,5,float('inf')]
        def group(values):
            return {'count':len(values),'bins_cm':['[0,0.5)','[0.5,1)','[1,2)','[2,3)','[3,5)','>=5'],
                'counts':np.histogram(values,bins=bins)[0].tolist(),
                'percentiles_p25_p50_p75_p90_p95_p99_max':np.percentile(values,[25,50,75,90,95,99,100]).tolist()}
        stopped=[r for r in rows if r['stopping_distance_error_m'] is not None]
        report={'visible_metric':'Maximum synchronous X error in frames65:105 while both trajectories are on the table and within first50cm; not stopping-distance error.',
            'visible_all160':group([r['visible_x_max_error_m']*100 for r in rows]),'visible_failed23':group([r['visible_x_max_error_m']*100 for r in bad]),
            'stopping_metric':'Final stopping distance only when both actually stopped on table within the recorded120 frames.',
            'stopping_both_stopped':group([r['stopping_distance_error_m']*100 for r in stopped]),'stopping_censored_cases':len(rows)-len(stopped)}
        write(self.root/'displacement_error_distribution.json',report)


def main():
    study=json.loads(CONFIG.read_text());settings=json.loads((REPO/study['base_config']).read_text());root=REPO/study['output_root']
    if root.exists():raise FileExistsError(root)
    root.mkdir(parents=True);write(root/'config_used.json',study)
    try:Study(settings,root,study).run()
    except BaseException as error:
        write(root/'failure.json',{'error':str(error),'traceback':traceback.format_exc()});write(root/'progress.json',{'stage':'failed','error':str(error)});raise


if __name__=='__main__':main()
