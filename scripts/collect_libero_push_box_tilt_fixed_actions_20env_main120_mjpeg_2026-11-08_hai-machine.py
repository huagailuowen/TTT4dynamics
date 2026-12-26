#!/usr/bin/env python3
"""Four fixed-action tilt collectors, independent rest gates, and explicit merge."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import traceback

REPO=Path(__file__).resolve().parents[1]
CONFIG=REPO/'configs/libero_push_box_tilt_fixed_actions_20env_main120_mjpeg_2026-11-08_hai-machine.json'
CAMERA='observation.images.image'


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False))
    temporary.replace(path)


def environments(config):
    old=read(REPO/config['source_15env_config'])
    if config['environment_blocks'][:3]!=old['environment_blocks']:
        raise RuntimeError('The original fifteen environment definitions changed')
    result=[];g=config['gravity_magnitude_mps2']
    for block in config['environment_blocks']:
        mu=float(block['base_mu'])
        for effective in block['effective_mu']:
            theta=math.atan(mu)-math.asin(float(effective)/math.sqrt(1+mu*mu))
            if abs(theta)<1e-12:theta=0.0
            if not 0<float(effective)<=.2 or abs(math.tan(theta))>=mu:
                raise RuntimeError('A tilt violates the approved non-sliding range')
            result.append({'environment_id':len(result),'base_friction_mu':mu,'friction_mu':mu,
                'equivalent_friction_mu':float(effective),'tilt_angle_deg':math.degrees(theta),
                'gravity_vector_mps2':[g*math.sin(theta),0.0,-g*math.cos(theta)],
                'gravity_activation_frame':config['gravity_activation_frame'],
                'gravity_application_scope':config['gravity_application_scope'],
                'static_slope_ratio':abs(math.tan(theta))/mu})
    if len(result)!=20:raise RuntimeError('Expected exactly twenty environments')
    return result


def base_module():
    path=REPO/'scripts/collect_libero_event80_fixed_actions_main120_mjpeg_2026-11-08_hai-machine.py'
    spec=importlib.util.spec_from_file_location('tilt20_fixed_action_base',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def launch(config,root,artifacts,envs):
    root.mkdir(parents=True,exist_ok=False);artifacts.mkdir(parents=True,exist_ok=False)
    write(root/'config_used.json',config);write(root/'environments.json',envs)
    jobs=[]
    for wid in range(config['workers']):
        ids=list(range(wid*5,(wid+1)*5))
        jobs.append({'worker_id':wid,'environment_ids':ids,'session':f'pushbox_tilt20_fixed_1108_w{wid}'})
    write(root/'plan.json',jobs)
    for job in jobs:
        command=shlex.join([str(REPO/'.venv/bin/python'),'-u',str(Path(__file__).resolve()),'--worker',str(job['worker_id'])])
        command='env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LIBERO_CONFIG_PATH='+shlex.quote(str(REPO/'configs/libero_runtime_2026-07-18_hai-machine'))+' '+command+' > '+shlex.quote(str(artifacts/f"worker_{job['worker_id']}.log"))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',job['session'],'-c',str(REPO),command],check=True)
    status(config,root)


def status(config,root):
    states=[]
    for job in read(root/'plan.json'):
        path=root/f"worker_shards/worker_{job['worker_id']}"
        state=read(path/'progress.json') if (path/'progress.json').is_file() else {'stage':'starting','episodes':0,'static_probes_passed':0}
        state['worker_id']=job['worker_id']
        if (path/'failure.json').is_file():state['failure']=read(path/'failure.json')
        states.append(state)
    complete=all(state['stage']=='worker_complete' for state in states)
    failed=any(state.get('failure') for state in states)
    report={'stage':'failed' if failed else 'ready_to_merge' if complete else 'collecting_tilt',
            'episodes':sum(state.get('episodes',0) for state in states),'expected':200,
            'static_probes_passed':sum(state.get('static_probes_passed',0) for state in states),
            'workers':states,'formal_collection_authorized':True,'monitor_process':False}
    write(root/'progress.json',report);print(json.dumps(report),flush=True)


def worker(config,root,artifacts,envs,wid):
    import numpy as np
    module=base_module()
    job=next(job for job in read(root/'plan.json') if job['worker_id']==wid)
    path=root/f'worker_shards/worker_{wid}';path.mkdir(parents=True)
    trace=artifacts/f'worker_{wid}';trace.mkdir()
    settings=read(REPO/config['base_config'])
    settings.update(purpose=config['purpose'],dataset_type='tilt_fixed20_main120_mjpeg',
                    dataset_name=f'push_box_tilt_fixed20_worker{wid}_hai_machine',output_root=str(path),tilt_config=config)

    class TiltCollection(module.Collection):
        def __init__(self):
            self.static_checks=[];self.active_environment=None
            super().__init__(settings,path)
            original_env=self.base.LiberoPushBoxEnv;owner=self

            class TiltEnv(original_env):
                def step(env,action=None):
                    frame=owner.current_frame
                    active=owner.current_env is env and owner.active_environment is not None and frame is not None
                    if active and frame>=config['gravity_activation_frame']:
                        sim=env.inner_env.sim
                        if not hasattr(env,'_tilt20_body'):
                            obj=env.inner_env.get_object(env.case.box_name)
                            env._tilt20_body=sim.model.body_name2id(obj.root_body)
                        body=env._tilt20_body
                        gravity=np.asarray(owner.active_environment['gravity_vector_mps2'])
                        flat=np.array([0.,0.,-config['gravity_magnitude_mps2']])
                        force=float(sim.model.body_mass[body])*(gravity-flat)
                        if frame==config['gravity_activation_frame']:
                            qpos,qvel,oldtime=sim.data.qpos.copy(),sim.data.qvel.copy(),float(sim.data.time)
                        sim.data.xfrc_applied[body,:3]=force
                        sim.data.xfrc_applied[body,3:]=0.
                        if frame==config['gravity_activation_frame'] and (not np.array_equal(qpos,sim.data.qpos) or not np.array_equal(qvel,sim.data.qvel) or oldtime!=float(sim.data.time)):
                            raise RuntimeError('Gravity activation changed state instead of applying force')
                    result=super().step(action)
                    if active:
                        result[3]['push_box']['effective_gravity_vector_mps2']=(owner.active_environment['gravity_vector_mps2'] if frame>=config['gravity_activation_frame'] else [0.,0.,-config['gravity_magnitude_mps2']])
                        result[3]['push_box']['gravity_active']=frame>=config['gravity_activation_frame']
                    return result

            self.base.LiberoPushBoxEnv=TiltEnv
            self.original_env=original_env
            features={key:value for key,value in self.base.build_features(224).items() if value['dtype']!='video'}
            self.rest_dataset=self.base.LeRobotDataset.create(repo_id=f'tilt20_rest_probe_worker{wid}',root=trace/'no_push_probes_lerobot',
                fps=20,features=features,use_videos=False,is_compute_episode_stats_image=False)

        def progress(self,stage):
            write(self.root/'progress.json',{'stage':stage,'episodes':len(self.rows),'expected':50,
                'static_probes_passed':len(self.static_checks),'elapsed_seconds':time.time()-self.started,
                'active_environment':self.active_environment,'formal_collection_authorized':True})

        def static_probe(self,environment):
            packet=self.templates[3]
            env=self.base.LiberoPushBoxEnv(self.case(environment['base_friction_mu'],packet),repo_root=REPO,seed=settings['seed'])
            records=[];origin=None
            try:
                env.reset();self.restore(env)
                model=env.inner_env.sim.model
                self.target_ids={i for i in range(model.ngeom) if (model.geom_id2name(i) or '').startswith(env.case.box_name+'_')}
                self.current_env=env;self.native=[]
                command=np.zeros(7,dtype=np.float64);command[-1]=1.
                for index in range(config['static_probe_frames']):
                    obs=env._last_obs;state=self.base._obs_to_state(obs)
                    if index==config['gravity_activation_frame']:origin=np.asarray(env.box_pose()[0]).copy()
                    self.current_frame=index
                    _,_,_,info=env.step(command)
                    row=copy.deepcopy(info['push_box']);row['frame_index']=index;records.append(row)
                    action=self.base._env_action_to_fastwam_action(np.asarray(row['action'],dtype=np.float32))
                    self.rest_dataset.add_frame({'observation.state':state,'action':action},task=self.base.prompt_for_case('observation','straight'),timestamp=index/20.)
                self.rest_dataset.save_episode()
            finally:
                self.current_env=self.current_frame=None;env.close()
            after=records[config['gravity_activation_frame']:]
            positions=np.asarray([record['box_xyz'] for record in after])
            max_drift=float(np.max(np.linalg.norm(positions[:,:2]-origin[:2],axis=1)))
            tail_speed=float(max(np.linalg.norm(record['box_vxy']) for record in after[-20:]))
            check={**environment,'max_xy_drift_m':max_drift,'tail_speed_max_mps':tail_speed,
                   'post_activation_duration_s':len(after)/20.,'passed':max_drift<=config['static_probe_max_xy_drift_m'] and tail_speed<=config['static_probe_tail_speed_max_mps']}
            write(trace/f"static_probe_env{environment['environment_id']:02d}.json",{'check':check,'records':records})
            if not check['passed']:raise RuntimeError('Tilt causes passive sliding: '+json.dumps(check))
            self.static_checks.append(check);write(self.root/'static_checks.json',self.static_checks)
            self.progress('static_probe_passed')
            print('STATIC_PROBE_PASS '+json.dumps(check),flush=True)

        def run(self):
            try:
                for eid in job['environment_ids']:
                    environment=envs[eid];self.active_environment=environment
                    self.progress('checking_static_stability');self.static_probe(environment)
                    for packet in self.templates:
                        self.run_episode(environment['base_friction_mu'],packet)
                        self.rows[-1].update(environment_id=eid,environment=environment,**{key:environment[key] for key in (
                            'base_friction_mu','equivalent_friction_mu','tilt_angle_deg','gravity_vector_mps2','gravity_activation_frame','gravity_application_scope')})
                        write(self.root/'episodes.json',self.rows)
                        self.base.write_dataset_metadata(self.dataset.root,{'dataset_type':'tilt_fixed20_main120_mjpeg','config':config,
                            'fixed_action_base_settings':settings,'environments':envs,'episodes':self.rows},self.rows)
                        self.progress('collecting_tilt')
                        print('TILT_PROGRESS '+json.dumps({'worker':wid,'episodes':len(self.rows),'environment_id':eid,'A':packet['action']['A']}),flush=True)
                if len(self.rows)!=50 or len(self.static_checks)!=5:raise RuntimeError('Incomplete tilt shard')
                write(self.root/'summary.json',{'episodes':50,'static_probes_passed':5,'all_prefix_checks_passed':True})
                self.progress('worker_complete')
            finally:self.base.LiberoPushBoxEnv=self.original_env

    try:TiltCollection().run()
    except BaseException as error:
        write(path/'failure.json',{'error':str(error),'traceback':traceback.format_exc()})
        write(path/'progress.json',{'stage':'failed','error':str(error)})
        images=path/'main_camera_lerobot/images'
        if images.is_dir():shutil.rmtree(images)
        raise


def lines(path):
    with path.open() as stream:return [json.loads(line) for line in stream if line.strip()]


def merge(config,root,artifacts,envs):
    import hashlib
    import av
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    jobs=read(root/'plan.json');sources=[root/f"worker_shards/worker_{job['worker_id']}" for job in jobs]
    for source in sources:
        if read(source/'progress.json')['stage']!='worker_complete':raise RuntimeError('A worker is incomplete')
    reference=read(sources[0]/'prefix_reference.json')
    if any(read(source/'prefix_reference.json')!=reference for source in sources):raise RuntimeError('Tilted image prefixes differ between workers')
    target=root/'main_camera_lerobot';temporary=root/'main_camera_lerobot_merging'
    if target.exists() or temporary.exists():raise FileExistsError('Merge destination already exists')
    (temporary/'meta').mkdir(parents=True)
    canonical=lines(sources[0]/'main_camera_lerobot/meta/tasks.jsonl')
    task_indices={task['task']:task['task_index'] for task in canonical}
    info=read(sources[0]/'main_camera_lerobot/meta/info.json')
    rows={};episodes={};statistics={};hashes={};static=[];video_bytes=0
    for source in sources:
        dataset=source/'main_camera_lerobot';source_rows=read(source/'episodes.json')
        meta={row['episode_index']:row for row in lines(dataset/'meta/episodes.jsonl')}
        stats={row['episode_index']:row['stats'] for row in lines(dataset/'meta/episodes_stats.jsonl')}
        mapping={task['task_index']:task_indices[task['task']] for task in lines(dataset/'meta/tasks.jsonl')}
        static.extend(read(source/'static_checks.json'))
        for row0 in source_rows:
            row=copy.deepcopy(row0);local=row['episode_index'];eid=row['environment_id'];aid=row['action_id'];index=eid*10+aid
            if index in rows or row['environment']!=envs[eid]:raise RuntimeError('Duplicated or mismatched environment/action')
            table=pq.read_table(dataset/f'data/chunk-000/episode_{local:06d}.parquet')
            action=np.asarray(table['action'].to_pylist(),dtype=np.float32)
            digest=hashlib.sha256(np.ascontiguousarray(action).tobytes()).hexdigest()
            if table.num_rows!=120 or digest!=row['recorded_action_sha256'] or (aid in hashes and hashes[aid]!=digest):
                raise RuntimeError('Tilted action program changed')
            hashes[aid]=digest
            changes={'episode_index':[index]*120,'index':list(range(index*120,(index+1)*120))}
            for column in ('coarse_task_index','task_index','coarse_quality_index','quality_index'):
                changes[column]=[mapping[int(value)] for value in table[column].to_pylist()]
            for column,values in changes.items():table=table.set_column(table.schema.get_field_index(column),column,pa.array(values,type=table[column].type))
            data_path=temporary/f'data/chunk-000/episode_{index:06d}.parquet';data_path.parent.mkdir(parents=True,exist_ok=True);pq.write_table(table,data_path)
            video=dataset/f'videos/chunk-000/{CAMERA}/episode_{local:06d}.mkv';count=0
            with av.open(str(video)) as container:
                stream=container.streams.video[0]
                if stream.codec_context.name!='mjpeg' or (stream.width,stream.height)!=(224,224):raise RuntimeError('Unexpected video format')
                for packet in container.demux(video=0):
                    if not packet.size:continue
                    if not packet.is_keyframe:raise RuntimeError('A frame is not independent')
                    if count<=65 and hashlib.sha256(bytes(packet)).hexdigest()!=reference['jpeg_packet_sha256'][count]:raise RuntimeError('A tilted encoded prefix differs')
                    if count==65:
                        decoder=av.CodecContext.create('mjpeg','r');frames=decoder.decode(av.Packet(bytes(packet)))
                        if len(frames)!=1 or hashlib.sha256(frames[0].to_ndarray(format='rgb24').tobytes()).hexdigest()!=reference['decoded_frame65_sha256']:
                            raise RuntimeError('Tilted frame65 does not decode independently to the same image')
                    count+=1
            if count!=120:raise RuntimeError('Incorrect video length')
            relative=Path(f'videos/chunk-000/{CAMERA}/episode_{index:06d}.mkv')
            (temporary/relative).parent.mkdir(parents=True,exist_ok=True);os.link(video,temporary/relative);video_bytes+=video.stat().st_size
            row.update(episode_index=index,videos={CAMERA:str(target/relative)});rows[index]=row
            episode=copy.deepcopy(meta[local]);episode.update(episode_index=index,environment_id=eid,action_id=aid,A=row['A'],mu=row['mu'],
                base_friction_mu=row['base_friction_mu'],equivalent_friction_mu=row['equivalent_friction_mu'],tilt_angle_deg=row['tilt_angle_deg'],
                gravity_vector_mps2=row['gravity_vector_mps2'],gravity_activation_frame=row['gravity_activation_frame'],
                gravity_application_scope=row['gravity_application_scope'],recorded_action_sha256=digest,
                raw_frame65_sha256=row['raw_frame65_sha256'],jpeg_frame65_sha256=row['jpeg_frame65_sha256'],decoded_frame65_sha256=row['decoded_frame65_sha256'])
            episodes[index]=episode
            stat=copy.deepcopy(stats[local])
            for column,values in changes.items():
                array=np.asarray(values,dtype=np.float64)
                stat[column]={'min':[float(array.min())],'max':[float(array.max())],'mean':[float(array.mean())],'std':[float(array.std())],'count':[120]}
            statistics[index]={'episode_index':index,'stats':stat}
            diagnostic=root/f'diagnostics/episode_{index:06d}.json';diagnostic.parent.mkdir(exist_ok=True)
            os.link(source/f'diagnostics/episode_{local:06d}.json',diagnostic)
    if set(rows)!=set(range(200)) or len(static)!=20 or not all(check['passed'] for check in static):raise RuntimeError('Incomplete tilt coverage or static-stability gates')
    ordered=[rows[i] for i in range(200)]
    info.update(total_episodes=200,total_frames=24000,total_videos=200,total_chunks=1,total_tasks=len(canonical),splits={'train':'0:200'},
                gravity_application_scope=config['gravity_application_scope'],gravity_activation_frame=70,environment_count=20)
    write(temporary/'meta/info.json',info);write(temporary/'meta/environments.json',envs)
    for name,values in (('tasks.jsonl',canonical),('episodes.jsonl',[episodes[i] for i in range(200)]),('episodes_stats.jsonl',[statistics[i] for i in range(200)])):
        with (temporary/'meta'/name).open('w') as stream:
            for value in values:stream.write(json.dumps(value)+'\n')
    module=base_module();base=module.driver.load(REPO/read(REPO/config['base_config'])['source_collector']).base
    base.write_dataset_metadata(temporary,{'dataset_type':'tilt_fixed20_main120_mjpeg','config':config,'environments':envs,'episodes':ordered},ordered)
    reader=base.LeRobotDataset(repo_id='push_box_tilt20_fixed_main120_hai_machine',root=temporary,video_backend='pyav',is_compute_episode_stats_image=False)
    for index in (0,65,105,120*99+65,120*199+65,23999):
        item=reader[index]
        if tuple(item[CAMERA].shape)!=(3,224,224):raise RuntimeError('Merged reader image dimensions are incorrect')
        if index%120==65:
            rgb=np.rint(item[CAMERA].numpy().transpose(1,2,0)*255).astype(np.uint8)
            if hashlib.sha256(rgb.tobytes()).hexdigest()!=reference['decoded_frame65_sha256']:raise RuntimeError('Merged reader has a different frame65')
    temporary.rename(target)
    for name in ('fixed_action_templates.json','original_initial_pose.json','original_initial_state.npz','prefix_reference.json'):
        shutil.copy2(sources[0]/name,root/name)
    for file in sources[0].glob('action*_commands_120frames.npy'):shutil.copy2(file,root/file.name)
    write(root/'episodes.json',ordered);write(root/'static_stability_checks.json',static)
    summary={'episodes':200,'environment_count':20,'action_count':10,'camera_count':1,'frames_per_episode':120,'total_frames':24000,
        'codec':'mjpeg','jpeg_quality':90,'video_bytes':video_bytes,'raw_images_retained':False,
        'all_action_arrays_identical_across_environments':True,'all_raw_and_encoded_prefixes_through65_identical':True,
        'all_decoded_frame65_identical':True,'all_200_videos_individually_audited':True,'installed_lerobot_reader_verified':True,
        'static_probes_passed':20,'static_max_xy_drift_m':max(check['max_xy_drift_m'] for check in static),
        'static_tail_speed_max_mps':max(check['tail_speed_max_mps'] for check in static),
        'gravity_activation_frame':70,'gravity_application_scope':config['gravity_application_scope'],
        'environments':envs,'dataset_root':str(target)}
    write(root/'summary.json',summary);write(artifacts/'summary.json',summary)
    shutil.rmtree(root/'worker_shards');write(root/'progress.json',dict(summary,stage='complete',expected=200))
    print(json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--launch',action='store_true');choice.add_argument('--status',action='store_true')
    choice.add_argument('--merge',action='store_true');choice.add_argument('--worker',type=int)
    args=parser.parse_args();config=read(CONFIG);root=REPO/config['output_root'];artifacts=REPO/config['artifact_root'];envs=environments(config)
    if args.launch:launch(config,root,artifacts,envs)
    elif args.status:status(config,root)
    elif args.merge:merge(config,root,artifacts,envs)
    else:worker(config,root,artifacts,envs,args.worker)


if __name__=='__main__':main()
