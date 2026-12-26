#!/usr/bin/env python3
"""Four independent experimental shards; status/report commands are one-shot only."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import traceback

REPO=Path(__file__).resolve().parents[1]
CONFIG=REPO/'configs/libero_push_box_friction_pairs84_expanded_2026-11-08_hai-machine.json'


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False))
    temporary.replace(path)


def launch(study,root):
    root.mkdir(parents=True,exist_ok=False)
    write(root/'config_used.json',study)
    bundles=[]
    for mu in study['constant_frictions']:
        count=1+sum(pair['before']==mu for pair in study['friction_pairs'])
        bundles.extend({'mu':mu,'action_id':aid,'rollouts':count} for aid in study['action_ids'])
    workers=[{'worker_id':i,'groups':[],'expected':0,'session':f'pushbox_pairs84_1108_w{i}'} for i in range(study['workers'])]
    for bundle in sorted(bundles,key=lambda x:-x['rollouts']):
        worker=min(workers,key=lambda w:w['expected'])
        worker['groups'].append(bundle);worker['expected']+=bundle['rollouts']
    write(root/'plan.json',workers)
    for worker in workers:
        command=shlex.join([str(REPO/'.venv/bin/python'),'-u',str(Path(__file__).resolve()),'--worker',str(worker['worker_id'])])
        command='env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LIBERO_CONFIG_PATH='+shlex.quote(str(REPO/'configs/libero_runtime_2026-07-18_hai-machine'))+' '+command+' > '+shlex.quote(str(root/f"worker_{worker['worker_id']}.log"))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',worker['session'],'-c',str(REPO),command],check=True)
    status(study,root)


def status(study,root):
    states=[]
    for job in read(root/'plan.json'):
        path=root/f"worker_{job['worker_id']}"
        state=read(path/'progress.json') if (path/'progress.json').is_file() else {'stage':'starting','rollouts':0}
        state.update(worker_id=job['worker_id'],expected=job['expected'])
        if (path/'failure.json').is_file():state['failure']=read(path/'failure.json')
        states.append(state)
    complete=all(s['stage']=='timing_study_complete' for s in states)
    result={'stage':'ready_for_report' if complete else 'experiment_running','rollouts':sum(s.get('rollouts',0) for s in states),
            'expected':study['expected_rollouts'],'workers':states,'formal_collection_authorized':False}
    write(root/'progress.json',result);print(json.dumps(result),flush=True)


def run_worker(study,root,wid):
    source=REPO/'scripts/test_libero_push_box_friction_switch_timing_2026-11-08_hai-machine.py'
    spec=importlib.util.spec_from_file_location('friction_pair_sweep_timing',source)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    job=next(w for w in read(root/'plan.json') if w['worker_id']==wid)
    path=root/f'worker_{wid}';path.mkdir()
    settings=read(REPO/study['base_config'])
    settings.update(purpose=study['purpose'],formal_collection_authorized=False,
                    dataset_type='friction_pair84_experiment',dataset_name=f'friction_pair84_experiment_worker{wid}',output_root=str(path))

    class Sweep(module.TimingStudy):
        def __init__(self):
            super().__init__(settings,path,study)
            groups={(g['mu'],g['action_id']) for g in job['groups']}
            self.specifications=[entry for entry in self.specifications if (entry['before'],entry['action_id']) in groups]
            if len(self.specifications)!=job['expected']:raise RuntimeError('Incorrect shard assignment')
            self.progress('experiment_running')

        def plot(self,comparisons,baselines):
            # A combined plot is produced by the explicit final report command.
            return

    try:Sweep().run()
    except BaseException as error:
        write(path/'failure.json',{'error':str(error),'traceback':traceback.format_exc()})
        write(path/'progress.json',{'stage':'failed','error':str(error)})
        images=path/'main_camera_lerobot/images'
        if images.is_dir():shutil.rmtree(images)
        raise


def report(study,root):
    comparisons=[];reference=None;total=0
    for job in read(root/'plan.json'):
        path=root/f"worker_{job['worker_id']}"
        if read(path/'progress.json')['stage']!='timing_study_complete':raise RuntimeError('A worker is not complete')
        current=read(path/'prefix_reference.json')
        if reference is None:reference=current
        elif reference!=current:raise RuntimeError('A worker has a different image prefix')
        total+=read(path/'summary.json')['rollouts']
        episodes=read(path/'episodes.json')
        for row in read(path/'timing_comparisons.json'):
            row.update(worker_id=job['worker_id'],video=episodes[row['episode_index']]['videos']['observation.images.image'])
            comparisons.append(row)
    comparisons.sort(key=lambda r:(r['before'],r['after'],r['action_id']))
    if total!=160 or len(comparisons)!=120 or len({(c['before'],c['after'],c['action_id']) for c in comparisons})!=120:
        raise RuntimeError('The experimental grid is incomplete or duplicated')
    pairs=[]
    for pair in study['friction_pairs']:
        rows=[r for r in comparisons if r['before']==pair['before'] and r['after']==pair['after']]
        valid=[r for r in rows if r['usable_free_slide_change']]
        pairs.append({**pair,'tested':len(rows),'effective_cases':len(valid),'effective_A':[r['A'] for r in valid],
                      'no_post_switch_contact_cases':sum(r['clean_post_contact_slide'] for r in rows),
                      'stopped_at_switch':sum(not r['moving_at_switch'] for r in rows),
                      'outside50cm_at_switch':sum(not r['within_first50cm_at_switch'] for r in rows),
                      'median_visible_position_effect_cm':float(sorted(r['max_visible_position_effect_cm'] for r in valid)[len(valid)//2]) if valid else None})
    write(root/'comparisons.json',comparisons);write(root/'pair_summary.json',pairs)
    with (root/'comparisons.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    matrix=np.zeros((len(pairs),10));effects=np.full_like(matrix,np.nan)
    for i,pair in enumerate(pairs):
        for row in comparisons:
            if row['before']==pair['before'] and row['after']==pair['after']:
                matrix[i,row['action_id']]=row['usable_free_slide_change']
                if row['usable_free_slide_change']:effects[i,row['action_id']]=row['max_visible_position_effect_cm']
    figure,axes=plt.subplots(1,2,figsize=(14,7))
    axes[0].imshow(matrix,aspect='auto',cmap=ListedColormap(['#eee5dd','#16796c']),vmin=0,vmax=1)
    image=axes[1].imshow(effects,aspect='auto',cmap='YlGnBu')
    for axis in axes:
        axis.set_xticks(range(10),labels=['.08','.11','.14','.17','.21','.26','.32','.34','.36','.50'])
        axis.set_yticks(range(len(pairs)),labels=[f"{p['before']:g} -> {p['after']:g}" for p in pairs]);axis.set_xlabel('Action amplitude A')
    axes[0].set_title('Effective, clean, visible change (green)');axes[1].set_title('Maximum visible displacement effect (cm)')
    figure.colorbar(image,ax=axes[1]);figure.suptitle('Fixed frame84; unchanged full action programs; no online trigger')
    figure.tight_layout();figure.savefig(root/'friction_pair84_coverage.png',dpi=150);plt.close(figure)
    parts=["<!doctype html><meta charset='utf-8'><h1>Frame84 friction-pair experiments</h1><p>Experiment traces only, no formal dataset. Open MJPEG/MKV video links in VLC or ffplay.</p><img src='friction_pair84_coverage.png' width='1100'><table border='1'><tr><th>friction</th><th>A</th><th>effective</th><th>effect cm</th><th>video</th></tr>"]
    for row in comparisons:
        parts.append(f"<tr><td>{row['before']} -> {row['after']}</td><td>{row['A']}</td><td>{row['usable_free_slide_change']}</td><td>{row['max_visible_position_effect_cm']:.2f}</td><td><a href='{os.path.relpath(row['video'],root)}'>main camera</a></td></tr>")
    (root/'index.html').write_text('\n'.join(parts)+'</table>')
    summary={'experiment_only':True,'formal_collection_authorized':False,'rollouts':total,'switch_cases':120,
             'effective_switch_cases':sum(r['usable_free_slide_change'] for r in comparisons),'pairs':pairs,
             'actions_with_effective_pairs':sorted({r['A'] for r in comparisons if r['usable_free_slide_change']}),
             'all_action_programs_unchanged':True,'all_prefixes_through65_identical':True,
             'all_pre_switch_trajectories_match_baselines':True}
    write(root/'summary.json',summary);write(root/'progress.json',{'stage':'experiment_complete',**summary})
    print(json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--launch',action='store_true');choice.add_argument('--status',action='store_true')
    choice.add_argument('--report',action='store_true');choice.add_argument('--worker',type=int)
    args=parser.parse_args();study=read(CONFIG);root=REPO/study['output_root']
    if args.launch:launch(study,root)
    elif args.status:status(study,root)
    elif args.report:report(study,root)
    else:run_worker(study,root,args.worker)


if __name__=='__main__':main()
