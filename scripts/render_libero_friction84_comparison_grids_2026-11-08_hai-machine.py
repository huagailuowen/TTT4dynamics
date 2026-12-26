#!/usr/bin/env python3
"""Compose existing matched rollouts into viewing-only synchronized video grids."""
from __future__ import annotations

from collections import Counter
import csv
from fractions import Fraction
import html
import json
import os
from pathlib import Path
import time

import av
import numpy as np
from PIL import Image,ImageDraw,ImageFont

REPO=Path(__file__).resolve().parents[1]
CONFIG=REPO/'configs/libero_friction84_comparison_grids_2026-11-08_hai-machine.json'
CAMERA='observation.images.image'
PAPER='#f4efe4';INK='#22372f';MOSS='#257b6b';AMBER='#b96525';LINE='#d5cec0';RED='#a44535'
CELL_W,CELL_H=480,300
GRID_W,GRID_H=1004,1024
MONO='/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
SANS='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
SERIF='/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'
FONTS={'small':ImageFont.truetype(MONO,11),'label':ImageFont.truetype(MONO,12),
       'title':ImageFont.truetype(SANS,14),'heading':ImageFont.truetype(SERIF,22)}


def read(path):return json.loads(path.read_text())


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2))


def encode(path,frames,config):
    path.parent.mkdir(parents=True,exist_ok=True)
    with av.open(str(path),'w',format='webm') as output:
        stream=None
        for index,rgb in enumerate(frames):
            if stream is None:
                stream=output.add_stream(config['display_codec'],rate=config['playback_fps'],options={
                    'crf':str(config['display_crf']),'b':'0','deadline':'good','cpu-used':'4',
                    'lag-in-frames':'0','auto-alt-ref':'0','row-mt':'1'})
                stream.width=rgb.shape[1];stream.height=rgb.shape[0];stream.pix_fmt='yuv420p'
                stream.codec_context.gop_size=1;stream.codec_context.thread_count=4
            frame=av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb),format='rgb24')
            frame.pts=index;frame.time_base=Fraction(1,config['playback_fps'])
            for packet in stream.encode(frame):output.mux(packet)
        for packet in stream.encode():output.mux(packet)


class Renderer:
    def __init__(self,config,output):
        self.config,self.output=config,output
        self.source=REPO/config['source_root'];self.rows=read(self.source/'comparisons.json')
        self.robust={(r['worker_id'],r['episode_index']):r['robust_valid'] for r in read(self.source/'sustained_effect_audit_2026-11-08_hai-machine.json')['cases']}
        self.baselines={};self.initial={};self.video_cache={};self.diagnostic_cache={}
        for wid in range(4):
            worker=self.source/f'worker_{wid}'
            self.baselines[wid]={(r['before'],r['action_id']):r for r in read(worker/'timing_metrics.json') if r['kind']=='constant'}
            self.initial[wid]=read(worker/'original_initial_pose.json')['xyz']
        self.frames=list(range(config['start_frame'],config['end_frame_exclusive']))
        self.selected=[]

    def clip(self,path):
        key=str(path)
        if key not in self.video_cache:
            frames=[]
            with av.open(key) as source:
                for index,frame in enumerate(source.decode(video=0)):
                    if index>=self.config['end_frame_exclusive']:break
                    if index>=self.config['start_frame']:frames.append(frame.to_ndarray(format='rgb24'))
            if len(frames)!=len(self.frames) or any(x.shape!=(224,224,3) for x in frames):
                raise RuntimeError('Unexpected source clip length or resolution')
            self.video_cache[key]=frames
        return self.video_cache[key]

    def diagnostics(self,wid,index):
        key=(wid,index)
        if key not in self.diagnostic_cache:
            self.diagnostic_cache[key]=read(self.source/f'worker_{wid}/diagnostics/episode_{index:06d}.json')
        return self.diagnostic_cache[key]

    def select(self,specification,number,page):
        if specification.get('select_recontact'):
            row=next(r for r in self.rows if r['robot_contact_frames_after_switch'])
        else:
            row=next(r for r in self.rows if r['before']==specification['before'] and r['after']==specification['after'] and r['A']==specification['A'])
        row=dict(row);wid=row['worker_id'];baseline=self.baselines[wid][(row['before'],row['action_id'])]
        left=self.source/f"worker_{wid}/main_camera_lerobot/videos/chunk-000/{CAMERA}/episode_{baseline['episode_index']:06d}.mkv"
        left_frames=self.clip(left);right_frames=self.clip(Path(row['video']))
        # The video observation precedes its same-index action. Even frame84 is
        # the common boundary image; changed dynamics first appear at frame85.
        for index,frame in enumerate(self.frames):
            if frame<=self.config['switch_frame'] and not np.array_equal(left_frames[index],right_frames[index]):
                raise RuntimeError(f'Matched pair differs before the intervention: case {number}, frame {frame}')
        quality='ROBUST' if self.robust[(wid,row['episode_index'])] else 'EXCLUDED' if not row['usable_free_slide_change'] else 'BORDERLINE'
        row.update(number=number,page=page,quality=quality,note=specification.get('note',''),constant_episode_index=baseline['episode_index'],
                   constant_video=str(left),pair_video=f'pairs/pair_{number:02d}.webm')
        self.selected.append(row)
        return row

    def cell(self,row,index):
        frame=self.frames[index];image=Image.new('RGB',(CELL_W,CELL_H),PAPER);draw=ImageDraw.Draw(image)
        color=RED if row['quality']=='EXCLUDED' else MOSS
        draw.text((12,3),f"{row['number']:02d}  mu {row['before']:g} -> {row['after']:g}    A={row['A']:.2f}",font=FONTS['title'],fill=INK)
        note=row['note'] or f"{row['quality']} | max visible |dx|={row['max_visible_position_effect_cm']:.1f}cm"
        draw.text((12,22),note,font=FONTS['small'],fill=color)
        right_mu=row['after'] if frame>=self.config['switch_frame'] else row['before']
        draw.rectangle((12,36,235,53),fill=MOSS);draw.rectangle((244,36,467,53),fill=AMBER)
        draw.text((17,38),f"CONSTANT  mu={row['before']:g}",font=FONTS['label'],fill='white')
        draw.text((249,38),f"SWITCH    mu={right_mu:g}",font=FONTS['label'],fill='white')
        image.paste(Image.fromarray(self.clip(Path(row['constant_video']))[index]),(12,54))
        image.paste(Image.fromarray(self.clip(Path(row['video']))[index]),(244,54))
        if frame==self.config['switch_frame']:
            draw.rectangle((243,53,468,278),outline=AMBER,width=3)
        for column,episode in ((12,row['constant_episode_index']),(244,row['episode_index'])):
            state=self.diagnostics(row['worker_id'],episode)[frame-1]
            x=100*(state['box_xyz'][0]-self.initial[row['worker_id']][0]);velocity=state['box_vxy'][0]
            draw.text((column,282),f"x={x:6.1f}cm  vx={velocity:+.3f}m/s",font=FONTS['small'],fill=INK)
        return np.asarray(image)

    def grid(self,page,rows,index):
        frame=self.frames[index];image=Image.new('RGB',(GRID_W,GRID_H),PAPER);draw=ImageDraw.Draw(image)
        draw.text((16,8),page['title'],font=FONTS['heading'],fill=INK)
        draw.text((16,38),page['subtitle'],font=FONTS['small'],fill=INK)
        phase='PRE-SWITCH' if frame<84 else 'SWITCH NOW' if frame==84 else 'AFTER SWITCH'
        draw.rounded_rectangle((734,8,988,47),radius=6,fill=INK)
        draw.text((746,12),f"FRAME {frame:03d}  |  {phase}",font=FONTS['small'],fill='white')
        draw.text((746,28),'0.5x playback / source 20fps',font=FONTS['small'],fill='#e5d8b8')
        for i,row in enumerate(rows):image.paste(Image.fromarray(self.cell(row,index)),(16+(i%2)*492,64+(i//2)*312))
        draw.line((16,1002,988,1002),fill=LINE,width=1)
        draw.text((16,1008),'LEFT: unchanged original friction    RIGHT: switch before action84; first motion difference at frame85',font=FONTS['small'],fill=INK)
        return np.asarray(image)

    def render(self):
        pages=[];number=0
        for page in self.config['pages']:
            rows=[]
            for specification in page['cases']:
                number+=1;rows.append(self.select(specification,number,page['id']))
            for row in rows:
                encode(self.output/row['pair_video'],(self.cell(row,i) for i in range(len(self.frames))),self.config)
            frames=[self.grid(page,rows,i) for i in range(len(self.frames))]
            video=f"grid_{page['id']}.webm";encode(self.output/video,frames,self.config)
            poster=f"grid_{page['id']}_frame{self.config['poster_frame']}.png"
            Image.fromarray(frames[self.config['poster_frame']-self.config['start_frame']]).save(self.output/poster)
            pages.append({**page,'rows':rows,'video':video,'poster':poster,'frames':frames})
            write(self.output/'progress.json',{'stage':'rendering','pages':len(pages),'expected_pages':4,'pairs':number})
            print('GRID_RENDERED',page['id'],number,flush=True)
        if self.config['master_grid']:
            def master():
                for i in range(len(self.frames)):
                    canvas=Image.new('RGB',(GRID_W*2,GRID_H*2),PAPER)
                    for j,page in enumerate(pages):canvas.paste(Image.fromarray(page['frames'][i]),((j%2)*GRID_W,(j//2)*GRID_H))
                    yield np.asarray(canvas)
            encode(self.output/'grid_all24.webm',master(),self.config)
            poster=Image.new('RGB',(GRID_W*2,GRID_H*2),PAPER)
            for j,page in enumerate(pages):poster.paste(Image.fromarray(page['frames'][self.config['poster_frame']-self.config['start_frame']]),((j%2)*GRID_W,(j//2)*GRID_H))
            poster.save(self.output/'grid_all24_frame96.png')
        manifest={"viewing_only":True,"do_not_train_on_labeled_grids":True,"pairs":self.selected,
            "source_fps":20,"playback_fps":10,"source_frames":[65,119],"switch_frame":84,
            "overlay_alignment":"Image frame f uses physical diagnostic f-1; frame84 is the boundary image, first changed motion is frame85.",
            "source_videos_modified":False,"source_image_size":[224,224],"page_size":[GRID_W,GRID_H],"master_size":[GRID_W*2,GRID_H*2]}
        write(self.output/'manifest.json',manifest)
        return pages


def distribution(config,output):
    rows=read(REPO/config['tilt_audit_root']/'comparisons.json');failed=[r for r in rows if not r['strict_pass']]
    groups=[]
    for eid in sorted({r['environment_id'] for r in failed}):
        cases=[r for r in failed if r['environment_id']==eid]
        groups.append({'environment_id':eid,'base_mu':cases[0]['base_mu'],'equivalent_mu':cases[0]['equivalent_mu'],
            'tilt_deg':cases[0]['tilt_deg'],'actions':[r['A'] for r in cases],'count':len(cases),
            'max_x_error_cm':100*max(r['visible_x_max_error_m'] for r in cases)})
    report={'failed_cases':len(failed),'strong_action_cases_A_ge034':sum(r['A']>=.34 for r in failed),
        'by_action':dict(sorted(Counter(r['A'] for r in failed).items())),
        'by_base_mu':dict(sorted(Counter(r['base_mu'] for r in failed).items())),
        'nonexclusive_failed_checks':dict(Counter(c for r in failed for c in r['failed_checks'])),
        'position_over2cm_cases':sum(r['visible_x_max_error_m']>.02 for r in failed),
        'contact_count_only_cases':sum(r['failed_checks']==['same_contact_bursts'] for r in failed),
        'velocity_only_cases':sum(r['visible_x_max_error_m']<=.02 and r['failed_checks']!=['same_contact_bursts'] for r in failed),
        'by_environment':groups}
    write(output/'tilt_failed_distribution.json',report)
    columns=('environment_id','A','base_mu','equivalent_mu','tilt_deg','visible_x_max_error_m','moving_velocity_rmse_mps','peak_actual_mps','peak_reference_mps','actual_contact_bursts','reference_contact_bursts','failed_checks')
    with (output/'tilt_failed_cases.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows({k:r[k] for k in columns} for r in failed)
    return report


def html_page(output,pages,report):
    controls="<button id='play'>Play</button><button id='pause'>Pause</button><button id='restart'>Replay</button><button data-seek='84'>Go to frame84</button><label>Frame <input id='seek' type='range' min='65' max='119' value='65'><output id='frame'>65</output></label>"
    tabs="<button class='tab active' data-target='all'>All 24 pairs</button>"+''.join(f"<button class='tab' data-target='{p['id']}'>{i+1:02d} / {html.escape(p['title'])}</button>" for i,p in enumerate(pages))
    sections=["<section class='panel active' id='all'><video class='grid-video' controls muted loop playsinline preload='metadata' poster='grid_all24_frame96.png' src='grid_all24.webm'></video><p>Overview: 24 matched pairs. Use the four page tabs for full-size 224px source views.</p></section>"]
    for page in pages:
        sections.append(f"<section class='panel' id='{page['id']}'><h2>{html.escape(page['title'])}</h2><p>{html.escape(page['subtitle'])}</p><video class='grid-video' controls muted loop playsinline preload='metadata' poster='{page['poster']}' src='{page['video']}'></video></section>")
    pairs=[]
    for page in pages:
        for row in page['rows']:
            pairs.append(f"<article class='pair'><h3>{row['number']:02d} / mu {row['before']:g} &rarr; {row['after']:g} / A={row['A']:.2f}</h3><p class='quality'>{html.escape(row['note'] or row['quality'])}</p><video controls muted loop playsinline preload='none' src='{row['pair_video']}'></video></article>")
    table=''.join(f"<tr><td>{r['environment_id']:02d}</td><td>{r['base_mu']:g}</td><td>{r['equivalent_mu']:g}</td><td>{r['tilt_deg']:+.3f}</td><td>{', '.join(f'{a:.2f}' for a in r['actions'])}</td><td>{r['max_x_error_cm']:.2f}</td></tr>" for r in report['by_environment'])
    document="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Frame84 / counterfactual atlas</title>
<style>
:root{--paper:#f4efe4;--ink:#22372f;--moss:#257b6b;--amber:#b96525;--line:#d5cec0}*{box-sizing:border-box}body{margin:0;color:var(--ink);background:linear-gradient(90deg,#22372f05 1px,transparent 1px),linear-gradient(#22372f05 1px,transparent 1px),var(--paper);background-size:28px 28px;font-family:Georgia,'Palatino Linotype',serif}main{max-width:1380px;margin:auto;padding:44px 28px}header{border-top:8px solid var(--ink);padding-top:24px}.eyebrow,.quality,button,label,th,td,.facts{font-family:'Courier New',monospace}.eyebrow{font-size:12px;letter-spacing:.18em}h1{font-size:clamp(38px,5vw,70px);font-weight:normal;line-height:1.02;max-width:900px;margin:20px 0}h1 span{color:var(--moss)}.intro{max-width:900px;font-size:18px;line-height:1.6}.facts{display:flex;flex-wrap:wrap;gap:10px;margin:24px 0}.facts span{padding:8px 12px;border:1px solid var(--line);background:#fff8}.warning{border-left:4px solid var(--amber);padding:12px 16px;background:#b965250b;line-height:1.6}.legend{display:flex;gap:24px;margin:20px 0;font-size:17px}.legend b:first-child{color:var(--moss)}.legend b:last-child{color:var(--amber)}nav,.controls{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}button{border:1px solid var(--ink);padding:10px 13px;background:transparent;color:var(--ink);cursor:pointer}button.active,#play{background:var(--ink);color:var(--paper)}label{display:flex;align-items:center;gap:10px;margin-left:10px}input{accent-color:var(--amber)}.panel{display:none;border:1px solid var(--line);background:#fffc;padding:20px}.panel.active{display:block;animation:reveal .35s ease}.panel video{display:block;width:100%;max-height:86vh;object-fit:contain;background:var(--paper)}.panel p{line-height:1.5}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:18px;margin-top:24px}.pair{padding:14px;background:#fff9;border:1px solid var(--line)}.pair h3{font-size:17px;margin:0 0 8px}.pair video{width:100%;display:block}.quality{font-size:12px;min-height:16px;color:var(--amber)}details{margin-top:32px;border-top:2px solid var(--ink);padding-top:18px}summary{font-size:26px;cursor:pointer}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;background:#fffb;margin-top:20px}th,td{padding:12px;text-align:left;border-bottom:1px solid var(--line);font-size:13px}th{background:var(--ink);color:var(--paper)}a{color:var(--moss)}footer{margin-top:30px;padding-top:20px;border-top:1px solid var(--line);font-size:13px;line-height:1.7}@keyframes reveal{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}@media(max-width:640px){main{padding:24px 12px}.panel{padding:8px}label{margin:8px 0;width:100%}.legend{font-size:14px;gap:12px}}@media(prefers-reduced-motion:reduce){.panel.active{animation:none}}
</style><main><header><div class="eyebrow">PHYSICS FIELD NOTES / 2026-11-08</div><h1>One action.<br><span>Two friction histories.</span></h1><p class="intro">A synchronized atlas of the existing simulator rollouts. Every pair uses the same complete action program and starts from the same state. The right-hand environment changes friction before action frame84; the left-hand environment keeps its original friction.</p><div class="facts"><span>24 matched pairs</span><span>4 pages + overview</span><span>All 10 action amplitudes</span><span>Frames 65-119 / 0.5x speed</span></div></header><p class="warning"><b>VIEWING COPIES ONLY.</b> Labels intentionally reveal friction. These WebM grids are not training data. Original MJPEG/LeRobot files are unchanged. Frame84 is the boundary observation; the first changed motion appears in frame85. Position/velocity overlays use diagnostic record f-1 to match video observation f.</p><div class="legend"><b>LEFT / constant original friction</b><b>RIGHT / switch at frame84</b></div><nav>"""+tabs+"</nav><div class='controls'>"+controls+"</div>"+''.join(sections)+"<details><summary>Individual paired videos / all 24</summary><div class='gallery'>"+''.join(pairs)+"</div></details><details><summary>Tilt audit / where the 23 failed cases are</summary><p>17 of 23 are at A=0.34, 0.36 or 0.50. Three weak A=0.08 cases fail only the contact-burst count criterion, with position errors below 1.2mm. Failure reasons can overlap.</p><div class='scroll'><table><tr><th>Env</th><th>Base mu</th><th>Equivalent mu</th><th>Tilt deg</th><th>Failed A</th><th>Max dx error cm</th></tr>"+table+"</table></div><p><a href='tilt_failed_cases.csv'>All 23 cases / CSV</a> &middot; <a href='tilt_failed_distribution.json'>Distribution / JSON</a></p></details><footer>All page grids and individual pairs are frame-aligned. Source images remain 224x224 in the encoded grids; use a page or individual pair for detail. Three explicitly excluded cases illustrate an already-stopped object, a too-late switch outside the first50cm window, and a re-contact flag.</footer></main>"+"""
<script>
const panels=[...document.querySelectorAll('.panel')],videos=[...document.querySelectorAll('.grid-video')],slider=document.querySelector('#seek'),frameOut=document.querySelector('#frame');let active=videos[0];
function seek(frame){const t=(frame-65)/10;for(const v of videos){if(v.readyState>=1)v.currentTime=t;else v.addEventListener('loadedmetadata',()=>v.currentTime=t,{once:true});}slider.value=frame;frameOut.value=frame;}
document.querySelectorAll('.tab').forEach(button=>button.onclick=()=>{const t=active.currentTime;videos.forEach(v=>v.pause());document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('active',b===button));panels.forEach(p=>p.classList.toggle('active',p.id===button.dataset.target));active=document.querySelector('#'+button.dataset.target+' video');if(active.readyState>=1)active.currentTime=t;else active.addEventListener('loadedmetadata',()=>active.currentTime=t,{once:true});});
document.querySelector('#play').onclick=()=>active.play();document.querySelector('#pause').onclick=()=>active.pause();document.querySelector('#restart').onclick=()=>{seek(65);active.play();};document.querySelector('[data-seek]').onclick=()=>{videos.forEach(v=>v.pause());seek(84);};slider.oninput=()=>seek(Number(slider.value));videos.forEach(v=>v.addEventListener('timeupdate',()=>{if(v===active){const f=Math.min(119,65+Math.floor(v.currentTime*10));slider.value=f;frameOut.value=f;}}));
</script></html>"""
    (output/'index.html').write_text(document,encoding='utf-8')


def main():
    config=read(CONFIG);output=REPO/config['output_root']
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);write(output/'config_used.json',config)
    started=time.time()
    report=distribution(config,output);renderer=Renderer(config,output);pages=renderer.render();html_page(output,pages,report)
    result={'stage':'complete','viewing_only':True,'matched_pairs':len(renderer.selected),'pages':len(pages),'master_grid':'grid_all24.webm',
            'original_videos_modified':False,'display_fps':10,'source_fps':20,'source_frames':[65,119],'elapsed_seconds':time.time()-started,
            'total_output_bytes':sum(p.stat().st_size for p in output.rglob('*') if p.is_file()),'output_root':str(output)}
    write(output/'progress.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
