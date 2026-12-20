import pickle,sys,json,cv2,time
from pathlib import Path
import processing.target_geometry as tg
root=Path(__file__).parent
d=root/sys.argv[1];d.mkdir(exist_ok=True)
import psutil; cv2.ocl.setUseOpenCL(False)
if (d/"source.txt").exists():exec(compile((d/"source.txt").read_text(encoding="utf8"),"variant","exec"),tg.__dict__)
for f in sorted(root.glob('*.bin')):
 k=f.stem
 args,kw=pickle.loads(f.read_bytes())
 t=time.perf_counter()
 b=tg.extract_target_geometry_bundle(*args,**kw)
 print(k,round(1000*(time.perf_counter()-t),1),b.validation if False else '',flush=True)
 m=b.target.mask_analysis
 e=m.occluder_masks['gt_excluded']>127
 a=b.to_summary_dict()
 a['pixel_leaks']=int(((m.observed_valid_mask>127)&e).sum())
 a['lm_leaks']=[p.name for p in b.target.landmarks.values() if p.is_ground_truth_valid and (p.status!='observed' or e[round(p.y),round(p.x)])]
 im=tg.visualize_target_geometry_overlay(kw['person_rgb'],kw['garment_rgb'],b,k)
 assert cv2.imwrite(str(d/(k+'.png')),im[:,:,::-1])
 (d/(k+'.json')).write_text(json.dumps(a,ensure_ascii=False,indent=2,default=str),encoding='utf8')
print("peak MiB",psutil.Process().memory_info().peak_wset/1048576)
