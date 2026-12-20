from pathlib import Path
import csv,json,cv2,sys,numpy as np
sys.path.insert(0,str(Path.cwd()))
from config import ProcessingConfig,SAMPLES_DIR
from processing.pipeline import VirtualTryOnPipeline
from processing.target_geometry import visualize_target_geometry_overlay
d=Path(__file__).parent
exec((d/'edges.py').read_text())
pipe=VirtualTryOnPipeline()
for row in csv.DictReader((d/'r6.csv').open(encoding='utf-8-sig')):
 k=f"{int(row['index']):02}_{row['case_id']}"
 print(k,flush=True)
 if k[:2] not in ("01","02","09","24"):continue
 o=pipe.run(SAMPLES_DIR/'persons'/row['person'],SAMPLES_DIR/'garments'/row['garment'],config=ProcessingConfig(fit_preset='match_old_garment',garment_type=row['garment_type'],enforce_compatibility_gate=True))
 b=o.target_geometry
 m=b.target.mask_analysis
 e=m.occluder_masks['gt_excluded']>127
 a=b.to_summary_dict()
 a['pixel_leaks']=int(((m.observed_valid_mask>127)&e).sum())
 a['lm_leaks']=[p.name for p in b.target.landmarks.values() if p.is_ground_truth_valid and (p.status!='observed' or e[round(p.y),round(p.x)])]
 im=visualize_target_geometry_overlay(o.person_rgb,o.garment_rgb,b,k)
 assert cv2.imwrite(str(d/(k+'.png')),im[:,:,::-1])
 (d/(k+'.json')).write_text(json.dumps(a,ensure_ascii=False,indent=2,default=str),encoding='utf8')
