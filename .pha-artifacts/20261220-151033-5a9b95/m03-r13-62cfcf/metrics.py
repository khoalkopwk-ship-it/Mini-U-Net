import csv,cv2,json,numpy as np,pickle,psutil
from pathlib import Path
import processing.target_geometry as tg
d=Path(__file__).parent
r=d.parent/'m03-r12-6f0897'
refs=json.loads((r/'references.json').read_text())
errors=[]
results=[]
mask={}
for k in refs:
 args,kw=pickle.loads(next(d.glob(k+'*.bin')).read_bytes())
 b=tg.extract_target_geometry_bundle(*args,**kw)
 mask[k]=b.target.mask_analysis.occluder_masks['gt_excluded']
print('peak RSS MiB 5 cached reference bundles CPU',psutil.Process().memory_info().peak_wset/1048576)
for folder in [r,d/'A',d/'B',d/'C',d/'D']:
 rows=list(csv.DictReader((folder/'pairs.csv').open(encoding='utf8')))
 assert len(rows)==27
 drift=[]
 groups={}
 for row in rows:
  k=row['case'][:2]
  a=json.loads((folder/(row['case']+'.json')).read_text(encoding='utf8'))
  v=a['metrics']['max_sleeve_arm_drift_px']
  if v is not None:drift.append(v)
  for n,xy in refs.get(k,{}).items():
   p=a['target_landmarks'][n]
   scale=576/mask[k].shape[1]
   pred=np.array([p['x'],p['y']])*scale
   ref=np.array(xy)*2
   x,y=np.rint(ref/scale).astype(int)
   excluded=mask[k][y,x]>127
   err=np.linalg.norm(ref-pred)
   group=n.split('_')[0]
   groups.setdefault(group,[]).append((err,excluded))
   errors.append([folder.name,k,n,*ref,*pred,p['status'],excluded,round(err,3)])
  if folder.name=='D':
   name=row['case']+'.png'
   im=np.hstack([cv2.imread(str(z/name)) for z in (r,folder)])
   assert cv2.imwrite(str(d/('R12_vs_D_'+name)),im)
 print(folder.name,'IoU',np.mean([float(x['iou']) for x in rows]),'drift n mean max',len(drift),np.mean(drift),max(drift),{k:sum(int(x[k]) for x in rows) for k in 'manual valid mesh pixel lm'.split()})
 for g,v in groups.items():
  clean=[x for x,e in v if not e]
  print(g,len(v),round(np.mean([x for x,e in v]),2),'unexcluded',len(clean),round(np.mean(clean),2) if clean else None)
with (d/'semantic.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('run case name refX576 refY768 predX576 predY768 status excluded error576'.split());w.writerows(errors)
