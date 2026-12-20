from pathlib import Path
import cv2,json,numpy as np,csv
d=Path(__file__).parent
r=d.parent/'m03-r12-6f0897'
base=d.parent/'m03-r13-62cfcf/D'
refs=json.loads((r/'references.json').read_text())
extra={'06':{'armpit_right':[205,215]},'07':{'side_upper_left':[83,190],'side_upper_right':[194,194]},'12':{'side_upper_left':[96,196]}}
for k,v in extra.items():refs.setdefault(k,{}).update(v)
errors=[]
for z in [r,base,d/'E',d/'F',d/'G']:
 rows=list(csv.DictReader((z/'pairs.csv').open(encoding='utf8')))
 assert len(rows)==27
 drift=[];groups={}
 for row in rows:
  case=row['case'];k=case[:2]
  a=json.loads((z/(case+'.json')).read_text(encoding='utf8'))
  v=a['metrics']['max_sleeve_arm_drift_px']
  if v!=None:drift.append(v)
  m=cv2.imread(str(d/(k+'.png')),0)
  scale=576/m.shape[1]
  for n,xy in refs.get(k,{}).items():
   p=a['target_landmarks'][n]
   ref=np.array(xy)*2
   x,y=np.rint(ref/scale).astype(int)
   excluded=m[y,x]>0
   err=np.linalg.norm(ref-np.array([p['x'],p['y']])*scale)
   if not excluded:groups.setdefault(n.split('_')[0],[]).append(err)
   errors.append([z.name,k,n,*ref,'new' if n in extra.get(k,{}) else 'R12',excluded,p['status'],'' if excluded else round(err,3)])
  if z.name=='G':
   frames=[]
   for src,title in [(base,'D'),(z,'G')]:
    im=cv2.imread(str(src/(case+'.png')))
    frames.append(cv2.putText(cv2.copyMakeBorder(im,36,0,0,0,0),title+' '+case,(10,25),0,.65,(255,255,255),1,cv2.LINE_AA))
   assert cv2.imwrite(str(d/('D_vs_G_'+case+'.png')),np.vstack(frames))
 print(z.name,np.mean([float(x['iou']) for x in rows]),len(drift),np.mean(drift),max(drift),{k:sum(int(x[k]) for x in rows) for k in 'manual valid mesh pixel lm'.split()})
 print({g:(len(v),round(np.mean(v),3)) for g,v in groups.items()})
with (d/'semantic.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('run case name refX576 refY768 origin excluded status error576'.split());w.writerows(errors)

