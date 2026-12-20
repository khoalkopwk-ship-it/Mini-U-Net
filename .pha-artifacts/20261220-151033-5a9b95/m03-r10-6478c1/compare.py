import json,csv,math,statistics,cv2
from pathlib import Path
d=Path(__file__).parent
r=d.parent/'m03-r09-8e2583'
def read(f):return json.loads(f.read_text(encoding='utf8'))
labels=read(d/'labels.json')
rows=[]
for f in sorted(d.glob('[0-9]*.json')):
 a=read(f)
 b=read(r/f.name)
 for k in ('target_landmarks','source_landmarks','metrics','v5_is_valid','requires_manual_edit','lm_leaks','pixel_leaks'):
  if a[k]!=b[k]:print('difference',f.name,k)
 pts=a['target_landmarks']
 for n,p in pts.items():
  if p['status']=='observed' and not p['is_ground_truth_valid']:print(f.name,p)
 if f.name.startswith('06_'):print('00035 inferred',[(n,p['occlusion_reason']) for n,p in pts.items() if p['status']=='inferred'])
 i=f.name[:2]
 if i not in labels:continue
 im=cv2.imread(str(d/(('00006' if i=='02' else '00035')+'_input.png')))
 for n,(x,y) in labels[i].items():
  p=pts[n]
  u,v=p['x'],p['y']
  err=math.hypot(x*1.5-u,y*1.5-v)
  rows.append([i,n,n.split('_')[0],x*1.5,y*1.5,u,v,p['status'],p['is_ground_truth_valid'],err])
  q=round(u/1.5),round(v/1.5)
  cv2.line(im,(x,y),q,(255,255,255))
  cv2.circle(im,(x,y),4,(0,255,0),1)
  cv2.circle(im,q,2,(0,0,255),-1)
 cv2.putText(im,'green: manual / red: predicted',(8,502),0,.46,(100,40,0),1)
 cv2.imwrite(str(d/(i+'_manual.png')),im)
with (d/'manual.csv').open('w',newline='') as h:
 w=csv.writer(h);w.writerow('case name group ref_x ref_y pred_x pred_y status gt error_px'.split());w.writerows(rows)
for g in sorted(set(x[2] for x in rows)):
 v=[x[-1] for x in rows if x[2]==g]
 print(g,len(v),round(statistics.mean(v),2),round(max(v),2))
