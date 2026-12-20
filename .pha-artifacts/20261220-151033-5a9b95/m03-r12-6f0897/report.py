import json,cv2,numpy as np,csv
from pathlib import Path
d=Path(__file__).parent
r=d.parent/'m03-r11-217fd7'
# hand-picked on raw.jpg and ref.jpg in local 288x384 tile coordinates
refs={'02':{'armpit_left':[82,206],'side_upper_left':[78,225]},
'06':{'armpit_right':[201,218],'side_upper_right':[199,235]},
'13':{'armpit_right':[182,216],'side_upper_right':[187,254],'hem_left':[54,319],'hem_center':[127,337],'hem_right':[197,334]},
'14':{'armpit_left':[91,169],'armpit_right':[184,168],'side_upper_left':[82,207],'side_upper_right':[184,206],'hem_left':[69,283],'hem_center':[128,294],'hem_right':[182,301]}}
# omit ambiguous underarms at merged sleeve boundaries
for k in ['02','06','13']:
 refs[k]={n:p for n,p in refs[k].items() if 'armpit' not in n}
refs['13'].pop('side_upper_right')
refs['14']['armpit_left']=[98,136]
refs['14']['armpit_right']=[179,144]
refs['14']['side_upper_left']=[90,183]
refs['11']={'armpit_left':[98,177],'armpit_right':[204,186],'side_upper_left':[104,191],'side_upper_right':[205,196]}
refs['14'].pop('side_upper_right')
for k in ['02','06']:
 for n,xy in json.loads((r/'labels.json').read_text()).get(k).items():
  if not n.startswith('hem'):refs[k][n]=[v*.75 for v in xy]
(d/'references.json').write_text(json.dumps(refs,indent=2))
rows=[]
for folder in [r,d]:
 errors={}
 drift=[]
 for f in sorted(folder.glob('[0-9]*.json')):
  a=json.loads(f.read_text(encoding='utf8'))
  m=a['metrics']
  if m['max_sleeve_arm_drift_px'] is not None:drift.append(m['max_sleeve_arm_drift_px'])
  k=f.name[:2]
  if k in refs:
   im=cv2.imread(str(d/('raw.jpg' if k in ['02','06'] else 'ref.jpg')))
   j={'02':1,'06':3,'13':1,'14':2,'11':0}[k]
   im=cv2.resize(im[:,j*288:(j+1)*288],(576,768))
   for n,xy in refs[k].items():
    p=a['target_landmarks'][n]
    scale=1 if k in ['02','06','11'] else 1.5
    pred=np.array([p['x'],p['y']])*scale
    coord=np.array(xy)*2
    e=np.linalg.norm(pred-coord)
    errors.setdefault(n.split('_')[0],[]).append(e)
    rows.append([folder.name,k,n,p['status'],p['is_ground_truth_valid'],*coord,*pred,round(e,2)])
    cv2.line(im,tuple(coord.astype(int)),tuple(pred.astype(int)),(255,0,0),1)
    cv2.circle(im,tuple(coord.astype(int)),5,(0,255,0),2)
    cv2.circle(im,tuple(pred.astype(int)),3,(0,0,255),-1)
   if folder==d:cv2.imwrite(str(d/('reference_'+k+'.png')),im)
  if folder==d and k in ['02','09','17']:
   pair=np.hstack([cv2.imread(str(z/f.with_suffix('.png').name)) for z in [r,d]])
   cv2.imwrite(str(d/('compare_R11_R12_'+k+'.png')),pair)
 print(folder.name,len(drift),np.mean(drift),max(drift))
 for name,v in errors.items():print(name,len(v),round(np.mean(v),2),round(max(v),2))
with (d/'semantic.csv').open('w',newline='') as h:
 w=csv.writer(h);w.writerow('run case name status eligible x y predx predy err576'.split());w.writerows(rows)
