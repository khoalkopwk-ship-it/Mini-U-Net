import cv2,numpy as np,json,csv
from pathlib import Path
b=Path(__file__).parent
a=b.parent/'m03-r14-c91e5f'
rows=list(csv.DictReader((a/'r6.csv').open(encoding='utf8')))
def data(i,z=a/'G'):return json.loads(next(z.glob(f'{i:02}*.json')).read_text(encoding='utf8'))
def save(name,rows):
 with (b/name).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
D=a.parent/'m03-r13-62cfcf/D'
src=[]
for i,refs in [(17,[(200,74),(68,479),(315,479)]),(19,[(193,72),(74,477),(308,477)]),(23,[(192,129),(69,484),(317,484)])]:
 for n,(x,y) in zip(['collar_center','hem_left','hem_right'],refs):
  r=dict(case=i,node=n,x=x,y=y)
  for z in [D,a/'G']:
   p=data(i,z)['source_landmarks'][n]
   r[z.name]=round(np.hypot(p['x']-x,p['y']-y),3)
  src.append(r);print(r)
save('source.csv',src)
for n in ['collar','hem']:
 print(n,[np.mean([r[z] for r in src if n in r['node']]) for z in 'DG'])
out=[];anchors=[]
for i in range(1,28):
 k=f'{i:02}';g=data(i);z=b/'H' if rows[i-1]['garment_type']=='long_sleeve' else a/'G'
 d=data(i,z);m=d['metrics'];mask=cv2.imread(str(a/(k+'.png')),0)
 if g['target_landmarks']!=d['target_landmarks']:print('changed',i,g['metrics']['poly_iou_unoccluded_target'],m['poly_iou_unoccluded_target'],d['manual_edit_reasons'])
 pts=d['target_landmarks']
 for p in pts.values():
  x,y=round(p['x']),round(p['y'])
  anchors.append(dict(case=k,**p,excluded=int(bool(mask[y,x])) if 0<=x<mask.shape[1] and 0<=y<mask.shape[0] else 1))
 leaks=sum(p['is_ground_truth_valid'] and (p['excluded'] or p['status']!='observed') for p in anchors if p['case']==k)
 errs=[]
 for r in csv.DictReader((a/'semantic.csv').open()):
  if r['run']=='G' and r['case']==k and r['excluded']=='False':
   p=pts[r['name']];s=576/mask.shape[1];errs.append(np.hypot(p['x']*s-float(r['refX576']),p['y']*s-float(r['refY768'])))
 out.append(dict(case=next(z.glob(k+'*.json')).stem,run=z.name,**{n:sum(p['status']=='observed' and p['name'].startswith(n) for p in pts.values()) for n in 'collar shoulder cuff elbow armpit side waist hem'.split()},obs=d['target_observed'],gt=d['target_gt_valid'],pixel=d['pixel_leaks'],lm=leaks,n=len(errs),error576=round(np.mean(errs),3) if errs else '',boundary=m['mean_obs_boundary_err_px'],iou=m['poly_iou_unoccluded_target'],manual=int(d['requires_manual_edit']),reason='|'.join(d['manual_edit_reasons']),valid=int(d['v5_is_valid']),stretch=d['v5_max_stretch'],**{n:d['v5_'+n] for n in ['flipped_triangles','degenerate_triangles','duplicate_pairs','self_intersections']}))
 assert not d['lm_leaks']
save('cases.csv',out);save('anchors.csv',anchors)
print({n:sum(r[n] for r in out) for n in 'manual valid pixel lm n gt obs'.split()},np.mean([r['iou'] for r in out]))
regions=sorted({p['region'] for p in anchors})
for r in out:
 k=r['case'][:2]
 for region in regions:
  r['obs_'+region]=sum(p['case']==k and p['region']==region and p['status']=='observed' for p in anchors)
 assert sum(r['obs_'+n] for n in regions)==r['obs']
 name=r['case']+'.png'
 if r['run']=='G':
  import shutil
  shutil.copyfile(a/'G'/name,b/('G_'+name))
 else:
  frames=[]
  for z in [a/'G',b/'H']:
   im=cv2.imread(str(z/name))
   frames.append(cv2.putText(cv2.copyMakeBorder(im,32,0,0,0,0),z.name+' '+name,(8,23),0,.6,(255,255,255)))
  assert cv2.imwrite(str(b/('G_vs_H_'+name)),np.vstack(frames))
save('cases.csv',out)
print('weighted error',sum(r['n']*(r['error576'] or 0) for r in out)/sum(r['n'] for r in out))
