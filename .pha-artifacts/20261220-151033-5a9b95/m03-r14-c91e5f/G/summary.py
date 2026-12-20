from pathlib import Path
import json,csv,random,statistics as st
from collections import defaultdict
d=Path(__file__).parent
files=sorted(d.glob('[0-9]*.json'))
assert len(files)==27
regions=defaultdict(list)
rows=[]
for f,r in zip(files,csv.DictReader((d/'r6.csv').open(encoding='utf-8-sig'))):
 assert r['case_id'] in f.stem
 a=json.loads(f.read_text(encoding='utf8'))
 m=a['metrics']
 for p in a['target_landmarks'].values():regions[p['region']].append(p)
 rows.append(dict(case=f.stem,obs=a['target_observed'],inf=a['target_inferred'],gt=a['target_gt_valid'],pixel=a['pixel_leaks'],lm=len(a['lm_leaks']),valid=int(a['v5_is_valid']),manual=int(a['requires_manual_edit']),iou=m['poly_iou_unoccluded_target'],delta=round(m['poly_iou_unoccluded_target']-float(r['r6_iou_unocc']),5),err=m['mean_obs_boundary_err_px'],drift=m['max_sleeve_arm_drift_norm'],stretch=a['v5_max_stretch'],mesh=sum(a['v5_'+x] for x in ['flipped_triangles','degenerate_triangles','duplicate_pairs','self_intersections']),reasons=a['manual_edit_reasons']))
def save(name,items):
 with (d/name).open('w',encoding='utf8',newline='') as h:
  w=csv.DictWriter(h,items[0]);w.writeheader();w.writerows(items)
save('pairs.csv',rows)
groups=[]
for k,v in regions.items():
 obs=sum(p['status']=='observed' for p in v)
 b=[p['boundary_dist_px'] for p in v if p['is_ground_truth_valid']]
 groups.append(dict(region=k,obs=obs,inf=len(v)-obs,gt=len(b),mean_px=round(st.mean(b),3) if b else None,max_px=max(b,default=None)))
save('regions.csv',groups)
print({k:sum(x[k] for x in rows) for k in 'obs inf gt pixel lm valid manual mesh'.split()})
print('mean IoU, contour px, changed IoUs',st.mean(x['iou'] for x in rows),st.mean(x['err'] for x in rows),sum(bool(x['delta']) for x in rows))
for x in rows:
 if any(i in x['case'] for i in ['00035_00','00071_00','00013_00']):print(x)
print('seed 9',*[f.with_suffix('.png').name for f in random.Random(9).sample(files,3)])

