from pathlib import Path
d=Path(__file__).parent
s=(d/'audit.py').read_text(encoding='utf-8-sig').replace("if (d/(k+'.json')).exists():continue","if int(row['index']) not in (6,16,10,14,22,27):continue")
exec(s.split(' im=visualize')[0]+"""
 for p in b.target.landmarks.values():
  if p.occlusion_reason=='gt_excluded_boundary':
   z=round(p.y),round(p.x)
   print(p.name,m.raw_target_mask[z],m.occluded_boundary_mask[z],[k for k,v in m.occluder_masks.items() if v[z]],flush=True)
""")
