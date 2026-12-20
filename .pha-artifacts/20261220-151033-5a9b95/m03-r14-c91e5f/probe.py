import pickle,cv2,numpy as np,pathlib
import processing.target_geometry as tg
d=pathlib.Path(__file__).parent
for f in sorted(d.glob('*.bin')):
 args,kw=pickle.loads(f.read_bytes())
 b=tg.extract_target_geometry_bundle(*args,**kw)
 m=b.target.mask_analysis
 cv2.imwrite(str(d/(f.stem[:2]+'.png')),m.occluder_masks['gt_excluded'])
 if f.stem[:2] in ['11','13','06']:
  mask=m.raw_target_mask
  print(f.stem,mask.shape)
  for y in range(340,460,8):
   print(y,tg._row_segments(mask,y))
