import pickle,glob,sys
from pathlib import Path
from processing.target_geometry import *
d=Path(__file__).parent
for k in sys.argv[1:]:
 args,kw=pickle.loads(next(d.glob(k+'*.bin')).read_bytes())
 exec((d/"tr.py").read_text());b=extract_target_geometry_bundle(*args,**kw)
 print(k,kw.keys(),b.garment_type)
 for obj in [b.source,b.target]:
  print(' '.join('%s:%d,%d'%(n,*obj.points_dict[n]) for n in get_contour_order(b.garment_type)))
 x,y,w,h=cv2.boundingRect(b.source.mask)
 for ry in range(y+h//2,y+h,h//12):
  print(ry,np.where(np.diff(np.pad(b.source.mask[ry],1)))[0][:12])
