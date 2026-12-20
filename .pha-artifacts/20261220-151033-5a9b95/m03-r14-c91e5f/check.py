from pathlib import Path
import json,cv2,numpy as np
d=Path(__file__).parent
for k in ['06','09','11','13','22']:
 for z in [d.parent/'m03-r13-62cfcf/D',d/'E',d/'F']:
  a=json.loads(next(z.glob(k+'*.json')).read_text(encoding='utf8'))
  print(k,z.name,a['metrics']['poly_iou_unoccluded_target'],[(n,p['x'],p['y']) for n,p in a['target_landmarks'].items() if n.startswith(('armpit','side_upper'))])
for k,pts in dict(zip(['04','07','11','13','06','12'],[[[94,194],[179,193],[93,207],[177,206]],[[81,165],[190,174],[83,190],[194,194]],[[100,180],[204,178],[105,193],[205,191]],[[82,211],[183,211],[74,246],[190,250]],[[116,211],[205,215],[109,235],[199,235]],[[94,180],[193,175],[96,196],[194,193]]])).items():
 m=cv2.resize(cv2.imread(str(d/(k+'.png')),0),(288,384),interpolation=cv2.INTER_AREA)
 print(k,[m[y-1:y+2,x-1:x+2].max() for x,y in pts])
