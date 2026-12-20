import cv2,numpy as np,json,csv
from pathlib import Path
b=Path(__file__).parent
a=b.parent/'m03-r14-c91e5f'
rows=list(csv.DictReader((a/'r6.csv').open(encoding='utf8')))
def data(i,z=a/'G'):return json.loads(next(z.glob(f'{i:02}*.json')).read_text(encoding='utf8'))
for group,col in [([17,19,23],'garment'),([10,11,24],'person')]:
 ims=[]
 for i in group:
  im=cv2.imread('dataset/samples/'+col+'s/'+rows[i-1][col])
  ims.append(cv2.resize(im,(384,512)))
  if col=='person':
   d=data(i);print(i,d["target_landmarks"]["side_upper_left"])
 cv2.imwrite(str(b/(col+'.jpg')),np.hstack(ims))
for i in [10,11,24]:
 m=cv2.imread(str(a/f'{i}.png'),0)
 print(i,m.shape)
 for n,p in data(i)['target_landmarks'].items():
  if n.startswith(('side','armpit','waist','sleeve','hem_center')):
   x,y=round(p['x']),round(p['y']);print(n,x,y,p['occlusion_reason'],m[y,x])
print(data(17)['source_landmarks']['hem_left'])
