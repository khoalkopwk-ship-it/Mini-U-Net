from pathlib import Path
import csv,cv2,statistics as st
d=Path(__file__).parent
r=d.parent/'m03-r10-6478c1'
for case in ['02','06']:
 ims=[]
 for folder,title in [(r,'R10'),(d,'R11')]:
  im=cv2.imread(str(folder/(case+'_manual.png')))
  cv2.putText(im,title,(10,30),0,.8,(0,0,255),2)
  ims.append(im)
 cv2.imwrite(str(d/(case+'_comparison.png')),cv2.hconcat(ims))
for folder in [r,d]:
 rows=list(csv.DictReader((folder/'manual.csv').open()))
 for group in ['collar','shoulder','cuff']:
  for status in ['observed','inferred']:
   v=[float(x['error_px']) for x in rows if x['group']==group and x['status']==status]
   if v:print(folder.name,group,status,len(v),round(st.mean(v),2),round(max(v),2))
 for case in ['02','06']:
  print(case,[round(float(x['error_px']),2) for x in rows if x['case']==case and x['group']=='cuff'])
