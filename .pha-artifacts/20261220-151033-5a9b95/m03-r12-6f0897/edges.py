def capture(frame,event,arg):
 if frame.f_code.co_name=='validate_warp_mesh' and event=='return':
  a=frame.f_locals
  if 'global_scale' in a:
   names=a['names']
   edges=[]
   for tri in a['triangles']:
    for i,j in zip(tri,(*tri[1:],tri[0])):
     s,t=[np.linalg.norm(a[n][i]-a[n][j]) for n in ('src_pts','dst_pts')]
     if s>8:edges.append((round(float(t/s/a['global_scale']),4),str(names[i] if i<len(names) else i),str(names[j] if j<len(names) else j),round(float(s),2),round(float(t),2)))
   print(k,min(edges),max(edges))
sys.setprofile(capture)
