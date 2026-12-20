import processing.target_geometry as t
orig=t._trace_pose_arm_sleeve
def trace(**kw):
 print(k,kw['side'],kw['e_pt'],kw['w_pt'],kw['vis_wrist'])
 cv2.imwrite(str(d/(k[:2]+'mask.png')),kw['raw_mask'])
 return orig(**kw)
t._trace_pose_arm_sleeve=trace
