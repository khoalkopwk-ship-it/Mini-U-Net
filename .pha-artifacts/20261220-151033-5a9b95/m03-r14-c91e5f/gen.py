from pathlib import Path
d=Path(__file__).parent
s=Path('processing/target_geometry.py').read_text(encoding='utf8')
E="""    # Look for a widening background wedge between sleeve and torso.
    # Parsing can bridge the narrow tip, so search RGB above the mask split.
    if is_long:
        gray = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2GRAY)
        def wedge(pt, info, sign):
            x, y = map(round, pt)
            radius = max(6, round(.12 * sh_w))
            lo, hi = max(0, x-radius), min(w, x+radius+1)
            top = max(int(np.ceil(min_ap_y)), y-radius)
            depth = max(4, radius//3)
            if top >= y or y+depth >= h or lo >= hi:
                return pt, info
            patch = gray[top:y+depth, lo:hi]
            # Require darker fabric on both flanks and sustained separation.
            floor = max(165, int(np.median(patch))+55)
            bright = patch > floor
            for j in range(y-top):
                cols = np.flatnonzero(bright[j])
                if not len(cols) or cols[0]<2 or cols[-1]>=hi-lo-2:
                    continue
                if len(cols)>depth or bright[j+depth].sum()<depth//2:
                    continue
                if not np.all(bright[j:j+depth].any(axis=1)):
                    continue
                px = lo + int(cols[0] if sign>0 else cols[-1]) - sign
                if abs(px-x) < .08*sh_w and not _point_near_mask(arms_hands, px, top+j, radius=6):
                    return (float(px), float(top+j)), ("inferred", "rgb_sleeve_gap", .68)
            return pt, info
        ap_l_pt, ap_l_meta = wedge(ap_l_pt, ap_l_meta, -1)
        ap_r_pt, ap_r_meta = wedge(ap_r_pt, ap_r_meta, 1)
"""
F="""    if is_long:
        c = max(cv2.findContours(raw_mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
        if len(c)>4:
            hull=cv2.convexHull(c,returnPoints=False)
            defects=cv2.convexityDefects(c,hull)
            for _,_,idx,depth in ([] if defects is None else defects[:,0]):
                x,y=map(float,c[idx,0])
                if depth<256*.08*sh_w or y<min_ap_y:continue
                if np.hypot(x-ap_l_pt[0],y-ap_l_pt[1])<.12*sh_w:
                    ap_l_pt,ap_l_meta=(x,y),("inferred","concavity",.65)
                if np.hypot(x-ap_r_pt[0],y-ap_r_pt[1])<.12*sh_w:
                    ap_r_pt,ap_r_meta=(x,y),("inferred","concavity",.65)
"""
for k,v in [('E',E),('F',F)]:
 (d/k).mkdir(exist_ok=True)
 anchor='    pts["armpit_left"] = ap_l_pt'
 (d/k/'source.txt').write_text(s.replace(anchor,v+anchor),encoding='utf8')
