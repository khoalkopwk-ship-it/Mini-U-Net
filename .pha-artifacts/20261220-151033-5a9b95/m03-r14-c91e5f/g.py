from pathlib import Path
d=Path(__file__).parent
s=(d/'E/source.txt').read_text(encoding='utf8')
v="""    structural = set()
    if gt == "sleeveless":
        # Recover a missing corner only when faint foreground continues
        # across the mirrored hem and differs from the image border.
        wl, wr = (pts_dict["waist_" + side][0] for side in ("left", "right"))
        span = wr - wl
        gray = cv2.cvtColor(garment_rgb, cv2.COLOR_RGB2GRAY)
        for side, peer, sign in (("left", "right", -1), ("right", "left", 1)):
            hx, hy = pts_dict["hem_" + side]
            ox, oy = pts_dict["hem_" + peer]
            tx, ty = round(wl + wr - ox), round(oy)
            if span > 20 and .15*span < sign*(tx-hx) < .4*span and 5 < tx < gray.shape[1]-5 and ty >= 8:
                strip = gray[ty-8:ty, min(tx,round(hx)):max(tx,round(hx))]
                bg = np.median(gray[ty-8:ty, :4 if sign < 0 else None] if sign < 0 else gray[ty-8:ty, -4:])
                if bg > 220 and strip.size and np.median(strip) <= bg-2 and np.mean(strip < bg) > .7:
                    pts_dict["hem_" + side] = (float(tx), float(ty))
                    structural.add("hem_" + side)
                    a, b = pts_dict["hem_left"], pts_dict["hem_right"]
                    for i, key in enumerate(("hem_mid_left", "hem_center", "hem_mid_right"), 1):
                        pts_dict[key] = tuple(u+(v-u)*i/4 for u, v in zip(a, b))
                        structural.add(key)

        # An asymmetric interior neckline may follow the back panel.
        # Seek a coherent transition from neutral lining to coloured fabric.
        lx, ly = pts_dict["collar_left_peak"]
        rx, ry = pts_dict["collar_right_peak"]
        width = rx-lx
        if width > 30 and abs(pts_dict["collar_left"][1]-pts_dict["collar_right"][1]) > .15*width:
            sat = cv2.cvtColor(garment_rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
            curve = {}
            for key in ("collar_left", "collar_center", "collar_right"):
                px, _ = pts_dict[key]
                start = round(max(ly,ry)+.18*width)
                band = sat[start:round(start+.65*width), max(0,round(px)-5):round(px)+6]
                if band.size and len(band)>12:
                    scores = np.median(band, axis=1)
                    jumps = scores[8:] - scores[:-8]
                    j = int(np.argmax(jumps))
                    if jumps[j]>65 and scores[j]<55:
                        curve[key] = (px, float(start+j+4))
            if len(curve)==3 and all(0 <= curve["collar_center"][1]-curve[key][1] < .2*width
                                     for key in ("collar_left", "collar_right")):
                pts_dict.update(curve)
                structural.update(curve)
"""
v=v.replace(':4 if sign < 0 else None',':4')
anchor='    outer_contour = _extract_main_outer_contour(binary)'
s=s.replace(anchor,v+anchor,1).replace('        if sp.id in repaired:', '''        if sp.id in structural:
            status, reason, conf = "inferred", "structural_estimate", 0.60
        if sp.id in repaired:''',1)
(d/'G').mkdir(exist_ok=True)
(d/'G/source.txt').write_text(s,encoding='utf8')

