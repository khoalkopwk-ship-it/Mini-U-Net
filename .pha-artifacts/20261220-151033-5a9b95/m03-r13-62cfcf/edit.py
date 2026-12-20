from pathlib import Path
p=Path('processing/target_geometry.py')
s=p.read_text(encoding='utf8')
s=s.replace('    outer_contour = _extract_main_outer_contour(binary)','''    if gt == "long_sleeve":
        # A scalloped hem can split the last row into narrow islands. Follow
        # the waist down to the last supported torso row before that split.
        x, y, width, height = cv2.boundingRect(binary)
        for side, sign in (("left", -1), ("right", 1)):
            wx, wy = pts_dict["waist_" + side]
            hx, hy = pts_dict["hem_" + side]
            if sign * (wx - hx) <= .07 * width:
                continue
            cx = int((pts_dict["waist_left"][0] + pts_dict["waist_right"][0]) / 2)
            for row in range(int(hy), max(int(wy), int(hy - .12 * height)), -1):
                span = _central_row_span(binary, row, cx)
                if span and abs(span[int(sign > 0)] - wx) < .045 * width:
                    pts_dict["hem_" + side] = (float(span[int(sign > 0)]), float(row))
                    break
        left, right = (pts_dict["hem_" + side][0] for side in ("left", "right"))
        for i, key in enumerate(("hem_mid_left", "hem_center", "hem_mid_right"), 1):
            px, py = pts_dict[key]
            tx = round(left + i * (right - left) / 4)
            if abs(tx - px) > .02 * width:
                bottom = _col_bottom(binary, tx, int(py - .1 * height), y + height - 1)
                if bottom is not None:
                    pts_dict[key] = (float(tx), float(bottom))
        # Limit extrapolation beyond the actual sleeve at the elbow and cuff.
        for side, sign in (("left", -1), ("right", 1)):
            for joint in ("elbow", "cuff"):
                name = joint + "_outer_" + side
                px, py = pts_dict[name]
                xs = np.flatnonzero(binary[int(py)])
                if len(xs):
                    edge = xs[-1 if sign > 0 else 0]
                    inner = pts_dict[joint + "_inner_" + side][0]
                    if sign * (px - edge) > .03 * width and sign * (edge - inner) > .05 * width:
                        pts_dict[name] = (float(edge), py)
    outer_contour = _extract_main_outer_contour(binary)''',1)
s=s.replace('    pts["armpit_left"] = ap_l_pt','''    # Couple the two armholes in shoulder-relative coordinates. A deep
    # neckline imposes a lower bound on the mesh row, even for inferred pits.
    def _balance_pit(pt, info, other, shoulder, opposite, index):
        offset = pt[1] - shoulder[1]
        peer = other[1] - opposite[1]
        if info[0] == "observed" or offset <= peer + .055 * torso_h:
            return pt, info
        row = int(np.ceil(max(min_ap_y, shoulder[1] + max(.2 * torso_h, peer))))
        span = _central_row_span(torso_mask, row, rib_cx)
        if span and row < pt[1] and abs(span[index] - pt[0]) < .12 * sh_w:
            return (float(span[index]), float(row)), info
        return pt, info

    if is_sleeveless:
        ap_l_pt, ap_l_meta = _balance_pit(ap_l_pt, ap_l_meta, ap_r_pt, s_l, s_r, 0)
        ap_r_pt, ap_r_meta = _balance_pit(ap_r_pt, ap_r_meta, ap_l_pt, s_r, s_l, 1)
    pts["armpit_left"] = ap_l_pt''')
p.write_text(s,encoding='utf8')
