from pathlib import Path
p=Path('processing/target_geometry.py')
s=p.read_text(encoding='utf8')
s=s.replace('        for side, sign in (("left", -1), ("right", 1)):', '''        repaired = set()
        for side, sign in (("left", -1), ("right", 1)):''',1)
s=s.replace('            for row in range(int(hy),','''            inner = pts_dict["cuff_inner_" + side][0]
            if 0 < sign * (inner - wx) < .05 * width and binary[int(hy), int(wx)]:
                pts_dict["hem_" + side] = (float(wx), hy)
                repaired.add("hem_" + side)
                continue
            for row in range(int(hy),''',1)
s=s.replace('                xs = np.flatnonzero(binary[int(py)])','''                xs = np.flatnonzero(binary[int(py)])
                if joint == "cuff" and not binary[int(py), int(px)]:
                    inner = pts_dict["cuff_inner_" + side][0]
                    for row in range(int(py), max(0, int(py - .08 * height)), -1):
                        support = np.flatnonzero(binary[row])
                        if len(support):
                            edge = support[-1 if sign > 0 else 0]
                            if sign * (edge - inner) > .065 * width and binary[row, int(inner)]:
                                pts_dict[name] = (float(edge), float(row))
                                pts_dict["cuff_inner_" + side] = (inner, float(row))
                                repaired.add("cuff_inner_" + side)
                                break
                    continue''',1)
s=s.replace('        landmarks[sp.id] = SemanticLandmarkPoint(','''        if gt == "long_sleeve" and sp.id in repaired:
            status, reason, conf = "inferred", "sleeve_merged_with_torso", 0.60
        landmarks[sp.id] = SemanticLandmarkPoint(''',1)
s=s.replace('    if is_sleeveless:\n        ap_l_pt, ap_l_meta = _balance','    if is_sleeveless or is_long:\n        ap_l_pt, ap_l_meta = _balance')
s=s.replace('        interp_lx = ap_l_pt','''        if is_long and l_name.startswith("side_upper"):
            # Use a shoulder-scaled sampling distance on elongated torsos.
            ry_l = min(ry_l, int(ap_l_pt[1] + max(10, .23 * sh_w)))
            ry_r = min(ry_r, int(ap_r_pt[1] + max(10, .23 * sh_w)))
        interp_lx = ap_l_pt''',1)
p.write_text(s,encoding='utf8')
