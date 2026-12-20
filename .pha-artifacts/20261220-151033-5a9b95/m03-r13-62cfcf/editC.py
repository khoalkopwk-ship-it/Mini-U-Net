from pathlib import Path
p=Path('processing/target_geometry.py')
s=p.read_text(encoding='utf8')
s=s[:s.index('        if is_long and l_name.startswith')] + s[s.index('        interp_lx = ap_l_pt'):]
s=s.replace('    if is_sleeveless or is_long:\n        ap_l_pt','    if is_sleeveless:\n        ap_l_pt')
s=s.replace('    collar_max_y = max(cl_pt','''    # For a hidden neckline viewed obliquely, transfer the source depth
    # fraction along the projected strap-to-centre chord before cap checks.
    if is_sleeveless and garment_dict:
        for side, peak in (("left", clp_cand), ("right", crp_cand)):
            name = "collar_" + side
            if meta[name][0] != "inferred" or abs(peak[0] - cc_pt[0]) > .20 * sh_w:
                continue
            if not all(n in garment_dict for n in (name, name + "_peak", "collar_center")):
                continue
            top = garment_dict[name + "_peak"][1]
            depth = garment_dict["collar_center"][1] - top
            if depth > 8 and cc_pt[1] - peak[1] > .25 * sh_w:
                t = float(np.clip((garment_dict[name][1] - top) / depth, .35, .75))
                pts[name] = tuple(a + t * (b - a) for a, b in zip(peak, cc_pt))
        cl_pt, cr_pt = pts["collar_left"], pts["collar_right"]
    collar_max_y = max(cl_pt''',1)
s=s.replace('        interp_lx = ap_l_pt','''        if is_sleeveless and l_name.startswith("side_upper"):
            # Preserve a short upper seam when a deep collar pushes the
            # mesh pits below their anatomical pose estimates.
            ry_l -= min((ry_l - int(ap_l_pt[1]) - 8) // 2, round(max(0, min_ap_y - pose_ap_ly) * .5))
            ry_r -= min((ry_r - int(ap_r_pt[1]) - 8) // 2, round(max(0, min_ap_y - pose_ap_ry) * .5))
        interp_lx = ap_l_pt''',1)
p.write_text(s,encoding='utf8')
