from pathlib import Path
p=Path('processing/target_geometry.py')
s=p.read_text(encoding='utf8')
s=s[:s.index('    # For a hidden neckline')] + s[s.index('    collar_max_y = max(cl_pt'):]
s=s[:s.index('        if is_sleeveless and l_name.startswith')] + s[s.index('        interp_lx = ap_l_pt'):]
s=s.replace('    if gt == "long_sleeve":\n        # A scalloped','    repaired = set()\n    if gt == "long_sleeve":\n        # A scalloped').replace('        repaired = set()\n        for side','        for side')
s=s.replace('if gt == "long_sleeve" and sp.id in repaired:', 'if sp.id in repaired:')
p.write_text(s,encoding='utf8')
