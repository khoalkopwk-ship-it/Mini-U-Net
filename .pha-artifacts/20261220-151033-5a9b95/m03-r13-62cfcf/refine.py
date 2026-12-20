from pathlib import Path
p=Path('processing/target_geometry.py')
s=p.read_text(encoding='utf8')
s=s[:s.index('            if (meta[name]')] + '''            if abs(peak[0] - cc_pt[0]) > .25 * sh_w:
                continue
            if not _point_near_mask(hair, *pts[name], radius=10):
                continue
''' + s[s.index('            if not all(n in garment_dict'):]
p.write_text(s,encoding='utf8')
