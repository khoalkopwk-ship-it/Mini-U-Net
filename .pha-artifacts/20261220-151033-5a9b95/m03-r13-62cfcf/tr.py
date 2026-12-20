def trace(f,e,a):
 if f.f_code.co_name=='extract_target_geometry' and e=='line' and f.f_lineno in [2337,2340,2345,2350,2528,2563,2600,2750]:
  print(f.f_lineno,*[f.f_locals.get(k) for k in ['sh_w','cl_pt','cc_pt','clp_cand','cl_occ','clp_occ']])
 return trace
sys.settrace(trace)
