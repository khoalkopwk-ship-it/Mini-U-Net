import processing.pipeline as pp,pickle
orig=pp.extract_target_geometry_bundle
def cache(*args,**kwargs):
 with (d/(k+'.bin')).open('wb') as f:pickle.dump((args,kwargs),f)
 return orig(*args,**kwargs)
pp.extract_target_geometry_bundle=cache
