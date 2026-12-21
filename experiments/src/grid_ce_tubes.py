from common import DATA
import numpy as np, jax, pickle, grid9 as G, dressing as D, time
d=pickle.load(open(DATA / "e1g9_s1.0.pkl","rb"))
m=G.Grid9(dk=d["dk"],kf=d["kf"],beta=(1,1)); E=D.Engine(m); t0=time.time()
insts=[dict(xi=i["xi"],path=i["path"],l=l) for l,i in enumerate(d["inst"])]
tubes=[E.riccati_d(i,tilt=True) for i in insts]
res={}
for temper in (1.0,):
    print("CE from tubes, temper",temper,flush=True)
    hist,ctrl=D.ce_refine(m,jax.random.PRNGKey(5),P=30000,iters=6,window=50,init=D.tube_ctrl(m,tubes,temper=temper),affine_from=3,monotone=True)
    res[temper]=[dict(logZ=h["logZ"],ess=h["ess"],relerr=h["relerr"],shares=np.asarray(h["shares"]).tolist()) for h in hist]
    if temper==1.0:
        lw,comps,rec=D.ce_paths(m,jax.random.PRNGKey(77),ctrl,P=20000,nrec=400)
        st=D.stats(lw,comps); res["final"]=dict(logZ=st["logZ"],ess=st["ess"],relerr=st["relerr"],shares=st["shares"].tolist())
        res["rec"]=dict(paths=rec[:,::5].astype(np.float32),w=np.exp(lw[:400]-lw[:400].max()),comps=comps[:400])
        print("final",res["final"],"%.0fs"%(time.time()-t0),flush=True)
d["ce_tubes"]=res; pickle.dump(d,open(DATA / "e1g9_s1.0.pkl","wb")); print("saved")
