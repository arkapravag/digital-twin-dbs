"""Per patient: controller choice vs best coarse setting, clinical, low dose; and whether its gain over clinical carries over to the other twins.  usage: 34_transfer.py"""
import pickle,glob,numpy as np
Z=[pickle.load(open(f,"rb")) for f in sorted(glob.glob("results/mab_no_zero/*.pkl"))]
b=np.random.default_rng(0).integers(0,8,(5000,8)); T=[]
for z in Z:
    W=z["reward"];n=len(z["runs"]);O=z["own_reward"];P=z["own_pb"].mean(-1);print(z["id"],"ctrl-best,-clin,-low",np.round((O[:,:1]-O[:,1:4]).mean(0),3),"pb ratio",np.round(np.exp(np.log(P[:,:4]/P[:,4:]).mean(0)),2))
    T.append([np.mean([np.mean([W[i,k]-W[-1,k] for k in range(W.shape[1]) if k!=i]) for i in range(n)]),np.mean([W[i,i]-W[-1,i] for i in range(n)])])
T=np.array(T)
for j,l in enumerate(["other twins minus clinical","own minus clinical (cross-check)"]): x=T[:,j];print(l,x.mean().round(4),np.percentile(x[b].mean(1),[2.5,97.5]).round(4),x.round(3))
