import sys,time;sys.path.insert(0,'.')
from multiprocessing import Pool
from scipy.stats import qmc
from pdtwin.model import *
LO=dict(I_stn=15,I_gpe=0,I_gpi=5,g_gesn=.2,g_snge=.05,g_gege=.1,g_sngi=.05,g_gegi=.1,noise_sd=0,shared=0)
HI=dict(I_stn=45,I_gpe=30,I_gpi=30,g_gesn=3,g_snge=.9,g_gege=2.5,g_sngi=1,g_gegi=2.5,noise_sd=25,shared=1)
K=list(LO)
def f(a):
    i,x=a;o=run(dict(zip(K,x)),tmax=6000,seed=i,dec=100)
    P=[]
    for s in ('vgi','vsn','vge'):
        y=o[s][500:];w=[y[k:k+950]-y[k:k+950].mean() for k in range(0,len(y)-949,475)];P.append((np.abs(np.fft.rfft(np.array(w)))[:, :106]*100).astype(np.float32))
    return x,np.array(P),o['rate']
if __name__=='__main__':
    n=int(sys.argv[1]);U=qmc.Sobol(len(K),seed=1).random(n);X=np.array([LO[k] for k in K])+U*(np.array([HI[k]-LO[k] for k in K]))
    t=time.time()
    with Pool(4) as p:r=p.map(f,enumerate(X),chunksize=4)
    np.savez('results/scan.npz',X=X,K=K,A=np.array([q[1] for q in r]),rate=np.array([q[2] for q in r]));print(time.time()-t)
