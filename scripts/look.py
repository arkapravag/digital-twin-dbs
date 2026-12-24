import numpy as np,glob,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from scipy.signal import welch
F=sorted(glob.glob('data/raw_lfp/*Off.npz'));F=[f for f in F if 'Move' not in f]
fig,ax=plt.subplots(5,5,figsize=(20,18));ax=ax.ravel()
for a,f in zip(ax,F):
    for g,ls in((f,'-'),(f.replace('Off','On'),'--')):
        try:d=np.load(g)
        except Exception:continue
        x=d['x_uV'];c=list(d['contacts']);ok=d['good'];sf=d['sf']
        for side,col in(('left','b'),('right','r')):
            i=[k for k,n in enumerate(c) if side in n]
            for p,q in zip(i[:-1],i[1:]):
                if ok[p]and ok[q]:
                    fr,P=welch(x[p]-x[q],sf,nperseg=4000);a.loglog(fr[2:200],P[2:200],col+ls,lw=.6)
    a.set_title(f.split('/')[-1][:14]);a.axvspan(13,35,alpha=.1)
plt.tight_layout();plt.savefig('psd.png',dpi=55)
