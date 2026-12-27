"""Ensemble MLP emulator: circuit parameters (unit cube, 12) -> beta amplitude spectrum, CV, rates."""
import glob, pickle, numpy as np, jax, jax.numpy as jnp, optax
from .patient import BETA
from .twin import NAMES, LO, HI, MNAMES, MLO, MHI, smooth
IB = np.flatnonzero(BETA); NB = len(IB); D = len(NAMES); lo, hi = jnp.array(LO), jnp.array(HI); mlo, mhi = jnp.array(MLO), jnp.array(MHI)
ix = {k: i for i, k in enumerate(NAMES)}

def outputs(S, cv, rate):              # training targets: log smoothed amplitude (21), cv, 3 rates
    return np.concatenate([np.log(smooth(S)), [cv], rate[1:4] / 30])
def pack_bank(files, site="vgi"):
    U, Y = [], []
    for f in files:
        d = dict(np.load(f)); U.append(d["U"]); Y.append(np.array([outputs(d["gi" if site == "vgi" else "sn"][i], d["cv"][i, 0 if site == "vgi" else 1], d["rate"][i]) for i in range(len(d["U"]))]))
    return np.concatenate(U), np.concatenate(Y)

def init(key, sizes):
    ks = jax.random.split(key, len(sizes))
    return [(jax.random.normal(k, (a, b)) / np.sqrt(a), jnp.zeros(b)) for k, a, b in zip(ks, sizes[:-1], sizes[1:])]
def net(w, x):
    x = 2 * x - 1
    for i, (W, b) in enumerate(w[:-1]):
        h = jax.nn.silu(x @ W * 1.7 + b); x = h + x if h.shape == x.shape else h
    return x @ w[-1][0] + w[-1][1]

def train(U, Y, weight=None, n_ens=5, steps=5000, seed=0, hid=192, init_w=None, lr=2e-3):
    mu, sd = Y.mean(0), Y.std(0) + 1e-6; X, Z = jnp.array(U, jnp.float32), jnp.array((Y - mu) / sd, jnp.float32)
    pw = jnp.array(np.ones(len(U)) if weight is None else weight, jnp.float32); pw = pw / pw.sum()
    keys = jax.random.split(jax.random.PRNGKey(seed), n_ens)
    W = init_w if init_w is not None else jax.vmap(lambda k: init(k, [D, hid, hid, hid, Y.shape[1]]))(keys)
    opt = optax.adamw(optax.cosine_decay_schedule(lr, steps), weight_decay=3e-4)
    def L(w, x, z): return jnp.mean(optax.huber_loss(net(w, x), z))
    st = jax.vmap(opt.init)(W); cdf = jnp.cumsum(pw)
    @jax.jit
    def run(W, st, key):
        def step(c, k):
            W, st = c
            def one(w, s, kk):
                i = jnp.searchsorted(cdf, jax.random.uniform(kk, (256,))); g = jax.grad(L)(w, X[i], Z[i]); u, s = opt.update(g, s, w); return optax.apply_updates(w, u), s
            return jax.vmap(one)(W, st, jax.random.split(k, n_ens)), 0
        return jax.lax.scan(step, (W, st), jax.random.split(key, steps))[0]
    W, _ = run(W, st, jax.random.PRNGKey(seed + 1))
    return dict(W=W, mu=jnp.array(mu, jnp.float32), sd=jnp.array(sd, jnp.float32))

def predict(em, u):                     # -> (ens, ..., out)
    return jax.vmap(lambda w: net(w, u))(em["W"]) * em["sd"] + em["mu"]

def med_u(u, m, med=1.0):               # same map as twin.apply_med in unit coordinates
    p = lo + u * (hi - lo); d = mlo + m * (mhi - mlo); d = d * med
    p = p.at[ix["I_stn"]].add(10 * d[0]).at[ix["I_gpe"]].add(13 * d[0]).at[ix["I_gpi"]].add(6 * d[0])
    p = p.at[ix["g_gesn"]].multiply(1 - d[1]).at[ix["g_snge"]].multiply(1 - d[1]).at[ix["noise_sd"]].multiply(1 - d[2])
    return (p - lo) / (hi - lo)
RL = jnp.array([5., 15, 40]) / 30; RH = jnp.array([60., 110, 140]) / 30

def loss1(y, t):                        # y: emulator output, t: target vector [log S (21), cv]
    s, ts = y[:NB], t[:NB]
    pb = jnp.log(jnp.exp(s).mean()) - jnp.log(jnp.exp(ts).mean())
    a = s - jnp.log(jnp.exp(s).mean()); b = ts - jnp.log(jnp.exp(ts).mean()); r = y[NB+1:NB+4]
    return (pb / .05)**2 + jnp.mean((a - b)**2) / .15**2 + .25 * ((y[NB] - t[NB]) / .05)**2 + jnp.sum((jnp.maximum(RL - r, 0) * 6)**2 + (jnp.maximum(r - RH, 0) * 3)**2)

def propose(em, tOFF, tON, starts, n_iter=600, fix_noise0=False, fix_med0=False, lam=.15, seed=0):
    """Multi-start Adam through the emulator. tON may be None. starts: (n,12). Returns u, m, loss sorted."""
    has = tON is not None; tO = jnp.array(tOFF); tN = jnp.array(tON if has else tOFF); n = len(starts)
    logit = lambda x: jnp.log(jnp.clip(x, .01, .99) / (1 - jnp.clip(x, .01, .99)))
    m0 = (np.array([.25, .1, .1]) - MLO) / (MHI - MLO); key = jax.random.PRNGKey(seed)
    z = jnp.concatenate([logit(jnp.array(starts)), logit(jnp.array(m0)) + .6 * jax.random.normal(key, (n, 3))], 1)
    zero = jnp.array(-MLO / (MHI - MLO))
    def dec(q):
        u, m = jax.nn.sigmoid(q[:D]), jax.nn.sigmoid(q[D:])
        if fix_noise0: u = u.at[ix["noise_sd"]].set(0.).at[ix["shared"]].set(.5)
        if fix_med0: m = zero
        return u, m
    def L(q):
        u, m = dec(q); y = predict(em, u); l = jnp.mean(jax.vmap(lambda v: loss1(v, tO))(y))
        uo = med_u(u, m)
        if has: l = l + jnp.mean(jax.vmap(lambda v: loss1(v, tN))(predict(em, uo)))
        out = jnp.sum(jnp.maximum(-uo, 0)**2 + jnp.maximum(uo - 1, 0)**2) * 200   # stay where the emulator was trained
        return l + (out if has else 0) + lam * jnp.sum(((mlo + m * (mhi - mlo)) / .5)**2)
    opt = optax.adam(optax.cosine_decay_schedule(.08, n_iter)); g = jax.vmap(jax.value_and_grad(L))
    def step(c, _):
        z, s = c; l, d = g(z); d, s = opt.update(d, s); return (z + d, s), 0
    (z, _), _ = jax.lax.scan(step, (z, opt.init(z)), None, n_iter)
    l = jax.vmap(L)(z); o = jnp.argsort(l); u, m = jax.vmap(dec)(z[o]); return u, m, l[o]
propose_j = jax.jit(propose, static_argnames=("n_iter", "fix_noise0", "fix_med0"))
