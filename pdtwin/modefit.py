"""Emulator-gradient fitting of ONE circuit with a shift per mode (brain state), and the beta axis used for slow dynamics."""
import numpy as np, jax, jax.numpy as jnp, optax
from .emulator import D, NB, predict, loss1, med_u, ix
from .twin import NAMES, MLO, MHI
MAXM = 8
Z0 = jnp.array(-MLO / (MHI - MLO))
def _modes(q, kind):
    u = jax.nn.sigmoid(q[:D])
    if kind == "med3":                               # three physiological variables (pd, synapses, drive)
        m = jax.nn.sigmoid(q[D:].reshape(MAXM, D)[:, :3]); m = m.at[0].set(Z0)
        return u, jax.vmap(lambda k: med_u(u, k))(m), jnp.sum(((MLO + m * (MHI - MLO)) / .5)**2, 1)
    d = .3 * jnp.tanh(q[D:].reshape(MAXM, D)); d = d.at[0].set(0.)
    return u, u + d, jnp.sum((d / .1)**2, 1)
def propose(em, T, w, starts, kind="all12", lam=.05, n_iter=500, seed=0):
    """T: (MAXM, 22) targets, mode 0 = reference; w: (MAXM,) weights.  Returns u, shifts (unit cube), loss; best first."""
    n = len(starts); s = jnp.clip(jnp.array(starts), .01, .99); key = jax.random.PRNGKey(seed)
    z = jnp.concatenate([jnp.log(s / (1 - s)), .15 * jax.random.normal(key, (n, MAXM * D))], 1)
    def L(q):
        u, um, pen = _modes(q, kind); y = predict(em, um)
        l = jnp.mean(jax.vmap(lambda v: jax.vmap(loss1)(v, T))(y), 0)
        out = jnp.sum(jnp.maximum(-um, 0)**2 + jnp.maximum(um - 1, 0)**2, 1) * 200
        return jnp.sum(w * (l + out + lam * pen))
    opt = optax.adam(optax.cosine_decay_schedule(.08, n_iter)); g = jax.vmap(jax.value_and_grad(L))
    def step(c, _): z, s = c; l, d = g(z); d, s = opt.update(d, s); return (z + d, s), 0
    (z, _), _ = jax.lax.scan(step, (z, opt.init(z)), None, n_iter); l = jax.vmap(L)(z); o = jnp.argsort(l)
    u, um, _ = jax.vmap(lambda q: _modes(q, kind))(z[o]); return u, jnp.clip(um, 0, 1) - u[:, None], l[o]
propose_j = jax.jit(propose, static_argnames=("kind", "n_iter"))
def logpb(em, u): return jnp.mean(jnp.log(jnp.mean(jnp.exp(predict(em, u)[..., :NB]), -1)), 0)
@jax.jit
def axis(em, u):
    """Unit-cube direction that raises log p_beta by 1 per unit (smallest-norm move, locally)."""
    g = jax.grad(lambda x: logpb(em, x))(u); g = jnp.where(((u < .03) & (g < 0)) | ((u > .97) & (g > 0)), 0., g); return g / jnp.maximum(jnp.sum(g * g), 1e-3)
