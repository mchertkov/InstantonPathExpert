"""Instanton + Gaussian (Riccati) dressing + exact importance weights for composed path laws.

A model supplies (all in jax.numpy):
    drift(x, t) -> (d,)      nominal composed drift  bbar
    sigma(x)    -> (d, m)    common noise matrix (may be degenerate, may depend on x)
    V(x, t)     -> scalar    correction potential V_beta (+ running query U)
    logg_list   -> list of terminal log-preferences, one per 'or' component g_l
    x0 (d,), T, N (time steps)
    barrier(x)  -> scalar    optional soft penalty keeping instantons out of forbidden regions (not part of the target)
    post(x)     -> x         optional map applied after each SDE step (e.g. reflection at a wall)

The target is  P*(dX) ∝ sum_l g_l(X_T) exp(-int V dt) Q_bbar(dX).
"""
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update("jax_enable_x64", True)


class Engine:
    def __init__(self, model):
        self.M = model
        self.dt = model.T / model.N
        self.ts = jnp.arange(model.N) * self.dt
        self._fwd = jax.jit(self._forward)
        self._vg = {}

    # ------------------------------------------------------------ deterministic forward map in noise space
    def _forward(self, xi):
        M, dt = self.M, self.dt
        def step(x, inp):
            t, z = inp
            xn = x + M.drift(x, t) * dt + M.sigma(x) @ z * jnp.sqrt(dt)
            return xn, xn
        _, xs = jax.lax.scan(step, M.x0, (self.ts, xi))
        return jnp.vstack([M.x0[None], xs])

    def _J(self, xi, l):
        M, dt = self.M, self.dt
        path = self._forward(xi)
        Vs = jax.vmap(M.V)(path[:-1], self.ts)
        bar = jnp.sum(jax.vmap(M.barrier)(path)) * dt if hasattr(M, "barrier") else 0.0
        return 0.5 * jnp.sum(xi**2) + jnp.sum(Vs) * dt - M.logg_list[l](path[-1]) + bar

    def instanton(self, xi0, l, maxiter=4000):
        if l not in self._vg: self._vg[l] = jax.jit(jax.value_and_grad(lambda z: self._J(z, l)))
        vg = self._vg[l]; shape = xi0.shape
        def f(z):
            v, g = vg(jnp.asarray(z).reshape(shape)); return float(v), np.asarray(g, float).ravel()
        r = minimize(f, np.asarray(xi0, float).ravel(), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter, maxfun=2 * maxiter))
        xi = r.x.reshape(shape)
        path = np.asarray(self._fwd(jnp.asarray(xi)))
        return dict(xi=xi, path=path, J=float(r.fun), l=l, nit=r.nit)

    def _Jpath(self, xs, l):
        """Minimum-action form for invertible sigma: variables are the path points x_1..x_N."""
        M, dt = self.M, self.dt
        path = jnp.vstack([M.x0[None], xs])
        def xi_of(x, xn, t):
            return jnp.linalg.solve(M.sigma(x), xn - x - M.drift(x, t) * dt) / jnp.sqrt(dt)
        xi = jax.vmap(xi_of)(path[:-1], path[1:], self.ts)
        Vs = jax.vmap(M.V)(path[:-1], self.ts)
        bar = jnp.sum(jax.vmap(M.barrier)(path)) * dt if hasattr(M, "barrier") else 0.0
        return 0.5 * jnp.sum(xi**2) + jnp.sum(Vs) * dt - M.logg_list[l](path[-1]) + bar, xi

    def instanton_path(self, path0, l, maxiter=20000, gtol=1e-8):
        key = ("p", l)
        if key not in self._vg:
            self._vg[key] = jax.jit(jax.value_and_grad(lambda z: self._Jpath(z, l)[0]))
            self._vg[("xi", l)] = jax.jit(lambda z: self._Jpath(z, l)[1])
        vg = self._vg[key]; shape = (self.M.N, self.M.d)
        def f(z):
            v, g = vg(jnp.asarray(z).reshape(shape)); return float(v), np.asarray(g, float).ravel()
        r = minimize(f, np.asarray(path0[1:], float).ravel(), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter, maxfun=2 * maxiter, gtol=gtol, maxcor=30))
        xs = r.x.reshape(shape)
        xi = np.asarray(self._vg[("xi", l)](jnp.asarray(xs)))
        path = np.vstack([np.asarray(self.M.x0)[None], xs])
        return dict(xi=xi, path=path, J=float(r.fun), l=l, nit=r.nit, msg=str(r.message))

    def action_parts(self, inst):
        """Split the action into noise cost, correction-potential cost and terminal preference."""
        M, dt = self.M, self.dt; path = jnp.asarray(inst["path"])
        Vs = float(jnp.sum(jax.vmap(M.V)(path[:-1], self.ts)) * dt)
        return dict(noise=0.5 * float(np.sum(inst["xi"]**2)), V=Vs, logg=float(M.logg_list[inst["l"]](path[-1])))

    # ------------------------------------------------------------ Riccati tube along an instanton
    def riccati(self, inst, sub=8):
        """Backward integration of  phi = c + p.dx - 1/2 dx^T A dx  around the instanton path x*(t), from the HJB
        d_t phi + H = 0,  H = b.grad phi + 1/2 tr(a Hess phi) + 1/2 grad phi^T a grad phi - V, with a = a(x):
            p' = -grad_x Hf + A (b + a p - xdot*)
            A' =  Hess_x Hf - A K - K^T A + A a A,      K = d/dx (b + a p)
            c' =  p.(xdot* - b) + 1/2 tr(aA) - 1/2 p^T a p + V
        Hf(x; p) = p.b + 1/2 p^T a p - V (Laplace order); terminal p=grad log g, A=-Hess log g, c=log g."""
        M, dt, N = self.M, self.dt, self.M.N
        path = jnp.asarray(inst["path"]); lg = M.logg_list[inst["l"]]
        xdot = (path[1:] - path[:-1]) / dt
        a_of = lambda x: M.sigma(x) @ M.sigma(x).T
        # Hfun(x; p, A, t) = p.b - 1/2 tr(a A) + 1/2 p^T a p - V : the HJB Hamiltonian with (p, A) frozen.
        # Its x-gradient and x-Hessian carry all state dependence of b, a (multiplicative noise) and V.
        # Laplace-consistent ordering: the O(1) term -1/2 tr(a A) is kept in c' but not in the p and A equations
        # (its gradient only shifts p at O(1), which does not change c at Laplace order).
        Hf = lambda x, p, A, t: p @ M.drift(x, t) + 0.5 * p @ a_of(x) @ p - M.V(x, t)
        gH = jax.grad(Hf); HH = jax.hessian(Hf)
        Kf = jax.jacfwd(lambda x, p, t: M.drift(x, t) + a_of(x) @ p)     # Jacobian of the tilted velocity b + a p
        xT = path[-1]
        p = jax.grad(lg)(xT); A = -jax.hessian(lg)(xT); c = lg(xT)
        P = np.zeros((N + 1, M.d)); AA = np.zeros((N + 1, M.d, M.d)); CC = np.zeros(N + 1)
        P[N], AA[N], CC[N] = p, A, c
        h = dt / sub
        def rhs(p, A, x, xd, t):
            a = a_of(x); b = M.drift(x, t); v = M.V(x, t); K = Kf(x, p, t)
            pd = -gH(x, p, A, t) + A @ (b + a @ p - xd)
            Ad = HH(x, p, A, t) - A @ K - K.T @ A + A @ a @ A
            cd = p @ (xd - b) + 0.5 * jnp.trace(a @ A) - 0.5 * p @ a @ p + v
            return pd, 0.5 * (Ad + Ad.T), cd
        @jax.jit
        def back(p, A, c, x0_, x1_, xd, t):
            # sub-stepped Heun (RK2) backward from x1_ (time t+dt) to x0_ (time t), path linear in between
            def body(k, carry):
                p, A, c = carry; s1 = 1.0 - k / sub; s2 = 1.0 - (k + 1) / sub
                xa = x0_ + s1 * (x1_ - x0_); xb = x0_ + s2 * (x1_ - x0_)
                pd, Ad, cd = rhs(p, A, xa, xd, t + s1 * dt)
                pp, AA_, cc = p - h * pd, A - h * Ad, c - h * cd
                pd2, Ad2, cd2 = rhs(pp, AA_, xb, xd, t + s2 * dt)
                return (p - 0.5 * h * (pd + pd2), A - 0.5 * h * (Ad + Ad2), c - 0.5 * h * (cd + cd2))
            return jax.lax.fori_loop(0, sub, body, (p, A, c))
        for n in range(N - 1, -1, -1):
            p, A, c = back(p, A, c, path[n], path[n + 1], xdot[n], self.ts[n])
            P[n], AA[n], CC[n] = p, A, c
        return dict(path=np.asarray(path), p=P, A=AA, c=CC, logZ_laplace=float(CC[0]), l=inst["l"])

    def riccati_d(self, inst, tilt=False):
        """Discrete-time Gaussian dressing, exact for the Gaussian step kernel x' ~ N(F(x), Sigma), F = x + b dt,
        Sigma = S S^T dt (frozen at x*_n).  With phi_{n+1} = c + p.m - 1/2 m^T A m,  m = x' - x*_{n+1}:
            G = (I + A Sigma)^{-1},  p' = G p,  A' = G A,  K = c + 1/2 p^T G^T Sigma p - 1/2 log det(I + Sigma A)
            (v3: v2 had p^T Sigma G^T p, which is wrong unless A and Sigma commute)
            q = p' - A' m0,  m0 = F(x*_n) - x*_{n+1}
            c_n = K + p'.m0 - 1/2 m0^T A' m0 - V dt,  p_n = J_F^T q - grad V dt,  A_n = J_F^T A' J_F - sum_k q_k Hess F_k + Hess V dt
        Needs no inverse of Sigma (degenerate noise allowed) and no small-dt assumption (stiff modes are exact)."""
        M, dt, N = self.M, self.dt, self.M.N
        path = jnp.asarray(inst["path"]); lg = M.logg_list[inst["l"]]; I = jnp.eye(M.d)
        Fm = lambda x, t: x + M.drift(x, t) * dt
        JF = jax.jacfwd(Fm); HqF = jax.hessian(lambda x, q, t: q @ Fm(x, t))
        gV = jax.grad(M.V); HV = jax.hessian(M.V)
        @jax.jit
        def back(p, A, c, x, xn, t):
            S = M.sigma(x); Sig = S @ S.T * dt
            G = jnp.linalg.solve(I + A @ Sig, I)
            pp = G @ p; Ap = G @ A; Ap = 0.5 * (Ap + Ap.T)
            K = c + 0.5 * p @ G.T @ Sig @ p - 0.5 * jnp.linalg.slogdet(I + Sig @ A)[1]   # v3: was p Sig G^T p (wrong unless A, Sig commute)
            m0 = Fm(x, t) - xn; q = pp - Ap @ m0
            cn = K + pp @ m0 - 0.5 * m0 @ Ap @ m0 - M.V(x, t) * dt
            J = JF(x, t)
            pn = J.T @ q - gV(x, t) * dt
            An = J.T @ Ap @ J - HqF(x, q, t) + HV(x, t) * dt
            return pn, 0.5 * (An + An.T), cn
        xT = path[-1]; p = jax.grad(lg)(xT); A = -jax.hessian(lg)(xT); c = lg(xT)
        if tilt:   # threshold events: exponential tilt at T (no terminal curvature along the event's normal)
            nrm = p / (jnp.linalg.norm(p) + 1e-30); A = A - jnp.outer(nrm, nrm) * (nrm @ A @ nrm)
        P = np.zeros((N + 1, M.d)); AA = np.zeros((N + 1, M.d, M.d)); CC = np.zeros(N + 1)
        P[N], AA[N], CC[N] = p, A, c
        for n in range(N - 1, -1, -1):
            p, A, c = back(p, A, c, path[n], path[n + 1], self.ts[n])
            P[n], AA[n], CC[n] = p, A, c
        return dict(path=np.asarray(path), p=P, A=AA, c=CC, logZ_laplace=float(CC[0]), l=inst["l"], discrete=True)

    # ------------------------------------------------------------ batch guided sampling with exact weights
    def sample(self, Npaths, key, tubes=(), mode="tubes", openloop=None, defensive=None, doob=None, psd=True,
               record=None, shifts=(0,)):
        """mode: 'nominal' | 'tubes' (or-mixture of Riccati tubes) | 'openloop' (instanton noise shift) | 'doob'
        Returns log-weights log[dP*/dQhat] * Z, terminal states, and optional recorded statistics."""
        M, dt, N = self.M, self.dt, self.M.N
        if tubes:
            TP = jnp.asarray(np.stack([t["path"] for t in tubes]))             # (L, N+1, d)
            TPp = jnp.asarray(np.stack([t["p"] for t in tubes]))
            TA = np.stack([t["A"] for t in tubes])
            if psd:  # clamp each tube curvature to be positive semidefinite (guide only; weights stay exact)
                w_, V_ = np.linalg.eigh(TA); TA = np.einsum("lnij,lnj,lnkj->lnik", V_, np.maximum(w_, 0), V_)
            TA = jnp.asarray(TA); TC = jnp.asarray(np.stack([t["c"] for t in tubes]))
        def dguide(x, n, b, S):
            # discrete-optimal mean shift for the step n -> n+1 under the or-mixture of discrete tubes
            Sig = S @ S.T * dt; I = jnp.eye(M.d)
            m = x + b * dt - TP[:, n + 1]                                            # (L, d)
            def comp(A, p, c, mm):
                G = jnp.linalg.solve(I + A @ Sig, I); pp = G @ p; Ap = G @ A
                K = c + 0.5 * p @ G.T @ Sig @ p - 0.5 * jnp.linalg.slogdet(I + Sig @ A)[1]   # v3: was p Sig G^T p (wrong unless A, Sig commute)
                return K + pp @ mm - 0.5 * mm @ Ap @ mm, pp - Ap @ mm
            psi, q = jax.vmap(comp)(TA[:, n + 1], TPp[:, n + 1], TC[:, n + 1], m)
            w = jax.nn.softmax(psi)
            return S.T @ (w @ q)
        def guide(x, n):
            if mode == "nominal": return jnp.zeros(M.d)
            if mode == "doob": return doob(x, n)
            if mode == "openloop": return None
            # or-mixture over tubes and over time-shifted copies of each tube (collective coordinate along the
            # soft time-shift mode): component (l, tau) is the Gaussian tube of instanton l evaluated at step n + tau
            ns = jnp.clip(n + SH, 0, N)                                            # (K,)
            Pn, Ppn, An, Cn = TP[:, ns], TPp[:, ns], TA[:, ns], TC[:, ns]           # (L, K, ...)
            dx = x[None, None, :] - Pn
            phi = (Cn + jnp.einsum("lkd,lkd->lk", Ppn, dx) - 0.5 * jnp.einsum("lkd,lkde,lke->lk", dx, An, dx)).ravel()
            grad = (Ppn - jnp.einsum("lkde,lke->lkd", An, dx)).reshape(-1, M.d)
            if defensive is not None:   # constant component: a share of the nominal process
                phi = jnp.concatenate([phi, jnp.array([TC[0, n] + defensive])]); grad = jnp.vstack([grad, jnp.zeros((1, M.d))])
            w = jax.nn.softmax(phi)
            return w @ grad
        SH = jnp.asarray(np.asarray(shifts, int))
        OL = jnp.asarray(openloop) / jnp.sqrt(dt) if openloop is not None else None
        def one(key):
            def step(carry, inp):
                x, lw, cv = carry; n, k = inp
                t = n * dt; S = M.sigma(x); b = M.drift(x, t)
                if mode == "openloop": v = OL[n]
                elif mode == "dtubes": v = dguide(x, n, b, S)
                else: v = S.T @ guide(x, n)
                z = jax.random.normal(k, (M.m,))
                xn = x + (b + S @ v) * dt + S @ z * jnp.sqrt(dt)
                if hasattr(M, "post"): xn = M.post(xn)
                lw = lw - v @ z * jnp.sqrt(dt) - 0.5 * v @ v * dt
                cv = cv + M.V(x, t) * dt
                out = record(x) if record is not None else 0.0
                return (xn, lw, cv), out
            keys = jax.random.split(key, N)
            (xT, lw, cv), rec = jax.lax.scan(step, (M.x0, 0.0, 0.0), (jnp.arange(N), keys))
            comps = jnp.array([lg(xT) for lg in M.logg_list])
            return lw - cv + jax.scipy.special.logsumexp(comps), xT, comps, rec
        f = jax.jit(jax.vmap(one))
        out_lw, out_x, out_c, out_r = [], [], [], []
        for ks in np.array_split(np.asarray(jax.random.split(key, Npaths)), max(1, Npaths // 2000)):
            a, b, c, r = f(jnp.asarray(ks)); out_lw.append(np.asarray(a)); out_x.append(np.asarray(b)); out_c.append(np.asarray(c)); out_r.append(np.asarray(r))
        return np.concatenate(out_lw), np.concatenate(out_x), np.concatenate(out_c), np.concatenate(out_r)


def stats(lw, comps=None):
    lw = np.asarray(lw); m = lw.max(); w = np.exp(lw - m); mean = w.mean()
    out = dict(logZ=float(np.log(mean) + m), cv2=float(w.var() / mean**2), ess=float(w.sum()**2 / (w**2).sum() / len(w)),
               relerr=float(np.sqrt(w.var() / len(w)) / mean))
    if comps is not None:   # route shares: posterior responsibility of each 'or' component at the endpoint
        r = np.exp(comps - comps.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
        out["shares"] = (w[:, None] * r).sum(0) / w.sum()
    return out


# ====================================================================== adaptive (cross-entropy) Gaussian dressing
class Ensemble:
    """Lock-step ensemble simulator (all paths advance together) with exact Girsanov weights and per-step weighted
    statistics, for cross-entropy refinement of an affine feedback control  v_n(x) = k_n + K_n (x - mu_n).
    The control is a mean shift of the Gaussian step kernel, so the weights stay exact for any control."""
    def __init__(self, model):
        self.M = model; self.dt = model.T / model.N

    def _step_noise(self, key, n, P):
        return jax.random.normal(jax.random.fold_in(key, n), (P, self.M.m))

    def run(self, key, P, ctrl_fn, wts=None, chunk=None, nrec=0):
        """ctrl_fn(x (P,d), n) -> v (P,m).  Returns log-weights, endpoints, comps; if wts is given (P,), instead returns
        per-step weighted sufficient statistics for the regression of the realized noise on (1, x)."""
        M, dt, N = self.M, self.dt, self.M.N
        drift = jax.vmap(M.drift, (0, None)); sig = jax.vmap(M.sigma); Vf = jax.vmap(M.V, (0, None))
        post = jax.vmap(M.post) if hasattr(M, "post") else (lambda x: x)
        X0 = jnp.tile(M.x0[None], (P, 1))
        def step(carry, n):
            X, lw = carry
            S = sig(X); b = drift(X, n * dt); v = ctrl_fn(X, n)
            z = self._step_noise(key, n, P)
            Xn = post(X + (b + jnp.einsum("pij,pj->pi", S, v)) * dt + jnp.einsum("pij,pj->pi", S, z) * jnp.sqrt(dt))
            lw = lw - jnp.sum(v * z, 1) * jnp.sqrt(dt) - 0.5 * jnp.sum(v * v, 1) * dt - Vf(X, n * dt) * dt
            if wts is None: return (Xn, lw), (X[:nrec] if nrec else None)
            y = z / jnp.sqrt(dt) + v                                               # realized noise / sqrt(dt)
            phi = jnp.concatenate([jnp.ones((P, 1)), X], 1)
            return (Xn, lw), (jnp.einsum("p,pi,pj->ij", wts, phi, phi), jnp.einsum("p,pi,pj->ij", wts, phi, y))
        (XT, lw), st = jax.lax.scan(step, (X0, jnp.zeros(P)), jnp.arange(N))
        if wts is not None: return st
        comps = jnp.stack([jax.vmap(lg)(XT) for lg in M.logg_list], 1)
        if nrec: return lw + jax.scipy.special.logsumexp(comps, 1), XT, comps, st
        return lw + jax.scipy.special.logsumexp(comps, 1), XT, comps

    def fit(self, key, P, ctrl_fn, lw, window=20, ridge=1e-1, affine=True):
        """One cross-entropy update: weighted least squares of the realized noise on (1, x - mu), with x - mu
        standardized per time window and a ridge on the feedback gains; pooled over time windows."""
        w = np.exp(lw - lw.max()); w = jnp.asarray(w / w.sum())
        G, Hm = jax.jit(lambda k: self.run(k, P, ctrl_fn, wts=w))(key)
        G, Hm = np.asarray(G), np.asarray(Hm); N, d1 = G.shape[0], G.shape[1]; d = d1 - 1; m = self.M.m
        kk = np.zeros((N, m)); KK = np.zeros((N, m, d)); MU = np.zeros((N, d))
        for a in range(0, N, window):
            Gs = G[a:a + window].sum(0); Hs = Hm[a:a + window].sum(0); W = Gs[0, 0]
            mu = Gs[0, 1:] / W; C = Gs[1:, 1:] / W - np.outer(mu, mu)              # weighted mean / covariance of x
            ybar = Hs[0] / W; Cxy = Hs[1:] / W - np.outer(mu, ybar)
            k = ybar; K = np.zeros((m, d))
            if affine:
                sd = np.sqrt(np.maximum(np.diag(C), 1e-12)); Cn = C / np.outer(sd, sd)
                K = (np.linalg.solve(Cn + ridge * np.eye(d), Cxy / sd[:, None]) / sd[:, None]).T
            kk[a:a + window], KK[a:a + window], MU[a:a + window] = k, K, mu
        kk, KK, MU = jnp.asarray(kk), jnp.asarray(KK), jnp.asarray(MU)
        return lambda X, n: kk[n][None] + (X - MU[n][None]) @ KK[n].T

def ce_refine(model, key, P=20000, iters=4, init=None, window=20, ridge=1e-1, verbose=True, mix=0.5, affine_from=1,
              monotone=False):
    """Cross-entropy refinement from an initial control (default: none).  With monotone=True a refitted control is
    kept only if it does not lower the ESS of the previous round (a safeguard when the ESS is tiny).
    Returns the history of (logZ, ess, relerr, shares) and the final control."""
    ens = Ensemble(model); ctrl = init or (lambda X, n: jnp.zeros((X.shape[0], model.m)))
    hist = []; best = None
    for it in range(iters + 1):
        k = jax.random.fold_in(key, it)
        lw, XT, comps = jax.jit(lambda kk: ens.run(kk, P, ctrl))(k)
        st = stats(np.asarray(lw), np.asarray(comps))
        if monotone and best is not None and st["ess"] < best[0]["ess"]:
            if verbose: print("  CE it %d  rejected (ess %.4f); keeping previous control" % (it, st["ess"]), flush=True)
            ctrl = best[1]; lw, XT, comps = jax.jit(lambda kk: ens.run(kk, P, ctrl))(k)
            st = stats(np.asarray(lw), np.asarray(comps))
        hist.append(st); best = (st, ctrl, lw)
        if verbose: print("  CE it %d  logZ %.3f relerr %.3f ess %.4f shares %s" % (it, st["logZ"], st["relerr"], st["ess"], np.round(st["shares"], 3)), flush=True)
        if it < iters:
            new = ens.fit(k, P, ctrl, np.asarray(lw), window, ridge, affine=it >= affine_from)
            old = ctrl; ctrl = (lambda o, nw: (lambda X, n: mix * o(X, n) + (1 - mix) * nw(X, n)))(old, new)
    return hist, ctrl

def ce_paths(model, key, ctrl, P=20000, nrec=300):
    """Run the final control once more and return log-weights, comps and nrec recorded paths (for figures)."""
    ens = Ensemble(model)
    lw, XT, comps, rec = jax.jit(lambda k: ens.run(k, P, ctrl, nrec=nrec))(key)
    return np.asarray(lw), np.asarray(comps), np.asarray(rec).transpose(1, 0, 2)

def tube_ctrl(model, tubes, psd=True, temper=1.0):
    """Ensemble control from an or-mixture of discrete Riccati tubes (discrete-optimal mean shift), for use as the
    starting point of cross-entropy refinement.  temper < 1 softens the tube curvature (broader guide)."""
    M = model; dt = M.T / M.N
    TP = jnp.asarray(np.stack([t["path"] for t in tubes])); TPp = jnp.asarray(np.stack([t["p"] for t in tubes]))
    TA = np.stack([t["A"] for t in tubes]) * temper
    if psd:
        w_, V_ = np.linalg.eigh(TA); TA = np.einsum("lnij,lnj,lnkj->lnik", V_, np.maximum(w_, 0), V_)
    TA = jnp.asarray(TA); TC = jnp.asarray(np.stack([t["c"] for t in tubes])); I = jnp.eye(M.d)
    def one(x, n):
        S = M.sigma(x); Sig = S @ S.T * dt; m = x + M.drift(x, n * dt) * dt - TP[:, n + 1]
        def comp(A, p, c, mm):
            G = jnp.linalg.solve(I + A @ Sig, I); pp = G @ p; Ap = G @ A
            K = c + 0.5 * p @ G.T @ Sig @ p - 0.5 * jnp.linalg.slogdet(I + Sig @ A)[1]   # v3: was p Sig G^T p (wrong unless A, Sig commute)
            return K + pp @ mm - 0.5 * mm @ Ap @ mm, pp - Ap @ mm
        psi, q = jax.vmap(comp)(TA[:, n + 1], TPp[:, n + 1], TC[:, n + 1], m)
        return S.T @ (jax.nn.softmax(psi) @ q)
    return lambda X, n: jax.vmap(one, (0, None))(X, n)
