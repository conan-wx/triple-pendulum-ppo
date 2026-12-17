"""Offline deterministic MuJoCo swing-up seed optimizer (simulation only)."""

import argparse
import hashlib
from pathlib import Path

import mujoco
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .env import TriplePendulumEnv

DOWN = np.array([0.0, np.pi, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
UP = np.zeros(8)
SCALE = np.array([0.5, 1.0, 1.0, 1.0, 2.0, 8.0, 8.0, 8.0])
U_SCALE = 0.5
X_LIMIT = 0.70
U_LIMIT = 0.94


class Dynamics:
    def __init__(self, env, block=4):
        self.model = env.model
        self.model.actuator_ctrllimited[0] = 0  # soft limit with usable gradients
        self.data = mujoco.MjData(self.model)
        self.nstep = env.frame_skip * block
        self.dt = env.dt * block

    def __call__(self, x, u):
        self.data.qpos[:] = x[:4]
        self.data.qvel[:] = x[4:]
        self.data.ctrl[0] = u
        self.data.time = 0
        # This specific model has no activation dynamics or contact constraints.
        mujoco.mj_step(self.model, self.data, nstep=self.nstep)
        return np.concatenate((self.data.qpos, self.data.qvel))


def initial_guess(n, dt, seed):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n + 1)
    phase = np.clip((t - 0.20) / 0.60, 0, 1)
    a1 = np.pi * (1 - (3 * phase**2 - 2 * phase**3))
    abs_q = np.tile(a1[:, None], (1, 3))
    x = np.zeros_like(t)
    if seed:
        envelope = np.sin(np.pi * t)**2
        phases = rng.uniform(0, 2*np.pi, 4)
        harmonics = rng.integers(1, 5, 4)
        oscillations = np.sin(2*np.pi*t[:,None]*harmonics + phases)
        abs_q += envelope[:, None] * oscillations[:, 1:] * rng.uniform(0.5, 2.1)
        x += 0.25 * envelope * oscillations[:,0]
    q = np.column_stack((x, np.diff(abs_q, axis=1, prepend=0)))
    qd = np.gradient(q, dt, axis=0, edge_order=2)
    state = np.concatenate((q, qd), axis=1)
    state[0], state[-1] = DOWN, UP
    return state, np.zeros(n)


class ShootingProblem:
    def __init__(self, dynamics, n):
        self.dyn = dynamics
        self.n = n
        self.k = (n - 1) * 8
        self.z_size = self.k + n
        ids = np.arange(8*n).reshape(n, 8)
        cs = np.arange(self.k).reshape(n - 1, 8)
        ju = np.arange(self.k, self.z_size)
        xd = cs[:,0]
        self.rows = np.concatenate([
            np.repeat(ids[1:].ravel(), 8),
            ids[:-1].ravel(),
            ids.ravel(),
            8*n+np.arange(n-1),
            9*n-1+np.arange(n),
        ])
        self.cols = np.concatenate([
            np.tile(cs, (1, 8)).ravel(),
            cs.ravel(),
            np.repeat(ju, 8),
            xd, ju,
        ])

    def pack(self, x, u):
        return np.concatenate(((x[1:-1] / SCALE).ravel(), u / U_SCALE))

    def unpack(self, z):
        return (np.vstack((DOWN, z[:self.k].reshape(-1, 8) * SCALE, UP)),
                z[self.k:] * U_SCALE)

    def system(self, z, jac=False):
        x, u = self.unpack(z)
        expected = np.array([self.dyn(xx, uu) for xx, uu in zip(x[:-1],u)])
        xp = x[1:-1,0]
        wp, wu = 3.0, 1.2
        violation_x = np.maximum(np.abs(xp) - X_LIMIT, 0.0)
        violation_u = np.maximum(np.abs(u) - U_LIMIT, 0.0)
        residual = np.concatenate((
            ((expected-x[1:])/SCALE).ravel(),
            wp * violation_x * np.sign(xp),
            wu * violation_u * np.sign(u),
        ))
        if not jac:
            return residual
        epsilon=3e-6
        basis = np.diag(SCALE * epsilon)
        ax = np.array([
            [(self.dyn(xx + dd, uu) - yy) / (SCALE * epsilon) for dd in basis]
            for xx,uu,yy in zip(x[1:-1],u[1:],expected[1:])
        ]).transpose(0, 2, 1)
        bu = np.array([
            (self.dyn(xx, uu+U_SCALE*epsilon)-yy)/(SCALE*epsilon)
            for xx,uu,yy in zip(x[:-1],u,expected)
        ])
        vals = np.concatenate((
            ax.ravel(),
            -np.ones(self.k),
            bu.ravel(),
            wp*SCALE[0]*(violation_x>0),
            wu*U_SCALE*(violation_u>0),
        ))
        jacobian = sparse.coo_matrix(
            (vals, (self.rows,self.cols)),
            shape=(len(residual), self.z_size),
        ).tocsr()
        return residual, jacobian


def _atomic_npz(path, **data):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as fd:
        np.savez_compressed(fd, **data)
    temp.replace(path)


def _digest(modelpath):
    return hashlib.sha256(modelpath.read_bytes()).hexdigest()


def optimize(out, n, block, seed, iters, resume=False):
    env = TriplePendulumEnv()
    dyn = Dynamics(env, block)
    problem = ShootingProblem(dyn, n)
    z = problem.pack(*initial_guess(n, dyn.dt, seed))
    asset = Path(__file__).resolve().parent/"assets"/"triple_pendulum.xml"
    digest = _digest(asset)
    damp=0.0005
    iteration=-1
    if resume and out.exists():
        with np.load(out, allow_pickle=False) as saved:
            if (int(saved["block"]),len(saved["controls"])) != (block,n):
                raise ValueError("checkpoint block/horizon do not match")
            if str(saved["mjcf_sha256"]) != digest or int(saved["seed"]) != seed:
                raise ValueError("checkpoint model fingerprint or seed does not match")
            z = problem.pack(saved["states"],saved["controls"])
            damp=float(saved["damping"])
            iteration=int(saved["iteration"])
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"seed={seed}; duration={n * dyn.dt:.2f}s, block={block}, n={n}; start={iteration+1}", flush=True)
    for it in range(iteration+1, iteration+1+iters):
        r, j = problem.system(z, jac=True)
        score=np.linalg.norm(r)
        for _ in range(8):
            reg = sparse.eye(j.shape[0], format="csc") * damp
            delta = -j.T @ spsolve((j@j.T+reg).tocsc(), r)
            ceiling = np.max(np.abs(delta))
            if ceiling > 3:
                delta *= 3/ceiling
            accepted=False
            for alpha in (1.0,0.5,0.25,0.125,0.0625):
                zz=z+alpha*delta
                rr=problem.system(zz)
                nn=np.linalg.norm(rr)
                if np.isfinite(nn) and nn < score:
                    z,r,score=zz,rr,nn
                    damp=max(5e-10,damp*(0.35 if alpha>=0.5 else 1.05))
                    accepted=True
                    break
            if accepted:
                break
            damp=min(damp*5,100)
        x,u=problem.unpack(z)
        defect=float(np.max(np.abs(r[:8*n])))
        peak_x=float(np.max(np.abs(x[:,0])))
        peak_u=float(np.max(np.abs(u)))
        _atomic_npz(out, states=x, controls=u, block=block,
                    dt=dyn.dt, score=score, defect=defect, seed=seed,
                    iteration=it, damping=damp, mjcf_sha256=digest)
        if it%5==0 or defect<1e-6:
            print(f"{it:04d} norm={score:.6g} defect={defect:.4g} x={peak_x:.4f} u={peak_u:.4f} damp={damp:.2g}",flush=True)
        if defect < 3e-8 and peak_x < 0.76 and peak_u <= 1.0:
            print("Converged nominal shooting seed; replay with feedback still required.",flush=True)
            return
        if not accepted:
            print("No improving step; saved last accepted iterate.",flush=True)
            return


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--knots",type=int,default=120)
    p.add_argument("--block",type=int,default=4,
                   help="number of 10ms action intervals per optimization knot")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--iterations",type=int,default=120)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args(argv)
    if a.knots < 8 or a.block < 1 or a.iterations < 1:
        p.error("expected knots >=8, block >=1, iterations >=1")
    if a.output.exists() and not a.resume:
        p.error("checkpoint exists; pass --resume or specify a new output")
    optimize(a.output,a.knots,a.block,a.seed,a.iterations,a.resume)


if __name__=="__main__":
    main()
