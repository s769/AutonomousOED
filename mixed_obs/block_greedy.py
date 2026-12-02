#!/usr/bin/env python
"""Greedy selection over mixed observation channels (pressure and seafloor velocity as separate
ground-set elements) by a block-pivoted Cholesky of the data-space Hessian.

Ground set: ``2 n`` channels; channel ``i < n`` is the pressure time series at candidate ``i``,
channel ``n + j`` the velocity time series at candidate ``j``; each channel is a block of ``nt``
rows.  For a selected sequence ``S = (c_1, ..., c_k)`` (any mix of the two kinds) let
``K_S = I + s C_SS`` (rows of ``S`` in selection order), ``B_S`` the covariance of those rows with
the QoI and ``Gq`` the prior QoI covariance (all with prior scale 1, ``s`` = prior scale).

Retained state (rows = selected blocks, columns = a fixed set ``V`` of channel blocks: the forced
channels and the candidates, distributed over ranks by column):

    W     (k nt, |V| nt)   W = L_S^-1 K_{S,V}            (L_S L_S^T = K_S; W[:, S] = L_S^T)
    Dres  (|V|, nt, nt)    Dres_c = K_cc - W_c^T W_c    residual Hessian block of c given S
    Rres  (|V| nt, nqt)    Rres_c = B_c - W_c^T X_S     residual QoI covariance, X_S = L_S^-1 B_S
    dres  (|V| nt, nrhs)   d_c - W_c^T z_S              residual data,          z_S = L_S^-1 d_S
    Gpost (nqt, nqt)       Gq - s X_S^T X_S             posterior QoI covariance / s

Appending ``c`` (any channel of ``V``):  ``r = K_{c,V} - W_c^T W`` (one block row of ``K`` and one
GEMM), ``Lc = chol(Dres_c)``, new rows ``w = Lc^-1 r``, ``x = Lc^-1 Rres_c``, ``z = Lc^-1 dres_c``;
then ``Dres_j -= w_j^T w_j``, ``Rres -= w^T x``, ``dres -= w^T z``, ``Gpost -= s x^T x``.

Objectives (cumulative values = sums of the gains, as in select_velocity.py):

    doptimal  log det K_S                         gain(c) = log det Dres_c
    aqoi      tr(B_S^T K_S^-1 B_S)                gain(c) = |chol(Dres_c)^-1 Rres_c|_F^2
    qoi       log det Gq - log det Gpost(S)       gain(c) = -log det(I - s J Gpost^-1 J^T),
                                                  J = chol(Dres_c)^-1 Rres_c
    qvar      tr(Gpost) / tr(Gq) = 1 - s aqoi / tr(Gq)   (fraction of prior QoI variance left)

Realised quantities come for free along any sequence: the QoI MAP is
``q = s B_S^T K_S^-1 d_S = s sum_j x_j^T z_j``; the data-space solution ``y = K_S^-1 d_S = L_S^-T z``
(needed for the parameter MAP ``m = s Gamma G_S^* y``) is a distributed block back substitution
with ``L_S^T = W[:, S]`` for any list of prefixes.

Cost per step: one block row of ``K`` (``nt x |V| nt``; pressure-pressure rows read from the flat
AutInv K, pressure-velocity rows from the lag tensor ``a``, velocity-velocity rows
``(I + s Gamma_red) (x) I``), one GEMM ``nt x k nt x |V| nt`` and per candidate one ``nt x nt``
Cholesky (plus an ``nt x nqt`` solve for the goal objectives).  Everything is fp64.  Exact for any
selection order, so it gives the conditioned problems of this study directly: a fixed pressure set
followed by greedy velocity (``--forced``), velocity-first designs followed by pressure, and joint
selection over all ``2 n`` elements (equal cost per element).
"""
import math
import time

import numpy as np
import torch

OBJECTIVES = ("doptimal", "aqoi", "qoi")


class SerialComm:
    """Stand-in for an mpi4py communicator (one rank)."""

    def Get_rank(self):
        return 0

    def Get_size(self):
        return 1

    def Bcast(self, buf, root=0):
        pass

    def Allreduce(self, sendbuf, recvbuf, op=None):
        recvbuf[...] = sendbuf

    def allgather(self, x):
        return [x]

    def bcast(self, x, root=0):
        return x

    def Barrier(self):
        pass


def _sum_op():
    try:
        from mpi4py import MPI

        return MPI.SUM
    except ImportError:  # serial
        return None


def split_columns(cols, n, size):
    """Distribute channel ids over ranks: pressure and velocity channels each in contiguous chunks
    of the sorted list (contiguous sensor ranges keep the K reads few and large)."""
    cols = sorted(set(int(c) for c in cols))
    p = [c for c in cols if c < n]
    v = [c for c in cols if c >= n]
    out = [[] for _ in range(size)]
    for lst, rev in ((p, False), (v, True)):
        ch = np.array_split(np.array(lst, dtype=np.int64), size)
        for r in range(size):
            out[size - 1 - r if rev else r].extend(int(x) for x in ch[r])
    return [sorted(o) for o in out]


class BlockGreedy:
    """State of the block-pivoted greedy; see the module docstring.

    ops: operator provider with attributes n, nt, s, nqt, nrhs, Gq (nqt, nqt) fp64 or None and methods
      k_rows(c, cols) -> (nt, len(cols) nt)  block row of K = I + s C (pick c against columns)
      k_diag(cols)    -> (len(cols), nt, nt) diagonal blocks of K
      b_rows(cols)    -> (len(cols) nt, nqt) raw QoI covariance rows (prior scale 1)
      data(cols)      -> (len(cols) nt, nrhs) observed data of the channels
    All returned as torch fp64 tensors on ``device``.
    """

    def __init__(self, ops, cols, kmax, comm=None, device="cpu", need_q=True, log=None):
        self.ops, self.comm = ops, comm or SerialComm()
        self.rank, self.size = self.comm.Get_rank(), self.comm.Get_size()
        self.dev = torch.device(device)
        self.nt, self.s, self.n = int(ops.nt), float(ops.s), int(ops.n)
        self.need_q = bool(need_q) and ops.nqt > 0
        self.log = log or (lambda *a: None)
        parts = split_columns(cols, self.n, self.size)
        self.owner = {}
        for r, part in enumerate(parts):
            for li, c in enumerate(part):
                self.owner[c] = (r, li)
        self.cols = parts[self.rank]
        self.nloc = len(self.cols)
        self.kmax = int(kmax)
        nt = self.nt
        f64 = dict(dtype=torch.float64, device=self.dev)
        self.W = torch.zeros(self.kmax * nt, self.nloc * nt, **f64)
        self.Dres = ops.k_diag(self.cols).to(**f64).clone() if self.nloc else torch.zeros(0, nt, nt, **f64)
        self.nrhs = int(ops.nrhs)
        self.dres = ops.data(self.cols).to(**f64).clone() if self.nloc else torch.zeros(0, self.nrhs, **f64)
        if self.need_q:
            nqt = ops.nqt
            self.Braw = ops.b_rows(self.cols).to(**f64) if self.nloc else torch.zeros(0, nqt, **f64)
            self.Rres = self.Braw.clone()
            self.Gq = torch.as_tensor(ops.Gq, **f64)
            self.Gpost = self.Gq.clone()
            self.logdet_Gq = float(2 * torch.log(torch.diagonal(torch.linalg.cholesky(self.Gq))).sum())
            # providers that condition on data outside the selection (velocity_cond.py) pass the
            # unconditioned trace and the values of that data as offsets
            self.tr_Gq = float(getattr(ops, "tr_Gq_ref", None) or torch.trace(self.Gq))
            q0 = getattr(ops, "q0", None)
            self.q_acc = torch.zeros(nqt, self.nrhs, **f64) if q0 is None else torch.as_tensor(q0, **f64).clone()
        self.picked = torch.zeros(self.nloc, dtype=torch.bool, device=self.dev)
        self.k = 0
        self.picks, self.Lc, self.zs = [], [], []
        self.val0 = dict(getattr(ops, "val0", None) or {"doptimal": 0.0, "aqoi": 0.0, "qoi": 0.0})
        self.val = dict(self.val0)
        self.max_diag_mismatch = 0.0
        self.sum_op = _sum_op()

    # -------------------------------------------------------------------------------------------
    def _bcast(self, t, root):
        """Broadcast a tensor (shape known on every rank) from ``root``."""
        if self.size == 1:
            return t
        buf = t.detach().cpu().numpy().copy() if self.rank == root else np.empty(tuple(t.shape), dtype=np.float64)
        self.comm.Bcast(buf, root=root)
        return torch.from_numpy(buf).to(self.dev)

    def _allreduce(self, t):
        if self.size == 1:
            return t
        a = t.detach().cpu().numpy().copy()
        out = np.empty_like(a)
        self.comm.Allreduce(a, out, op=self.sum_op)
        return torch.from_numpy(out).to(self.dev)

    def _block(self, li):
        return slice(li * self.nt, (li + 1) * self.nt)

    # -------------------------------------------------------------------------------------------
    def append(self, c):
        """Add channel ``c`` (must be one of the columns, not yet picked)."""
        c = int(c)
        if self.k >= self.kmax:
            raise RuntimeError(f"capacity {self.kmax} reached")
        o, li = self.owner[c]
        nt, k = self.nt, self.k
        f64 = dict(dtype=torch.float64, device=self.dev)
        nqt = self.ops.nqt if self.need_q else 0
        if self.rank == o:
            if bool(self.picked[li]):
                raise ValueError(f"channel {c} already selected")
            wc = self.W[: k * nt, self._block(li)].contiguous()
            Dc = self.Dres[li].clone()
            dc = self.dres[self._block(li)].clone()
            Rc = self.Rres[self._block(li)].clone() if self.need_q else None
        else:
            wc = torch.empty(k * nt, nt, **f64)
            Dc = torch.empty(nt, nt, **f64)
            dc = torch.empty(nt, self.nrhs, **f64)
            Rc = torch.empty(nt, nqt, **f64) if self.need_q else None
        if k:
            wc = self._bcast(wc, o)
        Dc = self._bcast(Dc, o)
        dc = self._bcast(dc, o)
        if self.need_q:
            Rc = self._bcast(Rc, o)
        Dc = 0.5 * (Dc + Dc.T)
        Lc = torch.linalg.cholesky(Dc)
        if self.nloc:
            r = self.ops.k_rows(c, self.cols).to(**f64)
            if k:
                r -= wc.T @ self.W[: k * nt]
            if self.rank == o:  # the recomputed residual block must equal the maintained one
                d = (r[:, self._block(li)] - Dc).abs().max() / Dc.abs().max()
                self.max_diag_mismatch = max(self.max_diag_mismatch, float(d))
            w = torch.linalg.solve_triangular(Lc, r, upper=False)
            self.W[k * nt : (k + 1) * nt] = w
            w3 = w.view(nt, self.nloc, nt)
            self.Dres -= torch.einsum("tja,tjb->jab", w3, w3)
            z = torch.linalg.solve_triangular(Lc, dc, upper=False)
            self.dres -= w.T @ z
        else:
            z = torch.linalg.solve_triangular(Lc, dc, upper=False)
        gain_d = float(2 * torch.log(torch.diagonal(Lc)).sum())
        self.val["doptimal"] += gain_d
        if self.need_q:
            x = torch.linalg.solve_triangular(Lc, Rc, upper=False)
            if self.nloc:
                self.Rres -= w.T @ x
            self.val["aqoi"] += float((x * x).sum())
            self.Gpost -= self.s * (x.T @ x)
            self.Gpost = 0.5 * (self.Gpost + self.Gpost.T)
            Lg = torch.linalg.cholesky(self.Gpost)
            self.val["qoi"] = self.val0["qoi"] + self.logdet_Gq - float(2 * torch.log(torch.diagonal(Lg)).sum())
            self.q_acc += self.s * (x.T @ z)
        if self.rank == o:
            self.picked[li] = True
        self.picks.append(c)
        self.Lc.append(Lc.cpu())
        self.zs.append(z.cpu())
        self.k += 1
        return gain_d

    # -------------------------------------------------------------------------------------------
    def scores(self, objective, cand_mask, chunk=16):
        """Gains of the local candidates (mask over local columns); -inf elsewhere."""
        nt = self.nt
        out = torch.full((self.nloc,), -math.inf, dtype=torch.float64)
        idx = torch.nonzero(cand_mask & ~self.picked).flatten().tolist()
        if not idx:
            return out
        if objective == "qoi":
            Lg = torch.linalg.cholesky(self.Gpost)
        for c0 in range(0, len(idx), chunk):
            ii = idx[c0 : c0 + chunk]
            D = self.Dres[ii]
            D = 0.5 * (D + D.transpose(1, 2))
            L, info = torch.linalg.cholesky_ex(D)
            for a, j in enumerate(ii):
                if int(info[a]) != 0:
                    out[j] = -math.inf
            ok = [a for a in range(len(ii)) if int(info[a]) == 0]
            if not ok:
                continue
            L = L[ok]
            jj = [ii[a] for a in ok]
            if objective == "doptimal":
                g = 2 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)
            else:
                R = torch.stack([self.Rres[self._block(j)] for j in jj])  # (b, nt, nqt)
                J = torch.linalg.solve_triangular(L, R, upper=False)
                if objective == "aqoi":
                    g = (J * J).sum((1, 2))
                elif objective == "qoi":
                    nq_ = J.shape[2]
                    Y = torch.linalg.solve_triangular(Lg, J.permute(2, 0, 1).reshape(nq_, len(jj) * nt),
                                                      upper=False).reshape(nq_, len(jj), nt)
                    Mm = torch.eye(nt, dtype=torch.float64, device=self.dev) - self.s * torch.einsum("qba,qbc->bac", Y, Y)
                    Lm, inf2 = torch.linalg.cholesky_ex(0.5 * (Mm + Mm.transpose(1, 2)))
                    g = -2 * torch.log(torch.diagonal(Lm, dim1=1, dim2=2)).sum(1)
                    g[inf2 != 0] = -math.inf
                else:
                    raise ValueError(objective)
            out[jj] = g.cpu()
        return out

    def best(self, objective, cand_mask):
        """Global argmax over candidates (ties: smallest channel id); (channel, gain) or (None, -inf)."""
        sc = self.scores(objective, cand_mask)
        if self.nloc and bool(torch.isfinite(sc).any()):
            j = int(torch.argmax(sc))
            # smallest channel among exact ties
            m = float(sc[j])
            ties = [a for a in range(self.nloc) if float(sc[a]) == m]
            j = min(ties, key=lambda a: self.cols[a])
            mine = (m, -self.cols[j])
        else:
            mine = (-math.inf, 0)
        allb = self.comm.allgather(mine)
        g, mc = max(allb)
        if not math.isfinite(g):
            return None, g
        return -mc, g

    def mask(self, channels):
        s = set(int(c) for c in channels)
        return torch.tensor([c in s for c in self.cols], dtype=torch.bool, device=self.dev)

    # -------------------------------------------------------------------------------------------
    def record(self):
        """Current values (and realised QoI errors when the provider knows the truth)."""
        rec = {"k": self.k, "doptimal": self.val["doptimal"]}
        if self.need_q:
            rec["aqoi"] = self.val["aqoi"]
            rec["qoi"] = self.val["qoi"]
            rec["qvar"] = 1.0 - self.s * self.val["aqoi"] / self.tr_Gq
            qt = getattr(self.ops, "q_true", None)
            if qt is not None:
                qt = torch.as_tensor(qt, dtype=torch.float64, device=self.dev)
                for e, name in enumerate(self.ops.rhs_names):
                    rec[f"qerr_{name}"] = float(torch.linalg.norm(qt - self.q_acc[:, e]) / torch.linalg.norm(qt))
        return rec

    def q_map(self):
        return self.q_acc.clone()

    # -------------------------------------------------------------------------------------------
    def snapshot(self):
        k, nt = self.k, self.nt
        snap = {"k": k, "picks": list(self.picks), "Lc": list(self.Lc), "zs": list(self.zs), "val": dict(self.val),
                "W": self.W[: k * nt].cpu().clone(), "Dres": self.Dres.cpu().clone(), "dres": self.dres.cpu().clone(),
                "picked": self.picked.clone()}
        if self.need_q:
            snap.update(Rres=self.Rres.cpu().clone(), Gpost=self.Gpost.cpu().clone(), q_acc=self.q_acc.cpu().clone())
        return snap

    def restore(self, snap):
        k, nt = snap["k"], self.nt
        self.k = k
        self.picks, self.Lc, self.zs, self.val = list(snap["picks"]), list(snap["Lc"]), list(snap["zs"]), dict(snap["val"])
        step = 4096  # chunked host -> device copy: no full-size temporary on the GPU
        for a in range(0, k * nt, step):
            self.W[a : min(a + step, k * nt)].copy_(snap["W"][a : min(a + step, k * nt)])
        self.W[k * nt :] = 0.0
        self.Dres.copy_(snap["Dres"].to(self.dev))
        self.dres.copy_(snap["dres"].to(self.dev))
        self.picked.copy_(snap["picked"])
        if self.need_q:
            self.Rres.copy_(snap["Rres"].to(self.dev))
            self.Gpost = snap["Gpost"].to(self.dev).clone()
            self.q_acc = snap["q_acc"].to(self.dev).clone()

    # -------------------------------------------------------------------------------------------
    def solve_prefixes(self, prefixes):
        """y = K_P^-1 d_P for every prefix length in ``prefixes`` (all right-hand sides).

        Returns {kp: (kp nt, nrhs) numpy} on every rank (block back substitution with
        L^T[j, i] = W[j rows, c_i columns], distributed by the owners of the picked columns)."""
        nt, k, nr0 = self.nt, self.k, self.nrhs
        prefixes = sorted(set(int(p) for p in prefixes if 0 < p <= k))
        if not prefixes:
            return {}
        nr = nr0 * len(prefixes)
        f64 = dict(dtype=torch.float64, device=self.dev)
        Z = torch.zeros(k * nt, nr, **f64)
        for a, kp in enumerate(prefixes):
            for i in range(kp):
                Z[i * nt : (i + 1) * nt, a * nr0 : (a + 1) * nr0] = self.zs[i].to(self.dev)
        acc = torch.zeros(k * nt, nr, **f64)
        X = torch.zeros(k * nt, nr, **f64)
        for i in reversed(range(k)):
            c = self.picks[i]
            o, li = self.owner[c]
            a_i = self._allreduce(acc[i * nt : (i + 1) * nt])
            if self.rank == o:
                xi = torch.linalg.solve_triangular(self.Lc[i].to(self.dev).T, Z[i * nt : (i + 1) * nt] - a_i, upper=True)
            else:
                xi = torch.empty(nt, nr, **f64)
            xi = self._bcast(xi, o)
            X[i * nt : (i + 1) * nt] = xi
            if self.rank == o and i:
                acc[: i * nt] += self.W[: i * nt, self._block(li)] @ xi
        Xc = X.cpu().numpy()
        return {kp: Xc[: kp * nt, a * nr0 : (a + 1) * nr0].copy() for a, kp in enumerate(prefixes)}

    def q_from_y(self, y, kp):
        """s B_P^T y (allreduced) for a solution of prefix kp: cross-check of the incremental q."""
        nt = self.nt
        part = torch.zeros(self.ops.nqt, y.shape[1], dtype=torch.float64, device=self.dev)
        yt = torch.as_tensor(y, device=self.dev)
        for i in range(kp):
            c = self.picks[i]
            o, li = self.owner[c]
            if self.rank == o:
                part += self.Braw[self._block(li)].T @ yt[i * nt : (i + 1) * nt]
        q0 = getattr(self.ops, "q0", None)
        out = self.s * self._allreduce(part)
        return out if q0 is None else out + torch.as_tensor(q0, dtype=torch.float64, device=self.dev)


# ---------------------------------------------------------------------------------------------
def run_sequence(state, forced=(), objective=None, candidates=(), budget=0, on_step=None):
    """Append the forced channels in order, then up to ``budget`` greedy picks among ``candidates``."""
    recs = []
    for c in forced:
        t0 = time.time()
        state.append(c)
        r = state.record()
        r.update(channel=int(c), how="forced", sec=time.time() - t0)
        recs.append(r)
        if on_step:
            on_step(r)
    if budget:
        cm = state.mask(candidates)
        for _ in range(int(budget)):
            t0 = time.time()
            c, g = state.best(objective, cm)
            if c is None:
                break
            state.append(c)
            r = state.record()
            r.update(channel=int(c), how=objective, gain=float(g), sec=time.time() - t0)
            recs.append(r)
            if on_step:
                on_step(r)
    return recs
