#mma.py  Svanberg Method of Moving Asymptotes (MMA) for multi-constraint topopt
# handles stress + volume constraints simultaneously via exact convex separable dual L-BFGS-B.

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


class MMAOptimizer:
    """Svanberg MMA optimizer solving the convex separable subproblem via its exact dual."""

    def __init__(
        self,
        n_vars: int,
        n_constraints: int,
        move_limit: float = 0.2,
        asyinit: float = 0.5,
        asyincr: float = 1.2,
        asydecr: float = 0.7,
        c_penalty: float = 1000.0,
    ):
        if n_vars < 1 or n_constraints < 1:
            raise ValueError(f"MMA needs >= 1 var and >= 1 constraint, got ({n_vars}, {n_constraints})")
        self.n_vars = n_vars
        self.n_constraints = n_constraints
        self.move_limit = float(move_limit)
        self.asyinit = float(asyinit)
        self.asyincr = float(asyincr)
        self.asydecr = float(asydecr)
        self.c_penalty = float(c_penalty)

        self.iter_count = 0
        self.x_old1: np.ndarray | None = None
        self.x_old2: np.ndarray | None = None
        self.low: np.ndarray | None = None
        self.upp: np.ndarray | None = None

    def reset_history(self) -> None:
        """reset moving asymptotes at continuation jumps so old curvature doesn't overshoot."""
        self.iter_count = 0
        self.x_old1 = None
        self.x_old2 = None
        self.low = None
        self.upp = None

    def update(
        self,
        xval: np.ndarray,
        xmin: np.ndarray,
        xmax: np.ndarray,
        df0dx: np.ndarray,
        fval: np.ndarray,
        dfdx: np.ndarray,
        move_limit: float | None = None,
    ) -> np.ndarray:
        """take one MMA step minimizing f0 subject to fval <= 0 within [xmin, xmax]."""
        move = self.move_limit if move_limit is None else float(move_limit)
        free = (xmax - xmin) > 1e-12
        if not np.any(free):
            return xmin.copy()

        xf = xval[free]
        lo_f = xmin[free]
        hi_f = xmax[free]
        xmami = np.maximum(hi_f - lo_f, 1e-5)

        if self.iter_count < 2 or self.low is None or self.upp is None:
            low = xf - self.asyinit * xmami
            upp = xf + self.asyinit * xmami
        else:
            xo1 = self.x_old1[free]
            xo2 = self.x_old2[free]
            prod = (xf - xo1) * (xo1 - xo2)
            fac = np.where(prod < 0.0, self.asydecr, np.where(prod > 0.0, self.asyincr, 1.0))
            low = xf - fac * (xo1 - self.low[free])
            upp = xf + fac * (self.upp[free] - xo1)
            low = np.clip(low, xf - 10.0 * xmami, xf - 0.01 * xmami)
            upp = np.clip(upp, xf + 0.01 * xmami, xf + 10.0 * xmami)

        # store full-length history vectors so free mask stays consistent
        low_full = xval.copy()
        upp_full = xval.copy()
        low_full[free] = low
        upp_full[free] = upp

        alpha = np.maximum.reduce([lo_f, low + 0.1 * (xf - low), xf - move * xmami])
        beta = np.minimum.reduce([hi_f, upp - 0.1 * (upp - xf), xf + move * xmami])
        # guard any numerical inversion if bounds touch
        mid = 0.5 * (alpha + beta)
        alpha = np.minimum(alpha, mid)
        beta = np.maximum(beta, mid)

        ux1 = upp - xf
        xl1 = xf - low
        ux2 = ux1 * ux1
        xl2 = xl1 * xl1

        raa0 = 1e-5
        df0_f = df0dx[free]
        df0_pos = np.maximum(df0_f, 0.0)
        df0_neg = np.maximum(-df0_f, 0.0)
        p0 = ux2 * (1.001 * df0_pos + 0.001 * df0_neg + raa0 / xmami)
        q0 = xl2 * (0.001 * df0_pos + 1.001 * df0_neg + raa0 / xmami)

        df_f = dfdx[:, free]
        df_pos = np.maximum(df_f, 0.0)
        df_neg = np.maximum(-df_f, 0.0)
        P = ux2[None, :] * (1.001 * df_pos + 0.001 * df_neg + (raa0 / xmami)[None, :])
        Q = xl2[None, :] * (0.001 * df_pos + 1.001 * df_neg + (raa0 / xmami)[None, :])
        b = P @ (1.0 / ux1) + Q @ (1.0 / xl1) - fval

        c_pen = self.c_penalty

        if self.n_constraints == 1:
            p_0, q_0, b_0 = P[0], Q[0], float(b[0])

            def _grad_1d(lam_s: float) -> float:
                pl = p0 + lam_s * p_0
                ql = q0 + lam_s * q_0
                sp = np.sqrt(np.maximum(pl, 0.0))
                sq = np.sqrt(np.maximum(ql, 0.0))
                xs = np.clip((sp * low + sq * upp) / np.maximum(sp + sq, 1e-30), alpha, beta)
                return float(np.dot(p_0, 1.0 / (upp - xs)) + np.dot(q_0, 1.0 / (xs - low)) - b_0 - max(0.0, lam_s - c_pen))

            # monotone 1D concave dual: deterministic across OpenBLAS/Accelerate
            if _grad_1d(0.0) <= 0.0:
                lam_star = np.array([0.0], dtype=np.float64)
            else:
                lo, hi = 0.0, 1.0
                while _grad_1d(hi) > 0.0 and hi < 1e12:
                    lo = hi
                    hi *= 2.0
                for _ in range(64):
                    mid = 0.5 * (lo + hi)
                    if _grad_1d(mid) > 0.0:
                        lo = mid
                    else:
                        hi = mid
                    if (hi - lo) <= 1e-12 * max(1.0, hi):
                        break
                lam_star = np.array([0.5 * (lo + hi)], dtype=np.float64)
        else:
            def _neg_dual(lam: np.ndarray) -> tuple[float, np.ndarray]:
                p_lam = p0 + lam @ P
                q_lam = q0 + lam @ Q
                sp = np.sqrt(np.maximum(p_lam, 0.0))
                sq = np.sqrt(np.maximum(q_lam, 0.0))
                denom = np.maximum(sp + sq, 1e-30)
                x_star = np.clip((sp * low + sq * upp) / denom, alpha, beta)

                ux = upp - x_star
                xl = x_star - low
                y_star = np.maximum(0.0, lam - c_pen)

                dual_val = float(
                    np.sum(p_lam / ux + q_lam / xl) - np.dot(lam, b) - 0.5 * np.sum(y_star * y_star)
                )
                grad_w = P @ (1.0 / ux) + Q @ (1.0 / xl) - b - y_star
                return -dual_val, -grad_w

            lam0 = np.ones(self.n_constraints, dtype=np.float64)
            opt = minimize(
                _neg_dual,
                lam0,
                method="L-BFGS-B",
                jac=True,
                bounds=[(0.0, None)] * self.n_constraints,
                options={"ftol": 1e-14, "gtol": 1e-11, "maxiter": 800},
            )
            lam_star = np.maximum(opt.x, 0.0)

        p_lam = p0 + lam_star @ P
        q_lam = q0 + lam_star @ Q
        sp = np.sqrt(np.maximum(p_lam, 0.0))
        sq = np.sqrt(np.maximum(q_lam, 0.0))
        x_star = np.clip((sp * low + sq * upp) / np.maximum(sp + sq, 1e-30), alpha, beta)

        x_out = xmin.copy()
        x_out[free] = np.clip(x_star, lo_f, hi_f)

        self.x_old2 = self.x_old1
        self.x_old1 = xval.copy()
        self.low = low_full
        self.upp = upp_full
        self.iter_count += 1
        return x_out
