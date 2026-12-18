"""Single-axis Schuler-coupled navigation error model aided by atom-interferometer bias updates."""
import numpy as np
from scipy.linalg import expm

from .airframe import G0
from .cai import CAI, CLS, K_EFF, metrics

NAV = dict(b0_ug=25.0, brw_ug_sqrth=3.0, rate=CAI['rate'], hours=1.0, dt=0.5)
WS2 = G0 / 6.371e6       # Schuler frequency squared


def shot_stats(psd, f, T, sigw, fn=10.0, tiptilt=0.05, axis=0, cls=CLS):
    """Per-shot acceleration noise and availability of the hybrid along one horizontal axis."""
    mm = metrics(psd, f, T, sigw, axis=axis, fn=fn, tiptilt=tiptilt, cls=cls)
    c = mm['crot']
    avail = (1 - mm['p_amb']) * (1.0 if c > 0.2 else 0.0)
    sa = np.sqrt(mm['sres'] ** 2 + (CAI['sig_tech'] / max(c, 1e-3)) ** 2) / (K_EFF * T * T)
    return sa, avail, mm


def discrete_model(cls=CLS, nav=NAV):
    dt = nav['dt']
    F = np.array([[0, 1, 0], [-WS2, 0, 1], [0, 0, 0.0]])          # states: position, velocity, bias
    qv = (cls['noise_ug'] * 1e-6 * G0) ** 2 / 2                     # velocity random walk
    qb = (nav['brw_ug_sqrth'] * 1e-6 * G0) ** 2 / 3600              # bias random walk
    A = np.block([[-F, np.diag([0, qv, qb])], [np.zeros((3, 3)), F.T]]) * dt
    E = expm(A)                                                      # Van Loan
    Phi = E[3:, 3:].T
    return Phi, Phi @ E[:3, 3:]


def nav_cov(sa, avail, use_cai=True, cls=CLS, nav=NAV):
    """1-sigma position error history; the CAI measures the bias with variance sa^2/avail."""
    Phi, Qd = discrete_model(cls, nav)
    dt = nav['dt']
    P = np.diag([0, 0, (nav['b0_ug'] * 1e-6 * G0) ** 2])
    H = np.array([[0, 0, 1.0]])
    n = int(nav['hours'] * 3600 / dt)
    per = 1.0 / nav['rate']
    R = (sa ** 2 / avail) if (use_cai and avail > 1e-6) else None
    sx = np.zeros(n)
    for i in range(n):
        P = Phi @ P @ Phi.T + Qd
        if R is not None and (i * dt) % per < dt / 2:
            K = P @ H.T / (H @ P @ H.T + R)
            P = (np.eye(3) - K @ H) @ P
        sx[i] = np.sqrt(P[0, 0])
    return sx


def monte_carlo(sa, avail, runs=200, seed=7, cls=CLS, nav=NAV):
    """Standard deviation of the final position error over simulated flights."""
    Phi, Qd = discrete_model(cls, nav)
    Lq = np.linalg.cholesky(Qd + 1e-30 * np.eye(3))
    dt = nav['dt']
    n = int(nav['hours'] * 3600 / dt)
    per = 1.0 / nav['rate']
    H = np.array([[0, 0, 1.0]])
    rng = np.random.default_rng(seed)
    b0 = nav['b0_ug'] * 1e-6 * G0
    err = []
    for _ in range(runs):
        x = np.array([0, 0, rng.normal() * b0])
        xh = np.zeros(3)
        P = np.diag([0, 0, b0 ** 2])
        for i in range(n):
            x = Phi @ x + Lq @ rng.standard_normal(3)
            xh = Phi @ xh
            P = Phi @ P @ Phi.T + Qd
            if (i * dt) % per < dt / 2 and rng.random() < avail:
                z = x[2] + rng.normal() * sa
                K = P @ H.T / (H @ P @ H.T + sa ** 2)
                xh = xh + (K * (z - xh[2])).ravel()
                P = (np.eye(3) - K @ H) @ P
        err.append(x[0] - xh[0])
    return float(np.std(err))
