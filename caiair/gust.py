"""Unsteady strip aerodynamics, Dryden turbulence and station response spectra."""
import numpy as np

from .airframe import aero_setup, G0


def sears(k):
    """Two-pole approximation of the Sears gust function (Kussner indicial form)."""
    ik = 1j * k
    return 1 - 0.5 * ik / (ik + 0.13) - 0.5 * ik / (ik + 1.0)


def theodorsen(k):
    """R.T. Jones approximation of the Theodorsen function."""
    ik = 1j * k
    return 1 - 0.165 * ik / (ik + 0.0455) - 0.335 * ik / (ik + 0.3)


def prepare(m, rigid_only=False, zeta=0.02, f_ap=0.1, zeta_ap=0.7):
    """Modal projections of the lifting strips, trim lift, and attitude-hold springs at 0.1 Hz."""
    A = aero_setup(m)
    m.A = A
    Phi = m.Phi[:, :6] if rigid_only else m.Phi
    freqs = m.freqs[:6] if rigid_only else m.freqs
    nm = Phi.shape[1]
    S = A['strips']
    xhat = np.array([1.0, 0, 0])
    Zs = np.array([Phi[6 * s['node']:6 * s['node'] + 3, :].T @ s['n'] for s in S])               # translation along normal
    Rs = np.array([Phi[6 * s['node'] + 3:6 * s['node'] + 6, :].T @ np.cross(xhat, s['n']) for s in S])  # incidence from rotation
    qA = np.array([A['q'] * s['A'] for s in S])
    surf = np.array([s['surf'] for s in S])
    wing = surf == 'wing'
    W = m.Mt * G0
    Ltrim = np.where(wing, W * qA / qA[wing].sum(), 0.0)
    jc = m.fid[min(m.fid, key=lambda k: abs(k - m.cg[0]))]
    Iax = np.array([m.Bphys[:, 3 + k] @ m.M @ m.Bphys[:, 3 + k] for k in range(3)])
    wap = 2 * np.pi * f_ap
    Kap = np.zeros((nm, nm))
    Cap = np.zeros((nm, nm))
    for k in range(3):
        r = Phi[6 * jc + 3 + k, :]
        Kap += Iax[k] * wap ** 2 * np.outer(r, r)
        Cap += 2 * zeta_ap * wap * Iax[k] * np.outer(r, r)
    m.prep = dict(Phi=Phi, freqs=freqs, nm=nm, Zs=Zs, Rs=Rs, qA=qA,
                  ch=np.array([s['c'] for s in S]), xs=np.array([s['x'] for s in S]),
                  ys=np.array([s['y'] for s in S]), surf=surf, Ltrim=Ltrim,
                  Kap=Kap, Cap=Cap, zeta=zeta, V=A['V'], jc=jc)
    return m.prep


def frf(m, fgrid, st):
    """Frequency response from the gust components (u, v, w, p) to specific force and
    angular rate at each station. Returns {station: array (f, 4 inputs, 6 outputs)}."""
    p = m.prep
    V, nm = p['V'], p['nm']
    om = 2 * np.pi * fgrid
    wn = 2 * np.pi * p['freqs']
    Ks = np.diag(wn ** 2)
    Cs = np.diag(2 * p['zeta'] * wn)
    hs = p['surf'] != 'fin'
    fin = p['surf'] == 'fin'
    rows = {k: p['Phi'][6 * st[k]['node']:6 * st[k]['node'] + 6, :] for k in st}
    H = {k: np.zeros((len(fgrid), 4, 6), complex) for k in st}
    for i, w in enumerate(om):
        kk = w * p['ch'] / (2 * V)
        C = theodorsen(kk)
        Sg = sears(kk)
        delay = np.exp(-1j * w * p['xs'] / V)              # gust penetration
        Ka = (p['Zs'].T * (p['qA'] * C)) @ p['Rs']
        Ca = (p['Zs'].T * (p['qA'] * C / V)) @ p['Zs']
        Z = -w * w * np.eye(nm) + 1j * w * (Cs + Ca + p['Cap']) + Ks + Ka + p['Kap']
        F = np.zeros((nm, 4), complex)
        F[:, 0] = p['Zs'].T @ (2 * p['Ltrim'] / V * delay)                    # u: dynamic-pressure change
        F[:, 1] = p['Zs'].T @ (p['qA'] * Sg * delay / V * fin)                # v: lateral gust on the fin
        F[:, 2] = p['Zs'].T @ (p['qA'] * Sg * delay / V * hs)                 # w: vertical gust
        F[:, 3] = p['Zs'].T @ (p['qA'] * Sg * delay * p['ys'] / V * hs)       # p: rolling gust
        Q = np.linalg.solve(Z, F)
        for k in st:
            U = rows[k] @ Q
            a = -w * w * U[:3, :]
            th = U[3:, :]
            H[k][i, :, 0] = a[0] - G0 * th[1]          # specific force includes the gravity projection
            H[k][i, :, 1] = a[1] + G0 * th[0]
            H[k][i, :, 2] = a[2]
            H[k][i, :, 3:] = (1j * w * th).T
    return H


def dryden(fgrid, V, sig, L=533.4, b=17.64):
    """One-sided Dryden spectra per Hz for u, v, w and rolling gust p (MIL-F-8785C, L = 1750 ft)."""
    om = 2 * np.pi * fgrid
    Pu = sig ** 2 * 2 * L / (np.pi * V) / (1 + (L * om / V) ** 2)
    Pv = sig ** 2 * L / (np.pi * V) * (1 + 3 * (L * om / V) ** 2) / (1 + (L * om / V) ** 2) ** 2
    Pw = Pv.copy()
    Pp = sig ** 2 / (L * V) * 0.8 * (np.pi * L / (4 * b)) ** (1 / 3) / (1 + (4 * b * om / (np.pi * V)) ** 2)
    return np.vstack([Pu, Pv, Pw, Pp]).T * 2 * np.pi


def von_karman(fgrid, V, sig, L=762.0, b=17.64):
    """One-sided von Karman spectra per Hz for u, v, w (MIL-F-8785C, L = 2500 ft); p as in dryden, at L = 1750 ft."""
    om = 2 * np.pi * fgrid
    x = (1.339 * L * om / V) ** 2
    Pu = sig ** 2 * 2 * L / (np.pi * V) / (1 + x) ** (5 / 6)
    Pv = sig ** 2 * L / (np.pi * V) * (1 + 8 / 3 * x) / (1 + x) ** (11 / 6)
    Pp = dryden(fgrid, V, sig, b=b)[:, 3]
    return np.vstack([Pu * 2 * np.pi, Pv * 2 * np.pi, Pv * 2 * np.pi, Pp]).T


def station_psd(m, fgrid, rigid_only=False, spectrum=dryden, zeta=0.02):
    """Specific-force and rate PSDs (f x 6: fx fy fz wx wy wz) at every station for sigma = 1 m/s."""
    prepare(m, rigid_only=rigid_only, zeta=zeta)
    H = frf(m, fgrid, m.st)
    Pd = spectrum(fgrid, m.P['V'], 1.0, b=m.P['b_w'])
    return {k: np.einsum('fco,fc->fo', np.abs(H[k]) ** 2, Pd) for k in m.st}


def flight_modes(m):
    """Eigenvalues of the rigid-body model with quasi-steady aerodynamics and attitude hold,
    tagged longitudinal or lateral by the motion at the centre of gravity."""
    p = prepare(m, rigid_only=True)
    V, nm = p['V'], p['nm']
    Ka = (p['Zs'].T * p['qA']) @ p['Rs']
    Ca = (p['Zs'].T * (p['qA'] / V)) @ p['Zs']
    Ass = np.block([[np.zeros((nm, nm)), np.eye(nm)], [-(Ka + p['Kap']), -(Ca + p['Cap'])]])
    ev, evec = np.linalg.eig(Ass)
    out = []
    for e, v in zip(ev, evec.T):
        if abs(e) < 1e-6 or e.imag < -1e-9:
            continue
        u = p['Phi'][6 * p['jc']:6 * p['jc'] + 6, :] @ v[:nm]
        kind = 'longitudinal' if np.abs(u[[0, 2, 4]]).sum() > np.abs(u[[1, 3, 5]]).sum() else 'lateral'
        if e.imag > 1e-6:
            out.append(dict(kind=kind, type='oscillatory', f_hz=abs(e) / 2 / np.pi, zeta=-e.real / abs(e)))
        else:
            out.append(dict(kind=kind, type='aperiodic', rate=-e.real))
    return out


def band_rms(psd, f, lo=None, hi=None):
    msk = np.ones_like(f, bool)
    if lo:
        msk &= f >= lo
    if hi:
        msk &= f <= hi
    return np.sqrt(np.trapezoid(psd[msk], f[msk], axis=0))
