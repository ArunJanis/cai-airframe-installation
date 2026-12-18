"""Beam-stick airframe models, trim geometry, mass properties and free-free modes."""
import numpy as np
import scipy.linalg as sla

from .beam import FrameModel

G0 = 9.80665

# 19-seat twin turboprop (1900D-class geometry), cruise 140 m/s at 6000 m, T-tail
G19 = dict(
    name='G19', Lf=17.6, dxf=0.4,
    mf=[(0, 2.0, 150.0), (2.0, 12.5, 360.0), (12.5, 99, 110.0)], EIf=[(0, 99, 1.8e8)],
    GJ_EI_f=0.6, rgf=0.6, kF=1.0,
    semi=8.82, y_root=0.85, cr=2.17, ct=1.09, nw=14, mw=60.0, mfuel=110.0, y_fuel=5.0,
    EIw=2.2e7, in_out=15.0, GJw=1.4e7, kW=1.0,
    m_eng_wing=450.0, y_eng=2.9, I_eng=(40.0, 150.0, 150.0),
    x_fin=15.8, h_fin=3.0, nfin=6, EIfin=1.2e7, GJfin=6e6, mfin_l=37.0, cfin=1.4, ttail=True,
    semi_ht=2.75, nht=6, EIht=6e6, GJht=3e6, mht_l=22.0, cht=1.0, kT=1.0,
    fus_stations=dict(F1=1.5, F2=4.0, F3=6.5, F5=10.5, F6=13.0, F7=15.0),
    wing_stations=dict(W1=2.9, W2=5.5, W3=8.3),
    V=140.0, h=6000.0, S_w=28.8, b_w=17.64, S_ht=5.5, b_ht=5.5, S_fin=3.36, h_fin_aero=2.4, fin_root_z=0.6,
    prop_blades=4, prop_rpm=(1550.0, 1700.0))

# medium-altitude long-endurance UAV, cruise 55 m/s at 4500 m, conventional tail
M12 = dict(
    name='M12', Lf=8.5, dxf=0.25,
    mf=[(0, 1.5, 60.0), (1.5, 5.0, 130.0), (5.0, 99, 15.0)], EIf=[(0, 5.0, 3.0e6), (5.0, 99, 8.0e5)],
    GJ_EI_f=0.6, rgf=0.3, kF=1.0,
    semi=8.3, y_root=0.35, cr=1.05, ct=0.55, nw=16, mw=16.0, mfuel=22.0, y_fuel=4.0,
    EIw=1.0e6, in_out=15.0, GJw=3.5e5, kW=1.0,
    m_eng_wing=0.0, y_eng=0, I_eng=(0, 0, 0),
    x_fin=8.2, h_fin=1.0, nfin=4, EIfin=2.0e5, GJfin=1e5, mfin_l=10.0, cfin=0.7, ttail=False,
    semi_ht=1.6, nht=4, EIht=2.5e5, GJht=1e5, mht_l=6.0, cht=0.55, kT=1.0,
    fus_point_masses=[(5.0, 80.0, (2.0, 4.0, 4.0))],
    fus_stations=dict(F1=0.75, F2=2.0, F4=4.5, F5=6.5),
    wing_stations=dict(W1=2.5, W2=5.0, W3=7.8),
    V=55.0, h=4500.0, S_w=13.3, b_w=16.6, S_ht=1.76, b_ht=3.2, S_fin=0.7, h_fin_aero=1.0, fin_root_z=0.0)

STATION_ORDER = {'G19': ['F1', 'F2', 'F3', 'WB', 'F5', 'F6', 'F7', 'W1', 'W2', 'W3'],
                 'M12': ['F1', 'F2', 'WB', 'F4', 'F5', 'W1', 'W2', 'W3']}


def std_atm(h):
    T0, p0, R, Lr = 288.15, 101325.0, 287.05, 0.0065
    T = T0 - Lr * h
    p = p0 * (T / T0) ** (G0 / (Lr * R))
    return p / (R * T), np.sqrt(1.4 * R * T)


def lift_slope(AR, mach):
    """Helmbold lift-curve slope with Prandtl-Glauert compressibility, per radian."""
    b = np.sqrt(max(1 - mach * mach, 0.05))
    return 2 * np.pi * AR / (2 + np.sqrt((AR * b) ** 2 + 4))


def _piecewise(table, x):
    for a, b, v in table:
        if a <= x < b:
            return v
    return table[-1][2]


def build_aircraft(P, xw):
    """Assemble the beam model with the wing elastic axis at fuselage station xw."""
    m = FrameModel()
    P = dict(P)
    xs = set(np.round(np.arange(0, P['Lf'] + 1e-9, P['dxf']), 4))
    xs |= {round(xw, 4), round(P['x_fin'], 4)} | {round(x, 4) for x in P['fus_stations'].values()}
    xs = sorted(xs)
    fid = {x: m.node([x, 0, 0]) for x in xs}
    for a, b in zip(xs[:-1], xs[1:]):
        xm = 0.5 * (a + b)
        ei = _piecewise(P['EIf'], xm) * P['kF']
        mf = _piecewise(P['mf'], xm)
        m.beam(fid[a], fid[b], 1e11, ei, ei, ei * P['GJ_EI_f'], mf, mf * P['rgf'] ** 2, 'fus')
    m.fid, m.fus_x = fid, np.array(xs)

    s, y0, cr, ct = P['semi'], P['y_root'], P['cr'], P['ct']

    def chord(y):
        return cr + (ct - cr) * (y - y0) / (s - y0) if y >= y0 else cr

    m.chord = chord
    m.wing_nodes = {+1: [], -1: []}
    yw = np.concatenate([[0.0, y0], np.linspace(y0, s, P['nw'] + 1)[1:]])
    for side in (+1, -1):
        m.wing_nodes[side].append((0.0, fid[round(xw, 4)]))
        for y in yw[1:]:
            m.wing_nodes[side].append((y, m.node([xw, side * y, 0])))
        for (ya, ia), (yb, ib) in zip(m.wing_nodes[side][:-1], m.wing_nodes[side][1:]):
            ym = 0.5 * (ya + yb)
            c = chord(ym)
            r = c / cr
            if ym < y0:     # stiff carry-through between fuselage axis and wing root
                m.beam(ia, ib, 1e11, P['EIw'] * P['kW'] * 20, P['EIw'] * P['kW'] * 200,
                       P['GJw'] * P['kW'] * 20, 5.0, 0.5, 'stub')
            else:
                mm = P['mw'] * r + (P['mfuel'] if ym < P['y_fuel'] else 0.0)
                m.beam(ia, ib, 1e11, P['EIw'] * P['kW'] * r ** 3, P['EIw'] * P['kW'] * P['in_out'] * r ** 3,
                       P['GJw'] * P['kW'] * r ** 3, mm, mm * (0.25 * c) ** 2, 'wing_R' if side > 0 else 'wing_L')
        if P.get('m_eng_wing'):
            ys = np.array([y for y, _ in m.wing_nodes[side]])
            j = m.wing_nodes[side][int(np.argmin(abs(ys - P['y_eng'])))][1]
            m.mass(j, P['m_eng_wing'], P['I_eng'])

    xf = P['x_fin']
    base = fid[round(xf, 4)]
    fin = [(0.0, base)]
    for z in np.linspace(0, P['h_fin'], P['nfin'] + 1)[1:]:
        fin.append((z, m.node([xf, 0, z])))
    for (za, ia), (zb, ib) in zip(fin[:-1], fin[1:]):
        r = 1 - 0.35 * 0.5 * (za + zb) / P['h_fin']
        m.beam(ia, ib, 1e11, P['EIfin'] * P['kT'] * 20 * r ** 3, P['EIfin'] * P['kT'] * r ** 3,
               P['GJfin'] * P['kT'] * r ** 3, P['mfin_l'], P['mfin_l'] * (0.25 * P['cfin']) ** 2, 'fin')
    m.fin_nodes = fin
    root_ht = fin[-1][1] if P['ttail'] else base
    zht = P['h_fin'] if P['ttail'] else 0.0
    m.ht_nodes = {+1: [(0.0, root_ht)], -1: [(0.0, root_ht)]}
    for side in (+1, -1):
        for y in np.linspace(0, P['semi_ht'], P['nht'] + 1)[1:]:
            m.ht_nodes[side].append((y, m.node([xf, side * y, zht])))
        for (ya, ia), (yb, ib) in zip(m.ht_nodes[side][:-1], m.ht_nodes[side][1:]):
            r = 1 - 0.4 * 0.5 * (ya + yb) / P['semi_ht']
            m.beam(ia, ib, 1e11, P['EIht'] * P['kT'] * r ** 3, P['EIht'] * P['kT'] * 10 * r ** 3,
                   P['GJht'] * P['kT'] * r ** 3, P['mht_l'], P['mht_l'] * (0.25 * P['cht']) ** 2, 'ht')
    for x, mm, inertia in P.get('fus_point_masses', []):
        m.mass(fid[min(fid, key=lambda k: abs(k - x))], mm, inertia)
    m.assemble()
    m.P, m.xw = P, xw
    return m


def mass_props(m):
    n = len(m.nodes)
    X = np.array(m.nodes)
    tz = np.zeros(6 * n)
    tz[2::6] = 1
    total = tz @ m.M @ tz
    mz = (m.M @ tz)[2::6]
    ty = np.zeros(6 * n)
    ty[1::6] = 1
    my = (m.M @ ty)[1::6]
    cg = np.array([(mz * X[:, 0]).sum() / mz.sum(), 0.0, (my * X[:, 2]).sum() / my.sum()])
    return total, cg


def aero_setup(m):
    """Lifting strips: node, normal, lift-slope times effective area, chord, surface, span position."""
    P = m.P
    rho, asnd = std_atm(P['h'])
    V = P['V']
    q = 0.5 * rho * V * V
    mach = V / asnd
    ARw = P['b_w'] ** 2 / P['S_w']
    ARt = P['b_ht'] ** 2 / P['S_ht']
    ARf = 2 * P['h_fin_aero'] ** 2 / P['S_fin']
    aw, at, af = lift_slope(ARw, mach), lift_slope(ARt, mach), lift_slope(ARf, mach)
    deda = 2 * aw / (np.pi * ARw)
    eta_t = (1 - deda) * (1.0 if P['ttail'] else 0.9)
    strips = []
    cbar = P['S_w'] / P['b_w']
    s = P['b_w'] / 2
    for side in (+1, -1):
        wn = m.wing_nodes[side]
        ys = np.array([y for y, _ in wn])
        for k, (y, j) in enumerate(wn):
            ya = 0.5 * (ys[k - 1] + y) if k > 0 else 0.0
            yb = 0.5 * (y + ys[k + 1]) if k < len(ys) - 1 else y
            yy = np.linspace(ya, yb, 21)
            w = (4 / np.pi) * np.sqrt(np.clip(1 - (yy / s) ** 2, 0, 1))   # elliptic loading weight
            area = cbar * np.trapezoid(w, yy)
            if k == 0:
                area *= 0.5      # centre node shared by both wing halves
            if area > 0:
                strips.append(dict(node=j, n=np.array([0, 0, 1.0]), A=aw * area, c=m.chord(y), surf='wing', y=side * y))
    st = P['b_ht'] / 2
    cht = P['S_ht'] / P['b_ht']
    for side in (+1, -1):
        hn = m.ht_nodes[side]
        ys = np.array([y for y, _ in hn])
        for k, (y, j) in enumerate(hn):
            ya = 0.5 * (ys[k - 1] + y) if k > 0 else 0.0
            yb = 0.5 * (y + ys[k + 1]) if k < len(ys) - 1 else y
            yy = np.linspace(ya, yb, 21)
            w = (4 / np.pi) * np.sqrt(np.clip(1 - (yy / st) ** 2, 0, 1))
            area = cht * np.trapezoid(w, yy)
            if k == 0:
                area *= 0.5
            if area > 0:
                strips.append(dict(node=j, n=np.array([0, 0, 1.0]), A=at * eta_t * area, c=cht, surf='ht', y=side * y))
    fn = m.fin_nodes
    zs = np.array([z for z, _ in fn])
    hfa, z0 = P['h_fin_aero'], P['fin_root_z']
    cf = P['S_fin'] / hfa
    for k, (z, j) in enumerate(fn):
        za = 0.5 * (zs[k - 1] + z) if k > 0 else z
        zb = 0.5 * (z + zs[k + 1]) if k < len(zs) - 1 else z
        lo, hi = max(za, z0), min(zb, z0 + hfa)
        if hi > lo:
            strips.append(dict(node=j, n=np.array([0, 1.0, 0]), A=af * cf * (hi - lo), c=cf, surf='fin', y=0.0))
    for strip in strips:
        strip['x'] = m.nodes[strip['node']][0]
    return dict(rho=rho, q=q, V=V, mach=mach, aw=aw, at=at, af=af, deda=deda, eta_t=eta_t,
                strips=strips, cbar=cbar, ARw=ARw)


def static_margin(m):
    A = aero_setup(m)
    total, cg = mass_props(m)
    hs = [s for s in A['strips'] if s['surf'] in ('wing', 'ht')]
    xnp = sum(s['A'] * s['x'] for s in hs) / sum(s['A'] for s in hs)
    return (xnp - cg[0]) / A['cbar'], cg, xnp, total


def place_wing(P, sm_target=0.15):
    """Move the wing along the fuselage until the static margin equals sm_target."""
    xw = 0.45 * P['Lf']
    for _ in range(30):
        m = build_aircraft(P, xw)
        sm, cg, xnp, total = static_margin(m)
        err = sm - sm_target
        if abs(err) < 1e-4:
            break
        xw = round(xw - err * P['S_w'] / P['b_w'] * 0.9, 3)
    return m, sm, cg, xnp, total


def member_dofs(m):
    groups = {}
    for e in m.elems:
        for n in (e['i'], e['j']):
            groups.setdefault(e['member'], set()).add(n)
    return {g: sorted(v) for g, v in groups.items()}


def rigid_basis(m, cg):
    """Rigid-body vectors about the centre of gravity, M-orthonormalised (Bn) and physical (B)."""
    n = len(m.nodes)
    X = np.array(m.nodes) - cg
    B = []
    for k in range(3):
        v = np.zeros(6 * n)
        v[k::6] = 1
        B.append(v)
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1
        v = np.zeros(6 * n)
        u = np.cross(e, X)
        v[0::6], v[1::6], v[2::6] = u[:, 0], u[:, 1], u[:, 2]
        v[3 + k::6] = 1
        B.append(v)
    B = np.array(B).T
    Lc = np.linalg.cholesky(B.T @ m.M @ B)
    return B @ np.linalg.inv(Lc).T, B


def modal(m, nmodes=40, fmax=60.0):
    """Six rigid-body vectors plus the elastic modes up to fmax."""
    total, cg = mass_props(m)
    w2, V = sla.eigh(m.K, m.M, subset_by_index=[0, nmodes + 5])
    f = np.sqrt(np.clip(w2, 0, None)) / 2 / np.pi
    elastic = f > 0.3
    Bn, B = rigid_basis(m, cg)
    Phi = np.hstack([Bn, V[:, elastic]])
    freqs = np.concatenate([np.zeros(6), f[elastic]])
    keep = freqs <= fmax
    m.Phi, m.freqs, m.cg, m.Mt, m.Bphys = Phi[:, keep], freqs[keep], cg, total, B
    return m


def mode_name(m, phi):
    """Name a mode by the member and degree of freedom holding most of its kinetic energy."""
    groups = member_dofs(m)
    ke = phi * (m.M @ phi)
    tot = ke.sum()
    share = {k: ke[np.concatenate([np.arange(6 * i, 6 * i + 6) for i in v])].sum() / tot for k, v in groups.items()}
    wing = share.get('wing_R', 0) + share.get('wing_L', 0) + share.get('stub', 0)
    tail = share.get('fin', 0) + share.get('ht', 0)
    fus = share.get('fus', 0)
    dof = np.array([ke[k::6].sum() for k in range(6)]) / tot
    yR, yL = m.wing_nodes[1][-1][1], m.wing_nodes[-1][-1][1]
    sym = phi[6 * yR + 2] * phi[6 * yL + 2] > 0
    grp = max((('wing', wing), ('tail', tail), ('fuselage', fus)), key=lambda t: t[1])[0]
    if grp == 'wing':
        if dof[4] > 0.3 * dof[2]:
            return 'wing torsion'
        if dof[0] > dof[2]:
            return 'wing in-plane bending'
        return ('symmetric' if sym else 'antisymmetric') + ' wing bending'
    if grp == 'tail':
        top = m.fin_nodes[-1][1]
        hR, hL = m.ht_nodes[1][-1][1], m.ht_nodes[-1][-1][1]
        cand = {'fin bending': abs(phi[6 * top + 1]),
                'fin torsion': abs(phi[6 * top + 5]) * m.P['semi_ht'],
                'tailplane roll': abs(phi[6 * hR + 2] - phi[6 * hL + 2]) / 2,
                'tailplane bending': abs(phi[6 * hR + 2] + phi[6 * hL + 2]) / 2}
        return max(cand, key=cand.get)
    return 'fuselage vertical bending' if dof[2] > dof[1] else 'fuselage lateral bending'


def stations(m):
    """Candidate mounting stations: fuselage stations, the wing box (WB) and right-wing stations."""
    P = m.P
    st = {}
    fus = dict(P['fus_stations'])
    fus['WB'] = m.xw
    for k, x in fus.items():
        j = m.fid[min(m.fid, key=lambda kk: abs(kk - x))]
        st[k] = dict(node=j, x=m.nodes[j][0], y=0.0, kind='fus')
    ys = np.array([y for y, _ in m.wing_nodes[1]])
    for k, y in P['wing_stations'].items():
        j = m.wing_nodes[1][int(np.argmin(abs(ys - y)))][1]
        st[k] = dict(node=j, x=m.nodes[j][0], y=m.nodes[j][1], kind='wing')
    return st


def make_model(P, stiffness_factor=1.0):
    P = dict(P)
    P.update(kW=stiffness_factor, kF=stiffness_factor, kT=stiffness_factor)
    m, sm, cg, xnp, total = place_wing(P)
    modal(m)
    m.st = stations(m)
    m.sm, m.xnp = sm, xnp
    return m
