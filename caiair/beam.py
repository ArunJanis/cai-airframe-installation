"""Three-dimensional Euler-Bernoulli frame elements with consistent mass."""
import numpy as np
import scipy.linalg as sla


def element_stiffness(L, EA, EIy, EIz, GJ):
    """12x12 local stiffness. EIy: bending with deflection along local e3; EIz: along e2."""
    K = np.zeros((12, 12))
    k = EA / L
    K[0, 0] = K[6, 6] = k
    K[0, 6] = K[6, 0] = -k
    k = GJ / L
    K[3, 3] = K[9, 9] = k
    K[3, 9] = K[9, 3] = -k
    c = EIz / L**3
    i = [1, 5, 7, 11]
    K[np.ix_(i, i)] += c * np.array([[12, 6 * L, -12, 6 * L],
                                     [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                                     [-12, -6 * L, 12, -6 * L],
                                     [6 * L, 2 * L * L, -6 * L, 4 * L * L]])
    c = EIy / L**3
    i = [2, 4, 8, 10]
    K[np.ix_(i, i)] += c * np.array([[12, -6 * L, -12, -6 * L],
                                     [-6 * L, 4 * L * L, 6 * L, 2 * L * L],
                                     [-12, 6 * L, 12, 6 * L],
                                     [-6 * L, 2 * L * L, 6 * L, 4 * L * L]])
    return K


def element_mass(L, m, Ip):
    """12x12 consistent local mass for mass per length m and polar inertia per length Ip."""
    M = np.zeros((12, 12))
    a = m * L / 6
    M[0, 0] = M[6, 6] = 2 * a
    M[0, 6] = M[6, 0] = a
    a = Ip * L / 6
    M[3, 3] = M[9, 9] = 2 * a
    M[3, 9] = M[9, 3] = a
    c = m * L / 420
    i = [1, 5, 7, 11]
    M[np.ix_(i, i)] += c * np.array([[156, 22 * L, 54, -13 * L],
                                     [22 * L, 4 * L * L, 13 * L, -3 * L * L],
                                     [54, 13 * L, 156, -22 * L],
                                     [-13 * L, -3 * L * L, -22 * L, 4 * L * L]])
    i = [2, 4, 8, 10]
    M[np.ix_(i, i)] += c * np.array([[156, -22 * L, 54, 13 * L],
                                     [-22 * L, 4 * L * L, -13 * L, -3 * L * L],
                                     [54, -13 * L, 156, 22 * L],
                                     [13 * L, -3 * L * L, 22 * L, 4 * L * L]])
    return M


def rotation_matrix(p1, p2):
    e1 = (p2 - p1) / np.linalg.norm(p2 - p1)
    v = np.array([0, 0, 1.0]) if abs(e1[2]) < 0.9 else np.array([1.0, 0, 0])
    e2 = np.cross(v, e1)
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    return np.vstack([e1, e2, e3])


class FrameModel:
    """Nodes with six degrees of freedom each, beam elements and lumped masses."""

    def __init__(self):
        self.nodes = []
        self.elems = []
        self.lumped = {}

    def node(self, xyz):
        self.nodes.append(np.array(xyz, float))
        return len(self.nodes) - 1

    def beam(self, i, j, EA, EIout, EIin, GJ, m, Ip, member):
        # EIout: bending with deflection along local e3; EIin: along local e2
        self.elems.append(dict(i=i, j=j, EA=EA, EIy=EIout, EIz=EIin, GJ=GJ, m=m, Ip=Ip, member=member))

    def mass(self, i, m, inertia=(0, 0, 0)):
        a = self.lumped.get(i, np.zeros(6))
        a[:3] += m
        a[3:] += np.array(inertia)
        self.lumped[i] = a

    def assemble(self):
        n = 6 * len(self.nodes)
        K = np.zeros((n, n))
        M = np.zeros((n, n))
        for e in self.elems:
            p1, p2 = self.nodes[e['i']], self.nodes[e['j']]
            L = np.linalg.norm(p2 - p1)
            T = np.kron(np.eye(4), rotation_matrix(p1, p2))
            dofs = list(range(6 * e['i'], 6 * e['i'] + 6)) + list(range(6 * e['j'], 6 * e['j'] + 6))
            K[np.ix_(dofs, dofs)] += T.T @ element_stiffness(L, e['EA'], e['EIy'], e['EIz'], e['GJ']) @ T
            M[np.ix_(dofs, dofs)] += T.T @ element_mass(L, e['m'], e['Ip']) @ T
        for i, a in self.lumped.items():
            M[6 * i:6 * i + 6, 6 * i:6 * i + 6] += np.diag(a)
        self.K, self.M = K, M
        return K, M


def beam_check():
    """First bending frequency of a uniform beam along x, y and z, cantilever and free-free,
    against the closed-form values. Returns rows (axis, boundary, FE Hz, exact Hz)."""
    rows = []
    L, EI, m, ne = 10.0, 2.0e6, 50.0, 40
    for axis, d in (('x', [1, 0, 0]), ('y', [0, 1, 0]), ('z', [0, 0, 1])):
        for bc, lam in (('cantilever', 1.875104), ('free-free', 4.730041)):
            t = FrameModel()
            ids = [t.node(np.array(d, float) * L * k / ne) for k in range(ne + 1)]
            for a, b in zip(ids[:-1], ids[1:]):
                t.beam(a, b, 1e10, EI, EI, 1e6, m, 0.5, 'test')
            K, M = t.assemble()
            if bc == 'cantilever':
                free = np.arange(6, K.shape[0])
                w2 = sla.eigh(K[np.ix_(free, free)], M[np.ix_(free, free)], eigvals_only=True)
            else:
                w2 = sla.eigh(K, M, eigvals_only=True)
                w2 = w2[w2 > 1e-9 * w2.max()]
            f = np.sqrt(np.abs(np.sort(w2))) / 2 / np.pi
            exact = lam**2 / (2 * np.pi) * np.sqrt(EI / (m * L**4))
            rows.append((axis, bc, float(f[f > 0.5 * exact][0]), float(exact)))
    return rows
