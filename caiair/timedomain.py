"""Time-domain simulation of the hybrid measurement, to check the spectral residual model.

Gust histories are drawn from the Dryden spectra and passed through the airframe frequency responses, so the
specific forces on the three axes keep their mutual correlation. The classical channel is then applied to the
histories sample by sample: scale-factor error, misalignment onto both cross axes, a second-order response whose
compensation is wrong by a fraction eta, a timing skew, and white noise. The interferometer phase is the
acceleration weighted by the triangular response of the three-pulse sequence. Nothing here uses the variance
formulas of cai.residual_terms.
"""
import numpy as np
from scipy.signal import bilinear, lfilter

from . import airframe as af
from . import cai
from . import gust

FS = 8000.0                 # sampling rate, Hz (Nyquist above the 2 kHz edge of the broadband spectrum)
N = 2 ** 21                 # samples per record, 262 s
SHOT = 0.1                  # s between sampled shots


def _complex_normal(rng, shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


class Station:
    """Frequency responses of one station on the grid of the synthesized records."""

    def __init__(self, m, key):
        self.f = np.fft.rfftfreq(N, 1 / FS)
        self.df = self.f[1]
        self.band = np.where((self.f >= 0.005) & (self.f <= 100.0))[0]
        gust.prepare(m, rigid_only=False)
        fb = self.f[self.band]
        self.H = gust.frf(m, fb, {key: m.st[key]})[key][:, :, :3]
        self.P = gust.dryden(fb, m.P['V'], 1.0, b=m.P['b_w'])
        self.bb = np.where((self.f >= 20.0) & (self.f <= 2000.0))[0]

    def histories(self, rng, sigw, bb_grms=0.1):
        """Spectra (three axes) of the specific force at the mount base for one record."""
        A = _complex_normal(rng, self.P.shape) * np.sqrt(self.P * self.df) * sigw     # E|A|^2 = 2 P df
        X = np.zeros((3, len(self.f)), complex)
        X[:, self.band] = np.einsum('fco,fc->of', self.H, A)
        Sb = (bb_grms * af.G0) ** 2 / 1980.0
        X[:, self.bb] += _complex_normal(rng, (3, len(self.bb))) * np.sqrt(Sb * self.df)
        return X


def residual_phase(X, f, rng, Ts, fn=None, cls=cai.CLS):
    """Residual and total interferometer phase (rad) of every shot in one record, for each T."""
    a = np.fft.irfft(X * cai.isolator(f, fn), N, axis=1) * N / 2
    par, c1, c2 = a[2], a[0], a[1]
    w0 = 2 * np.pi * cls['fc']
    b, den = bilinear([w0 ** 2], [1, 2 * cls['zc'] * w0, w0 ** 2], FS)
    sensed = lfilter(b, den, par)
    rate = (np.roll(par, 2) - 8 * np.roll(par, 1) + 8 * np.roll(par, -1) - np.roll(par, -2)) * FS / 12
    noise = rng.standard_normal(N) * cls['noise_ug'] * 1e-6 * af.G0 * np.sqrt(FS / 2)
    err = cls['eps_sf'] * par + cls['delta'] * (c1 + c2) + cls['eta'] * (par - sensed) + cls['dt'] * rate + noise
    start = np.arange(int(FS), N - int(FS), int(SHOT * FS))
    out = {}
    for T in Ts:
        t = np.arange(int(np.ceil(2 * T * FS)) + 1) / FS
        w = np.clip(np.minimum(t, 2 * T - t), 0, None) / FS
        idx = start[:, None] + np.arange(len(t))
        out[T] = (cai.K_EFF * err[idx] @ w, cai.K_EFF * par[idx] @ w)
    return out


def run(m, key, sigw, cases, records, seed=0):
    """cases: list of (isolator frequency or None, list of T). Returns {(fn, T): (residual, total)} with
    one row per record."""
    st = Station(m, key)
    rng = np.random.default_rng(seed)
    acc = {(fn, T): ([], []) for fn, Ts in cases for T in Ts}
    for _ in range(records):
        X = st.histories(rng, sigw)
        for fn, Ts in cases:
            for T, (r, p) in residual_phase(X, st.f, rng, Ts, fn=fn).items():
                acc[(fn, T)][0].append(r)
                acc[(fn, T)][1].append(p)
    return {k: (np.array(v[0]), np.array(v[1])) for k, v in acc.items()}


def summarize(res, tot, seed=1):
    """RMS and ambiguity probability with 95 % intervals from resampling whole records."""
    rng = np.random.default_rng(seed)
    n = len(res)
    amb = np.abs(res) > np.pi / 2
    pick = rng.integers(0, n, (2000, n))
    ms, pa = (res ** 2).mean(1), amb.mean(1)
    rb, pb = np.sqrt(ms[pick].mean(1)), pa[pick].mean(1)
    q = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    return dict(shots=int(res.size), rms=float(np.sqrt(ms.mean())), rms_ci=q(rb), p_amb=float(pa.mean()), p_amb_ci=q(pb),
                total_rms=float(np.sqrt((tot ** 2).mean())),
                kurtosis=float(np.mean((res - res.mean()) ** 4) / res.var() ** 2))


# station, T grid (ms) on the 10 Hz isolator, T grid (ms) on a rigid mount
CASES = {('G19', 'WB'): ((4, 6, 7, 9, 10, 12), (3, 4, 5, 6, 8, 10)),
         ('G19', 'F1'): ((3, 4, 5, 7, 8, 10), ()),
         ('G19', 'W3'): ((1.5, 2, 3, 3.5, 4, 5), ()),
         ('M12', 'WB'): ((3, 4, 5, 6, 8, 10), ()),
         ('M12', 'W3'): ((1.5, 2, 2.5, 3.5, 4, 5), ())}


def _one(job):
    name, key, sigw, cases, records, seed = job
    m = af.make_model(getattr(af, name))
    return run(m, key, sigw, cases, records, seed)


def check(PSD, F, sigw=2.0, records=100, jobs=2):
    """Simulated residual RMS and ambiguity probability beside the spectral values at five stations,
    each at a grid of T and at its own usable interrogation time."""
    from concurrent.futures import ProcessPoolExecutor
    todo = []
    for i, ((name, key), (iso, rig)) in enumerate(CASES.items()):
        p = PSD[name]['flex'][key]
        cases = []
        for fn, grid in ((10.0, iso), (None, rig)):
            if grid:
                tm = cai.tmax(p, F, sigw, fn=fn, tiptilt=0.05)
                cases.append((fn, sorted([1e-3 * t for t in grid] + [tm])))
        todo.append((name, key, sigw, cases, records, i))
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        done = list(ex.map(_one, todo))
    rows = []
    for (name, key, _, _, _, _), res in zip(todo, done):
        for (fn, T), (r, tot) in res.items():
            t = cai.residual_terms(PSD[name]['flex'][key], F, T, sigw=sigw, fn=fn)
            s = float(np.sqrt(sum(t.values())))
            pa = float(cai.erfc(np.pi / 2 / np.sqrt(2) / s))
            rows.append(dict(airframe=name, station=key, mount='rigid' if fn is None else f'{fn:g} Hz', T_ms=1e3 * T,
                             spectral_rms=s, spectral_p_amb=pa, **summarize(r, tot)))
    return rows


def histories(models, name='G19', keys=('F1', 'WB'), sigw=2.0, T=7.87e-3, seed=11, start=60.0, span=60.0):
    """The same gust record at two stations: gust-borne vertical specific force and the residual of a 2 Hz shot train."""
    out = {}
    for k in keys:
        st = Station(models[name], k)
        X = st.histories(np.random.default_rng(seed), sigw)
        G = X[2].copy()
        G[st.f > 100.0] = 0
        G[st.f >= 20.0] = 0                              # leaves the airframe's own motion, without broadband vibration
        fz = np.fft.irfft(G * cai.isolator(st.f, 10.0), N) * N / 2
        r, _ = residual_phase(X, st.f, np.random.default_rng(seed + 1), [T], fn=10.0)[T]
        i0, i1, d = int(start * FS), int((start + span) * FS), 40
        j0 = int(round((start - 1.0) / SHOT))
        n = int(span / SHOT)
        out[k] = dict(t=np.arange(i0, i1, d) / FS - start, fz=fz[i0:i1:d], ts=np.arange(0, n, 5) * SHOT, r=r[j0:j0 + n:5])
    return out


def index_from_records(m, psd, F, keys=('WB', 'F1'), sigw=2.0, records=40, lengths=(30.0, 60.0, 240.0), seed=5):
    """Scatter of the station index J when it is estimated from accelerometer records of finite length: relative
    standard deviation over all segments, and the mean relative to the spectral value."""
    out = {}
    fx = cai.corner_frequency()
    for k in keys:
        st = Station(m, k)
        rng = np.random.default_rng(seed)
        W = np.abs(cai.isolator(st.f, 10.0)) * (st.f <= 100.0) * (st.f >= 0.05)
        J = {L: [] for L in lengths}
        for _ in range(records):
            A = _complex_normal(rng, st.P.shape) * np.sqrt(st.P * st.df) * sigw
            X = np.zeros((3, len(st.f)), complex)
            X[:, st.band] = np.einsum('fco,fc->of', st.H, A)
            X *= W
            X[2] *= 1 + 1j * st.f / fx
            y2 = ((np.fft.irfft(X, N, axis=1) * N / 2) ** 2).sum(0)
            for L in lengths:
                n = int(L * FS)
                J[L] += list(np.sqrt(y2[:len(y2) // n * n].reshape(-1, n).mean(1)))
        band = F >= 0.05
        ref = cai.station_index(psd[k][band], F[band], sigw, fn=10.0)
        out[k] = dict(J=ref, **{f'{L:g} s': dict(segments=len(J[L]), rel_std=float(np.std(J[L]) / ref),
                                                 rel_mean=float(np.mean(J[L]) / ref)) for L in lengths})
    return out
