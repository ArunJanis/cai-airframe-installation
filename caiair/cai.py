"""Atom-interferometer phase response, hybrid residual budget, rotation contrast and usable T."""
import numpy as np
from scipy.special import erfc, erfcinv

from .airframe import G0

KB = 1.380649e-23
AMU = 1.66053907e-27

CAI = dict(lam=780.241e-9, T_atom=3e-6, mass_amu=86.909, tau_pi=10e-6, sig_tech=0.02, rate=2.0)
CLS = dict(noise_ug=2.0, fc=300.0, zc=0.707, eta=0.02, dt=2e-6, eps_sf=3e-4, delta=3e-4)
P_MAX = 1e-3          # largest accepted fringe-ambiguity probability per shot
C_MIN = 0.5           # smallest accepted mean contrast ratio
F_BB = np.logspace(np.log10(20.0), np.log10(2000.0), 3000)
SIG_LIMIT = (np.pi / 2) / (np.sqrt(2) * erfcinv(P_MAX))    # residual (rad) at which P_a = P_MAX

# MIL-STD-810H Method 514.8, Annex C, Category 8, propeller aircraft other than C-130:
# narrowband level L0 (g^2/Hz) by transportation location, Table 514.8C-XIII (p. 514.8C-26)
MIL_L0 = {'forward of propeller': 0.035,
          'within one blade radius of propeller plane': 0.42,
          'aft of propeller': 0.11}


def keff(lam):
    return 4 * np.pi / lam


def sigma_v(T_atom, mass_amu):
    return np.sqrt(KB * T_atom / (mass_amu * AMU))


K_EFF = keff(CAI['lam'])
SIG_V = sigma_v(CAI['T_atom'], CAI['mass_amu'])


def contrast_constant_rate(Omega, T, k=K_EFF, sv=SIG_V):
    """Contrast ratio for a constant transverse rotation rate Omega."""
    return np.exp(-2 * (k * sv * Omega * T * T) ** 2)


def mz_gain2(f, T):
    """|H_a|^2: phase per unit acceleration of a three-pulse Mach-Zehnder sequence (divided by k^2)."""
    w = 2 * np.pi * f
    return 16 * np.sin(w * T / 2) ** 4 / w ** 4


def classical_response(f, fc, z):
    s = 1j * f / fc
    return 1 / (s * s + 2 * z * s + 1)


def isolator(f, fn, zi=0.2):
    """Base-to-payload transmissibility of a single-degree-of-freedom mount (fn=None: rigid mount)."""
    if fn is None:
        return np.ones_like(f, complex)
    r = f / fn
    return (1 + 2j * zi * r) / (1 - r * r + 2j * zi * r)


def broadband_psd(f, grms=0.1, f1=20.0, f2=2000.0):
    return np.where((f >= f1) & (f <= f2), (grms * G0) ** 2 / (f2 - f1), 0.0)


def mil_tones(rpm, blades=4, L0=MIL_L0['aft of propeller'], scale=1.0):
    """Propeller sine tones of MIL-STD-810H Method 514.8, Table 514.8C-XIII and Figure 514.8C-13.

    S0 = 1.414*sqrt(0.1*f0*L0) g peak at the blade-passage frequency f0 = blades*rpm/60, falling
    at -3 dB per octave (in g) through f1 = 2 f0, f2 = 3 f0 and f3 = 4 f0. rpm may be an array.
    scale multiplies every amplitude. Returns (frequencies in Hz, peak amplitudes in g), each of
    shape (len(rpm), 4)."""
    rpm = np.atleast_1d(np.asarray(rpm, float))
    f0 = blades * rpm / 60.0
    n = np.arange(1, 5)
    s0 = 1.414 * np.sqrt(0.1 * f0 * L0)
    return np.outer(f0, n), scale * np.outer(s0, 10 ** (-3 / 20 * np.log2(n)))


def one_p_tone(rpm, amp_g):
    """Shaft-rate (1P) tone of peak amplitude amp_g (g) for each rpm. Same return shape as mil_tones."""
    rpm = np.atleast_1d(np.asarray(rpm, float))
    return (rpm / 60.0)[:, None], np.full((len(rpm), 1), float(amp_g))


def join_tones(*sets):
    """Combine tone sets of equal rpm count into one (frequencies, amplitudes) pair."""
    sets = [s for s in sets if s is not None]
    return np.hstack([s[0] for s in sets]), np.hstack([s[1] for s in sets])


def tone_variance(fr, amp_g, T, cls=CLS, fn=None, zi=0.2):
    """Phase variance (rad^2) of sine tones for each rpm case: rows of fr and amp_g are rpm cases.

    Each tone of peak amplitude a contributes k_eff^2 |H_a|^2 |T_i|^2
    (|eps + eta(1 - H_c) + j 2 pi f dt|^2 + 2 delta^2) (a/sqrt 2)^2, the tone being present with
    the same amplitude on all three axes, as the broadband vibration is."""
    fr = np.asarray(fr, float)
    a_rms = np.asarray(amp_g, float) * G0 / np.sqrt(2)
    dyn = np.abs(cls['eps_sf'] + cls['eta'] * (1 - classical_response(fr, cls['fc'], cls['zc']))
                 + 2j * np.pi * fr * cls['dt']) ** 2 + 2 * cls['delta'] ** 2
    v = K_EFF ** 2 * mz_gain2(fr, T) * np.abs(isolator(fr, fn, zi)) ** 2 * dyn * a_rms ** 2
    return v.sum(axis=-1)


def residual_terms(psd, f, T, sigw=1.0, axis=2, cls=CLS, fn=None, zi=0.2, bb_grms=0.1,
                   tones=None, tone_case='worst'):
    """Variance (rad^2) of each part of the hybrid residual phase.

    psd: f x 6 station spectra for sigma_w = 1 m/s. The classical channel carries a scale-factor
    error eps_sf, a misalignment delta onto the two cross axes, a second-order response whose
    correction is wrong by a fraction eta, and a timing skew dt. Broadband vibration is the same
    flat spectrum on all three axes at the mount. tones = (frequencies, peak amplitudes in g), one
    row per propeller speed; the 'propeller tones' term is the largest variance over the rows
    (tone_case='worst') or the smallest ('best')."""
    S = psd * sigw ** 2
    Ti = np.abs(isolator(f, fn, zi)) ** 2
    Saa = S[:, axis] * Ti
    cross = [a for a in (0, 1, 2) if a != axis]
    Sxx = (S[:, cross[0]] + S[:, cross[1]]) * Ti
    H = mz_gain2(f, T)
    dyn = np.abs(cls['eta'] * (1 - classical_response(f, cls['fc'], cls['zc'])) + 2j * np.pi * f * cls['dt']) ** 2
    k2 = K_EFF ** 2
    t = {}
    t['gust: scale factor'] = k2 * np.trapezoid(H * cls['eps_sf'] ** 2 * Saa, f)
    t['gust: misalignment'] = k2 * np.trapezoid(H * cls['delta'] ** 2 * Sxx, f)
    t['gust: dynamic mismatch'] = k2 * np.trapezoid(H * dyn * Saa, f)
    fb = F_BB
    Sb = broadband_psd(fb, bb_grms) * np.abs(isolator(fb, fn, zi)) ** 2
    Hb = mz_gain2(fb, T)
    dynb = np.abs(cls['eps_sf'] + cls['eta'] * (1 - classical_response(fb, cls['fc'], cls['zc']))
                  + 2j * np.pi * fb * cls['dt']) ** 2
    t['broadband vibration'] = k2 * (np.trapezoid(Hb * dynb * Sb, fb) + np.trapezoid(Hb * cls['delta'] ** 2 * 2 * Sb, fb))
    Sn = (cls['noise_ug'] * 1e-6 * G0) ** 2           # one-sided white noise, (m/s^2)^2/Hz
    t['classical-sensor noise'] = k2 * Sn * T ** 3 / 3   # closed form of the integral of |H_a|^2
    if tones is not None:
        v = tone_variance(tones[0], tones[1], T, cls=cls, fn=fn, zi=zi)
        t['propeller tones'] = float(v.max() if tone_case == 'worst' else v.min())
    return t


def tone_tolerance(psd, f, T, sigw, f_tone, axis=2, fn=None, zi=0.2, cls=CLS, bb=0.1, tones=None):
    """Largest peak amplitude (g) of an extra tone for which the residual at interrogation time T
    stays within the ambiguity limit SIG_LIMIT at every propeller speed (0 if already above).

    f_tone holds the extra tone's frequency for each propeller speed; tones, if given, has one row
    per propeller speed in the same order, so the extra tone and the tones it joins are taken
    together, speed by speed."""
    t = residual_terms(psd, f, T, sigw=sigw, axis=axis, cls=cls, fn=fn, zi=zi, bb_grms=bb)
    room = SIG_LIMIT ** 2 - sum(t.values())
    f_tone = np.asarray(f_tone, float)
    if tones is not None:
        room = room - tone_variance(tones[0], tones[1], T, cls=cls, fn=fn, zi=zi)
    room = np.broadcast_to(room, f_tone.shape)
    if np.any(room <= 0):
        return 0.0
    v1 = tone_variance(f_tone[:, None], np.ones((len(f_tone), 1)), T, cls=cls, fn=fn, zi=zi)
    return float(np.sqrt(np.min(room / v1)))


def ambiguity_sine_gaussian(sig_total, sine_fraction, n_sines=1, samples=200000, seed=1):
    """Ambiguity probability P(|x| > pi/2) when x is Gaussian noise plus n_sines equal sine tones of
    random phase, the tones carrying sine_fraction of the total variance sig_total^2. The Gaussian
    part is integrated exactly, the tone phases by sampling."""
    vs = sine_fraction * sig_total ** 2
    sg = np.sqrt(max(sig_total ** 2 - vs, 1e-30))
    a = np.sqrt(2 * vs / n_sines)                    # peak amplitude of each tone
    phi = np.random.default_rng(seed).uniform(0, 2 * np.pi, (samples, n_sines))
    x = a * np.sin(phi).sum(axis=1)
    return float(np.mean(0.5 * erfc((np.pi / 2 - x) / (np.sqrt(2) * sg))
                         + 0.5 * erfc((np.pi / 2 + x) / (np.sqrt(2) * sg))))


def corner_frequency(cls=CLS):
    """Frequency (Hz) at which the dynamic errors of the classical channel (compensation error eta and timing
    skew dt) overtake its scale-factor error. Well below f_c, 1 - H_c = j 2 zeta_c f / f_c."""
    return cls['eps_sf'] / (2 * cls['zc'] * cls['eta'] / cls['fc'] + 2 * np.pi * cls['dt'])


def station_index(psd, f, sigw, axis=2, fn=None, zi=0.2, cls=CLS):
    """Weighted RMS specific force J (m/s^2) of a station: the sensitive axis counted as acceleration below the
    corner frequency and as jerk above it, plus the cross axes through the misalignment."""
    S = psd * sigw ** 2
    cross = [a for a in (0, 1, 2) if a != axis]
    w = (1 + (f / corner_frequency(cls)) ** 2) * S[:, axis] \
        + (cls['delta'] / cls['eps_sf']) ** 2 * (S[:, cross[0]] + S[:, cross[1]])
    return float(np.sqrt(np.trapezoid(np.abs(isolator(f, fn, zi)) ** 2 * w, f)))


def tmax_from_index(J, cls=CLS):
    """Closed-form estimate of the usable interrogation time from a weighted RMS specific force."""
    return float(np.sqrt(SIG_LIMIT / (K_EFF * cls['eps_sf'] * J)))


def metrics(psd, f, T, sigw, axis=2, fn=None, zi=0.2, cls=CLS, bb=0.1, tiptilt=None, tones=None,
            tone_case='worst'):
    """Residual phase, ambiguity probability and mean rotation contrast for one interrogation time."""
    t = residual_terms(psd, f, T, sigw=sigw, axis=axis, cls=cls, fn=fn, zi=zi, bb_grms=bb,
                       tones=tones, tone_case=tone_case)
    sres = np.sqrt(sum(t.values()))
    p_amb = erfc((np.pi / 2) / (np.sqrt(2) * sres))
    S = psd * sigw ** 2
    Ti = np.abs(isolator(f, fn, zi)) ** 2
    rot_axes = [3 + a for a in (0, 1, 2) if a != axis]
    sOm = np.array([np.sqrt(np.trapezoid(S[:, r] * Ti, f)) for r in rot_axes])
    if tiptilt is not None:
        sOm = sOm * tiptilt                      # fraction of the rotation rate left after compensation
    a = 2 * (K_EFF * SIG_V * T * T) ** 2
    crot = float(np.prod(1 / np.sqrt(1 + 2 * a * sOm ** 2)))   # expectation over Gaussian rates
    return dict(terms=t, sres=sres, p_amb=p_amb, crot=crot, sOm=sOm)


def feasible(psd, f, T, sigw, **kw):
    mm = metrics(psd, f, T, sigw, **kw)
    return (mm['p_amb'] <= P_MAX) and (mm['crot'] >= C_MIN)


def tmax(psd, f, sigw, lo=0.2e-3, hi=40e-3, iterations=14, **kw):
    """Largest interrogation time meeting both criteria, by bisection (resolution about 2.5 us)."""
    if not feasible(psd, f, lo, sigw, **kw):
        return 0.0
    if feasible(psd, f, hi, sigw, **kw):
        return hi
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if feasible(psd, f, mid, sigw, **kw):
            lo = mid
        else:
            hi = mid
    return lo
