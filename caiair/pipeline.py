"""Every calculation reported in the paper, in one place."""
import json
import time

import numpy as np
from scipy.stats import spearmanr

from . import airframe as af
from . import cai
from . import gust
from . import navigation as nav
from . import timedomain as td
from .beam import beam_check

FGRID = np.logspace(np.log10(0.005), np.log10(100.0), 2400)
SIGW = (1.0, 2.0, 4.0)
TT = np.linspace(1e-3, 30e-3, 59)      # 0.5 ms steps, includes 10 ms
NAV_STATIONS = {'G19': ['F1', 'WB', 'F7', 'W3'], 'M12': ['F1', 'WB', 'F5', 'W3']}
MOUNTS = {'rigid mount': dict(fn=None, tiptilt=None),
          'rigid mount + tip-tilt': dict(fn=None, tiptilt=0.05),
          '10 Hz isolator': dict(fn=10.0, tiptilt=None),
          '10 Hz isolator + tip-tilt': dict(fn=10.0, tiptilt=0.05)}
NOMINAL = dict(fn=10.0, tiptilt=0.05)
TONE_RPM = np.linspace(af.G19['prop_rpm'][0], af.G19['prop_rpm'][1], 61)    # 2.5 rpm steps
TONE_LEVELS = {'MIL-STD-810H': 1.0, 'quarter': 0.25}                         # factor on tone amplitude
TONE_ZONE = 'aft of propeller'                                               # Table 514.8C-XIII row
FN_MAP = np.logspace(np.log10(2), 2, 30)          # isolator frequencies of Fig. 9(b) and 9(c)
FN_1P = np.logspace(np.log10(2), 2, 120)          # finer grid for the 1P tolerance, Fig. 9(d)
FLIGHT_BANDS = {'full': (None, None), '0.2-20 Hz': (0.2, 20.0), 'below 1 Hz': (None, 1.0),
                'below 5 Hz': (None, 5.0)}
# Published flight values (m/s^2).
# Studinger et al. (2008), Geophysics 73(6), Table 1 (p. I56): RMS vertical acceleration of each pass,
# from DGPS at 2 Hz, Twin Otter over the Rocky Mountains; smallest and largest of the 20 passes.
# Bidel et al. (2020), J. Geod. 94:20, Sec. 3 (arXiv:1910.06666v1): vertical acceleration excursions in
# the sensor head, sampled at 10 Hz, below 0.3 in quiet air and up to 10 in turbulence.
FLIGHT_DATA = dict(studinger_rms_range=(0.06, 0.70), bidel_quiet_excursion=0.3,
                   bidel_turbulent_excursion=10.0)


# Bidel et al. (2026), arXiv:2612.30802, Table II: RMS difference (rad) between the measured phase of a hybrid
# interferometer and its classical estimate on a motion simulator, {(isolated, T in ms): rad}, and the percentage
# of cycles kept by their contrast cut. The isolation platform has a vertical natural frequency of 6.5 Hz.
SIMULATOR = dict(fn=6.5,
                 static={(0, 10): 0.058, (0, 20): 0.072, (1, 10): 0.056, (1, 20): 0.072},
                 airborne={(0, 10): 0.246, (0, 20): 0.315, (1, 10): 0.121, (1, 20): 0.152},
                 marine={(0, 10): 0.268, (0, 20): 0.369, (1, 10): 0.113, (1, 20): 0.119},
                 kept=dict(airborne={(0, 10): 99.6, (0, 20): 67.6, (1, 10): 90.9, (1, 20): 16.4},
                           marine={(0, 10): 45.7, (0, 20): 2.1, (1, 10): 38.9, (1, 20): 1.1}))


def _log(verbose, msg):
    if verbose:
        print(msg, flush=True)


def _ranges(x, flag):
    """Contiguous ranges [first, last] of x over which flag is True."""
    out, start = [], None
    for i, fl in enumerate(flag):
        if fl and start is None:
            start = i
        if start is not None and (not fl or i == len(flag) - 1):
            out.append([float(x[start]), float(x[i if fl else i - 1])])
            start = None
    return out


def tone_study(psd_wb, F, sigw=2.0, tiptilt=0.05):
    """G19 wing box with propeller tones added to the broadband vibration: isolator sweep with the
    tones of MIL-STD-810H Table 514.8C-XIII at full and quarter amplitude over the rpm range, and
    the shaft-rate (1P) tone each mount tolerates."""
    rpm, blades = TONE_RPM, af.G19['prop_blades']
    L0 = cai.MIL_L0[TONE_ZONE]
    tones = {lab: cai.mil_tones(rpm, blades, L0, scale=s) for lab, s in TONE_LEVELS.items()}
    tones['none'] = None
    fr, amp = tones['MIL-STD-810H']
    S = dict(zone=TONE_ZONE, L0_g2_per_hz=L0, all_zones_L0=cai.MIL_L0, blades=blades,
             rpm_range=[float(rpm[0]), float(rpm[-1])], rpm_points=len(rpm), amplitude_factors=TONE_LEVELS,
             one_p_hz=[float(rpm[0] / 60), float(rpm[-1] / 60)], bpf_hz=[float(fr[0, 0]), float(fr[-1, 0])],
             tones_full_level={f'{rpm[i]:g} rpm': dict(f_hz=fr[i].tolist(), peak_g=amp[i].tolist(),
                                                       rms_g=(amp[i] / np.sqrt(2)).tolist())
                               for i in (0, len(rpm) - 1)},
             mil_broadband_floor_grms=float(np.sqrt(0.0035 * (2000 - 15))),   # Figure 514.8C-13 floor
             sigma_w=sigw, broadband_grms=0.1, tiptilt=tiptilt)
    R = dict(fn=FN_MAP, rpm=rpm)
    sweep = {}
    for lab, tn in tones.items():
        kw = dict(bb=0.1, tiptilt=tiptilt, tones=tn)
        worst = np.array([cai.tmax(psd_wb, F, sigw, fn=fn, **kw) for fn in FN_MAP])
        rig = cai.tmax(psd_wb, F, sigw, fn=None, **kw)
        R[lab] = dict(T=worst, T_rigid=rig)
        row = dict(rigid_ms=1e3 * rig,
                   isolator_ms={f'{fn:g} Hz': 1e3 * cai.tmax(psd_wb, F, sigw, fn=fn, **kw)
                                for fn in (3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0)},
                   best_fn_hz=float(FN_MAP[int(np.argmax(worst))]), best_ms=1e3 * float(worst.max()),
                   within_10pct_of_best_hz=_ranges(FN_MAP, worst >= 0.9 * worst.max()),
                   worse_than_rigid_hz=_ranges(FN_MAP, (FN_MAP > 10) & (worst < rig)))
        if tn is not None:
            best = np.array([cai.tmax(psd_wb, F, sigw, fn=fn, tone_case='best', **kw) for fn in FN_MAP])
            R[lab]['T_best_rpm'] = best
            R[lab]['T_rigid_best_rpm'] = cai.tmax(psd_wb, F, sigw, fn=None, tone_case='best', **kw)
            row['rigid_best_rpm_ms'] = 1e3 * R[lab]['T_rigid_best_rpm']
            row['best_rpm_isolator_ms'] = {f'{fn:g} Hz': 1e3 * cai.tmax(psd_wb, F, sigw, fn=fn, tone_case='best', **kw)
                                           for fn in (5.0, 10.0, 20.0)}
            # the residual is not monotone in T once tones are present: check that the feasible
            # set is one interval starting at the shortest T, so that bisection finds T_max
            Ts = np.arange(0.2e-3, 20e-3 + 1e-9, 0.1e-3)
            reentries = 0
            for fn in [None] + list(FN_MAP):
                ok = np.array([cai.feasible(psd_wb, F, T, sigw, fn=fn, **kw) for T in Ts])
                reentries += int(np.sum(np.diff(ok.astype(int)) == 1))
            row['feasible_set_reentries'] = reentries
        budget = {}
        for mount, fn in (('rigid', None), ('10 Hz', 10.0)):
            t = cai.residual_terms(psd_wb, F, 10e-3, sigw=sigw, fn=fn, bb_grms=0.1, tones=tn)
            budget[mount] = dict({k: float(np.sqrt(v)) for k, v in t.items()}, total=float(np.sqrt(sum(t.values()))))
        row['budget_T10_rad'] = budget
        sweep[lab] = row
    S['sweep_sigma2_bb0p1'] = sweep
    # crossover and best isolator for every broadband level, worst case over rpm
    S['by_broadband_level'] = {}
    for bb in (0.05, 0.1, 0.2, 0.5, 1.0):
        rows = {}
        for lab, tn in tones.items():
            kw = dict(bb=bb, tiptilt=tiptilt, tones=tn)
            worst = np.array([cai.tmax(psd_wb, F, sigw, fn=fn, **kw) for fn in FN_MAP])
            rig = cai.tmax(psd_wb, F, sigw, fn=None, **kw)
            rows[lab] = dict(rigid_ms=1e3 * rig, best_fn_hz=float(FN_MAP[int(np.argmax(worst))]),
                             best_ms=1e3 * float(worst.max()),
                             within_10pct_of_best_hz=_ranges(FN_MAP, worst >= 0.9 * worst.max()),
                             worse_than_rigid_hz=_ranges(FN_MAP, (FN_MAP > 10) & (worst < rig)))
        S['by_broadband_level'][f'{bb:g} g'] = rows
    # 1P tone: largest amplitude at the mount base that costs no more than 10 % of T_max,
    # taken jointly with the blade-passage tones at each propeller speed
    f1p = rpm / 60.0

    def tol_at(fn, tn):
        T0 = cai.tmax(psd_wb, F, sigw, fn=fn, bb=0.1, tiptilt=tiptilt, tones=tn)
        return cai.tone_tolerance(psd_wb, F, 0.9 * T0, sigw, f1p, fn=fn, bb=0.1, tones=tn)

    tol = {lab: np.array([tol_at(fn, tn) for fn in [None] + list(FN_1P)]) for lab, tn in tones.items()}
    R['one_p_tolerance'] = dict(fn=FN_1P, rigid={k: v[0] for k, v in tol.items()},
                                iso={k: v[1:] for k, v in tol.items()})
    S['one_p_tolerance_g_peak'] = {}
    for lab, tn in tones.items():
        row = {'rigid': float(tol[lab][0])}
        for fn in (3.0, 5.0, 10.0, 20.0, 25.0, 27.0, 30.0, 50.0):
            row[f'{fn:g} Hz'] = tol_at(fn, tn)
        k = int(np.argmin(tol[lab][1:]))
        row['worst_fn_hz'] = float(FN_1P[k])
        row['worst_value'] = float(tol[lab][1 + k])
        S['one_p_tolerance_g_peak'][lab] = row
    S['one_p_transmissibility'] = {f'{fn:g} Hz': [float(abs(cai.isolator(np.array([fr1]), fn)[0])) for fr1 in (f1p[0], f1p[-1])]
                                   for fn in (5.0, 10.0, 20.0, 25.83, 28.33, 30.0)}
    S['one_p_transmissibility_peak'] = float(np.abs(cai.isolator(np.linspace(0.5, 1.5, 100001), 1.0)).max())
    S['c130_4blade_vertical_1p_g_peak'] = 0.5         # Table 514.8C-XI, for scale only
    S['one_p_tolerance_below_rigid_hz'] = {lab: _ranges(FN_1P, v[1:] < v[0]) for lab, v in tol.items()}
    S['c130_1p_over_worst_tolerance_no_bpf'] = 0.5 / S['one_p_tolerance_g_peak']['none']['worst_value']
    # interferometer response to the blade-passage tone: first maximum at T = 1/(2 f0), null at T = 1/f0
    f0 = fr[:, 0]
    S['bpf_response_T_ms'] = dict(first_peak=[1e3 / (2 * f0.max()), 1e3 / (2 * f0.min())],
                                  first_null=[1e3 / f0.max(), 1e3 / f0.min()])
    # the ambiguity criterion takes the residual as Gaussian; with tones it is not. Ambiguity
    # probability at the residual limit, divided by P_MAX = 1e-3 (1 for a Gaussian residual)
    S['ambiguity_with_tones_at_limit_over_pmax'] = {
        f'{n} tone(s)': {f'{q:g} of variance': cai.ambiguity_sine_gaussian(cai.SIG_LIMIT, q, n) / cai.P_MAX
                         for q in (0.25, 0.5, 0.75, 0.95)} for n in (1, 4)}
    S['amplitude_factor_vs_zone'] = {z: float(np.sqrt(v / L0)) for z, v in cai.MIL_L0.items()}
    # tone term (worst propeller speed) at the tone-free T_max of a mount, and its largest value up to 10 ms
    Tg = np.arange(1e-3, 10e-3 + 1e-9, 0.05e-3)
    S['tone_term_rad'] = {}
    for fn in (5.0, 10.0):
        T0 = cai.tmax(psd_wb, F, sigw, fn=fn, bb=0.1, tiptilt=tiptilt)
        row = dict(tone_free_tmax_ms=1e3 * T0)
        for lab, tn in tones.items():
            if tn is None:
                continue
            v = np.array([cai.tone_variance(tn[0], tn[1], T, fn=fn).max() for T in Tg])
            row[lab] = dict(at_tone_free_tmax=float(np.sqrt(cai.tone_variance(tn[0], tn[1], T0, fn=fn).max())),
                            max_up_to_10ms=float(np.sqrt(v.max())), T_of_max_ms=1e3 * float(Tg[int(np.argmax(v))]))
        S['tone_term_rad'][f'{fn:g} Hz'] = row
    # sway space of soft mounts: gusts at sigma_w = 4 m/s, and the full-level tones at either end of the rpm range
    w = 2 * np.pi * F
    S['sway_mm'] = {}
    for fn in (3.0, 4.0, 5.0):
        rel = np.abs(1 - cai.isolator(F, fn)) ** 2 * psd_wb[:, 2] * 16 / w ** 4
        tone_rms = [np.sqrt(np.sum((np.abs(1 - cai.isolator(fr[i], fn)) * amp[i] * af.G0 / np.sqrt(2)
                                    / (2 * np.pi * fr[i]) ** 2) ** 2)) for i in (0, len(rpm) - 1)]
        S['sway_mm'][f'{fn:g} Hz'] = dict(gust_sigma4=1e3 * float(np.sqrt(np.trapezoid(rel, F))),
                                          tones_full_level=1e3 * float(max(tone_rms)))
    return R, S


def flight_comparison(models, PSD, F):
    """Vertical specific-force RMS in the bands of the flight measurements, and the vertical modal
    displacement of the wing box relative to the wing tip for the first elastic modes."""
    out = {}
    for name, m in models.items():
        keys = af.STATION_ORDER[name]
        fus = [k for k in keys if m.st[k]['kind'] == 'fus']
        wing = [k for k in keys if m.st[k]['kind'] == 'wing']
        rows = {}
        for sw in SIGW:
            r = {}
            for band, (lo, hi) in FLIGHT_BANDS.items():
                v = {k: float(gust.band_rms(PSD[name]['flex'][k], F, lo, hi)[2] * sw) for k in keys}
                kmin, kmax = min(fus, key=v.get), max(fus, key=v.get)
                r[band] = dict(WB=v['WB'], fuselage_min=v[kmin], fuselage_min_station=kmin,
                               fuselage_max=v[kmax], fuselage_max_station=kmax, wing={k: v[k] for k in wing})
            rows[f'sigma={sw:g}'] = r
        modes = []
        for k in range(6, min(16, len(m.freqs))):
            phi = m.Phi[:, k]
            z = {s: abs(phi[6 * m.st[s]['node'] + 2]) for s in keys}
            modes.append(dict(f_hz=float(m.freqs[k]), name=af.mode_name(m, phi), wb_over_w3=z['WB'] / z['W3'],
                              fuselage_max_over_w3=max(z[s] for s in fus) / z['W3']))
        r2 = rows['sigma=2']
        out[name] = dict(bands_hz={b: [F[0] if lo is None else lo, F[-1] if hi is None else hi]
                                   for b, (lo, hi) in FLIGHT_BANDS.items()},
                         vertical_rms_m_s2=rows, modes=modes,
                         w3_over_wb_sigma2={b: r2[b]['wing']['W3'] / r2[b]['WB'] for b in FLIGHT_BANDS})
    # the model is linear in sigma_w: turbulence intensity at which the G19 RMS equals a measured RMS,
    # and measured excursions over the G19 RMS in the band of the measurement
    g = out['G19']['vertical_rms_m_s2']
    lo, hi = FLIGHT_DATA['studinger_rms_range']
    b1 = g['sigma=1']['below 1 Hz']
    b5 = {sw: g[f'sigma={sw:g}']['below 5 Hz'] for sw in SIGW}
    out['against_sources'] = dict(
        data=FLIGHT_DATA,
        studinger_equivalent_sigma_w_wing_box=[lo / b1['WB'], hi / b1['WB']],
        studinger_equivalent_sigma_w_fuselage=[lo / b1['fuselage_max'], hi / b1['fuselage_min']],
        bidel_quiet_over_rms_sigma1=dict(WB=FLIGHT_DATA['bidel_quiet_excursion'] / b5[1.0]['WB']),
        bidel_turbulent_over_rms_sigma4=dict(
            WB=FLIGHT_DATA['bidel_turbulent_excursion'] / b5[4.0]['WB'],
            fuselage=[FLIGHT_DATA['bidel_turbulent_excursion'] / b5[4.0]['fuselage_max'],
                      FLIGHT_DATA['bidel_turbulent_excursion'] / b5[4.0]['fuselage_min']]))
    return out


def simulator_comparison(psd, F, zi=0.2):
    """Isolator model against the motion-simulator data. The two rows without isolation fix the size of the
    low-frequency (gust-type) and broadband parts of the residual; the rows with isolation are then predicted."""
    def parts(T, fn, z):
        t = cai.residual_terms(psd, F, T, sigw=1.0, fn=fn, zi=z, bb_grms=0.1)
        low = t['gust: scale factor'] + t['gust: misalignment'] + t['gust: dynamic mismatch']
        return low, t['broadband vibration']
    out = {}
    M = np.array([parts(10e-3, None, zi), parts(20e-3, None, zi)])
    for case in ('airborne', 'marine'):
        meas, st = SIMULATOR[case], SIMULATOR['static']
        a, b = np.linalg.solve(M, [meas[(0, T)] ** 2 - st[(0, T)] ** 2 for T in (10, 20)])
        row = dict(low_part_T10=float(np.sqrt(a * M[0, 0])), broadband_part_T10=float(np.sqrt(b * M[0, 1])))
        for z in (0.1, 0.2, 0.3):
            for T in (10, 20):
                lo, bb = parts(T * 1e-3, SIMULATOR['fn'], z)
                row[f'predicted_isolated_T{T}_zeta{z:g}'] = float(np.sqrt(a * lo + b * bb + st[(1, T)] ** 2))
        for T in (10, 20):
            row[f'measured_isolated_T{T}'] = meas[(1, T)]
            row[f'measured_rigid_T{T}'] = meas[(0, T)]
        out[case] = row
    return out


def index_study(PSD, F):
    """Weighted station index J and its closed-form interrogation time against the full calculation."""
    S, pts = dict(corner_frequency_hz=cai.corner_frequency()), []
    vk = PSD['von_karman']
    cases = {'nominal': {}, **{f'isolator {f:g} Hz': dict(fn=float(f)) for f in (3, 5, 7, 15, 20)},
             'rigid mount, 0.1 g': dict(fn=None), 'rigid mount, 0.01 g': dict(fn=None, bb=0.01),
             'eps = delta = 1e-4': dict(cls=dict(cai.CLS, eps_sf=1e-4, delta=1e-4)),
             'eps = delta = 1e-3': dict(cls=dict(cai.CLS, eps_sf=1e-3, delta=1e-3)),
             'eta = 1 %': dict(cls=dict(cai.CLS, eta=0.01)), 'eta = 4 %': dict(cls=dict(cai.CLS, eta=0.04)),
             'noise 1 ug': dict(cls=dict(cai.CLS, noise_ug=1.0)), 'noise 5 ug': dict(cls=dict(cai.CLS, noise_ug=5.0)),
             'von Karman': dict(spec='vk'), 'fore-aft axis': dict(axis=0),
             'sigma_w = 1 m/s': dict(sigw=1.0), 'sigma_w = 4 m/s': dict(sigw=4.0)}
    for lab, kw in cases.items():
        fn, cls, axis = kw.get('fn', 10.0), kw.get('cls', cai.CLS), kw.get('axis', 2)
        sw, bb = kw.get('sigw', 2.0), kw.get('bb', 0.1)
        err, plain, ranks = [], [], {}
        for name in af.STATION_ORDER:
            Ts, Js = [], []
            for k in af.STATION_ORDER[name]:
                p = vk[name][k] if kw.get('spec') else PSD[name]['flex'][k]
                T = cai.tmax(p, F, sw, axis=axis, fn=fn, cls=cls, bb=bb, tiptilt=0.05)
                J = cai.station_index(p, F, sw, axis=axis, fn=fn, cls=cls)
                rms = float(gust.band_rms(p, F)[axis] * sw)
                err.append(cai.tmax_from_index(J, cls) / T - 1)
                plain.append(cai.tmax_from_index(rms, cls) / T - 1)
                Ts.append(T)
                Js.append(J)
                if lab in ('nominal', 'sigma_w = 1 m/s', 'sigma_w = 4 m/s'):
                    pts.append(dict(airframe=name, station=k, sigma_w=sw, T_ms=1e3 * T, J=J, rms=rms))
            ranks[name] = float(spearmanr(Ts, -np.array(Js))[0])
        S[lab] = dict(index_error_pct=[100 * min(err), 100 * max(err)],
                      plain_rms_error_pct=[100 * min(plain), 100 * max(plain)], rank_correlation=ranks,
                      corner_hz=cai.corner_frequency(cls))
    S['points'] = pts
    return S


def compute(verbose=True, monte_carlo_runs=200, time_domain_records=100):
    t0 = time.time()
    F = FGRID
    R = dict(fgrid=F, sigw=SIGW, TT=TT)
    S = {}                                  # numbers quoted in the text, written to summary.json

    S['beam_check'] = [dict(axis=a, bc=b, fe_hz=fe, exact_hz=ex, err_pct=100 * (fe / ex - 1))
                       for a, b, fe, ex in beam_check()]

    models = {'G19': af.make_model(af.G19), 'M12': af.make_model(af.M12)}
    R['models'] = models
    S['airframes'] = {}
    for name, m in models.items():
        S['airframes'][name] = dict(
            mass_kg=m.Mt, wing_axis_x=m.xw, cg_x=m.cg[0], np_x=m.xnp, static_margin=m.sm,
            elastic_modes=[dict(f_hz=float(m.freqs[k]), name=af.mode_name(m, m.Phi[:, k]))
                           for k in range(6, min(16, len(m.freqs)))],
            n_elastic_below_60hz=int(len(m.freqs) - 6),
            stations={k: dict(x=v['x'], y=v['y'], kind=v['kind']) for k, v in m.st.items()},
            flight_modes=gust.flight_modes(m))
    _log(verbose, f"models built ({time.time() - t0:.0f} s)")

    PSD = {name: {'flex': gust.station_psd(m, F, False), 'rigid': gust.station_psd(m, F, True)}
           for name, m in models.items()}
    R['psd'] = PSD
    S['station_rms_sigma2'] = {}
    for name in models:
        rows = {}
        for k in af.STATION_ORDER[name]:
            rf = gust.band_rms(PSD[name]['flex'][k], F, 2, 100) * 2.0
            rr = gust.band_rms(PSD[name]['rigid'][k], F, 2, 100) * 2.0
            wf = gust.band_rms(PSD[name]['flex'][k], F) * 2.0
            wr = gust.band_rms(PSD[name]['rigid'][k], F) * 2.0
            rows[k] = dict(fz_2_100_flex=rf[2], fz_2_100_rigid=rr[2],
                           roll_rate_flex_deg=np.degrees(wf[3]), roll_rate_rigid_deg=np.degrees(wr[3]),
                           pitch_rate_flex_deg=np.degrees(wf[4]), pitch_rate_rigid_deg=np.degrees(wr[4]),
                           fz_total_flex=wf[2], fz_total_rigid=wr[2])
        S['station_rms_sigma2'][name] = rows
    _log(verbose, f"station spectra done ({time.time() - t0:.0f} s)")

    # contrast model against the parabolic-flight data of Barrett et al. (2016)
    S['barrett_check'] = []
    for lab, lam, mass, temp, t_obs in (('Rb-87, 4 uK', 780.241e-9, 86.909, 4e-6, 5.0e-3),
                                        ('K-39, 18 uK', 766.701e-9, 38.964, 18e-6, 2.8e-3)):
        Ts = np.linspace(0.5e-3, 10e-3, 20000)
        C = cai.contrast_constant_rate(np.radians(5.0), Ts, cai.keff(lam), cai.sigma_v(temp, mass))
        S['barrett_check'].append(dict(case=lab, model_t60_ms=1e3 * Ts[np.argmin(abs(C - 0.40))], observed_ms=1e3 * t_obs))
    S['k_eff'] = cai.K_EFF
    S['sigma_v_mm_s'] = 1e3 * cai.SIG_V

    # residual budget against T at the turboprop wing box, sigma_w = 2 m/s
    psd_wb = PSD['G19']['flex']['WB']
    TERMS = {}
    for lab, fn in (('bare', None), ('iso', 10.0)):
        rows = [cai.residual_terms(psd_wb, F, T, sigw=2.0, fn=fn) for T in TT]
        TERMS[lab] = {k: np.sqrt([r[k] for r in rows]) for k in rows[0]}
    R['terms'] = TERMS
    i10 = int(np.argmin(abs(TT - 0.01)))
    S['budget_T10'] = {lab: dict({k: float(v[i10]) for k, v in TERMS[lab].items()},
                                 total=float(np.sqrt(sum(v[i10] ** 2 for v in TERMS[lab].values()))))
                       for lab in TERMS}
    S['budget_T10_value_T'] = float(TT[i10])
    S['isolator_sweep_T10'] = {}
    for fn in (None, 50, 30, 20, 10, 5, 3):
        t = cai.residual_terms(psd_wb, F, 10e-3, sigw=2.0, fn=fn)
        S['isolator_sweep_T10'][str(fn)] = dict(
            gust=float(np.sqrt(t['gust: scale factor'] + t['gust: misalignment'] + t['gust: dynamic mismatch'])),
            broadband=float(np.sqrt(t['broadband vibration'])), total=float(np.sqrt(sum(t.values()))))

    # mean rotation contrast against T, wing box, 10 Hz isolator, no tip-tilt
    CON = {}
    for name in models:
        p = PSD[name]['flex']['WB']
        for axis, suffix in ((2, ''), (0, '_x')):
            CON[name + suffix] = {sw: np.array([cai.metrics(p, F, T, sw, axis=axis, fn=10.0)['crot'] for T in TT])
                                  for sw in SIGW}
    R['contrast'] = CON
    S['contrast_T10_sigma2'] = {k: float(v[2.0][i10]) for k, v in CON.items()}
    S['rate_rms_wb_sigma2_deg'] = {name: np.degrees(cai.metrics(PSD[name]['flex']['WB'], F, 0.01, 2.0, fn=10.0)['sOm']).tolist()
                                   for name in models}
    _log(verbose, f"budget and contrast done ({time.time() - t0:.0f} s)")

    # usable interrogation time per station, vertical axis, nominal mount
    TMAX = {}
    for name in models:
        TMAX[name] = {}
        for k in af.STATION_ORDER[name]:
            row = {}
            for sw in SIGW:
                row[f'flex_{sw:g}'] = cai.tmax(PSD[name]['flex'][k], F, sw, **NOMINAL)
                row[f'rigid_{sw:g}'] = cai.tmax(PSD[name]['rigid'][k], F, sw, **NOMINAL)
            row['flex_x_2'] = cai.tmax(PSD[name]['flex'][k], F, 2.0, axis=0, **NOMINAL)
            TMAX[name][k] = row
    R['tmax'] = TMAX
    S['tmax_ms'] = {n: {k: {c: 1e3 * v for c, v in r.items()} for k, r in d.items()} for n, d in TMAX.items()}
    S['mount_configs_sigma2_ms'] = {}
    for name in models:
        S['mount_configs_sigma2_ms'][name] = {
            k: {lab: 1e3 * cai.tmax(PSD[name]['flex'][k], F, 2.0, **kw) for lab, kw in MOUNTS.items()}
            for k in ('F1', 'WB', 'W3')}
    # which criterion sets the limit at the wing box: contrast alone, and tip-tilt with better classical sensors
    def t_contrast(psd, sw, **kw):
        lo, hi = 0.2e-3, 40e-3
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            if cai.metrics(psd, F, mid, sw, **kw)['crot'] >= cai.C_MIN:
                lo = mid
            else:
                hi = mid
        return lo

    S['criterion_wb_ms'] = {}
    for name in models:
        p = PSD[name]['flex']['WB']
        for sw in SIGW:
            row = dict(contrast_only_no_tiptilt=1e3 * t_contrast(p, sw, fn=10.0),
                       contrast_only_tiptilt=1e3 * t_contrast(p, sw, fn=10.0, tiptilt=0.05))
            for ep in (1e-4, 3e-4):
                c = dict(cai.CLS, eps_sf=ep, delta=ep)
                row[f'eps{ep:g}_no_tiptilt'] = 1e3 * cai.tmax(p, F, sw, fn=10.0, cls=c)
                row[f'eps{ep:g}_tiptilt'] = 1e3 * cai.tmax(p, F, sw, fn=10.0, tiptilt=0.05, cls=c)
            S['criterion_wb_ms'][f'{name} sigma={sw:g}'] = row
    _log(verbose, f"station limits done ({time.time() - t0:.0f} s)")

    # design maps at the turboprop wing box
    eps_g = np.logspace(-4.5, -2.5, 25)
    sig_g = np.linspace(0.5, 5.0, 25)
    M1 = np.zeros((len(sig_g), len(eps_g)))
    for i, sw in enumerate(sig_g):
        for j, ep in enumerate(eps_g):
            c = dict(cai.CLS, eps_sf=ep, delta=ep)
            M1[i, j] = cai.tmax(psd_wb, F, sw, cls=c, **NOMINAL)
    fn_g = FN_MAP
    bb_list = [0.05, 0.1, 0.2, 0.5, 1.0]
    M2 = np.array([[cai.tmax(psd_wb, F, 2.0, fn=fn, bb=bb, tiptilt=0.05) for fn in fn_g] for bb in bb_list])
    M2b = np.array([cai.tmax(psd_wb, F, 2.0, fn=None, bb=bb, tiptilt=0.05) for bb in bb_list])
    R['map1'] = dict(eps=eps_g, sig=sig_g, T=M1)
    R['map2'] = dict(fn=fn_g, bb=bb_list, T=M2, T_rigid=M2b)
    S['map2_ms'] = dict(rigid_mount={f'{b:g} g': 1e3 * v for b, v in zip(bb_list, M2b)},
                        isolator_10hz={f'{b:g} g': 1e3 * float(np.interp(np.log(10), np.log(fn_g), M2[i]))
                                       for i, b in enumerate(bb_list)},
                        isolator_50hz={f'{b:g} g': 1e3 * float(np.interp(np.log(50), np.log(fn_g), M2[i]))
                                       for i, b in enumerate(bb_list)})
    S['isolator_worse_than_rigid_above_hz'] = {}
    for i, b in enumerate(bb_list):
        worse = [fn for fn, t in zip(fn_g, M2[i]) if fn > 10 and t < M2b[i]]
        S['isolator_worse_than_rigid_above_hz'][f'{b:g} g'] = float(worse[0]) if worse else None
    S['isolator_best_fn_hz'] = {f'{b:g} g': float(fn_g[int(np.argmax(M2[i]))]) for i, b in enumerate(bb_list)}
    S['map1_selected_ms'] ={f'eps={ep:g}, sigma={sw:g}': 1e3 * cai.tmax(psd_wb, F, sw, cls=dict(cai.CLS, eps_sf=ep, delta=ep), **NOMINAL)
                             for ep in (1e-4, 3e-4, 1e-3) for sw in (1.0, 2.0, 4.0)}
    _log(verbose, f"design maps done ({time.time() - t0:.0f} s)")

    R['tones'], S['propeller_tones'] = tone_study(psd_wb, F)
    _log(verbose, f"propeller tones done ({time.time() - t0:.0f} s)")

    S['flight_comparison'] = flight_comparison(models, PSD, F)
    _log(verbose, f"flight comparison done ({time.time() - t0:.0f} s)")

    # navigation: longitudinal channel, one hour
    NR = {}
    for name in models:
        for k in NAV_STATIONS[name]:
            p = PSD[name]['flex'][k]
            for sw in SIGW:
                tm = cai.tmax(p, F, sw, axis=0, **NOMINAL)
                out = {}
                for strat, T in (('fixed10', 10e-3), ('scheduled', max(tm, 1e-3))):
                    sa, av, mm = nav.shot_stats(p, F, T, sw)
                    out[strat] = dict(T=T, sa=sa, avail=av, sx=nav.nav_cov(sa, av), p_amb=mm['p_amb'], crot=mm['crot'])
                NR[(name, k, sw)] = out
    sx_cls = nav.nav_cov(1.0, 0.0, use_cai=False)
    R['nav'] = NR
    R['t_nav'] = np.arange(len(sx_cls)) * nav.NAV['dt']
    R['sx_cls'] = sx_cls
    S['nav_classical_1h_m'] = dict(final=float(sx_cls[-1]), peak=float(sx_cls.max()))
    S['nav_1h_m'] = {f'{a} {b} sigma={sw:g}': {s: dict(T_ms=1e3 * v['T'], sa_ug=1e6 * v['sa'] / af.G0,
                                                       avail=v['avail'], final_m=float(v['sx'][-1]))
                                              for s, v in o.items()} for (a, b, sw), o in NR.items()}
    v = NR[('G19', 'WB', 2.0)]['fixed10']
    if monte_carlo_runs:
        S['monte_carlo'] = dict(runs=monte_carlo_runs, mc_std_m=nav.monte_carlo(v['sa'], v['avail'], runs=monte_carlo_runs),
                                covariance_m=float(v['sx'][-1]))
    _log(verbose, f"navigation done ({time.time() - t0:.0f} s)")

    # stiffness sensitivity, +/- 30 % on every member
    S['stiffness_sensitivity'] = {}
    for name, P0 in (('G19', af.G19), ('M12', af.M12)):
        for kfac in (0.7, 1.0, 1.3):
            m = models[name] if kfac == 1.0 else af.make_model(P0, kfac)
            psd = PSD[name]['flex'] if kfac == 1.0 else gust.station_psd(m, F)
            S['stiffness_sensitivity'][f'{name} x{kfac}'] = dict(
                modes_hz=[float(f) for f in m.freqs[6:12]],
                tmax_ms={k: 1e3 * cai.tmax(psd[k], F, 2.0, **NOMINAL) for k in af.STATION_ORDER[name]})
    _log(verbose, f"stiffness sensitivity done ({time.time() - t0:.0f} s)")

    # von Karman instead of Dryden spectra, and modal damping of 1 % and 4 % instead of 2 %
    PSD['von_karman'] = {n: gust.station_psd(m, F, spectrum=gust.von_karman) for n, m in models.items()}
    S['spectrum_and_damping_ms'] = {}
    for name, m in models.items():
        var = dict(von_karman_flex=PSD['von_karman'][name],
                   von_karman_rigid=gust.station_psd(m, F, rigid_only=True, spectrum=gust.von_karman),
                   damping_1pct=gust.station_psd(m, F, zeta=0.01), damping_4pct=gust.station_psd(m, F, zeta=0.04))
        S['spectrum_and_damping_ms'][name] = {
            k: {lab: 1e3 * cai.tmax(p[k], F, 2.0, **NOMINAL) for lab, p in var.items()} for k in af.STATION_ORDER[name]}
        gust.prepare(m)
    S['station_index'] = index_study(PSD, F)
    S['motion_simulator'] = simulator_comparison(PSD['G19']['flex']['WB'], F)
    _log(verbose, f"spectrum, damping and station index done ({time.time() - t0:.0f} s)")

    if time_domain_records:
        S['time_domain'] = td.check(PSD, F, records=time_domain_records)
        R['histories'] = td.histories(models)
        S['index_from_records'] = td.index_from_records(models['G19'], PSD['G19']['flex'], F)
        _log(verbose, f"time-domain check done ({time.time() - t0:.0f} s)")

    # relative displacement across the isolator (sway space)
    S['isolator_sway_mm'] = {}
    w = 2 * np.pi * F
    wb = 2 * np.pi * cai.F_BB
    for fn in (5.0, 10.0, 20.0):
        rel = np.abs(1 - cai.isolator(F, fn)) ** 2 * psd_wb[:, 2] * 16 / w ** 4
        relb = np.abs(1 - cai.isolator(cai.F_BB, fn)) ** 2 * cai.broadband_psd(cai.F_BB, 0.1) / wb ** 4
        S['isolator_sway_mm'][f'{fn:g} Hz'] = dict(gust_sigma4=1e3 * float(np.sqrt(np.trapezoid(rel, F))),
                                                   broadband_0p1g=1e3 * float(np.sqrt(np.trapezoid(relb, cai.F_BB))))
    S['runtime_s'] = time.time() - t0
    R['summary'] = S
    _log(verbose, f"all done ({S['runtime_s']:.0f} s)")
    return R


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (np.floating, float)):
        return round(float(x), 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def write_summary(R, path):
    with open(path, 'w') as fh:
        json.dump(_plain(R['summary']), fh, indent=1)
