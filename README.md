# Where to mount a cold-atom accelerometer on a flexible aircraft

Code for the paper *Where to mount a cold-atom accelerometer on a flexible aircraft: gust-induced vibration, isolation and interrogation-time limits* (A. Janakiraman).

The model follows atmospheric turbulence through a flexible airframe to the usable interrogation time of a hybrid atom-interferometer accelerometer at any mounting station, and then to the navigation error after one hour without satellite aiding.

## Running it

```
pip install -r requirements.txt
python run_all.py
```

This writes the ten figures of the paper to `figures/` (PNG and PDF), named by their figure number, and every number quoted in the text to `results/summary.json`. `figS1_station_rms` is an extra figure, not in the paper, with the RMS vertical specific force (2-100 Hz) and roll rate at every station, flexible and rigid, at a gust intensity of 2 m/s. A full run takes about five minutes on two cores, most of it for the time-domain check; the run time is written to `results/summary.json` as `runtime_s`. `python run_all.py --quick` takes about a minute and skips the time-domain check, Fig. 4 and the 200-flight Monte Carlo check.

## What is in the model

| Step | Module | Content |
|---|---|---|
| Structure | `caiair/beam.py`, `caiair/airframe.py` | 3-D Euler-Bernoulli frame elements with consistent mass; beam-stick models of a 19-seat turboprop (G19) and a MALE UAV (M12); wing placed for a 15 % static margin; free-free modes up to 60 Hz |
| Loads | `caiair/gust.py` | Strip aerodynamics, Theodorsen function (Jones approximation) for motion, Sears function for gusts, gust penetration delay, attitude-hold springs at 0.1 Hz; Dryden spectra (MIL-F-8785C, L = 533.4 m) and von Karman spectra (L = 762 m) |
| Sensor | `caiair/cai.py` | Mach-Zehnder phase response; hybrid residual from classical scale factor, misalignment, dynamic mismatch, timing skew, noise, broadband vibration and propeller tones; isolator transmissibility; rotation contrast; usable T by bisection |
| Propeller tones | `caiair/cai.py`, `caiair/pipeline.py` | Blade-passage tones of MIL-STD-810H Method 514.8, Annex C, Category 8 (Table 514.8C-XIII, propeller aircraft other than C-130) for the 4-blade G19 propellers at 1550-1700 rpm, at full and quarter amplitude; isolator sweep with the worst propeller speed; shaft-rate (1P) tone that costs 10 % of the usable T |
| Flight comparison | `caiair/pipeline.py` | Vertical acceleration RMS at every station in the bands of the published flight measurements, and modal amplitude at the wing box relative to the wing tip |
| Station index | `caiair/cai.py` (`corner_frequency`, `station_index`, `tmax_from_index`) | Weighted RMS specific force: acceleration below the corner frequency of the classical channel, jerk above it; closed-form usable T |
| Time-domain check | `caiair/timedomain.py` | Synthesized gust records passed through the airframe and the classical channel sample by sample; residual RMS and ambiguous shots at five stations; index from short records |
| Navigation | `caiair/navigation.py` | Single-axis Schuler-coupled error covariance with interferometer bias updates at 2 Hz; Monte Carlo check |
| Driver | `caiair/pipeline.py`, `caiair/figures.py`, `run_all.py` | All calculations and figures of the paper |

The usable interrogation time at a station is the largest T for which the probability of a fringe ambiguity per shot stays below 1e-3 and the mean contrast stays above 0.5.

## Changing the inputs

* Airframe geometry, mass and stiffness: the `G19` and `M12` dictionaries in `caiair/airframe.py`. Any beam-stick model built with `FrameModel` can be used.
* Atom interferometer and classical accelerometer: `CAI` and `CLS` in `caiair/cai.py`.
* Navigation filter: `NAV` in `caiair/navigation.py`.
* Mounting stations: `fus_stations` and `wing_stations` in each airframe dictionary.
* Propeller tones: `MIL_L0` and `mil_tones` in `caiair/cai.py`; blade count and rpm range (`prop_blades`, `prop_rpm`) in the `G19` dictionary; zone, amplitude factors and rpm grid (`TONE_ZONE`, `TONE_LEVELS`, `TONE_RPM`) in `caiair/pipeline.py`. Measured tones can be passed to `cai.metrics` and `cai.tmax` through the `tones` argument as (frequencies, peak amplitudes in g), one row per propeller speed.

## Using the station index on measured data

Pass one-sided spectra of the three specific-force components (columns 0-2, in (m/s^2)^2/Hz) and the frequency grid to `cai.station_index(psd, f, 1.0, fn=10.0)`, then the result to `cai.tmax_from_index`. The index does not contain broadband vibration or tones; check those with `cai.residual_terms`.

## Checks included

* Residual RMS and ambiguity probability of the spectral model against a time-domain simulation, 42 cases, within 2 %.
* Isolator model against the motion-simulator results of Bidel et al. (2026), arXiv:2612.30802, Table II.
* Frame element against closed-form cantilever and free-free beam frequencies (error below 1e-5 %).
* Contrast model against the parabolic-flight contrast loss reported by Barrett et al., Nat. Commun. 7, 13786 (2016).
* Navigation covariance against a 200-flight Monte Carlo simulation.
* With propeller tones the phase residual is not monotone in T; a scan at 0.1 ms steps confirms that the usable set of T is a single interval at every isolator frequency of the sweep, so bisection still returns its upper end.
* Vertical acceleration RMS against flight data from a Twin Otter: Studinger et al., Geophysics 73(6), I51-I61 (2008), Table 1, and Bidel et al., J. Geod. 94, 20 (2020).

## Requirements

Python 3.10 or later, NumPy 2.0 or later, SciPy and Matplotlib.
