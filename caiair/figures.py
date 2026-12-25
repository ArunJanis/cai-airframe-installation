"""Figures 1-10. Each function takes the dictionary returned by pipeline.compute and returns a figure."""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from . import airframe as af
from . import cai

K_, G1, G2, G3 = '#000000', '#4D4D4D', '#8C8C8C', '#C8C8C8'
W2C = 7.16          # figure width, inches
SIGW = (1.0, 2.0, 4.0)


def set_style():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.titlelocation': 'left', 'axes.titleweight': 'normal',
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'lines.linewidth': 1.0,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in',
        'legend.frameon': False, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})


def plabel(ax, s, dx=-0.13, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, ha='left', va='bottom', fontsize=8)


def fig1_airframes(R):
    models = R['models']
    fig, axs = plt.subplots(1, 2, figsize=(W2C, 2.3), gridspec_kw=dict(width_ratios=[18.6, 9.6]))
    for ax, name in zip(axs, ('G19', 'M12')):
        m = models[name]
        P = m.P
        xf = np.array(sorted(m.fid))
        ax.plot(xf, 0 * xf, color=K_, lw=1.5, solid_capstyle='butt')

        def planform(x_ea, y1, c0, c1):
            pts = [(x_ea - 0.4 * c0, 0), (x_ea - 0.4 * c1, y1), (x_ea + 0.6 * c1, y1), (x_ea + 0.6 * c0, 0)]
            ax.add_patch(Polygon(pts, closed=True, fill=False, ec=G2, lw=0.6))

        planform(m.xw, P['semi'], P['cr'], P['ct'])
        ys = [y for y, _ in m.wing_nodes[1]]
        ax.plot([m.xw] * len(ys), ys, color=K_, lw=1.0)
        planform(P['x_fin'], P['semi_ht'], P['cht'] * 1.2, P['cht'] * 0.8)
        ax.plot([P['x_fin']] * 2, [0, P['semi_ht']], color=K_, lw=0.8)
        if P.get('m_eng_wing'):
            ax.plot(m.xw - 0.9, P['y_eng'], marker='o', ms=5, mfc=G3, mec=G2, mew=0.6, ls='none', zorder=3)
        ax.plot(m.cg[0], 0, marker='+', ms=8, mew=1.0, color=K_, ls='none', zorder=6)
        for k, s in m.st.items():
            if s['kind'] == 'fus':
                ax.plot(s['x'], 0, marker='o', ms=4.2, mfc='white', mec=K_, mew=0.8, ls='none', zorder=5)
                ax.text(s['x'], -0.55 if k != 'WB' else -1.25, k, ha='center', va='top', fontsize=7)
            else:
                ax.plot(s['x'], s['y'], marker='s', ms=4.0, mfc=K_, mec=K_, ls='none', zorder=5)
                ax.text(s['x'] + 0.6 * P['cr'] + 0.3, s['y'], k, ha='left', va='center', fontsize=7)
        ax.set_aspect('equal')
        ax.set_xlabel('Fuselage station $x$ (m)')
        ax.set_ylabel('Span station $y$ (m)')
        ax.set_xlim(-0.5, P['Lf'] + 0.5)
        ax.set_ylim(-2.3, P['semi'] + 0.5)
    plabel(axs[0], '(a)', -0.09)
    plabel(axs[1], '(b)', -0.19)
    fig.tight_layout(w_pad=1.0)
    return fig


def _proj(P3, az=np.radians(-35), el=np.radians(22)):
    xr = P3[:, 0] * np.cos(az) - P3[:, 1] * np.sin(az)
    yr = P3[:, 0] * np.sin(az) + P3[:, 1] * np.cos(az)
    return np.c_[xr, yr * np.sin(el) + P3[:, 2] * np.cos(el)]


def fig2_modes(R, name='G19'):
    m = R['models'][name]
    X = np.array(m.nodes)
    fig, axs = plt.subplots(2, 3, figsize=(W2C, 2.8))
    for n, ax in enumerate(axs.ravel()):
        k = 6 + n
        phi = m.Phi[:, k]
        U = np.c_[phi[0::6], phi[1::6], phi[2::6]]
        U = U / np.abs(U).max() * 1.6
        for e in m.elems:
            a, b = e['i'], e['j']
            p0 = _proj(X[[a, b]])
            p1 = _proj(X[[a, b]] + U[[a, b]])
            ax.plot(p0[:, 0], p0[:, 1], color=G3, lw=0.7)
            ax.plot(p1[:, 0], p1[:, 1], color=K_, lw=0.9)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(f"({'abcdef'[n]}) {m.freqs[k]:.1f} Hz, {af.mode_name(m, phi)}", fontsize=7, loc='left', pad=1)
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.3)
    return fig


def fig3_station_psd(R):
    F = R['fgrid']
    fig, axs = plt.subplots(1, 2, figsize=(W2C, 2.75), sharey=True)
    sel = {'G19': [('WB', '-', K_), ('F1', '--', K_), ('F7', ':', K_), ('W3', '-', G2)],
           'M12': [('WB', '-', K_), ('F1', '--', K_), ('F5', ':', K_), ('W3', '-', G2)]}
    labs = {'WB': 'wing box (WB)', 'F1': 'nose (F1)', 'F7': 'aft fuselage (F7, F5)', 'F5': 'aft fuselage (F7, F5)',
            'W3': 'outer wing (W3)'}
    for ax, name in zip(axs, ('G19', 'M12')):
        for k, ls, c in sel[name]:
            ax.loglog(F, 4 * R['psd'][name]['flex'][k][:, 2], ls=ls, color=c, lw=0.9, label=labs[k])
        ax.loglog(F, 4 * R['psd'][name]['rigid']['WB'][:, 2], ls='-', color=G3, lw=1.8,
                  label='wing box, rigid airframe', zorder=1)
        ax.set_xlim(0.05, 50)
        ax.set_ylim(1e-8, 30)
        ax.set_xlabel('Frequency (Hz)')
    axs[0].set_ylabel('Vertical specific force PSD ((m/s$^2$)$^2$/Hz)')
    axs[1].legend(loc='lower left', fontsize=7, handlelength=2.2)
    plabel(axs[0], '(a)', -0.16)
    plabel(axs[1], '(b)', -0.06)
    fig.tight_layout(w_pad=0.8)
    return fig


def _separator(ax, m, keys):
    nf = sum(1 for k in keys if m.st[k]['kind'] == 'fus')
    ax.axvline(nf - 0.5, color=G3, lw=0.5)


def figS1_station_rms(R):
    S = R['summary']['station_rms_sigma2']
    fig, axs = plt.subplots(2, 2, figsize=(W2C, 3.0), gridspec_kw=dict(width_ratios=[1, 1]))
    for row, name in enumerate(('G19', 'M12')):
        m = R['models'][name]
        keys = af.STATION_ORDER[name]
        xs = np.arange(len(keys))
        for col, (qf, qr, lab) in enumerate((('fz_2_100_flex', 'fz_2_100_rigid', 'Vertical specific force,\nRMS 2-100 Hz (m/s$^2$)'),
                                             ('roll_rate_flex_deg', 'roll_rate_rigid_deg', 'Roll rate, RMS (deg/s)'))):
            ax = axs[row, col]
            ax.plot(xs, [S[name][k][qf] for k in keys], 'o', color=K_, ms=4, ls='none')
            ax.plot(xs, [S[name][k][qr] for k in keys], 'o', mfc='white', mec=G2, ms=4, ls='none')
            ax.set_xticks(xs)
            ax.set_xticklabels(keys)
            _separator(ax, m, keys)
            ax.set_ylabel(lab)
            ax.margins(x=0.05, y=0.08)
            if row == 1:
                ax.set_xlabel('Mounting station')
            plabel(ax, '(' + 'abcd'[2 * row + col] + ')', -0.15)
    hdl = [Line2D([], [], marker='o', color=K_, ls='none', ms=4),
           Line2D([], [], marker='o', mfc='white', mec=G2, ls='none', ms=4)]
    axs[0, 0].legend(hdl, ['flexible airframe', 'rigid airframe'], loc='upper left', fontsize=7)
    fig.tight_layout(w_pad=1.2, h_pad=0.8)
    return fig


TERM_STYLE = [('gust: scale factor', '--', K_, 1.0, 'gust, scale factor'),
              ('gust: misalignment', ':', K_, 1.0, 'gust, misalignment'),
              ('gust: dynamic mismatch', '--', G2, 1.0, 'gust, dynamic mismatch'),
              ('broadband vibration', '-', G2, 1.0, 'broadband vibration'),
              ('classical-sensor noise', ':', G2, 1.2, 'classical-sensor noise')]


def fig4_time_domain(R):
    """Simulated records beside the spectral model: motion, shot residuals, residual RMS and ambiguity."""
    H, rows = R['histories'], R['summary']['time_domain']
    fig, axs = plt.subplots(2, 2, figsize=(W2C, 4.3))
    axs = axs.ravel()
    ax = axs[0]
    for k, c, lw, lab in (('F1', G2, 0.7, 'nose (F1)'), ('WB', K_, 0.8, 'wing box (WB)')):
        ax.plot(H[k]['t'], H[k]['fz'], color=c, lw=lw, label=lab)
    ax.set_xlim(0, 15)
    ax.set_ylim(-5, 5)
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Vertical specific force (m/s$^2$)')
    ax.legend(loc='upper right', fontsize=7, ncol=2, columnspacing=1.0, handlelength=1.6)
    ax = axs[1]
    ax.axhspan(-np.pi / 2, np.pi / 2, color=G3, alpha=0.35, lw=0)
    for k, mk, c, mfc, lab in (('F1', 's', G2, 'white', 'nose (F1)'), ('WB', 'o', K_, K_, 'wing box (WB)')):
        ax.plot(H[k]['ts'], H[k]['r'], mk, ms=2.8, mec=c, mfc=mfc, mew=0.7, ls='none', label=lab)
    ax.set_xlim(-1, 61)
    ax.set_ylim(-3.6, 3.6)
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Residual phase of a shot (rad)')
    ax.legend(loc='upper right', fontsize=7, ncol=2, columnspacing=1.0, handletextpad=0.3)
    sty = [(('G19', 'F1', '10 Hz'), 's', K_, 'white', 'G19 nose'), (('G19', 'WB', '10 Hz'), 'o', K_, K_, 'G19 wing box'),
           (('G19', 'WB', 'rigid'), 'D', G2, 'white', 'G19 wing box, rigid mount'),
           (('G19', 'W3', '10 Hz'), '^', K_, 'white', 'G19 outer wing'), (('M12', 'WB', '10 Hz'), 'v', G2, G2, 'M12 wing box'),
           (('M12', 'W3', '10 Hz'), 'x', G2, G2, 'M12 outer wing')]
    for key, mk, c, mfc, lab in sty:
        q = sorted([x for x in rows if (x['airframe'], x['station'], x['mount']) == key], key=lambda x: x['T_ms'])
        T = [x['T_ms'] for x in q]
        axs[2].semilogy(T, [x['spectral_rms'] for x in q], '-', color=G3, lw=1.0, zorder=1)
        axs[2].semilogy(T, [x['rms'] for x in q], mk, ms=3.8, mec=c, mfc=mfc, ls='none', label=lab)
        z = [x for x in q if x['p_amb'] * x['shots'] >= 20]
        axs[3].errorbar([x['spectral_p_amb'] for x in z], [x['p_amb'] for x in z],
                        yerr=[[x['p_amb'] - x['p_amb_ci'][0] for x in z], [x['p_amb_ci'][1] - x['p_amb'] for x in z]],
                        fmt=mk, ms=3.8, mec=c, mfc=mfc, ecolor=c, elinewidth=0.6, ls='none')
    axs[2].set_xlabel('Interrogation time $T$ (ms)')
    axs[2].set_ylabel('Residual phase, 1$\\sigma$ (rad)')
    axs[2].set_ylim(0.06, 2.6)
    axs[2].set_xlim(1, 12.5)
    ln = np.array([3e-4, 0.5])
    axs[3].loglog(ln, ln, '-', color=G3, lw=1.0, zorder=0)
    axs[3].set_xlim(*ln)
    axs[3].set_ylim(*ln)
    axs[3].set_xlabel('Ambiguity probability, spectral model')
    axs[3].set_ylabel('Simulated ambiguous fraction')
    hdl = [Line2D([], [], marker=mk, mec=c, mfc=mfc, ls='none', ms=3.8) for _, mk, c, mfc, _ in sty]
    fig.legend(hdl, [x[4] for x in sty], loc='lower center', ncol=6, fontsize=7, bbox_to_anchor=(0.52, -0.005),
               columnspacing=1.2, handletextpad=0.3)
    for a, t in zip(axs, ('(a)', '(b)', '(c)', '(d)')):
        plabel(a, t, -0.16)
    fig.tight_layout(w_pad=1.0, h_pad=1.0, rect=(0, 0.045, 1, 1))
    return fig


def fig6_residual_budget(R):
    TT, TERMS = R['TT'], R['terms']
    fig, axs = plt.subplots(1, 2, figsize=(W2C, 2.4), sharey=True)
    for ax, lab in zip(axs, ('bare', 'iso')):
        tot = np.sqrt(sum(np.asarray(v) ** 2 for v in TERMS[lab].values()))
        for k, ls, c, lw, text in TERM_STYLE:
            ax.semilogy(1e3 * TT, TERMS[lab][k], ls=ls, color=c, lw=lw, label=text)
        ax.semilogy(1e3 * TT, tot, '-', color=K_, lw=1.5, label='total')
        ax.axhline((np.pi / 2) / 3.2905, color=G3, lw=1.0, zorder=0)
        ax.set_xlim(1, 30)
        ax.set_ylim(1e-3, 20)
        ax.set_xlabel('Interrogation time $T$ (ms)')
    axs[0].set_ylabel('Residual phase, 1$\\sigma$ (rad)')
    axs[0].legend(loc='lower right', fontsize=7, handlelength=2.4)
    plabel(axs[0], '(a)', -0.16)
    plabel(axs[1], '(b)', -0.06)
    fig.tight_layout(w_pad=0.8)
    return fig


def fig5_contrast(R):
    TT, CON = R['TT'], R['contrast']
    fig, axs = plt.subplots(1, 2, figsize=(W2C, 2.3))
    ax = axs[0]
    Tv = np.linspace(0.1e-3, 8e-3, 400)
    for lab, lam, mass, temp, t_obs, c in (('$^{87}$Rb, 4 $\\mu$K', 780.241e-9, 86.909, 4e-6, 5.0e-3, K_),
                                           ('$^{39}$K, 18 $\\mu$K', 766.701e-9, 38.964, 18e-6, 2.8e-3, G2)):
        C = cai.contrast_constant_rate(np.radians(5.0), Tv, cai.keff(lam), cai.sigma_v(temp, mass))
        ax.plot(1e3 * Tv, C, '-', color=c, label=lab + ', model')
        ax.plot(1e3 * t_obs, 0.40, 's', ms=5, mfc='white', mec=c, mew=1.0, ls='none')
    ax.axhline(0.40, color=G3, lw=0.6, zorder=0)
    ax.set_xlabel('Interrogation time $T$ (ms)')
    ax.set_ylabel('Contrast ratio $C/C_0$')
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 8)
    ax.plot([], [], 's', ms=5, mfc='white', mec=K_, ls='none', label='60% loss in flight (Barrett et al.)')
    ax.legend(loc='upper right', fontsize=7)
    ax = axs[1]
    for name, c in (('G19', K_), ('M12', G2)):
        for sw, ls in zip(SIGW, ('-', '--', ':')):
            ax.plot(1e3 * TT, CON[name][sw], ls=ls, color=c)
    ax.set_xlabel('Interrogation time $T$ (ms)')
    ax.set_ylabel('Mean contrast ratio, vertical axis')
    ax.set_xlim(1, 30)
    ax.set_ylim(0, 1.05)
    hdl = [Line2D([], [], color=K_, ls='-'), Line2D([], [], color=K_, ls='--'), Line2D([], [], color=K_, ls=':'),
           Line2D([], [], color=K_, lw=2), Line2D([], [], color=G2, lw=2)]
    ax.legend(hdl, ['$\\sigma_w$ = 1 m/s', '$\\sigma_w$ = 2 m/s', '$\\sigma_w$ = 4 m/s', 'turboprop', 'MALE UAV'],
              loc='upper right', fontsize=7, ncol=2, handlelength=2.0, columnspacing=1.0)
    plabel(axs[0], '(a)', -0.16)
    plabel(axs[1], '(b)', -0.16)
    fig.tight_layout(w_pad=1.0)
    return fig


def _fn_axis(ax, xr, ylabel):
    ax.axvline(1.75, color=G3, lw=0.6)
    ax.set_xlim(1.15, 110)
    ax.set_xticks([xr, 2, 5, 10, 20, 50, 100])
    ax.set_xticklabels(['rigid', '2', '5', '10', '20', '50', '100'])
    ax.set_xlabel('Isolator natural frequency $f_n$ (Hz)')
    ax.set_ylabel(ylabel)


TONE_STYLE = [('none', '-', 'o', 'no propeller tones'), ('quarter', '--', 's', 'tones at 1/4 amplitude'),
              ('MIL-STD-810H', ':', '^', 'tones of MIL-STD-810H')]


def fig8_station_index(R):
    """Frequency weighting of the classical channel, and usable interrogation time against the station index."""
    fig, axs = plt.subplots(1, 2, figsize=(W2C, 2.6))
    ax = axs[0]
    f, c, fx = np.logspace(-1, 2, 400), cai.CLS, cai.corner_frequency()
    dyn = np.abs(c['eps_sf'] + c['eta'] * (1 - cai.classical_response(f, c['fc'], c['zc'])) + 2j * np.pi * f * c['dt'])
    ax.loglog(f, dyn / c['eps_sf'], '-', color=K_, lw=1.2, label='classical-channel error')
    ax.loglog(f, np.sqrt(1 + (f / fx) ** 2), '--', color=G2, lw=1.0, label='$[1+(f/f_x)^2]^{1/2}$')
    ax.loglog(f, dyn / c['eps_sf'] * np.sqrt(cai.mz_gain2(f, 8e-3)) / 8e-3 ** 2 * np.abs(cai.isolator(f, 10.0)), ':',
              color=K_, lw=1.2, label='with 10 Hz isolator, $T$ = 8 ms')
    ax.plot([fx, fx], [0.1, np.sqrt(2)], color=G2, lw=0.7, zorder=0)
    ax.text(fx * 0.9, 0.13, f'$f_x$ = {fx:.1f} Hz', ha='right', va='bottom', fontsize=7)
    ax.set_xlim(0.1, 100)
    ax.set_ylim(0.1, 60)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Weight on specific force')
    ax.legend(loc='upper left', fontsize=7)
    ax = axs[1]
    pts = R['summary']['station_index']['points']
    J = np.logspace(np.log10(0.5), np.log10(40), 100)
    ax.loglog(J, [1e3 * cai.tmax_from_index(j) for j in J], '-', color=G2, lw=1.0, zorder=1)
    for name, mk in (('G19', 'o'), ('M12', 's')):
        q = [x for x in pts if x['airframe'] == name]
        ax.loglog([x['rms'] for x in q], [x['T_ms'] for x in q], mk, ms=3.6, mfc='white', mec=G2, mew=0.7, ls='none')
        ax.loglog([x['J'] for x in q], [x['T_ms'] for x in q], mk, ms=3.6, mfc=K_, mec=K_, ls='none')
    ax.set_xlim(0.45, 40)
    ax.set_ylim(1.5, 14)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20'])
    ax.set_yticks([2, 3, 5, 7, 10])
    ax.set_yticklabels(['2', '3', '5', '7', '10'])
    ax.minorticks_off()
    ax.set_xlabel('Index $J$ or plain RMS of $f_z$ (m/s$^2$)')
    ax.set_ylabel('Usable interrogation time $T_{\\max}$ (ms)')
    hdl = [Line2D([], [], color=G2, lw=1.0)] + \
          [Line2D([], [], marker=mk, color=K_, ls='none', ms=3.6) for mk in ('o', 's')] + \
          [Line2D([], [], marker=mk, mfc='white', mec=G2, ls='none', ms=3.6) for mk in ('o', 's')]
    ax.legend(hdl, ['closed form', 'index $J$, G19', 'index $J$, M12', 'plain RMS, G19', 'plain RMS, M12'], loc='upper right',
              fontsize=7, handletextpad=0.5, labelspacing=0.3)
    plabel(axs[0], '(a)', -0.16)
    plabel(axs[1], '(b)', -0.14)
    fig.tight_layout(w_pad=1.0)
    return fig


def fig9_design_maps(R):
    M1, M2, TN = R['map1'], R['map2'], R['tones']
    fig, axs = plt.subplots(2, 2, figsize=(W2C, 4.9))
    axs = axs.ravel()
    ax = axs[0]
    EE, SS = np.meshgrid(M1['eps'], M1['sig'])
    cs = ax.contour(EE, SS, 1e3 * M1['T'], levels=[2, 3, 4, 5, 6, 8, 10, 12, 14], colors=K_, linewidths=0.8)
    ax.clabel(cs, fmt='%g ms', fontsize=7, inline_spacing=3)
    ax.set_xscale('log')
    ax.set_xlabel('Classical scale-factor and alignment error $\\epsilon$')
    ax.set_ylabel('Turbulence intensity $\\sigma_w$ (m/s)')
    ax.plot(cai.CLS['eps_sf'], 2.0, '+', ms=8, color=K_, mew=1.0)
    ax = axs[1]
    xr = 1.35
    styles = list(zip(('-', '--', ':', '-', '--'), (K_, K_, K_, G2, G2), ('o', 's', '^', 'v', 'D')))
    for i, (ls, c, mk) in enumerate(styles):
        ax.semilogx(M2['fn'], 1e3 * M2['T'][i], ls=ls, color=c, lw=1.0)
        ax.plot(xr, 1e3 * M2['T_rigid'][i], marker=mk, ms=4, color=c, mfc=c, ls='none')
        ax.plot(M2['fn'][::4], 1e3 * M2['T'][i][::4], marker=mk, ms=3.2, mfc='white', mec=c, ls='none')
    _fn_axis(ax, xr, 'Usable interrogation time $T_{\\max}$ (ms)')
    ax.set_ylim(-0.4, 15.5)
    ax.set_yticks(range(0, 13, 2))
    hdl = [Line2D([], [], color=c, ls=ls, marker=mk, ms=3.2, mfc='white', mec=c) for ls, c, mk in styles]
    ax.legend(hdl, [f'{b:g} g RMS' for b in M2['bb']], loc='upper right', fontsize=7, ncol=3, handlelength=1.8,
              title='broadband vibration at mount', title_fontsize=7, columnspacing=0.8)
    # (c) propeller tones on top of 0.1 g broadband, worst propeller speed; band: spread over speed
    ax = axs[2]
    for lab, ls, mk, _ in TONE_STYLE:
        d = TN[lab]
        if 'T_best_rpm' in d:
            ax.fill_between(TN['fn'], 1e3 * d['T'], 1e3 * d['T_best_rpm'], color=G3, lw=0, alpha=0.7)
        ax.semilogx(TN['fn'], 1e3 * d['T'], ls=ls, color=K_, lw=1.0)
        ax.plot(TN['fn'][::4], 1e3 * d['T'][::4], marker=mk, ms=3.2, mfc='white', mec=K_, ls='none')
        ax.plot(xr, 1e3 * d['T_rigid'], marker=mk, ms=4, color=K_, ls='none')
    _fn_axis(ax, xr, 'Usable interrogation time $T_{\\max}$ (ms)')
    ax.set_ylim(-0.4, 15.5)
    ax.set_yticks(range(0, 13, 2))
    hdl = [Line2D([], [], color=K_, ls=ls, marker=mk, ms=3.2, mfc='white', mec=K_) for _, ls, mk, _ in TONE_STYLE]
    hdl.append(Patch(color=G3, alpha=0.7, lw=0))
    lab_rpm = f"{TN['rpm'][0]:.0f}\u2013{TN['rpm'][-1]:.0f} rpm spread"
    ax.legend(hdl, [t for *_, t in TONE_STYLE] + [lab_rpm], loc='upper right', fontsize=7)
    # (d) shaft-rate tone that costs 10 % of T_max
    ax = axs[3]
    P1 = TN['one_p_tolerance']
    f1 = TN['rpm'][[0, -1]] / 60.0
    ax.axvspan(f1[0], f1[1], color=G3, lw=0, alpha=0.7)
    for lab, ls, mk, _ in TONE_STYLE:
        y = P1['iso'][lab]
        ax.loglog(P1['fn'], y, ls=ls, color=K_, lw=1.0)
        ax.plot(P1['fn'][::8], y[::8], marker=mk, ms=3.2, mfc='white', mec=K_, ls='none')
        ax.plot(xr, P1['rigid'][lab], marker=mk, ms=4, color=K_, ls='none')
    _fn_axis(ax, xr, 'Tolerable 1P tone (g peak)')
    ax.set_ylim(3e-3, 30)
    ax.text(np.sqrt(f1[0] * f1[1]), 18, '1P', ha='center', va='center', fontsize=7)
    for a, s in zip(axs, ('(a)', '(b)', '(c)', '(d)')):
        plabel(a, s, -0.16)
    fig.tight_layout(w_pad=1.0, h_pad=1.2)
    return fig


def fig7_station_tmax(R):
    fig, axs = plt.subplots(1, 2, figsize=(W2C, 2.8), sharey=True, gridspec_kw=dict(width_ratios=[10, 8]))
    for ax, name in zip(axs, ('G19', 'M12')):
        m = R['models'][name]
        keys = af.STATION_ORDER[name]
        rows = R['tmax'][name]
        xs = np.arange(len(keys))
        for sw, mk, off in zip(SIGW, ('o', 's', '^'), (-0.2, 0, 0.2)):
            ax.plot(xs + off, [1e3 * rows[k][f'flex_{sw:g}'] for k in keys], mk, color=K_, ms=4, ls='none')
            ax.plot(xs + off, [1e3 * rows[k][f'rigid_{sw:g}'] for k in keys], mk, mfc='white', mec=G2, ms=4, ls='none')
        ax.set_xticks(xs)
        ax.set_xticklabels(keys)
        ax.set_xlabel('Mounting station')
        _separator(ax, m, keys)
        ax.margins(x=0.05)
    axs[0].set_ylabel('Usable interrogation time $T_{\\max}$ (ms)')
    axs[0].set_ylim(0, 12.5)
    hdl = [Line2D([], [], marker=mk, color=K_, ls='none', ms=4) for mk in ('o', 's', '^')] + \
          [Line2D([], [], marker='o', color=K_, ls='none', ms=4),
           Line2D([], [], marker='o', mfc='white', mec=G2, ls='none', ms=4)]
    fig.legend(hdl, ['$\\sigma_w$ = 1 m/s', '$\\sigma_w$ = 2 m/s', '$\\sigma_w$ = 4 m/s',
                     'flexible airframe (filled)', 'rigid airframe (open)'],
               loc='lower center', ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.01), columnspacing=1.2, handletextpad=0.3)
    plabel(axs[0], '(a)', -0.12)
    plabel(axs[1], '(b)', -0.06)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.07, 1, 1))
    return fig


def fig10_navigation(R):
    NR, t, sx_cls = R['nav'], R['t_nav'], R['sx_cls']
    fig, axs = plt.subplots(1, 2, figsize=(W2C, 2.7))
    ax = axs[0]
    tmin = t / 60
    ax.semilogy(tmin, sx_cls, '-', color=G2, lw=1.4, label='classical accelerometer only')
    for sw, ls in zip(SIGW, ('-', '--', ':')):
        ax.semilogy(tmin, NR[('G19', 'WB', sw)]['fixed10']['sx'], ls=ls, color=K_, label=f'hybrid, $\\sigma_w$ = {sw:g} m/s')
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('Horizontal position error, 1$\\sigma$ (m)')
    ax.set_xlim(2, 60)
    ax.set_ylim(0.05, 600)
    ax.legend(loc='lower right', fontsize=7, labelspacing=0.3)
    ax = axs[1]
    keys = [('G19', 'F1'), ('G19', 'WB'), ('G19', 'F7'), ('G19', 'W3'), ('M12', 'F1'), ('M12', 'WB'), ('M12', 'F5'), ('M12', 'W3')]
    xs = np.arange(len(keys))
    for sw, mk, off in zip(SIGW, ('o', 's', '^'), (-0.2, 0, 0.2)):
        ax.plot(xs + off, [NR[(a, b, sw)]['fixed10']['sx'][-1] for a, b in keys], mk, color=K_, ms=4, ls='none')
        ax.plot(xs + off, [NR[(a, b, sw)]['scheduled']['sx'][-1] for a, b in keys], mk, mfc='white', mec=G2, ms=4, ls='none')
    ax.set_yscale('log')
    ax.set_ylim(3, 100)
    ax.set_xticks(xs)
    ax.set_xticklabels([b for a, b in keys])
    ax.axvline(3.5, color=G3, lw=0.5)
    ax.text(1.5, 92, 'turboprop', ha='center', fontsize=7, va='top')
    ax.text(5.5, 92, 'MALE UAV', ha='center', fontsize=7, va='top')
    ax.set_ylabel('Position error after 1 h, 1$\\sigma$ (m)')
    ax.set_xlabel('Mounting station')
    hdl = [Line2D([], [], marker=mk, color=K_, ls='none', ms=4) for mk in ('o', 's', '^')] + \
          [Line2D([], [], marker='o', color=K_, ls='none', ms=4),
           Line2D([], [], marker='o', mfc='white', mec=G2, ls='none', ms=4)]
    fig.legend(hdl, ['$\\sigma_w$ = 1 m/s', '$\\sigma_w$ = 2 m/s', '$\\sigma_w$ = 4 m/s',
                     'fixed $T$ = 10 ms (filled)', 'scheduled $T$ (open)'],
               loc='lower center', ncol=5, fontsize=7, bbox_to_anchor=(0.62, -0.01), columnspacing=1.0, handletextpad=0.3)
    plabel(axs[0], '(a)', -0.17)
    plabel(axs[1], '(b)', -0.17)
    fig.tight_layout(w_pad=1.0, rect=(0, 0.07, 1, 1))
    return fig


FIGURES = [('fig1_airframes', fig1_airframes), ('fig2_modes_G19', fig2_modes), ('fig3_station_psd', fig3_station_psd),
           ('fig4_time_domain', fig4_time_domain), ('fig5_contrast', fig5_contrast),
           ('fig6_residual_budget', fig6_residual_budget), ('fig7_station_tmax', fig7_station_tmax),
           ('fig8_station_index', fig8_station_index), ('fig9_design_maps', fig9_design_maps),
           ('fig10_navigation', fig10_navigation), ('figS1_station_rms', figS1_station_rms)]
