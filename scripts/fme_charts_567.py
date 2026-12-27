import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "svg.fonttype": "none",
})

def save_both(fig, stem):
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.svg")
    plt.close(fig)

# ==============================================================================
# SHARED PARAMETERS & 1D MULTI-LAYER TRANSIENT SOLVER
# ==============================================================================
A_tot = 2 * (0.17*0.23 + 0.17*0.32 + 0.23*0.32)  # 0.3342 m^2
A_Z1, A_Z2 = 0.5 * A_tot, 0.5 * A_tot
TC_BASE_MM = 10.0  # Analytical minimum t_c* (2.31 kg baseline; 12 mm CAD = 2.38 kg)

m_Al_shell = A_tot * 0.002 * 2700.0
m_aero     = A_Z2  * (TC_BASE_MM * 1e-3) * 200.0
m_mica     = A_Z2  * 0.0005 * 2100.0
m_hyb_tot  = m_Al_shell + m_aero + m_mica

def solve_1d_multilayer(layers, t_end=300.0, dt=1.0, T0=40.0, Tin=700.0, Tinf=40.0, h_ext=10.0):
    dx_list, k_list, rcp_list = [], [], []
    for L in layers:
        dx = L["t"] / L["n"]
        dx_list.extend([dx] * L["n"])
        k_list.extend([L["k"]] * L["n"])
        rcp_list.extend([L["rho"] * L["cp"]] * L["n"])
    N = len(dx_list)
    dx = np.array(dx_list); k = np.array(k_list); rcp = np.array(rcp_list)
    T = np.full(N, T0, dtype=float)
    T_out_hist = [T0]
    times = np.arange(0, t_end + dt, dt)

    G_in = k[0] / (dx[0] / 2.0)
    G_out = 1.0 / (dx[-1] / (2.0 * k[-1]) + 1.0 / h_ext)
    A = np.zeros((N, N))
    for i in range(N):
        A[i, i] = rcp[i] * dx[i] / dt
        if i == 0:
            A[i, i] += G_in
        else:
            G_L = 1.0 / (dx[i-1]/(2*k[i-1]) + dx[i]/(2*k[i]))
            A[i, i] += G_L; A[i, i-1] = -G_L
        if i == N - 1:
            A[i, i] += G_out
        else:
            G_R = 1.0 / (dx[i]/(2*k[i]) + dx[i+1]/(2*k[i+1]))
            A[i, i] += G_R; A[i, i+1] = -G_R

    A_inv = np.linalg.inv(A)
    for _ in times[1:]:
        b = (rcp * dx / dt) * T
        b[0] += G_in * Tin
        b[-1] += G_out * Tinf
        T = A_inv @ b
        T_out_hist.append(T[-1])
    return times, np.array(T_out_hist)

def make_zonal_layers(t_aero_mm):
    return [
        {"t": 0.0005,         "k": 0.250, "rho": 2100, "cp": 880, "n": 6},
        {"t": t_aero_mm*1e-3, "k": 0.020, "rho": 200,  "cp": 950, "n": 24},
        {"t": 0.0020,         "k": 167.0, "rho": 2700, "cp": 896, "n": 10},
    ]

# ==============================================================================
# CHART 5: 1D TRANSIENT RUNAWAY SIZING (5 curves at uniform h = 10 W/m^2·K)
# Feasible = solid ("-"), Infeasible = dashed ("--"), zero repeating colors
# ==============================================================================
fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)
sweep_cases = [
    ("Monolithic Al 6061-T6 (2.0 mm)",  [{"t":0.002,"k":167.0,"rho":2700,"cp":896,"n":20}], 10.0, "#C0392B", "--", 2.2, 4),
    ("Monolithic 30% GF-PA66 (3.0 mm)", [{"t":0.003,"k":0.35,"rho":1380,"cp":1500,"n":20}], 10.0, "#E66100", "--", 2.2, 4),
    ("Zonal hybrid: 5 mm aerogel",      make_zonal_layers(5.0),                             10.0, "#7B2CBF", "--", 2.2, 4),
    ("Zonal hybrid: 10 mm aerogel",     make_zonal_layers(10.0),                            10.0, "#0057B8", "-",  2.3, 5),
    ("Zonal hybrid: 12 mm aerogel",     make_zonal_layers(12.0),                            10.0, "#008744", "-",  2.4, 5),
]
for lbl, lyrs, h_val, col, ls, lw, zo in sweep_cases:
    t_arr, Tout = solve_1d_multilayer(lyrs, h_ext=h_val)
    ax.plot(t_arr, Tout, lw=lw, color=col, ls=ls, zorder=zo, label=f"{lbl} ({Tout[-1]:.1f} °C)")

ax.axhline(70.0, color="#1A1A1A", ls=":", lw=1.6, zorder=3, label="Outer-wall safety limit (70 °C)")
ax.axhspan(30, 70, color="#008744", alpha=0.06, zorder=1)
ax.set_xlabel(r"Time, $\tau$ (s)", fontsize=10.5, fontweight="bold")
ax.set_ylabel(r"Outer Wall Temperature, $T_{\mathrm{out}}$ (°C)", fontsize=10.5, fontweight="bold")
ax.set_xlim(0, 300); ax.set_ylim(30, 725)
ax.grid(True, ls=":", alpha=0.45)
ax.legend(
    loc="center right", bbox_to_anchor=(0.985, 0.56), fontsize=8.6,
    framealpha=0.96, edgecolor="#CCCCCC",
    title=r"All cases at $h = 10\ \mathrm{W/m^2\cdot K}$, $T_0 = 40\ ^\circ\mathrm{C}$",
    title_fontsize=8.3,
)
plt.tight_layout()
save_both(fig, "Chart5_Runaway_1D_Sweep_final")

# ==============================================================================
# SHARED HIGH-CONTRAST PALETTE FOR CHARTS 6 & 7 (Zero repeating colors)
# Feasible = solid ("-"), Infeasible = dashed ("--")
# ==============================================================================
COL_AL6061   = "#0057B8"  # Cobalt Blue    (infeasible, dashed)
COL_304SS    = "#4A5568"  # Slate Charcoal (infeasible, dashed)
COL_GFPA66   = "#E66100"  # Vivid Orange   (infeasible, dashed)
COL_GFRP     = "#7B2CBF"  # Royal Purple   (infeasible, dashed)
COL_HYB_PRIM = "#D49B00"  # Amber Gold     (feasible, solid)
COL_HYB_REC  = "#008744"  # Emerald Green  (feasible, solid)

# ==============================================================================
# CHART 6: CORRELATED MONTE CARLO PARETO WITH 95% CONFIDENCE ELLIPSES (N=10,000)
# ==============================================================================
rng = np.random.default_rng(42)
N_MC = 10000

def add_conf_ellipse(ax, x, y, color, ls="-", lw=1.5):
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    # 95% confidence interval for 2D Gaussian: sqrt(chi2(2, 0.95)) = 2.4477
    w, h = 2.0 * 2.4477 * np.sqrt(vals)
    ell = Ellipse(xy=(np.mean(x), np.mean(y)), width=w, height=h, angle=theta,
                  facecolor=color, alpha=0.13, edgecolor="none", zorder=3)
    ax.add_patch(ell)
    ell_edge = Ellipse(xy=(np.mean(x), np.mean(y)), width=w, height=h, angle=theta,
                       facecolor="none", edgecolor=color, lw=lw, ls=ls, alpha=0.92, zorder=4)
    ax.add_patch(ell_edge)

def stats_from_bounds(lo, hi):
    return 0.5 * (lo + hi), (hi - lo) / np.sqrt(12.0)

contenders = [
    ("Al 6061-T6 (infeasible: F6, F7)", False,
     (m_Al_shell*0.97, m_Al_shell*1.03), (12.0, 17.0), (m_Al_shell*11.5, m_Al_shell*13.5), COL_AL6061, "--"),
    ("304 SS (infeasible: F6, F7)", False,
     (A_tot*0.0015*7900*0.97, A_tot*0.0015*7900*1.03), (20.0, 28.0), (A_tot*0.0015*7900*4.8, A_tot*0.0015*7900*5.8), COL_304SS, "--"),
    ("Ribbed 30% GF-PA66 (infeasible: F5, F6)", False,
     (A_tot*0.003*1380*0.95, A_tot*0.003*1380*1.05), (10.0, 15.0), (A_tot*0.003*1380*6.5, A_tot*0.003*1380*8.0), COL_GFPA66, "--"),
    ("GFRP QI (infeasible: F5, F6)", False,
     (A_tot*0.0025*1850*0.95, A_tot*0.0025*1850*1.05), (22.0, 32.0), (A_tot*0.0025*1850*8.0, A_tot*0.0025*1850*10.5), COL_GFRP, "--"),
    ("Zonal hybrid, primary Al (feasible: F1–F7)", True,
     (m_hyb_tot*0.95, m_hyb_tot*1.05), (34.0, 46.0), (m_Al_shell*11.5+m_aero*10+m_mica*2.5, m_Al_shell*13.5+m_aero*14+m_mica*4.0), COL_HYB_PRIM, "-"),
    ("Zonal hybrid, 70% recycled Al (feasible: F1–F7)", True,
     (m_hyb_tot*0.95, m_hyb_tot*1.05), (32.0, 43.0), (m_Al_shell*4.5+m_aero*10+m_mica*2.5, m_Al_shell*5.8+m_aero*14+m_mica*4.0), COL_HYB_REC, "-"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
print("=== CORRELATED MONTE CARLO CHECK (N = 10,000, 95% Confidence Ellipses) ===")
for name, passes, m_b, c_b, e_b, col, ls in contenders:
    mu_m, sd_m = stats_from_bounds(*m_b)
    mu_c, sd_c = stats_from_bounds(*c_b)
    mu_e, sd_e = stats_from_bounds(*e_b)

    # Correlated joint sampling: mass-cost r=0.65, mass-CO2 r=0.85, cost-CO2 r=0.55
    cov_3d = np.array([
        [sd_m**2,            0.65*sd_m*sd_c, 0.85*sd_m*sd_e],
        [0.65*sd_m*sd_c,     sd_c**2,        0.55*sd_c*sd_e],
        [0.85*sd_m*sd_e,     0.55*sd_c*sd_e, sd_e**2       ],
    ])
    samples = rng.multivariate_normal([mu_m, mu_c, mu_e], cov_3d, size=N_MC)
    m_s, c_s, e_s = samples[:, 0], samples[:, 1], samples[:, 2]
    print(f"  {name:50s} | m={m_s.mean():.2f}±{m_s.std():.2f} kg | ${c_s.mean():.1f}±{c_s.std():.1f} | CO2={e_s.mean():.1f}±{e_s.std():.1f} kg")

    mk, sz = ("*", 230) if passes else ("o", 75)
    ax1.scatter(m_s[::50], c_s[::50], c=col, alpha=0.14, s=9, edgecolors="none", zorder=2)
    add_conf_ellipse(ax1, m_s, c_s, col, ls=ls)
    ax1.scatter([m_s.mean()], [c_s.mean()], c=col, marker=mk, s=sz, edgecolors="#111111", lw=0.9, zorder=6, label=name)

    ax2.scatter(m_s[::50], e_s[::50], c=col, alpha=0.14, s=9, edgecolors="none", zorder=2)
    add_conf_ellipse(ax2, m_s, e_s, col, ls=ls)
    ax2.scatter([m_s.mean()], [e_s.mean()], c=col, marker=mk, s=sz, edgecolors="#111111", lw=0.9, zorder=6)

ax1.text(0.03, 0.95, "(a)", transform=ax1.transAxes, fontsize=11.5, fontweight="bold", va="top")
ax2.text(0.03, 0.95, "(b)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", va="top")
ax1.set_xlabel(r"Enclosure Mass, $m$ (kg)", fontsize=10.5, fontweight="bold")
ax1.set_ylabel("Unit Cost (USD)", fontsize=10.5, fontweight="bold")
ax2.set_xlabel(r"Enclosure Mass, $m$ (kg)", fontsize=10.5, fontweight="bold")
ax2.set_ylabel(r"Embodied $\mathrm{CO_2}$ (kg $\mathrm{CO_2}$-eq)", fontsize=10.5, fontweight="bold")
for a in (ax1, ax2):
    a.grid(True, ls=":", alpha=0.45)
h, l = ax1.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, fontsize=8.1, frameon=True, edgecolor="#CCCCCC")
plt.subplots_adjust(bottom=0.21, top=0.95, left=0.06, right=0.98, wspace=0.16)
save_both(fig, "Chart6_MonteCarlo_Pareto_final")

# ==============================================================================
# CHART 7: GRID-DEPENDENT LIFECYCLE CO2 CROSSOVER (50,000 km)
# ==============================================================================
dist_km = np.linspace(0, 50000, 200)
kwh_per_kg_km = 0.16 / 0.85 / 1000.0

m_ss = A_tot * 0.0015 * 7900.0
emb_ss = m_ss * 5.3
emb_hyb_prim = m_Al_shell*12.5 + m_aero*12.0 + m_mica*3.2
emb_hyb_rec  = m_Al_shell*5.15 + m_aero*12.0 + m_mica*3.2

lca_cases = [
    ("Zonal hybrid, 70% recycled Al (feasible)", m_hyb_tot, emb_hyb_rec, COL_HYB_REC, "-"),
    ("Zonal hybrid, primary Al (feasible)",      m_hyb_tot, emb_hyb_prim, COL_HYB_PRIM, "-"),
    ("Ribbed 30% GF-PA66 (infeasible)",          A_tot*0.003*1380, A_tot*0.003*1380*7.25, COL_GFPA66, "--"),
    ("GFRP QI (infeasible)",                     A_tot*0.0025*1850, A_tot*0.0025*1850*9.25, COL_GFRP, "--"),
    ("Monolithic 304 SS (infeasible)",           m_ss, emb_ss, COL_304SS, "--"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300, sharey=True)
for lbl, mass_kg, emb_co2, col, ls in lca_cases:
    ax1.plot(dist_km/1000, emb_co2 + mass_kg * kwh_per_kg_km * dist_km * 0.85, lw=2.3, color=col, ls=ls, label=lbl)
    ax2.plot(dist_km/1000, emb_co2 + mass_kg * kwh_per_kg_km * dist_km * 0.05, lw=2.3, color=col, ls=ls, label=lbl)

d_cross_km = (emb_hyb_prim - emb_ss) / ((m_ss - m_hyb_tot) * kwh_per_kg_km * 0.85)
y_cross = emb_hyb_prim + m_hyb_tot * kwh_per_kg_km * d_cross_km * 0.85
ax1.scatter([d_cross_km/1000], [y_cross], s=55, facecolors="white", edgecolors="#222222", lw=1.4, zorder=6)
ax1.annotate(f"Crossover (~{d_cross_km/1000:.1f}k km)", xy=(d_cross_km/1000, y_cross),
             xytext=(d_cross_km/1000 - 11.5, y_cross + 7.5), fontsize=8.3, style="italic", color="#222222",
             arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9, shrinkB=4))

ax1.text(0.03, 0.95, r"(a) Coal-intensive grid (0.85 kg $\mathrm{CO_2}$/kWh)", transform=ax1.transAxes, fontsize=9.8, fontweight="bold", va="top")
ax2.text(0.03, 0.95, r"(b) Renewable grid (0.05 kg $\mathrm{CO_2}$/kWh)", transform=ax2.transAxes, fontsize=9.8, fontweight="bold", va="top")
for a in (ax1, ax2):
    a.set_xlabel("Cumulative Distance (×1,000 km)", fontsize=10.5, fontweight="bold")
    a.grid(True, ls=":", alpha=0.45); a.set_xlim(0, 50)
ax1.set_ylabel(r"Cumulative Lifecycle $\mathrm{CO_2}$ (kg $\mathrm{CO_2}$-eq)", fontsize=10.5, fontweight="bold")
h, l = ax1.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, fontsize=8.2, frameon=True, edgecolor="#CCCCCC")
plt.subplots_adjust(bottom=0.21, top=0.95, left=0.06, right=0.98, wspace=0.07)
save_both(fig, "Chart7_Grid_CO2_Crossover_final")

print("\nFinal Charts 5, 6, and 7 (.png + .svg) exported cleanly!")