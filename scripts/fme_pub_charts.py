import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

try:
    from adjustText import adjust_text
    HAS_ADJUSTTEXT = True
except ImportError:
    HAS_ADJUSTTEXT = False

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "svg.fonttype": "none",
})

# ==============================================================================
# 1. SHARED PARAMETERS & 1D MULTI-LAYER TRANSIENT SOLVER
# ==============================================================================
A_tot = 2 * (0.17*0.23 + 0.17*0.32 + 0.23*0.32)  # 0.3342 m^2
A_Z1, A_Z2 = 0.5 * A_tot, 0.5 * A_tot
TC_DESIGN_MM = 10.0  # Analytical minimum t_c* (h_ext = 10 W/m2K)

m_Al_shell = A_tot * 0.002 * 2700.0
m_aero     = A_Z2  * (TC_DESIGN_MM * 1e-3) * 200.0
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
# 2. 20-MATERIAL DATASET FOR ASHBY CHARTS 1-4
# ==============================================================================
materials = [
    ("Al 6061-T6",      "Metals",     (2.65, 2.75), (67, 72),     (240, 290),   (26, 33),    (155, 175), 896,  (3.5e0, 4.5e0)),
    ("AZ31B Mg",        "Metals",     (1.74, 1.80), (43, 46),     (180, 220),   (15, 20),    (85, 105),  1020, (8.0e0, 1.1e1)),
    ("304 Stainless",   "Metals",     (7.85, 8.05), (190, 205),   (205, 290),   (90, 130),   (14, 18),   500,  (6.8e1, 7.6e1)),
    ("Ti-6Al-4V",       "Metals",     (4.38, 4.48), (110, 119),   (830, 950),   (65, 85),    (6.2, 7.4), 526,  (1.5e2, 1.9e2)),
    ("ABS",             "Polymers",   (1.02, 1.08), (1.8, 2.6),   (32, 48),     (1.8, 3.2),  (0.17,0.22),1400, (1.0e20,1.0e22)),
    ("FR PC/ABS",       "Polymers",   (1.15, 1.22), (2.3, 2.9),   (48, 62),     (2.4, 3.8),  (0.19,0.25),1300, (1.0e20,1.0e22)),
    ("PA66",            "Polymers",   (1.12, 1.16), (2.5, 3.3),   (65, 85),     (2.2, 3.4),  (0.22,0.28),1700, (1.0e19,1.0e21)),
    ("PEEK",            "Polymers",   (1.28, 1.35), (3.4, 4.2),   (90, 110),    (2.8, 4.2),  (0.23,0.28),1340, (1.0e21,1.0e23)),
    ("Silicone",        "Elastomers", (1.12, 1.28), (0.005,0.02), (5.0, 9.0),   (0.07,0.15), (0.18,0.25),1300, (1.0e20,1.0e22)),
    ("EPDM",            "Elastomers", (1.08, 1.22), (0.01, 0.04), (9.0, 16.0),  (0.14,0.28), (0.22,0.30),1600, (1.0e19,1.0e21)),
    ("Al2O3",           "Ceramics",   (3.85, 4.00), (340, 390),   (260, 350),   (3.3, 4.6),  (25, 36),   880,  (1.0e19,1.0e21)),
    ("AlN",             "Ceramics",   (3.20, 3.32), (310, 345),   (240, 310),   (2.5, 3.5),  (140, 200), 740,  (1.0e19,1.0e21)),
    ("SiC",             "Ceramics",   (3.05, 3.18), (390, 440),   (350, 460),   (3.6, 4.8),  (100, 145), 750,  (1.0e8, 1.0e10)),
    ("Borosilicate",    "Glasses",    (2.18, 2.28), (60, 68),     (50, 72),     (0.65,0.85), (1.05,1.25),830,  (1.0e20,1.0e22)),
    ("Soda-Lime",       "Glasses",    (2.44, 2.56), (66, 74),     (42, 60),     (0.60,0.80), (0.95,1.15),840,  (1.0e17,1.0e19)),
    ("30% GF-PA66",     "Composites", (1.34, 1.42), (9.0, 11.8),  (145, 185),   (5.0, 7.2),  (0.30,0.42),1500, (1.0e19,1.0e21)),
    ("GFRP (QI)",       "Composites", (1.78, 1.92), (18, 26),     (270, 370),   (12, 19),    (0.35,0.50),1100, (1.0e19,1.0e21)),
    ("CFRP (QI)",       "Composites", (1.50, 1.60), (60, 82),     (500, 720),   (18, 28),    (4.5, 8.0), 950,  (1.0e3, 1.0e4)),
    ("Phlogopite Mica", "Liners",     (2.00, 2.20), (20, 32),     (75, 110),    (0.9, 1.5),  (0.20,0.32),880,  (1.0e19,1.0e21)),
    ("Aerogel Blanket", "Liners",     (0.17, 0.23), (0.012,0.03), (0.7, 1.5),   (0.03,0.08), (0.016,0.024),950,(1.0e20,1.0e22)),
]

rows = []
for name, fam, rho, E, sig, K, lam, Cp, rhoe in materials:
    a_lo = lam[0] / (rho[1] * 1000.0 * Cp)
    a_hi = lam[1] / (rho[0] * 1000.0 * Cp)
    rows.append({
        "Name": name, "Family": fam,
        "rho_lo": rho[0], "rho_hi": rho[1], "rho": np.sqrt(rho[0]*rho[1]),
        "E_lo": E[0], "E_hi": E[1], "E": np.sqrt(E[0]*E[1]),
        "sig_lo": sig[0], "sig_hi": sig[1], "sig": np.sqrt(sig[0]*sig[1]),
        "K_lo": K[0], "K_hi": K[1], "K": np.sqrt(K[0]*K[1]),
        "lam_lo": lam[0], "lam_hi": lam[1], "lam": np.sqrt(lam[0]*lam[1]),
        "a_lo": a_lo, "a_hi": a_hi, "a": np.sqrt(a_lo*a_hi),
        "rhoe_lo": rhoe[0], "rhoe_hi": rhoe[1], "rhoe": np.sqrt(rhoe[0]*rhoe[1]),
    })
df = pd.DataFrame(rows)
df_struct = df[df["Name"] != "Aerogel Blanket"].copy()

fam_style = {
    "Metals":     ("#4C78A8", "#1F3B5C"),
    "Polymers":   ("#F58518", "#9E4A00"),
    "Elastomers": ("#B279A2", "#633657"),
    "Ceramics":   ("#E45756", "#8F1D1C"),
    "Glasses":    ("#72B7B2", "#265E5A"),
    "Composites": ("#54A24B", "#1F541A"),
    "Liners":     ("#8C8C8C", "#333333"),
}

def draw_bubbles(ax, sub_df, x_key, y_key, pad_x=0.018, pad_y=0.028):
    texts = []
    for _, r in sub_df.iterrows():
        fcol, ecol = fam_style[r["Family"]]
        lx0, lx1 = np.log10(r[f"{x_key}_lo"]), np.log10(r[f"{x_key}_hi"])
        ly0, ly1 = np.log10(r[f"{y_key}_lo"]), np.log10(r[f"{y_key}_hi"])
        cx, cy = 0.5*(lx0 + lx1), 0.5*(ly0 + ly1)
        rx = max(0.5*(lx1 - lx0), pad_x)
        ry = max(0.5*(ly1 - ly0), pad_y)
        t = np.linspace(0, 2*np.pi, 64)
        ax.fill(10**(cx + rx*np.cos(t)), 10**(cy + ry*np.sin(t)),
                facecolor=fcol, alpha=0.82, edgecolor=ecol, linewidth=1.0, zorder=4)
        texts.append(ax.text(r[x_key], r[y_key], r["Name"], fontsize=8.0,
                             color="#1A1A1A", zorder=7))
    return texts

def repulse(ax, texts):
    if HAS_ADJUSTTEXT and texts:
        adjust_text(texts, ax=ax, expand=(1.4, 1.6), force_text=(0.9, 1.1),
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, shrinkA=0, shrinkB=4))

def save_both(fig, stem):
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.svg")
    plt.close(fig)

def add_legend(fig, extra=None, ncol=5):
    handles = [Patch(facecolor=fam_style[f][0], edgecolor=fam_style[f][1], alpha=0.82, label=f)
               for f in ["Metals","Composites","Ceramics","Glasses","Polymers","Elastomers","Liners"]]
    if extra: handles.extend(extra)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=ncol, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.3)

rho_g = np.logspace(np.log10(0.8), np.log10(11.0), 200)

# --- CHART 1: E vs rho ---
fig, ax = plt.subplots(figsize=(9.0, 6.4), dpi=300)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.8, 11.0); ax.set_ylim(0.004, 900)
texts = draw_bubbles(ax, df_struct, "rho", "E")
ax.axhspan(0.004, 14.1, color="#D62728", alpha=0.05, zorder=1)
ax.axhline(14.1, color="#B22222", ls="--", lw=1.4, zorder=5)
ax.axhline(47.9, color="#7F0000", ls=":", lw=1.2, zorder=5)
ax.text(4.3, 16.5, "E ≥ 14.1 GPa (clamped)", color="#B22222", fontsize=8.3)
ax.text(4.3, 54.0, "E ≥ 47.9 GPa (simply supported)", color="#7F0000", fontsize=7.9)
for M1_val, xpos in [(1.5, 0.88), (2.5, 0.88)]:
    ax.plot(rho_g, (M1_val * rho_g)**3, color="#1B365D", ls="-.", lw=1.1, alpha=0.8, zorder=3)
    ax.text(xpos, (M1_val*xpos)**3 * 1.25, f"M₁ = {M1_val}", color="#1B365D", fontsize=8.2, rotation=37)
y_sr = np.maximum(14.1, (1.5 * rho_g)**3)
ax.fill_between(rho_g, y_sr, 900, where=(y_sr < 900), color="#2CA02C", alpha=0.06, zorder=1)
ax.text(0.87, 480, "Feasible region", color="#1E6B1E", fontsize=8.8, fontweight="semibold")
repulse(ax, texts)
ax.set_xlabel("Density, ρ (Mg/m³)", fontsize=10.5, fontweight="bold")
ax.set_ylabel("Young's Modulus, E (GPa)", fontsize=10.5, fontweight="bold")
ax.grid(True, which="major", alpha=0.32); ax.grid(True, which="minor", ls=":", alpha=0.18)
add_legend(fig, [
    Line2D([0],[0], color="#B22222", ls="--", lw=1.4, label="F1 cutoff (14.1 GPa)"),
    Line2D([0],[0], color="#1B365D", ls="-.", lw=1.1, label="M₁ = E¹/³/ρ (slope 3)")
], ncol=5)
plt.subplots_adjust(bottom=0.17, top=0.96, left=0.09, right=0.97)
save_both(fig, "Chart1_E_rho")

# --- CHART 2: sigma_f vs rho ---
fig, ax = plt.subplots(figsize=(9.0, 6.4), dpi=300)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.8, 11.0); ax.set_ylim(3.0, 1600)
texts = draw_bubbles(ax, df_struct, "rho", "sig")
ax.axhspan(3.0, 117, color="#D62728", alpha=0.05, zorder=1)
ax.axhline(117, color="#B22222", ls="--", lw=1.4, zorder=5)
ax.axhline(133, color="#7F0000", ls=":", lw=1.2, zorder=5)
ax.text(4.5, 146, "σf ≥ 117 MPa (1 m drop) / 133 MPa (28g)", color="#7F0000", fontsize=8.0)
for M2_val, xpos in [(6.0, 0.85), (12.0, 0.85)]:
    ax.plot(rho_g, (M2_val * rho_g)**2, color="#1B365D", ls="-.", lw=1.1, alpha=0.8, zorder=3)
    ax.text(xpos, (M2_val*xpos)**2 * 1.18, f"M₂ = {M2_val}", color="#1B365D", fontsize=8.2, rotation=32)
y_sr2 = np.maximum(117, (6.0 * rho_g)**2)
ax.fill_between(rho_g, y_sr2, 1600, where=(y_sr2 < 1600), color="#2CA02C", alpha=0.06, zorder=1)
ax.text(0.87, 1050, "Feasible region", color="#1E6B1E", fontsize=8.8, fontweight="semibold")
repulse(ax, texts)
ax.set_xlabel("Density, ρ (Mg/m³)", fontsize=10.5, fontweight="bold")
ax.set_ylabel("Failure Strength, σf (MPa)", fontsize=10.5, fontweight="bold")
ax.grid(True, which="major", alpha=0.32); ax.grid(True, which="minor", ls=":", alpha=0.18)
add_legend(fig, [
    Line2D([0],[0], color="#B22222", ls="--", lw=1.4, label="F3 cutoff (117 MPa)"),
    Line2D([0],[0], color="#1B365D", ls="-.", lw=1.1, label="M₂ = σf¹/²/ρ (slope 2)")
], ncol=5)
plt.subplots_adjust(bottom=0.17, top=0.96, left=0.09, right=0.97)
save_both(fig, "Chart2_Sigma_rho")

# --- CHART 3: K1C vs rho ---
fig, ax = plt.subplots(figsize=(9.0, 6.4), dpi=300)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.8, 11.0); ax.set_ylim(0.05, 220)
texts = draw_bubbles(ax, df_struct, "rho", "K")
ax.axhspan(0.05, 5.2, color="#D62728", alpha=0.05, zorder=1)
ax.axhline(5.2, color="#B22222", ls="--", lw=1.4, zorder=5)
ax.text(4.8, 6.1, "K₁C ≥ 5.2 MPa·m¹/²", color="#B22222", fontsize=8.3)
for M3_val, xpos in [(1.5, 0.85), (3.0, 0.85)]:
    ax.plot(rho_g, (M3_val * rho_g)**2, color="#1B365D", ls="-.", lw=1.1, alpha=0.8, zorder=3)
    ax.text(xpos, (M3_val*xpos)**2 * 1.18, f"M₃ = {M3_val}", color="#1B365D", fontsize=8.2, rotation=30)
ax.text(3.6, 0.22, "Infeasible (brittle fracture,\nG₁C < 0.05 kJ/m²)", color="#8B1A1A", fontsize=8.2, style="italic")
repulse(ax, texts)
ax.set_xlabel("Density, ρ (Mg/m³)", fontsize=10.5, fontweight="bold")
ax.set_ylabel("Fracture Toughness, K₁C (MPa·m¹/²)", fontsize=10.5, fontweight="bold")
ax.grid(True, which="major", alpha=0.32); ax.grid(True, which="minor", ls=":", alpha=0.18)
add_legend(fig, [
    Line2D([0],[0], color="#B22222", ls="--", lw=1.4, label="F4 cutoff (5.2 MPa·m¹/²)"),
    Line2D([0],[0], color="#1B365D", ls="-.", lw=1.1, label="M₃ = K₁C¹/²/ρ (slope 2)")
], ncol=5)
plt.subplots_adjust(bottom=0.17, top=0.96, left=0.09, right=0.97)
save_both(fig, "Chart3_K1C_rho")

# --- CHART 4: (a) Monolithic F5 & F7 | (b) Hybrid Synthesis in Uncovered Space ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.4), dpi=300)

# Panel (a)
ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xlim(1e0, 1e24); ax1.set_ylim(0.01, 450)
t1 = draw_bubbles(ax1, df, "rhoe", "lam", pad_x=0.32, pad_y=0.032)
ax1.axhline(1.8, color="#B22222", ls="--", lw=1.4, zorder=5)
ax1.axvline(1e16, color="#B22222", ls="--", lw=1.4, zorder=5)
ax1.fill_between([1e16, 1e24], 1.8, 450, color="#2CA02C", alpha=0.07, zorder=1)
ax1.text(2.5e16, 4.2, "F5 & F7 feasible\n(brittle ceramics only)", color="#1E6B1E", fontsize=8.0, style="italic")
ax1.text(0.03, 0.96, "(a)", transform=ax1.transAxes, fontsize=11.5, fontweight="bold", va="top")
repulse(ax1, t1)
ax1.set_xlabel("Electrical Resistivity, ρe (μΩ·cm)", fontsize=10.5, fontweight="bold")
ax1.set_ylabel("Thermal Conductivity, λ (W/m·K)", fontsize=10.5, fontweight="bold")
ax1.grid(True, which="major", alpha=0.32); ax1.grid(True, which="minor", ls=":", alpha=0.18)

# Panel (b)
ax2.set_xscale("log"); ax2.set_yscale("log")
ax2.set_xlim(8e-10, 4e-4); ax2.set_ylim(0.01, 450)
t2 = draw_bubbles(ax2, df, "a", "lam", pad_x=0.08, pad_y=0.032)
a_hyb_eff, lam_hyb = 2.0e-9, 167.0
al_row = df[df["Name"] == "Al 6061-T6"].iloc[0]
ae_row = df[df["Name"] == "Aerogel Blanket"].iloc[0]
ax2.annotate("", xy=(a_hyb_eff*1.35, lam_hyb), xytext=(al_row["a"]*0.7, al_row["lam"]),
             arrowprops=dict(arrowstyle="->", color="#9A7D0A", ls="--", lw=1.4, connectionstyle="arc3,rad=0.12"), zorder=6)
ax2.annotate("", xy=(a_hyb_eff, lam_hyb*0.75), xytext=(ae_row["a"]*0.8, ae_row["lam"]*1.3),
             arrowprops=dict(arrowstyle="->", color="#9A7D0A", ls="--", lw=1.4, connectionstyle="arc3,rad=-0.15"), zorder=6)
ax2.scatter([a_hyb_eff], [lam_hyb], marker="*", s=340, c="#FFD700", edgecolors="#111111", lw=1.1, zorder=8)
ax2.text(6.0e-9, 235, "Zonal hybrid\n(Zone 1 Al-6061 + Zone 2 aerogel/mica)",
         fontsize=8.1, fontweight="semibold", color="#6E5500", zorder=9)
ax2.axhline(1.8, color="#1F77B4", ls="--", lw=1.4, zorder=5)
ax2.axvline(3.74e-9, color="#B22222", ls="--", lw=1.4, zorder=5)
a_ref = np.logspace(-9.2, -3.4, 100)
ax2.plot(a_ref, 3e6 * a_ref, "k:", lw=1.2, alpha=0.75, zorder=3)
ax2.text(1.4e-8, 0.055, "λ ≈ (3×10⁶) a", fontsize=8.0, style="italic", rotation=31)
ax2.fill_between([8e-10, 3.74e-9], 1.8, 450, color="#FFD700", alpha=0.14, zorder=1)
ax2.text(1.0e-9, 10.0, "Uncovered\nmonolithic\nspace", color="#8B1A1A", fontsize=8.0, style="italic")
ax2.text(0.03, 0.96, "(b)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", va="top")
repulse(ax2, t2)
ax2.set_xlabel("Thermal Diffusivity, a (m²/s)", fontsize=10.5, fontweight="bold")
ax2.set_ylabel("Thermal Conductivity, λ (W/m·K)", fontsize=10.5, fontweight="bold")
ax2.grid(True, which="major", alpha=0.32); ax2.grid(True, which="minor", ls=":", alpha=0.18)

add_legend(fig, [
    Line2D([0],[0], marker="*", color="w", markerfacecolor="#FFD700", markeredgecolor="k", ms=11, label="Zonal hybrid (panel b)"),
    Line2D([0],[0], color="#B22222", ls="--", lw=1.4, label="Attribute limit")
], ncol=5)
plt.subplots_adjust(bottom=0.17, top=0.95, left=0.06, right=0.98, wspace=0.16)
save_both(fig, "Chart4_Thermal_Electrical")

# --- CHART 5: 1D Transient Runaway Sizing ---
fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)
sweep_cases = [
    ("Monolithic Al 6061-T6 (2.0 mm)", [{"t":0.002,"k":167.0,"rho":2700,"cp":896,"n":20}], 10.0, "#B22222", "-"),
    ("Monolithic 30% GF-PA66 (3.0 mm)", [{"t":0.003,"k":0.35,"rho":1380,"cp":1500,"n":20}], 10.0, "#E67E22", "-"),
    ("Zonal hybrid: 5 mm aerogel (h = 10 W/m²·K)", make_zonal_layers(5.0), 10.0, "#7FB3D5", "--"),
    ("Zonal hybrid: 10 mm aerogel (h = 15 W/m²·K)", make_zonal_layers(10.0), 15.0, "#2E86C1", "-"),
    ("Zonal hybrid: 10 mm aerogel (h = 10 W/m²·K)", make_zonal_layers(10.0), 10.0, "#1B4F72", "-"),
    ("Zonal hybrid: 12 mm aerogel (h = 10 W/m²·K)", make_zonal_layers(12.0), 10.0, "#1E8449", "-"),
]
for lbl, lyrs, h_val, col, ls in sweep_cases:
    t_arr, Tout = solve_1d_multilayer(lyrs, h_ext=h_val)
    ax.plot(t_arr, Tout, lw=2.1, color=col, ls=ls, label=f"{lbl} ({Tout[-1]:.1f} °C)")
ax.axhline(70.0, color="#B22222", ls="--", lw=1.4, label="Outer-wall limit (70 °C)")
ax.axhspan(30, 70, color="#2CA02C", alpha=0.07)
ax.set_xlabel("Time, τ (s)", fontsize=10.5, fontweight="bold")
ax.set_ylabel("Outer Wall Temperature, T_out (°C)", fontsize=10.5, fontweight="bold")
ax.set_xlim(0, 300); ax.set_ylim(30, 720); ax.grid(True, ls=":", alpha=0.45)
ax.legend(loc="center right", fontsize=8.3, framealpha=0.95)
plt.tight_layout()
save_both(fig, "Chart5_Runaway_1D_Sweep")

# --- CHART 6: Monte Carlo Pareto (N = 10,000) ---
rng = np.random.default_rng(42)
N_MC = 10000
contenders = [
    ("Al 6061-T6 (infeasible: F6, F7)", False,
     (m_Al_shell*0.97, m_Al_shell*1.03), (12.0, 17.0), (m_Al_shell*11.5, m_Al_shell*13.5), "#4C78A8"),
    ("304 SS (infeasible: F6, F7)", False,
     (A_tot*0.0015*7900*0.97, A_tot*0.0015*7900*1.03), (20.0, 28.0), (A_tot*0.0015*7900*4.8, A_tot*0.0015*7900*5.8), "#8C8C8C"),
    ("Ribbed 30% GF-PA66 (infeasible: F5, F6)", False,
     (A_tot*0.003*1380*0.95, A_tot*0.003*1380*1.05), (10.0, 15.0), (A_tot*0.003*1380*6.5, A_tot*0.003*1380*8.0), "#F58518"),
    ("GFRP QI (infeasible: F5, F6)", False,
     (A_tot*0.0025*1850*0.95, A_tot*0.0025*1850*1.05), (22.0, 32.0), (A_tot*0.0025*1850*8.0, A_tot*0.0025*1850*10.5), "#54A24B"),
    ("Zonal hybrid, primary Al (feasible: F1–F7)", True,
     (m_hyb_tot*0.95, m_hyb_tot*1.05), (34.0, 46.0), (m_Al_shell*11.5+m_aero*10+m_mica*2.5, m_Al_shell*13.5+m_aero*14+m_mica*4.0), "#D4AC0D"),
    ("Zonal hybrid, 70% recycled Al (feasible: F1–F7)", True,
     (m_hyb_tot*0.95, m_hyb_tot*1.05), (32.0, 43.0), (m_Al_shell*4.5+m_aero*10+m_mica*2.5, m_Al_shell*5.8+m_aero*14+m_mica*4.0), "#1E8449"),
]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
for name, passes, m_rng, c_rng, co2_rng, col in contenders:
    m_s = rng.uniform(*m_rng, N_MC); c_s = rng.uniform(*c_rng, N_MC); e_s = rng.uniform(*co2_rng, N_MC)
    mk, sz = ("*", 240) if passes else ("o", 80)
    ax1.scatter(m_s[::40], c_s[::40], c=col, alpha=0.14, s=12, edgecolors="none")
    ax1.scatter([m_s.mean()], [c_s.mean()], c=col, marker=mk, s=sz, edgecolors="k", lw=0.9, label=name)
    ax2.scatter(m_s[::40], e_s[::40], c=col, alpha=0.14, s=12, edgecolors="none")
    ax2.scatter([m_s.mean()], [e_s.mean()], c=col, marker=mk, s=sz, edgecolors="k", lw=0.9)

ax1.text(0.03, 0.95, "(a)", transform=ax1.transAxes, fontsize=11.5, fontweight="bold", va="top")
ax2.text(0.03, 0.95, "(b)", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", va="top")
ax1.set_xlabel("Enclosure Mass, m (kg)", fontsize=10.5, fontweight="bold")
ax1.set_ylabel("Unit Cost (USD)", fontsize=10.5, fontweight="bold")
ax2.set_xlabel("Enclosure Mass, m (kg)", fontsize=10.5, fontweight="bold")
ax2.set_ylabel("Embodied CO₂ (kg CO₂-eq)", fontsize=10.5, fontweight="bold")
for a in (ax1, ax2): a.grid(True, ls=":", alpha=0.45)
h, l = ax1.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, fontsize=8.1, frameon=True)
plt.subplots_adjust(bottom=0.21, top=0.95, left=0.06, right=0.98, wspace=0.16)
save_both(fig, "Chart6_MonteCarlo_Pareto")

# --- CHART 7: Grid-Dependent Lifecycle CO2 (50,000 km) ---
dist_km = np.linspace(0, 50000, 200)
kwh_per_kg_km = 0.16 / 0.85 / 1000.0
lca_cases = [
    ("Zonal hybrid, 70% recycled Al (feasible)", m_hyb_tot, m_Al_shell*5.15 + m_aero*12 + m_mica*3.2, "#1E8449", "-"),
    ("Zonal hybrid, primary Al (feasible)",      m_hyb_tot, m_Al_shell*12.5 + m_aero*12 + m_mica*3.2, "#D4AC0D", "-"),
    ("Ribbed 30% GF-PA66 (infeasible)",          A_tot*0.003*1380, A_tot*0.003*1380*7.25, "#F58518", "--"),
    ("GFRP QI (infeasible)",                     A_tot*0.0025*1850, A_tot*0.0025*1850*9.25, "#54A24B", "--"),
    ("Monolithic 304 SS (infeasible)",           A_tot*0.0015*7900, A_tot*0.0015*7900*5.3, "#7F8C8D", ":"),
]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300, sharey=True)
for lbl, mass_kg, emb_co2, col, ls in lca_cases:
    ax1.plot(dist_km/1000, emb_co2 + mass_kg * kwh_per_kg_km * dist_km * 0.85, lw=2.2, color=col, ls=ls, label=lbl)
    ax2.plot(dist_km/1000, emb_co2 + mass_kg * kwh_per_kg_km * dist_km * 0.05, lw=2.2, color=col, ls=ls, label=lbl)

ax1.text(0.03, 0.95, "(a) Coal-intensive grid (0.85 kg CO₂/kWh)", transform=ax1.transAxes, fontsize=9.8, fontweight="bold", va="top")
ax2.text(0.03, 0.95, "(b) Renewable grid (0.05 kg CO₂/kWh)", transform=ax2.transAxes, fontsize=9.8, fontweight="bold", va="top")
for a in (ax1, ax2):
    a.set_xlabel("Cumulative Distance (×1,000 km)", fontsize=10.5, fontweight="bold")
    a.grid(True, ls=":", alpha=0.45); a.set_xlim(0, 50)
ax1.set_ylabel("Cumulative Lifecycle CO₂ (kg CO₂-eq)", fontsize=10.5, fontweight="bold")
h, l = ax1.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, fontsize=8.2, frameon=True)
plt.subplots_adjust(bottom=0.21, top=0.95, left=0.06, right=0.98, wspace=0.07)
save_both(fig, "Chart7_Grid_CO2_Crossover")

print("All 7 clean, journal-grade figures (.png + .svg) exported!")