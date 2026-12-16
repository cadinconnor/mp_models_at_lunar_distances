# Run python plotting.py from the project directory. Choose figures in the block at the bottom.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogLocator, MultipleLocator
from matplotlib.path import Path as PolygonPath
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Wedge
from scipy.stats import ks_2samp
from pyspedas import get_data
from pyspedas.projects import themis
# Local function imports
from draw_celestial_bodies import draw_earth, draw_moon, get_moon_coord
from boundary_models import chao02, lin10, shue98, lu11, jelinek12_2D

CROSSINGS_LIST = "local_data/THEMIS-ARTEMIS-P1_MP_crossings_list.pkl"
ERROR_FILE = "local_data/model_errors/{}_distance_errors.pkl"
BZ_ZERO_ERROR_FILE = "local_data/model_errors/agsm_bz_comparison.pkl"
OMNI_MINUTE_2011_2017 = "local_data/omni/2011-2017_omni_hro_1min.pkl"
OMNI_MINUTE_2014_2025 = "local_data/omni/2014-2025_omni_hro_1min.pkl"

MODELS = ["shue98", "lin10", "lu11"]
COLOR = {"shue98": "#2B83BA", "lin10": "#D27B18", "lu11": "#C73533"}
ABS_LABEL = r"Absolute Distance Error [$R_E$]"
SIGNED_LABEL = r"Distance [$R_E$]"

crossings_df = pd.read_pickle(CROSSINGS_LIST)
model_results = pd.DataFrame(index=crossings_df.index)

for name in MODELS:
    errors = pd.read_pickle(ERROR_FILE.format(name))
    model_results[f"{name}_gsm_error_RE"] = errors["gsm_error_RE"]
    model_results[f"{name}_agsm_error_RE"] = errors["agsm_error_RE"]

def print_error_statistics(results):
    data = pd.DataFrame(index=results.index)
    data["-Vx GSE [km/s]"] = -results["vx_gse[km/s]"]
    data["Bz GSM [nT]"] = results["bz_gsm[nT]"]
    data["Pdyn [nPa]"] = results["pdyn[nPa]"]
    for name in MODELS:
        # Print GSM stats too
        data[f"{name.capitalize()} |GSM error| [RE]"] = results[f"{name}_gsm_error_RE"].abs()
        data[f"{name.capitalize()} |AGSM error| [RE]"] = results[f"{name}_agsm_error_RE"].abs()

    stats = pd.DataFrame()
    stats["Count"] = data.count()
    stats["Min"] = data.min()
    stats["Median"] = data.median()
    stats["Mean"] = data.mean()
    stats["Max"] = data.max()
    stats["Std"] = data.std(ddof=0)
    print(stats.to_string(float_format="{:.2f}".format))

    # Percentage of absolute errors at or above each manuscript threshold.
    errors = data.filter(like="error")
    percentages = pd.DataFrame()
    for threshold in (5, 10, 15):
        percentages[f"≥ {threshold} R_E"] = (errors >= threshold).sum() / errors.count()
    print("\nPercentage of absolute distance errors")
    print(percentages.to_string(float_format="{:.2%}".format))

def xy_cut(model):
    # Helper function to get XY cut of magnetopause models for comparison in Figure 1
    if model is lin10:
        phi = 0
    else:
        phi = 90
    x, y, _ = model(pdyn=2.0, bz=-0.1, start_phi=phi, end_phi=phi + 180, phi_resolution=180)
    # Get curves for dawn and dusk side 
    curve_x = np.concatenate((np.flip(x[:, 0]), x[1:, 1]))
    curve_y = np.concatenate((np.flip(y[:, 0]), y[1:, 1]))
    return curve_x, curve_y

#####
# Creation of manuscript figures
def plot_magnetopause_comparison(save_fig=False):
    # Figure 1. Nominal boundaries for Shue98, Chao02, Lin10, and Lu11 with an example lunar orbit in GSE
    FS = 11
    time = pd.Timestamp("2011-08-11 16:30")
    time_span = pd.Timedelta(days=10)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 5))
    shue98_x, shue98_y = xy_cut(shue98)
    lin10_x, lin10_y = xy_cut(lin10)
    lu11_x, lu11_y = xy_cut(lu11)  
    chao02_x, chao02_y = xy_cut(chao02)

    for ax in (ax1, ax2):
        ax.plot(chao02_x, chao02_y, "b-", label="Chao")
        ax.plot(shue98_x, shue98_y, "r--", label="Shue")
        ax.plot(lu11_x, lu11_y, "g-.", label="Lu")
        ax.plot(lin10_x, lin10_y, "m:", label="Lin")
        draw_earth(ax, zorder=3)
        draw_moon(ax, [time - time_span, time + time_span], color="black", lw=0.8)
        draw_moon(ax, time, zorder=3)

    ax1.set_xlabel(r"$X_{GSE}$ [$R_E$]", fontsize=FS)
    ax1.set(aspect="equal")
    ax1.grid(alpha=0.3)

    ax2.set_xlabel(r"$X_{GSE}$ [$R_E$]", fontsize=FS)
    ax2.set(aspect="equal")
    ax2.grid(alpha=0.3)
    ax1.set_ylabel(r"$Y_{GSE}$ [$R_E$]", fontsize=FS)
    ax1.set(xlim=(15, -65), ylim=(40, -40))
    ax2.set(xlim=(-49, -59), ylim=(28, 18))
    ax2.legend(loc="upper left", fontsize=FS - 1)
    for axis in fig.axes:
        axis.tick_params(which="both", labelsize=FS)
    if save_fig:
        fig.savefig("figures/fig1_magnetopause_comparison.pdf", dpi=600, bbox_inches="tight")
    return fig


def plot_example_crossing(save_fig=False):
    # Figure 2. Example MP crossing signature
    FS = 13
    trange = ["2012-02-04 20:00:00",
              "2012-02-05 12:00:00"]
    esa_names = ["thb_peir_en_eflux", "thb_peif_density", "thb_peif_avgtemp"]
    fgm_names = ["thb_fgs_gsm"]
    esa_data = themis.esa(probe="b", level="l2", trange=trange, varnames=esa_names,
                          no_update=True, time_clip=True)
    fgm_data = themis.fgm(probe="b", level="l2", trange=trange, varnames=fgm_names, 
                          no_update=True, time_clip=True)

    flux = get_data("thb_peir_en_eflux")
    energy = np.asarray(flux.v)
    density = get_data("thb_peif_density")
    temp = get_data("thb_peif_avgtemp")
    
    mag_field = get_data("thb_fgs_gsm")
    
    if energy.ndim == 2:
        energy = energy[0]
    spectra = pd.DataFrame(flux.y, index=pd.to_datetime(flux.times, unit="s"), columns=energy)
    spectra = spectra.sort_index()       
    spectra = spectra.sort_index(axis=1) # Sorting energy channels

    def edges(centers):
        mid = (centers[:-1] + centers[1:]) / 2
        first_edge = 2 * centers[0] - mid[0]
        last_edge = 2 * centers[-1] - mid[-1]
        return np.concatenate(([first_edge], mid, [last_edge]))

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(7, 9), sharex=True, layout="constrained")
    time_edges = edges(mdates.date2num(spectra.index))
    log_energy = np.log(spectra.columns.to_numpy())
    energy_edges = np.exp(edges(log_energy))
    mesh = ax1.pcolormesh(time_edges, energy_edges,
                            spectra.where(spectra > 0).T, norm=LogNorm())
    colorbar = fig.colorbar(mesh, ax=ax1, location="right", ticks=LogLocator(base=10, numticks=10))
    colorbar.set_label(r"Flux $[\mathrm{eV}/(\mathrm{cm}^2 \cdot \mathrm{s} \cdot \mathrm{sr} \cdot \mathrm{eV})]$", fontsize=FS-1)    
    ax1.set_ylabel("Ion energy [eV]", fontsize=FS)
    ax1.set(yscale="log")
    density_times = pd.to_datetime(density.times, unit="s")
    positive_density = np.where(density.y > 0, density.y, np.nan)
    ax2.plot(density_times, positive_density, lw=2, color="tab:blue")
    ax2.set_ylabel(r"Density [cm$^{-3}$]", fontsize=FS)
    ax2.set(yscale="log")

    temp_times = pd.to_datetime(temp.times, unit="s")
    positive_temp = np.where(temp.y > 0, temp.y, np.nan)
    ax3.plot(temp_times, positive_temp, lw=2, color="tab:orange")
    ax3.set_ylabel("Temperature [eV]", fontsize=FS)
    ax3.set(yscale="log")

    mag_field_times = pd.to_datetime(mag_field.times, unit="s")
    ax4.plot(mag_field_times, mag_field.y[:, 0], lw=1, color="tab:red", label=r"$B_{x}$")
    ax4.plot(mag_field_times, mag_field.y[:, 1], lw=1, color="tab:green", label=r"$B_{y}$")
    ax4.plot(mag_field_times, mag_field.y[:, 2], lw=1, color="tab:blue", label=r"$B_{z}$")
    ax4.set_ylabel("$\\mathrm{B_{GSM}} [nT]$", fontsize=FS)
    ax4.set_xlabel("Time HH:MM [UTC]", fontsize=FS)
    ax4.set(ylim=(-15, 18))
    ax4.legend(loc="upper right", fontsize=FS - 1)
    locator = mdates.HourLocator(interval=2)
    formatter = mdates.ConciseDateFormatter(locator)
    ax4.xaxis.set_major_locator(locator)
    ax4.xaxis.set_major_formatter(formatter)
    ax4.xaxis.get_offset_text().set_fontsize(FS-2)
    ax4.set_xlim(pd.Timestamp(trange[0]), pd.Timestamp(trange[1]))
    for ax in (ax1, ax2, ax3, ax4):
        for time in pd.to_datetime(["2012-02-04 23:20", "2012-02-05 05:00"]):
            ax.axvline(time, color="red", ls="--", lw=1)

    for axis in fig.axes:
        axis.tick_params(which="both", labelsize=FS-1)
    if save_fig:
        fig.savefig(rf"{fig_dir}fig2_example_crossing.pdf", dpi=600, bbox_inches="tight")
    return fig


def plot_solar_wind_plasma_parameters(crossings_df,save_fig=False):
    # Figure 3. Comparison of input solar wind parameters;
    # those measured by THEMIS-ARTEMIS-P1 at the time of MP crossing vs. OMNI 1-min data
    FS = 13
    omni_df = pd.read_pickle(OMNI_MINUTE_2011_2017)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(5.5, 8))
    blue = "#1f77b4"

    # Pdyn comparison
    bins = np.linspace(0, 15, 30)
    ax1.hist(crossings_df["pdyn[nPa]"], bins=bins, color=blue, edgecolor="black", alpha=0.5, density=True)
    ax1.hist(omni_df["pdyn[nPa]"], bins=bins, edgecolor="black", fill=False, linewidth=1.5, alpha=0.9, density=True)
    ax1.set_xlabel(r"$P_{DYN}$ [nPa]", fontsize=FS)
    pdyn_mean = crossings_df["pdyn[nPa]"].mean()
    pdyn_std = crossings_df["pdyn[nPa]"].std(ddof=0)
    ax1.text(0.99, 0.95, f"Crossings list: $\\mathrm{{\\mu}}$={pdyn_mean:.2f}nPa, $\\sigma$={pdyn_std:.2f}nPa",
            transform=ax1.transAxes, ha="right", va="top", color=blue, fontsize=12)
    omni_pdyn_mean = omni_df["pdyn[nPa]"].mean()
    omni_pdyn_std = omni_df["pdyn[nPa]"].std(ddof=0)
    ax1.text(0.99, 0.83, f"Total: $\\mathrm{{\\mu}}$={omni_pdyn_mean:.2f}nPa, $\\sigma$={omni_pdyn_std:.2f}nPa",
            transform=ax1.transAxes, ha="right", va="top", color="black", fontsize=12)

    # Bz comparison
    bins = np.linspace(-40, 40, 30)
    ax2.hist(crossings_df["bz_gsm[nT]"], bins=bins, color=blue, edgecolor="black", alpha=0.5, density=True)
    ax2.hist(omni_df["bz_gsm[nT]"], bins=bins, edgecolor="black", fill=False, linewidth=1.5, alpha=0.9, density=True)
    ax2.set_xlabel(r"$B_{Z,GSM}$ [nT]", fontsize=FS)
    ax2.set_ylabel("Frequency", fontsize=FS)
    bz_mean = crossings_df["bz_gsm[nT]"].mean()
    bz_std = crossings_df["bz_gsm[nT]"].std(ddof=0)
    ax2.text(0.99, 0.95, f"$\\mathrm{{\\mu}}$={bz_mean:.2f}nT, $\\sigma$={bz_std:.2f}nT",
            transform=ax2.transAxes, ha="right", va="top", color=blue, fontsize=12)
    omni_bz_mean = omni_df["bz_gsm[nT]"].mean()
    omni_bz_std = omni_df["bz_gsm[nT]"].std(ddof=0)
    ax2.text(0.99, 0.83, f"$\\mathrm{{\\mu}}$={omni_bz_mean:.2f}nT, $\\sigma$={omni_bz_std:.2f}nT",
            transform=ax2.transAxes, ha="right", va="top", color="black", fontsize=12)

    # Vx comparison
    bins = np.linspace(-1000, -200, 30)
    ax3.hist(crossings_df["vx_gse[km/s]"], bins=bins, color=blue, edgecolor="black", alpha=0.5, density=True)
    ax3.hist(omni_df["vx_gse[km/s]"], bins=bins, edgecolor="black", fill=False, linewidth=1.5, alpha=0.9, density=True)
    ax3.set_xlabel(r"$V_{X,GSM}$ [km/s]", fontsize=FS)
    ax3.set_xlim(-200, -1000)
    ax3.set_xticks(np.linspace(-1000, -200, 5))
    vx_mean = crossings_df["vx_gse[km/s]"].mean()
    vx_std = crossings_df["vx_gse[km/s]"].std(ddof=0)
    ax3.text(0.99, 0.95, f"$\\mathrm{{\\mu}}$={vx_mean:.2f}km/s, $\\sigma$={vx_std:.2f}km/s",
            transform=ax3.transAxes, ha="right", va="top", color=blue, fontsize=12)
    omni_vx_mean = omni_df["vx_gse[km/s]"].mean()
    omni_vx_std = omni_df["vx_gse[km/s]"].std(ddof=0)
    ax3.text(0.99, 0.83, f"$\\mathrm{{\\mu}}$={omni_vx_mean:.2f}km/s, $\\sigma$={omni_vx_std:.2f}km/s",
            transform=ax3.transAxes, ha="right", va="top", color="black", fontsize=12)

    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.3)
    for axis in fig.axes:
        axis.tick_params(which="both", labelsize=FS)
    fig.tight_layout()

    print(f"Number of THEMIS-ARTEMIS-P1 points: {len(crossings_df)}")
    print(f"Number of OMNI points: {len(omni_df)}")
    print(f"THEMIS-ARTEMIS-P1 Pdyn mean: {pdyn_mean:.2f} nPa, std: {pdyn_std:.2f} nPa")
    print(f"OMNI Pdyn mean: {omni_pdyn_mean:.2f} nPa, std: {omni_pdyn_std:.2f} nPa")
    print(f"THEMIS-ARTEMIS-P1 Bz mean: {bz_mean:.2f} nT, std: {bz_std:.2f} nT")
    print(f"OMNI Bz mean: {omni_bz_mean:.2f} nT, std: {omni_bz_std:.2f} nT")
    print(f"THEMIS-ARTEMIS-P1 Vx mean: {vx_mean:.2f} km/s, std: {vx_std:.2f} km/s")
    print(f"OMNI Vx mean: {omni_vx_mean:.2f} km/s, std: {omni_vx_std:.2f} km/s")
    if save_fig:
        fig.savefig(f"{fig_dir}fig3_solar_wind_distributions.pdf", dpi=600, bbox_inches="tight")
    return fig


def plot_crossing_spatial_distribution(crossings_df, save_fig=False):
    # Figure 4. Spatial distribution of MP crossings identified by THEMIS-ARTEMIS-P1
    # Note: Some of the labels found in the manuscript were added/edited in Adobe Illustrator
    FS = 12
    df = crossings_df
    print(f"Number of crossings: {len(df)}")
    print(f"Number of dawn crossings: {len(df[df['y_agsm[Re]'] < 0])}")
    print(f"Number of dusk crossings: {len(df[df['y_agsm[Re]'] > 0])}")
    print(f"X range: {df['x_agsm[Re]'].min()} to {df['x_agsm[Re]'].max()}")
    print(f"Y range: {df['y_agsm[Re]'].min()} to {df['y_agsm[Re]'].max()}")
    print(f"Z range: {df['z_agsm[Re]'].min()} to {df['z_agsm[Re]'].max()}")
    x_agsm = df["x_agsm[Re]"]
    xedges = np.arange(-75, 15, 2)
    yedges = np.arange(-45, 45, 2)
    zedges = np.arange(-22, 22, 2)
    H_xy, _, _ = np.histogram2d(x_agsm, df["y_agsm[Re]"], bins=(xedges, yedges))
    H_xz, _, _ = np.histogram2d(x_agsm, df["z_agsm[Re]"], bins=(xedges, zedges))
    norm = LogNorm(vmin=1, vmax=max(H_xy.max(), H_xz.max()))

    # Example boundary locations for reference
    shue_x, shue_y = xy_cut(shue98)
    xbs, ybs = jelinek12_2D(pdyn=2.0)
    moon_coord = get_moon_coord(["2013-03-01", "2013-04-01"], "gsm", "1h")

    y_limits = (45, -45)
    z_limits = (-22, 22)
    height_ratios = [abs(y_limits[1] - y_limits[0]), abs(z_limits[1] - z_limits[0])]
    
    fig = plt.figure(figsize=(5, 5))
    gs = fig.add_gridspec(2, 2, width_ratios=[20, 1], height_ratios=height_ratios,
                          left=0.19, right=0.77, bottom=0.12, top=0.98, hspace=0.1, wspace=0.04)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    cax = fig.add_subplot(gs[:, 1])

    # X–Y plane
    c_xy = ax1.pcolormesh(xedges, yedges, H_xy.T, cmap="plasma", norm=norm)
    draw_earth(ax1, radius=2.0, color="black", zorder=3)
    ax1.plot(shue_x, shue_y, "k--", lw=2)
    ax1.plot(xbs, ybs, "--", color="lightgray", lw=1)
    ax1.plot(moon_coord[:, 0], moon_coord[:, 1], color="grey", lw=0.5)
    ax1.set_xlim(15, -75)
    ax1.set_xticks(np.arange(-60, 16, 20))
    ax1.set_ylim(y_limits)
    ax1.set_ylabel(r"$Y_{AGSM}$ [$R_E$]", fontsize=FS)
    ax1.set_aspect("equal")
    ax1.tick_params(labelbottom=False)


    # X–Z plane
    ax2.pcolormesh(xedges, zedges, H_xz.T, cmap="plasma", norm=norm)
    draw_earth(ax2, radius=2.0, color="black", zorder=3)
    ax2.plot(shue_x, shue_y, "k--", lw=2)
    ax2.plot(moon_coord[:, 0], moon_coord[:, 2], color="grey", lw=0.5)
    ax2.set_ylim(z_limits)
    ax2.set_xlabel(r"$X_{AGSM}$ [$R_E$]", fontsize=FS)
    ax2.set_ylabel(r"$Z_{AGSM}$ [$R_E$]", fontsize=FS)
    ax2.set_aspect("equal")
    colorbar = fig.colorbar(c_xy, cax=cax)
    colorbar.set_label("Number of crossings", fontsize=FS)
    for axis in fig.axes:
        axis.tick_params(which="both", labelsize=FS-1)
    if save_fig:
        fig.savefig(f"{fig_dir}fig4_crossing_spatial_distribution.pdf", dpi=600, bbox_inches="tight")
    return fig


def plot_signed_errors(model_results, save_fig=False):
    # Figure 5. Comparison of model performances for GSM and AGSM coordinate system.
    FS = 11
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True, layout="constrained")
    bins = np.arange(-28, 28)
    for ax, name in [(ax1, "shue98"), (ax2, "lin10"), (ax3, "lu11")]:
        measured = model_results[f"{name}_agsm_error_RE"]
        agsm_box_label = f"AGSM"
        agsm_stats_label = f"$\\mathrm{{\\mu}}$={measured.mean():.2f}, $\\mathrm{{\\sigma}}$={measured.std(ddof=0):.2f}"
        ax.hist(measured, bins=bins, density=True, histtype="step", lw=1.6, color=COLOR[name], label=agsm_box_label)
        gsm = model_results[f"{name}_gsm_error_RE"]
        gsm_box_label = f"GSM"
        gsm_stats_label = f"$\\mathrm{{\\mu}}$={gsm.mean():.2f}, $\\mathrm{{\\sigma}}$={gsm.std(ddof=0):.2f}"
        ax.hist(gsm, bins=bins, density=True, histtype="step", lw=1.6, color="0.3", label=gsm_box_label)
        ax.axvline(0, color="0.6", ls="--", lw=0.7)
        ax.set_xlabel(SIGNED_LABEL, fontsize=FS)
        ax.set(title=name.capitalize(), xlim=(-27,27))
        ax.legend(loc="upper left", fontsize=FS - 1)
        ax.text(0.98, 0.97, agsm_stats_label, transform=ax.transAxes, ha="right", va="top", fontsize=9, color=COLOR[name])
        ax.text(0.98, 0.89, gsm_stats_label, transform=ax.transAxes, ha="right", va="top", fontsize=9, color="0.3")
        ax.grid(alpha=0.3, which="both")
    ax1.set_ylabel("Frequency", fontsize=FS)
    for axis in fig.axes:
        axis.tick_params(which="both", labelsize=FS)
        # Add minor ticks between the major ticks
        axis.xaxis.set_minor_locator(MultipleLocator(5))
    if save_fig:
        fig.savefig(f"{fig_dir}fig5_signed_errors.pdf", dpi=600, bbox_inches="tight")
        ax.grid(alpha=0.3)
    return fig


def plot_absolute_errors(model_results, save_fig=False):
    # Figure 6. Absolute error histogram for each model
    FS = 14
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    max_error = max(model_results[f"{name}_agsm_error_RE"].abs().max() for name in MODELS)
    print(f"Maximum absolute AGSM error across all models: {max_error:.2f} R_E")
    
    for i, name in enumerate(MODELS):
        values = model_results[f"{name}_agsm_error_RE"].abs()
        ax.hist(values, bins=np.arange(0, 29), density=True,
                histtype="step", lw=1.6, color=COLOR[name])

        label = rf"{name.capitalize()}: μ={values.mean():.2f}, σ={values.std(ddof=0):.2f} $R_E$"
        ax.text(0.98, 0.97 - 0.07 * i, label, transform=ax.transAxes,
                ha="right", va="top", fontsize=FS+1, color=COLOR[name])

    ax.set_xlim(0, max_error + 2)
    ax.set_xlabel(ABS_LABEL, fontsize=FS)
    ax.set_ylabel("Frequency", fontsize=FS)
    ax.tick_params(which="both", labelsize=FS)
    ax.xaxis.set_minor_locator(MultipleLocator(2.5))
    ax.grid(alpha=0.3, which="both")
    if save_fig:
        fig.savefig(f"{fig_dir}fig6_absolute_errors.pdf", dpi=600, bbox_inches="tight")
    return fig


def plot_storm_errors(model_results, save_fig=False):
    # Figure 7. Comparison of model performances during disturbed and calm solar wind conditions
    # Storm list provided by Collado et al. (https://doi.org/10.1007/s11069-023-06241-1)
    FS = 11
    storms = pd.read_csv("local_data/Collado_et_al_storm_list.csv")
    storms["Start date"] = pd.to_datetime(storms["Start date"], utc=True)
    storms["End date"] = pd.to_datetime(storms["End date"], utc=True)
    disturbed = np.zeros(len(model_results), dtype=bool)
    for i in range(len(storms)):
        start = storms["Start date"].iloc[i]
        end = storms["End date"].iloc[i]
        during_storm = (model_results.index >= start) & (model_results.index <= end)
        disturbed[during_storm] = True

    n_disturbed = disturbed.sum()
    n_calm = len(model_results) - n_disturbed
    counts = f"Disturbed crossings: {n_disturbed}     Calm crossings: {n_calm}"
    print(counts)
    print("Absolute AGSM distance errors [R_E]")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, layout="constrained")
    for ax, name in [(ax1, "shue98"), (ax2, "lin10"), (ax3, "lu11")]:
        values = model_results[f"{name}_agsm_error_RE"].abs()
        disturbed_errors = values[disturbed]
        stats = f"Disturbed: $\\mathrm{{\\mu}}$={disturbed_errors.mean():.2f}, $\\mathrm{{\\sigma}}$={disturbed_errors.std(ddof=0):.2f} $R_E$"
        ax.hist(disturbed_errors, bins=np.arange(29), density=True, histtype="step",
                lw=1.6, color=COLOR[name],
                linestyle="-",
                alpha=1.0)
        ax.text(0.98, 0.97, stats, transform=ax.transAxes, ha="right", va="top", fontsize=11, color=COLOR[name])

        calm_errors = values[~disturbed]
        print(name.capitalize())
        print(f"  Disturbed: min = {disturbed_errors.min():.3f}, max = {disturbed_errors.max():.3f}")
        print(f"  Calm:      min = {calm_errors.min():.3f}, max = {calm_errors.max():.3f}")
        stats = f"Calm: $\\mathrm{{\\mu}}$={calm_errors.mean():.2f}, $\\mathrm{{\\sigma}}$={calm_errors.std(ddof=0):.2f} $R_E$"
        ax.hist(calm_errors, bins=np.arange(29), density=True, histtype="step",
                lw=1.6, color="#2A2A2A",
                linestyle="--",
                alpha=0.65)
        ax.text(0.98, 0.89, stats, transform=ax.transAxes, ha="right", va="top", fontsize=11, color="black")

        ax.set_title(name.capitalize())
        ax.grid(alpha=0.2)
        ax.set_yticks(np.arange(0, ax.get_ylim()[1] + 0.05, 0.05))
        ax.set_xlabel(ABS_LABEL, fontsize=FS)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.set_xlim(0, 23)
        ax.set_ylim(0, 0.24)
    ax1.set_ylabel("Frequency", fontsize=FS)
    
    for axis in fig.axes:
        axis.tick_params(which="both", labelsize=FS)
    if save_fig:
        fig.savefig(f"{fig_dir}fig7_storm_errors.pdf", dpi=600, bbox_inches="tight")
    
    
    return fig


def plot_error_vs_conditions(crossings_df, model_results, save_fig=False):
    #Figure 8. Comparison of model performances for different input solar wind conditions
    FS = 13
    
    bmin, bmax, db = -22, 20, 2
    vmin, vmax, dv = 250, 1050, 50
    pmin, pmax, dp = 0, 16, 1
    xmin, xmax, dx = 0, 23, 1
    
    bins_x = np.arange(xmin, xmax + dx, dx)
    speed_bins = np.arange(vmin, vmax + dv, dv)
    bz_bins = np.arange(bmin, bmax + db, db)
    pressure_bins = np.arange(pmin, pmax + dp, dp)
    
    fig, axes = plt.subplots(3, 3, sharex=True, sharey="row", figsize=(10, 8), layout="constrained")
    speed = -crossings_df["vx_gse[km/s]"].to_numpy()
    bz = crossings_df["bz_gsm[nT]"].to_numpy()
    pressure = crossings_df["pdyn[nPa]"].to_numpy()
    rows = [(speed, speed_bins), (bz, bz_bins), (pressure, pressure_bins)]
    def plot_model_column(col, model_name):
        errors = model_results[f"{model_name}_agsm_error_RE"].abs().to_numpy()
        max_error_index = errors.argmax()

        meshes = []
        for row, (driver, bins_y) in enumerate(rows):
            ax = axes[row, col]
            counts, _, _, mesh = ax.hist2d(errors, driver, bins=[bins_x, bins_y],
                                          cmin=1, cmap="plasma", norm=LogNorm(vmin=1),
                                          linewidth=0.01, edgecolor="#00000015")
            meshes.append(mesh)

            # Mark every bin tied for the highest count.
            i, j = np.where(counts == np.nanmax(counts))
            peak_x = (bins_x[i] + bins_x[i + 1]) / 2
            peak_y = (bins_y[j] + bins_y[j + 1]) / 2
            ax.plot(peak_x, peak_y, "kx", markersize=7, markeredgewidth=1.5)
            peak_labels = []
            for x, y in zip(peak_x, peak_y):
                if row == 0:
                    peak_labels.append(f"X: ({x:.2f}, {y:.1f})")
                else:
                    peak_labels.append(f"X: ({x:.2f}, {y:.2f})")
            peak_label = "\n".join(peak_labels)
            ax.text(0.97, 0.965, peak_label, transform=ax.transAxes, ha="right", va="top",
                    fontsize=FS - 1, bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                                               alpha=1, edgecolor="black"))

            # Outline the bin containing this model's largest error.
            error = errors[max_error_index]
            condition = driver[max_error_index]
            if bins_x[0] <= error <= bins_x[-1] and bins_y[0] <= condition <= bins_y[-1]:
                i = bins_x[1:-1].searchsorted(error, side="right")
                j = bins_y[1:-1].searchsorted(condition, side="right")
                width = bins_x[i + 1] - bins_x[i]
                height = bins_y[j + 1] - bins_y[j]
                ax.add_patch(Rectangle((bins_x[i], bins_y[j]), width, height, fill=False,
                                       edgecolor="red", linewidth=2, zorder=5))
            ax.xaxis.set_major_locator(MultipleLocator(5))
            ax.xaxis.set_minor_locator(MultipleLocator(1))

        axes[0, col].set_title(model_name.capitalize(), fontsize=FS)
        return meshes

    shue = plot_model_column(0, "shue98")
    lin = plot_model_column(1, "lin10")
    lu = plot_model_column(2, "lu11")

    axes[0, 0].set_ylabel(r"$|V_{X,GSM}|$ [km/s]", fontsize=FS - 1)
    axes[1, 0].set_ylabel(r"$B_{Z,GSM}$ [nT]", fontsize=FS - 1)
    axes[2, 0].set_ylabel(r"$P_{DYN}$ [nPa]", fontsize=FS - 1)
    axes[2, 1].set_xlabel(ABS_LABEL, fontsize=FS)
    axes[0, 0].set_xlim(xmin, xmax)
    axes[0, 0].set_ylim(vmin, vmax)
    axes[1, 0].set_ylim(bmin, bmax)
    axes[2, 0].set_ylim(pmin, pmax)

    meshes = shue + lin + lu
    max_count = max(mesh.get_array().max() for mesh in meshes)
    norm = LogNorm(vmin=1, vmax=max_count)
    for mesh in meshes:
        mesh.set_norm(norm)

    for row in range(3):
        colorbar = fig.colorbar(lu[row], ax=axes[row, :], pad=0.01, fraction=0.03)
        colorbar.set_label("Counts", fontsize=FS - 1)
    for axis in fig.axes:
        axis.tick_params(which="both", labelsize=FS)
    if save_fig:
        fig.savefig(f"{fig_dir}fig8_errors_vs_inputs.pdf", dpi=600, bbox_inches="tight")
    return fig


def plot_bz_comparison(save_fig=False):
    # Figure 9. Comparison of model performances for observed Bz and Bz = 0 nT
    FS = 11
    box_width, box_height = 0.3, 0.24  # Fractions of each panel
    box_bottom = 0.97 - box_height
    box_center_y = box_bottom + box_height / 2
    errors = pd.read_pickle(BZ_ZERO_ERROR_FILE)
    bins = np.arange(-28, 28)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, layout="constrained")
    for ax, name in [(ax1, "shue98"), (ax2, "lin10"), (ax3, "lu11")]:
        observed = errors[f"{name}_agsm_error_RE"]
        zero_bz = errors[f"{name}_agsm_bz0_error_RE"]
        ax.hist(observed, bins=bins, density=True, histtype="step", lw=1.6,
                color=COLOR[name], label=r"OMNI $B_z$")
        ax.hist(zero_bz, bins=bins, density=True, histtype="step", lw=1.6,
                color="black", label=r"$B_z=0$", alpha=0.6)
        stat, p = ks_2samp(observed, zero_bz)
        p_label = r"$p < 10^{-14}$" if p < 1e-14 else f"p={p:.2g}"
        # Draw matching boxes behind the legend and KS statistics.
        for left in (0.02, 0.98 - box_width):
            ax.add_patch(FancyBboxPatch((left, box_bottom), box_width, box_height,
                         transform=ax.transAxes, boxstyle="round,pad=0,rounding_size=0.015",
                         facecolor="white", edgecolor="0.7", zorder=3))
        ax.text(0.98 - box_width / 2, box_center_y, f"KS test\nD={stat:.2f}\n{p_label}",
                transform=ax.transAxes, ha="center", va="center", fontsize=FS, zorder=4)
        ax.axvline(0, color="0.6", ls="--", lw=0.7)
        ax.set_xlabel(SIGNED_LABEL, fontsize=FS)
        ax.set_title(name.capitalize(), fontsize=12)
        ax.legend(loc="center", bbox_to_anchor=(0.02 + box_width / 2, box_center_y),
                  fontsize=FS, frameon=False, borderpad=0, handlelength=1.5)
        ax.grid(alpha=0.3)
        ax.set_xlim(-24, 24)
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.xaxis.set_minor_locator(MultipleLocator(5))
    ax1.set_ylabel("Frequency", fontsize=FS)
    for axis in fig.axes:
        axis.tick_params(which="both", labelsize=FS)
    if save_fig:
        fig.savefig(f"{fig_dir}fig9_mp_model_comparison_bz0.pdf", dpi=600, bbox_inches="tight")
    return fig


def plot_landing_geometry(save_fig=False):
    # Figure 10. Example landing geometry
    # Note: Some of the labels found in the manuscript were added/edited in Adobe Illustrator
    FS = 11
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    test_angle = 55
    start = 60 * np.array([np.cos(np.deg2rad(test_angle)), np.sin(np.deg2rad(test_angle))])
    ax1.add_patch(Wedge((0, 0), 60, test_angle, test_angle + 180, color="#dff4da"))
    ax1.add_patch(Wedge((0, 0), 60, test_angle + 180, test_angle + 360, color="#f5e6e6"))
    ax1.add_patch(Circle((0, 0), 60, fill=False, ls="--"))
    mp_x, mp_y = xy_cut(shue98)
    ax1.plot(mp_x, mp_y, color="0.4", lw=0.8)
    bs_x, bs_y = jelinek12_2D()
    ax1.plot(bs_x, bs_y, color="0.6", lw=0.8, ls="--")
    ax1.plot([60, 0, start[0]], [0, 0, start[1]], color="black", lw=0.8)
    draw_earth(ax1)
    ax1.text(20, 10, r"$\mathrm{\lambda}$", fontsize=12)
    ax1.text(18, -37, "Lunar Night", ha="center", fontsize=11)
    ax1.text(-8, 50, "Lunar Day", ha="center", fontsize=11)
    ax1.set_xlim(65, -65)
    ax1.set_ylim(65, -65)
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$X_{GSE}$ [$R_E$]", fontsize=FS)
    ax1.set_ylabel(r"$Y_{GSE}$ [$R_E$]", fontsize=FS)

    lat = np.linspace(-np.pi / 2, np.pi / 2, 181)
    limb, height = np.cos(lat), np.sin(lat)
    terminator = np.cos(np.deg2rad(test_angle)) * limb
    ax2.fill_betweenx(height, -limb, terminator, color="#425966")
    ax2.fill_betweenx(height, terminator, limb, color="#fff1aa")
    for lon in [0, 30, 55, 90, 120, 150, 180]:
        meridian = np.cos(np.deg2rad(lon)) * limb
        if lon == test_angle:
            ax2.plot(meridian, height, color="#00ff22", lw=1.5, zorder=1)
        else:
            ax2.plot(meridian, height, color="0.2", lw=0.5)
    ax2.plot(terminator[len(lat)//2], 0, "kx", markersize=9)
    ax2.set_aspect("equal")
    ax2.set_title("Earth's Perspective of Moon")
    ax2.axis("off")
    for axis in fig.axes:
        axis.tick_params(which="both", labelsize=FS)
    if save_fig:
        fig.savefig(f"{fig_dir}fig10_landing_geometry.pdf", dpi=600, bbox_inches="tight")
    return fig


def plot_lunar_probability(save_fig=False):
    # Figure 11. Probability map of encountering the magnetotail or magnetosheath for a given landing longitude
    FS = 11
    moon = pd.read_pickle("local_data/lunar_ephem/2012_2025_moon_GSE_long.pkl")
    moon.index = pd.to_datetime(moon.index, utc=True)
    moon = moon.sort_index()
    moon = moon.loc["2014":"2025", ["x_gse", "y_gse"]]
    omni = pd.read_pickle(OMNI_MINUTE_2014_2025)
    omni = omni.sort_index()
    omni = omni.loc["2014":"2025"]

    moon = moon.resample("1h").mean().interpolate() # Interpolate to 1 hour cadence
    omni = omni.resample("1h").mean().interpolate()
    data = moon.join(omni[["pdyn[nPa]", "bz_gsm[nT]"]], how="inner")

    # Each hourly position belongs to at most one of the two regions.
    tail = []
    sheath = []
    for _, hour in data.iterrows():
        position = (hour["x_gse"], hour["y_gse"])
        mp_x, mp_y = shue98(hour["pdyn[nPa]"], hour["bz_gsm[nT]"], xy=True)
        bs_x, bs_y = jelinek12_2D(hour["pdyn[nPa]"])
        mp = PolygonPath(np.column_stack((mp_x, mp_y)))
        bs = PolygonPath(np.column_stack((bs_x, bs_y)))
        inside_mp = mp.contains_point(position)
        tail.append(inside_mp)
        if inside_mp:
            sheath.append(False)
        else:
            sheath.append(bs.contains_point(position))

    longitude = np.degrees(np.arctan2(data.y_gse, data.x_gse)) % 360
    centers = np.arange(360) + 0.5
    bins = pd.cut(longitude, np.arange(361), labels=centers, include_lowest=True)
    regions = pd.DataFrame({"Magnetotail": tail, "Magnetosheath": sheath}, index=data.index)
    # The mean of True/False observations is the fraction of hours inside.
    by_longitude = regions.groupby(bins, observed=False)
    probability = by_longitude.mean()
    probability = probability.fillna(0)

    # Shift each landing longitude by 0–180 degrees over a 15-day half orbit.
    offsets = np.arange(181)
    days = offsets * 15 / 180
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, sharey=True, layout="constrained")
    for ax, region in [(ax1, "Magnetotail"), (ax2, "Magnetosheath")]:
        frequency = probability[region].to_numpy()
        values = np.zeros((len(offsets), 360))
        for offset in offsets:
            for landing_longitude in range(360):
                orbit_longitude = (landing_longitude + offset) % 360
                values[offset, landing_longitude] = frequency[orbit_longitude]
        mesh = ax.pcolormesh(centers, days, values, shading="nearest", cmap="plasma", vmin=0, vmax=1)
        contours = ax.contour(centers, days, values, levels=[0.5], colors="white", linewidths=0.8, linestyles="--")
        positions = [line[len(line)//2] for line in contours.allsegs[0] if len(line)]
        labels = ax.clabel(contours, fmt="%.1f", fontsize=8, colors="black", manual=positions)
        for label in labels:
            label.set_bbox(dict(facecolor="white", edgecolor="none", pad=1))
        colorbar = fig.colorbar(mesh, ax=ax)
        colorbar.set_label(f"Probability\n(inside {region.lower()})", fontsize=FS)
        ax.set_ylabel("Time since landing [days]", fontsize=FS)
        ax.set(ylim=(0, 15), xlim=(0, 360))
    for lon, phase in [(0, "New\nMoon"), (90, "First\nQuarter"), (180, "Full\nMoon"), (270, "Last\nQuarter")]:
        ax2.text(lon + 2, 14.6, phase, color="white", fontsize=10, va="top")
    ax2.set_xlabel("Landing longitude [degrees]", fontsize=FS)
    for axis in fig.axes:
        axis.tick_params(which="both", labelsize=FS)
    if save_fig:
        fig.savefig(f"{fig_dir}fig11_lunar_probability.pdf", dpi=600, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    save_plots = False
    fig_dir = 'figures/'
    print_error_statistics(crossings_df.join(model_results))
    # plot_magnetopause_comparison(save_fig=save_plots) # Figure 1
    # plot_example_crossing(save_fig=save_plots) # Figure 2 requires the local THEMIS cache
    # plot_solar_wind_plasma_parameters(crossings_df, save_fig=save_plots) # Figure 3
    # plot_crossing_spatial_distribution(crossings_df, save_fig=save_plots) # Figure 4
    # plot_signed_errors(model_results, save_fig=save_plots) # Figure 5
    # plot_absolute_errors(model_results, save_fig=save_plots) # Figure 6
    # plot_storm_errors(model_results, save_fig=save_plots) # Figure 7
    # plot_error_vs_conditions(crossings_df,model_results, save_fig=save_plots) # Figure 8
    # plot_bz_comparison(save_fig=save_plots) # Figure 9
    # plot_landing_geometry(save_fig=save_plots) # Figure 10
    # plot_lunar_probability(save_fig=save_plots) # Figure 11
    plt.show()
