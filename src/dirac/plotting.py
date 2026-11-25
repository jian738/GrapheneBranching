"""Figure style and the Phase 2 figures (one source of truth for every script's look).

Color by the job it does (dataviz method, reference palette): V has a sign → diverging blue ↔ red with a gray
midpoint; |ψ|² and fluence are magnitudes → one blue ramp, light → dark; the ε values are ordered → an ordinal
blue ramp (steps 250/400/500/600/700: monotone lightness, adjacent ΔL ≥ 0.094, light end 2.06:1 on the surface;
computed in Python because the palette validator needs node, which is not installed).
Uses matplotlib Figure objects directly (no pyplot), so no GUI backend is needed.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, TwoSlopeNorm
from matplotlib.figure import Figure

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES_1 = "#2a78d6"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # steps 100…700 (even)
ORDINAL_RAMP = ["#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]                     # steps 250…700
DIVERGING = ["#2a78d6", "#f0efec", "#e34948"]                                             # blue, neutral, red

DPI = 150
LINE = 2 * 72 / DPI      # 2 px line in points
HAIRLINE = 1 * 72 / DPI  # 1 px
MARKER = 9 * 72 / DPI    # ≥ 8 px marker diameter

STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.linewidth": HAIRLINE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": HAIRLINE, "grid.linestyle": "-",
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "lines.linewidth": LINE, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": DPI,
}


def _figure(**kwargs) -> Figure:
    """A Figure with the project style applied (rc values are read when artists are created)."""
    import matplotlib as mpl

    with mpl.rc_context(STYLE):
        return Figure(**kwargs)


def sequential_cmap() -> LinearSegmentedColormap:
    """One-hue magnitude ramp: the chart surface (zero recedes) through blue steps 100…700."""
    return LinearSegmentedColormap.from_list("blue_seq", [SURFACE] + BLUE_RAMP)


def diverging_cmap() -> LinearSegmentedColormap:
    """Blue ↔ red with a neutral gray midpoint, equal arms.

    N = 257 (odd) so one lookup entry sits exactly at 0.5: with the default 256, V = 0 renders faintly red.
    """
    return LinearSegmentedColormap.from_list("blue_red", DIVERGING, N=257)


def ordinal_colors(n: int) -> list[str]:
    """n colors from the validated 5-step ordinal ramp, light → dark; ValueError for n > 5 (not validated)."""
    if not 1 <= n <= len(ORDINAL_RAMP):
        raise ValueError(f"ordinal ramp is validated for 1..{len(ORDINAL_RAMP)} classes, got {n}")
    idx = np.round(np.linspace(0, len(ORDINAL_RAMP) - 1, n)).astype(int) if n > 1 else [len(ORDINAL_RAMP) - 1]
    return [ORDINAL_RAMP[i] for i in idx]


def _colorbar_spacer(fig, ax):
    """Reserve the same right-hand slot a colorbar takes, invisibly, so line panels align with the maps."""
    from matplotlib.cm import ScalarMappable

    cb = fig.colorbar(ScalarMappable(), ax=ax, fraction=0.025, pad=0.01)
    cb.ax.set_visible(False)


def _map(fig, ax, field, x_lam, y_lam, cmap, norm, label):
    """Image of a (ny, nx) field with x, y in wavelengths and a slim colorbar. The image fills the panel width
    (aspect 'auto') so all panels share one x axis; the figure's height ratios keep it close to 1:1."""
    import matplotlib as mpl

    with mpl.rc_context(STYLE):
        im = ax.imshow(field, origin="lower", extent=(x_lam[0], x_lam[-1], y_lam[0], y_lam[-1]),
                       cmap=cmap, norm=norm, interpolation="nearest", aspect="auto")
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=7)
        cb.set_label(label, color=INK_2, fontsize=8)
        ax.set_ylabel("y / λ")


def plot_branching(result: dict, cfg: dict, d_c: float) -> Figure:
    """Five panels for one run: V, last |ψ|² snapshot, fluence, SI(x), transverse entropy S(x).

    In: result from build.run_branching, its config, d_c (first-caustic distance, code units, may be NaN).
    Intensities use a √ color scale clipped at the 99.5th percentile so faint branches stay visible.
    """
    import matplotlib as mpl

    lam = 2 * np.pi / cfg["physics"]["k0"]
    x_lam, y_lam = result["x"] / lam, result["y"] / lam
    d, an = cfg["disorder"], cfg["analysis"]
    fig = _figure(figsize=(10, 13.4), layout="constrained")
    with mpl.rc_context(STYLE):
        # Maps are Lx × Ly; with ~8.5 in of panel width these ratios give them roughly their true aspect.
        axes = fig.subplots(5, 1, sharex=True, height_ratios=[1, 1, 1, 0.62, 0.62])
        vmax = np.max(np.abs(result["V"])) or 1.0
        _map(fig, axes[0], result["V"] / cfg["physics"]["k0"], x_lam, y_lam, diverging_cmap(),
             TwoSlopeNorm(0.0, -vmax, vmax), "V / E")
        axes[0].set_title(f"Potential: ε = V_rms/E = {result['eps']:g}, ξ = {d['xi'] / lam:g} λ, seed {result['seed']}")
        step = max(result["frames"]) if result["frames"] else None
        if step is not None:
            frame = result["frames"][step]
            _map(fig, axes[1], frame, x_lam, y_lam, sequential_cmap(),
                 PowerNorm(0.5, 0.0, np.percentile(frame, 99.5)), "|ψ|²  (√ scale)")
            axes[1].set_title(f"|ψ|² at t = {step * result['dt'] / lam:.0f} λ/v_F")
        fl = result["fluence"]
        _map(fig, axes[2], fl, x_lam, y_lam, sequential_cmap(), PowerNorm(0.5, 0.0, np.percentile(fl, 99.5)),
             "fluence  (√ scale)")
        axes[2].set_title("Fluence Σ|ψ|² dt (stationary flow pattern)")
        window = (result["x"] >= d["x_on"] - 2 * lam) & (result["x"] <= an["x_max"])
        # Explanations go in the titles, not inside the plot: SI curves are spiky and in-plot text collides.
        peak = (f"first caustic (dot) d_c = {d_c / lam:.1f} λ after onset" if np.isfinite(d_c)
                else "no SI peak inside the window: domain too short?")
        for ax, key, title, ref in (
            (axes[3], "si", f"Scintillation index SI(x) across y; {peak}; gray: SI = 1 (speckle), disorder onset",
             1.0),
            (axes[4], "entropy", "Transverse entropy S(x) of the fluence; gray: ln n_y (uniform), disorder onset",
             np.log(fl.shape[0])),
        ):
            ax.plot(x_lam[window], result[key][window], color=SERIES_1)
            ax.axhline(ref, color=MUTED, lw=HAIRLINE)
            ax.axvline(d["x_on"] / lam, color=MUTED, lw=HAIRLINE)
            _colorbar_spacer(fig, ax)
            ax.set_title(title)
        if np.isfinite(d_c):
            xp = (d["x_on"] + d_c) / lam
            yp = np.interp(xp, x_lam, result["si"])
            axes[3].plot([xp], [yp], "o", ms=MARKER, color=SERIES_1, mec=SURFACE, mew=LINE, zorder=3)
        axes[4].set_xlabel("x / λ")
    return fig


def _plain_log_ticks(ax, xs, ys) -> None:
    """Label log axes with plain numbers: x ticks at the ε values, y ticks at round values in the data range."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    ax.xaxis.set_major_locator(FixedLocator(xs))
    ys = np.asarray(ys)
    if ys.size:
        nice = np.array([1, 1.5, 2, 3, 4, 5, 6, 8]) * 10.0 ** np.arange(0, 4)[:, None]
        nice = np.sort(nice.ravel())
        inside = nice[(nice >= ys.min() / 1.15) & (nice <= ys.max() * 1.15)]
        ax.yaxis.set_major_locator(FixedLocator(inside if inside.size >= 2 else nice))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())


def plot_onset(x, si_mean, eps, fit: dict, cfg: dict) -> Figure:
    """Seed-averaged SI(x) for each ε (ordinal ramp) and the log–log onset fit with the −2/3 reference.

    In: x (nx,), si_mean (n_eps, nx) seed-averaged SI, eps (n_eps,), fit from diagnostics.onset_exponent.
    """
    import matplotlib as mpl

    lam = 2 * np.pi / cfg["physics"]["k0"]
    d, an = cfg["disorder"], cfg["analysis"]
    eps = np.asarray(eps, float)
    colors = ordinal_colors(eps.size)
    fig = _figure(figsize=(10, 4.2), layout="constrained")
    with mpl.rc_context(STYLE):
        ax1, ax2 = fig.subplots(1, 2, width_ratios=[1.6, 1])
        window = (x >= d["x_on"]) & (x <= an["x_max"])
        dist = (x[window] - d["x_on"]) / lam
        for e, (ep, c) in enumerate(zip(eps, colors)):
            ax1.plot(dist, si_mean[e][window], color=c, label=f"ε = {ep:g}")
            dc = fit["d_c"][e]
            if np.isfinite(dc):
                ax1.plot([dc / lam], [np.interp(dc / lam, dist, si_mean[e][window])], "o", ms=MARKER, color=c,
                         mec=SURFACE, mew=LINE)
        ax1.axhline(1.0, color=MUTED, lw=HAIRLINE)
        ax1.set_xlabel("distance into the disorder / λ")
        ax1.set_ylabel("SI, mean over seeds")
        ax1.set_title(f"Scintillation index; dots mark d_c ({an.get('estimator', 'peak')} estimator)")
        ax1.legend(loc="upper right")
        ok = np.isfinite(fit["d_c"])
        ax2.loglog(eps[ok], fit["d_c"][ok] / lam, "o", ms=MARKER, color=SERIES_1, mec=SURFACE, mew=LINE,
                   label="measured d_c", zorder=3)
        grid_eps = np.geomspace(eps.min(), eps.max(), 50)
        if np.isfinite(fit["slope"]):
            ax2.loglog(grid_eps, np.exp(fit["intercept"]) * grid_eps ** fit["slope"] / lam, color=SERIES_1,
                       label="least-squares fit")
            anchor = np.exp(np.mean(np.log(fit["d_c"][ok] / lam)))  # reference through the data's geometric mean
            e0 = np.exp(np.mean(np.log(eps[ok])))
            ax2.loglog(grid_eps, anchor * (grid_eps / e0) ** (-2 / 3), color=MUTED, lw=HAIRLINE,
                       label="slope −2/3 (Kaplan; Mattheakis et al.)")
            lo, hi = fit["ci95"]
            ax2.set_title(f"Onset: slope {fit['slope']:.2f}, 95% CI [{lo:.2f}, {hi:.2f}]".replace("-", "−"))
        else:
            ax2.set_title("Onset: fit not possible (missing d_c)")
        ax2.set_xlabel("ε = V_rms / E")
        ax2.set_ylabel("d_c / λ")
        _plain_log_ticks(ax2, eps, fit["d_c"][ok] / lam)
        ax2.legend(loc="lower left")
    return fig


def plot_collapse(x, si_mean, eps, d_c, cfg: dict, residual: float) -> Figure:
    """Seed-averaged SI against (x − onset)/d_c(ε): curves that lie on one line mean the shape only stretches with d_c.

    In: x (nx,), si_mean (n_eps, nx), eps (n_eps,), d_c (n_eps,) in code units, residual from collapse_residual.
    """
    import matplotlib as mpl

    from .diagnostics import collapse_residual

    out = collapse_residual(x, si_mean, d_c, cfg["disorder"]["x_on"])
    colors = ordinal_colors(len(eps))
    fig = _figure(figsize=(6.4, 4.2), layout="constrained")
    with mpl.rc_context(STYLE):
        ax = fig.subplots()
        for e, (ep, c) in enumerate(zip(eps, colors)):
            ax.plot(out["u"], out["curves"][e], color=c, label=f"ε = {ep:g}")
        ax.axhline(1.0, color=MUTED, lw=HAIRLINE)
        ax.set_xlabel("distance into the disorder / d_c(ε)")
        ax.set_ylabel("SI, mean over seeds")
        ax.set_title(f"Collapse test: residual {residual:.3f} (0 = one shape)")
        ax.legend(loc="upper right")
    return fig


def plot_field_sweep(beta, kept, flipped, clean, cfg: dict, floor: float = 1e-16) -> Figure:
    """1 − F against β = B w / k0 on log axes: kept B, flipped B, and the clean (V = 0) kept curve.

    In: beta (n,) > 0; kept (n, n_seeds) and flipped (n, n_seeds) hold 1 − F per seed; clean (n,) is 1 − F without
    disorder (NaN to omit). Kept shows the seed mean with a 95% bootstrap interval; flipped shows |1 − F|, clamped at
    `floor` so round-off values (which can be ≤ 0) stay on a log axis. The 1e-10 echo criterion is a hairline.
    """
    import matplotlib as mpl

    from .diagnostics import bootstrap_ci

    beta = np.asarray(beta, float)
    fig = _figure(figsize=(6.6, 4.4), layout="constrained")
    with mpl.rc_context(STYLE):
        ax = fig.subplots()
        mean = np.mean(kept, axis=1)
        ci = np.array([bootstrap_ci(row, np.mean, n_boot=2000, seed=0) for row in np.asarray(kept)])
        ax.fill_between(beta, ci[:, 0], ci[:, 1], color=SERIES_1, alpha=0.18, lw=0)
        ax.plot(beta, mean, "-o", color=SERIES_1, lw=LINE, ms=MARKER, mec=SURFACE, mew=LINE, label="B kept (mean, 95% CI)")
        fl = np.maximum(np.mean(np.abs(flipped), axis=1), floor)
        ax.plot(beta, fl, "-s", color=INK_2, lw=LINE, ms=MARKER, mec=SURFACE, mew=LINE, label="B flipped (|1 − F|)")
        clean = np.asarray(clean, float)
        ok = np.isfinite(clean)
        if ok.any():
            ax.plot(beta[ok], np.maximum(clean[ok], floor), "--^", color=MUTED, lw=LINE, ms=MARKER, mec=SURFACE,
                    mew=LINE, label="B kept, no disorder")
        ax.axhline(1e-10, color=MUTED, lw=HAIRLINE)
        ax.annotate("1e-10 criterion", (beta[0], 1e-10), textcoords="offset points", xytext=(2, 3), color=MUTED, fontsize=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("β = B w / k0 = strip width / cyclotron radius")
        ax.set_ylabel("1 − F")
        ax.set_title(f"Echo fidelity loss, ε = {cfg['disorder']['eps']:g}", loc="left")
        ax.legend(loc="lower right")
    return fig
