from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Wedge

MOON_EPHEM_DIR = "local_data/lunar_ephem/"
R_MOON_RE = 1737.0 / 6371.0

def _to_ephem_timestamp(value):
    """Convert a timestamp to timezone-naive UTC for matching the CSV index."""
    timestamp = pd.Timestamp(value)
    if timestamp.tz is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp

def _parse_trange(trange):
    """Return start, end, and whether the request is a single time."""
    if pd.api.types.is_scalar(trange):
        start = end = _to_ephem_timestamp(trange)
        return start, end, True

    values = list(trange)
    if len(values) == 1:
        start = end = _to_ephem_timestamp(values[0])
        return start, end, True
    if len(values) == 2:
        start, end = map(_to_ephem_timestamp, values)
        if start > end:
            raise ValueError("Start time must be before or equal to end time.")
        return start, end, start == end

    raise ValueError("trange must be a timestamp or a one- or two-element sequence.")

def _load_moon_ephem_for_range(start, end, ephem_dir=MOON_EPHEM_DIR):
    """Load and combine the annual ephemeris files needed for [start, end]."""
    ephem_dir = Path(ephem_dir)
    yearly_data = []

    for year in range(start.year, end.year + 1):
        filepath = ephem_dir / f"{year}_moon_GSE_GSM.pkl"
        if not filepath.exists():
            raise FileNotFoundError(f"Moon ephemeris file not found: {filepath}")

        df = pd.read_pickle(filepath.with_suffix(".pkl"))
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
        df.index.name = "Time"
        yearly_data.append(df)

    ephem = pd.concat(yearly_data).sort_index()
    ephem = ephem.loc[~ephem.index.duplicated(keep="first")]

    if ephem.empty:
        raise ValueError("The loaded Moon ephemeris contains no records.")
    return ephem

def get_moon_coord(trange, coord_system="gse", resample_rule="1d", ephem_dir=MOON_EPHEM_DIR):
    """
    Get Moon coordinates in Earth radii.

    A scalar timestamp returns one interpolated [x, y, z] row. A [start, end]
    range returns coordinates sampled at resample_rule, including both endpoints.
    """
    coord_system = coord_system.lower()
    if coord_system not in {"gse", "gsm"}:
        raise ValueError("coord_system must be 'gse' or 'gsm'.")

    start, end, is_single_time = _parse_trange(trange)
    ephem = _load_moon_ephem_for_range(start, end, ephem_dir)
    columns = [f"{axis}_{coord_system}" for axis in ("x", "y", "z")]

    missing = [column for column in columns if column not in ephem.columns]
    if missing:
        raise KeyError(f"Ephemeris is missing columns: {missing}")

    if start < ephem.index[0] or end > ephem.index[-1]:
        raise ValueError(
            f"Requested interval {start} to {end} is outside the loaded "
            f"ephemeris coverage ({ephem.index[0]} to {ephem.index[-1]})."
        )

    if is_single_time:
        target = pd.DatetimeIndex([start])
    else:
        try:
            target = pd.date_range(start=start, end=end, freq=resample_rule)
        except ValueError as exc:
            raise ValueError(f"Invalid resample_rule: {resample_rule!r}") from exc
        target = target.union(pd.DatetimeIndex([start, end])).sort_values()

    expanded_index = ephem.index.union(target).sort_values()
    interpolated = (
        ephem[columns]
        .reindex(expanded_index)
        .interpolate(method="time", limit_area="inside")
        .reindex(target)
    )
    return interpolated.to_numpy(dtype=float)

def draw_earth(ax, radius=1, color="black", zorder=1):
    """Draw a schematic half-lit Earth centered at the origin."""
    ax.add_patch(Wedge((0, 0), radius, 270, 90, facecolor="white", edgecolor="none", zorder=zorder))
    ax.add_patch(Wedge((0, 0), radius, 90, 270, facecolor="black", edgecolor="none", zorder=zorder))
    ax.add_patch(Circle((0, 0), radius, facecolor="none", edgecolor=color, zorder=zorder + 0.1))
    return ax

def draw_moon(ax, trange, coord_system="gse", resample_rule="1h", color="grey", zorder=2,
              line_kwargs=None, circle_kwargs=None, ephem_dir=MOON_EPHEM_DIR, **plot_kwargs):
    """Draw the Moon at one time or plot its trajectory over a time range."""
    coords = get_moon_coord(trange, coord_system, resample_rule, ephem_dir)
    if coords.size == 0:
        raise ValueError("No Moon ephemeris coordinates are available.")

    line_options = {"color": color, "linestyle": "--", "zorder": zorder}
    line_options.update(plot_kwargs)
    if line_kwargs is not None:
        line_options.update(line_kwargs)

    circle_options = {"edgecolor": color, "facecolor": color, "zorder": zorder}
    circle_options.update(plot_kwargs)
    if circle_kwargs is not None:
        circle_options.update(circle_kwargs)

    x, y = coords[:, 0], coords[:, 1]
    if len(coords) == 1:
        ax.add_patch(Circle((x[0], y[0]), radius=R_MOON_RE, **circle_options))
    else:
        ax.plot(x, y, **line_options)
    return ax

