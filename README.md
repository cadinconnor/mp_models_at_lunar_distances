# Magnetopause models at lunar distances

This repository compares the Shue98, Lin10 and Lu11 magnetopause models using 663 THEMIS-ARTEMIS P1 crossings. The supplied error files let you reproduce the figures without rerunning the models.

## Plot the saved results

Run commands from the repository directory. Install the Python packages with

```bash
python -m pip install numpy pandas matplotlib scipy tqdm pyspedas pytz
```

Open `plotting.py` and comment out any figures you want to skip at the bottom of the file. **Figure 2 requires locally cached THEMIS-B ESA and FGM data for February 4–5, 2012.** If you do not have those files, comment out the `plot_example_crossing` call.

```bash
python plotting.py
```

Set `save_plots = True` to save PDFs in `figures/`. Create that folder first if it is missing. Uncomment the `print_error_statistics` call to print solar wind statistics, model errors and the percentage of absolute errors at or above 5, 10 and 15 Earth radii.

## Repository guide

- `local_data/` contains the crossing list, OMNI solar wind data, lunar positions, storm intervals and model results.
- `boundary_models.py` defines the magnetopause surfaces (`shue98`, `lin10`, `lu11`, `chao02`) and the bow shock in the XY plane (`jelinek12_2D`). Chao02 appears only in the boundary comparison.
- `draw_celestial_bodies.py` loads lunar positions with `get_moon_coord` and draws Earth and the Moon with `draw_earth` and `draw_moon`.
- `mp_eval_main.py` uses `compute_signed_distances` to find the distance from each crossing to the nearest model grid point in GSM and aberrated GSM (AGSM). A positive error means the crossing was closer to the magnetotail axis than predicted at the same X position and azimuth. Distances are in Earth radii.
- `compare_bz_inputs.py` reuses the saved AGSM errors and repeats the calculation with the solar wind magnetic field component Bz set to zero.
- `plotting.py` reads the saved results and produces the manuscript figures. Its `xy_cut` function extracts the model curves for Figure 1.

| Figure | Function | Description |
|---|---|---|
| 1 | `plot_magnetopause_comparison` | Model boundaries and an example lunar orbit |
| 2 | `plot_example_crossing` | Plasma and magnetic field measurements during an example crossing |
| 3 | `plot_solar_wind_plasma_parameters` | Solar wind conditions at crossings compared with the full OMNI sample |
| 4 | `plot_crossing_spatial_distribution` | Crossing locations in the AGSM XY and XZ planes |
| 5 | `plot_signed_errors` | Signed errors in GSM and AGSM |
| 6 | `plot_absolute_errors` | Absolute AGSM errors for each model |
| 7 | `plot_storm_errors` | Errors during calm and disturbed periods |
| 8 | `plot_error_vs_conditions` | Errors versus solar wind speed, Bz and dynamic pressure |
| 9 | `plot_bz_comparison` | AGSM errors with observed Bz and with Bz set to zero |
| 10 | `plot_landing_geometry` | Lunar landing geometry and illumination |
| 11 | `plot_lunar_probability` | Magnetotail and magnetosheath probabilities by landing longitude and lunar phase |

## Recalculate the model errors (optional)

These steps overwrite the corresponding saved results. Keep a copy of the supplied files if you want to compare runs.

1. Run `python mp_eval_main.py`. This writes `shue98_distance_errors.pkl`, `lin10_distance_errors.pkl` and `lu11_distance_errors.pkl` to `local_data/model_errors/`. Each file contains signed GSM and AGSM errors indexed by crossing time.
2. For Figure 9, make sure `BZ_ZERO_ERROR_FILE` in `compare_bz_inputs.py` matches the path used by `plotting.py`, `local_data/model_errors/agsm_bz_comparison.pkl`. Run `python compare_bz_inputs.py` after the first step finishes.
3. Run `python plotting.py` to view the updated results.
