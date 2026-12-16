# Compare signed magnetopause distances for the catalogued THEMIS-ARTEMIS crossings
import numpy as np  
import pandas as pd  
from tqdm import tqdm  
# Local imports
from boundary_models import shue98, lin10, lu11

CROSSINGS_LIST = "local_data/THEMIS-ARTEMIS-P1_MP_crossings_list.pkl"
ERROR_FILE = "local_data/model_errors/{}_distance_errors.pkl"
MODELS = {"shue98": shue98, "lin10": lin10, "lu11": lu11}

def compute_signed_distances(df, model_func, frame="agsm"):
    distances = []
    label = f"{model_func.__name__} {frame.upper()}"

    for _, row in tqdm(df.iterrows(), total=len(df), desc=label, unit="crossing"):
        pdyn = row["pdyn[nPa]"]
        bz = row["bz_gsm[nT]"]

        x_sc = row[f"x_{frame}[Re]"]
        y_sc = row[f"y_{frame}[Re]"]
        z_sc = row[f"z_{frame}[Re]"]
        rho_sc = np.sqrt(y_sc**2 + z_sc**2)

        if model_func is lin10:
            # Additional Lin10 inputs
            bx = row["bx_gsm[nT]"]
            by = row["by_gsm[nT]"]
            tilt = row["dipole_tilt[deg]"]

            # Lin10 azimuth measured from +Y toward +Z
            phi_sc = np.degrees(np.arctan2(z_sc, y_sc)) % 360

            # Full magnetopause surface
            x_mp, y_mp, z_mp = lin10(pdyn, bx, by, bz, tilt)

            # Slice to get signed distance
            x_slice, y_slice, z_slice = lin10(pdyn, bx, by, bz, tilt,
                start_theta=90, end_theta=179.75, start_phi=phi_sc, end_phi=phi_sc)

        else:
            # Shue98 and Lu11 azimuth measured from +Z toward +Y
            phi_sc = np.degrees(np.arctan2(y_sc, z_sc)) % 360

            # Full magnetopause surface
            x_mp, y_mp, z_mp = model_func(pdyn, bz)

            # Magnetopause slice at spacecraft azimuth
            x_slice, y_slice, z_slice = model_func(pdyn, bz,
                start_theta=90, end_theta=179.75, start_phi=phi_sc, end_phi=phi_sc)

        # Calculate minimum Euclidean distance to the magnetopause
        dx = x_mp - x_sc
        dy = y_mp - y_sc
        dz = z_mp - z_sc
        dists = np.sqrt(dx**2 + dy**2 + dz**2)
        min_dist = np.min(dists)

        # Extract the single azimuthal slice
        x_slice = x_slice[:, 0]
        y_slice = y_slice[:, 0]
        z_slice = z_slice[:, 0]

        # Calculate magnetotail radius along the slice
        rho_slice = np.sqrt(y_slice**2 + z_slice**2)

        # Interpolate magnetotail radius at spacecraft X position
        rho_mp = np.interp(x_sc, x_slice[::-1], rho_slice[::-1],
                           left=np.nan, right=np.nan)

        # Positive if spacecraft is closer to the tail axis than predicted
        sign = np.sign(rho_mp - rho_sc)
        distances.append(sign * min_dist)

    return np.array(distances)

if __name__ == "__main__":  # Run the comparisons only when this script is launched directly
    crossings = pd.read_pickle(CROSSINGS_LIST)  # Load crossing list
    shue98_errors = pd.DataFrame(index=crossings.index) 
    lin10_errors = pd.DataFrame(index=crossings.index) 
    lu11_errors = pd.DataFrame(index=crossings.index)

    for frame in ("gsm", "agsm"):
        column = f"{frame}_error_RE"
        shue98_errors[column] = compute_signed_distances(crossings, shue98, frame)
        lin10_errors[column] = compute_signed_distances(crossings, lin10, frame)
        lu11_errors[column] = compute_signed_distances(crossings, lu11, frame)
    
    shue98_errors.to_pickle(ERROR_FILE.format("shue98"))  
    lin10_errors.to_pickle(ERROR_FILE.format("lin10"))    
    lu11_errors.to_pickle(ERROR_FILE.format("lu11"))      
