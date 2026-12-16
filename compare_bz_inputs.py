# Compare AGSM signed distances using observed Bz and Bz = 0 nT; save results to pkl files
import pandas as pd
# Local imports
from boundary_models import shue98, lin10, lu11
from mp_eval_main import compute_signed_distances

CROSSINGS_LIST = "local_data/THEMIS-ARTEMIS-P1_MP_crossings_list.pkl"
ERROR_FILE = "local_data/model_errors/{}_distance_errors.pkl"
BZ_ZERO_ERROR_FILE = "local_data/model_errors/agsm_bz_comparison.pkl"
MODELS = {"shue98": shue98, "lin10": lin10, "lu11": lu11}

if __name__ == "__main__":
    zero_bz = pd.read_pickle(CROSSINGS_LIST)
    zero_bz["bz_gsm[nT]"] = 0.0 # Set Bz to zero

    zero_bz_errors = pd.DataFrame(index=zero_bz.index)

    for name, model in MODELS.items():
        # Load previously calculated AGSM errors
        model_errors = pd.read_pickle(ERROR_FILE.format(name))
        zero_bz_errors[f"{name}_agsm_error_RE"] = model_errors["agsm_error_RE"]

        # Calculate AGSM errors with Bz artificially set to zero
        zero_bz_errors[f"{name}_agsm_bz0_error_RE"] = compute_signed_distances(zero_bz, model)

    zero_bz_errors.to_pickle(BZ_ZERO_ERROR_FILE)
