**Magnetopause Model Performances at Lunar Distances**
This repository compares the Shue98, Lin10 and Lu11 magnetopause models using 663 THEMIS-ARTEMIS P1 crossings. Error files are provided but can be regenerated using mp_eval_main.py and compare_bz_inputs.py.

Required packages: numpy, pandas, matplotlib, scipy, pyspedas, tqdm (if you want a progress bar)

Run commands from the repository directory

'plotting.py'
    - Comment out any figures you want to skip at the bottom of the file. **'plot_example_crossing' for Figure 2 requires locally cached THEMIS-B ESA and FGM data for February 4–5, 2012. If you do not have these files, change no_update keyword to False in lines 123 and 125. Otherwise, simply comment out the 'plot_example_crossing' call.** 
    
    
    - Set 'save_plots = True' to save PDFs in 'figures/'
    
    - Uncomment the 'print_error_statistics' call to print statistics on solar wind inputs and model performances

'local_data/'
    - Contains the crossing list, OMNI solar wind data, lunar positions, storm intervals and model results.

'boundary_models.py'
    - Defines the magnetopause surfaces ('shue98', 'lin10', 'lu11', 'chao02') and the bow shock in the XY plane ('jelinek12_2D'). Chao02 appears only in the boundary comparison.

'draw_celestial_bodies.py'
    - Loads lunar positions with 'get_moon_coord'; draws Earth and Moon with 'draw_earth' and 'draw_moon'.

'mp_eval_main.py'
    - Uses 'compute_signed_distances' to find the distance from each crossing to the nearest model grid point in GSM and aberrated GSM (AGSM) coordinates. A positive error means the crossing was closer to the magnetotail axis than predicted. Distances are in Earth radii.

'compare_bz_inputs.py'
    - Reuses the saved AGSM errors and repeats the calculation with the solar wind magnetic field Bz component set to zero.

'plotting.py'
    - Reads the saved results and produces the manuscript figures
