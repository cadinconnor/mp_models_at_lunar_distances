# Shue98, Chao02, Lin10, and Lu11 magnetopause boundary models, and Jelinek12 bow shock model
import numpy as np

START_THETA_DEG = 0
END_THETA_DEG = 179.75
START_PHI_DEG = 0
END_PHI_DEG = 360
THETA_RESOLUTION_DEG = 0.25
PHI_RESOLUTION_DEG = 0.25
NUM_THETA_POINTS = int(np.ceil((END_THETA_DEG - START_THETA_DEG) / THETA_RESOLUTION_DEG)) + 1
NUM_PHI_POINTS = int(np.ceil((END_PHI_DEG - START_PHI_DEG) / PHI_RESOLUTION_DEG)) + 1

# Shue et al. (1998) magnetopause model
def shue98(pdyn=2.0, bz=-0.1,
           start_theta=START_THETA_DEG, end_theta=END_THETA_DEG,
           theta_resolution=THETA_RESOLUTION_DEG,
           start_phi=START_PHI_DEG, end_phi=END_PHI_DEG,
           phi_resolution=PHI_RESOLUTION_DEG, *, xy=False):
    """Shue98 magnetopause model. XYZ coordinates output in Earth radii"""
    if xy:
        # Original probability-map sampling, stopping short of the infinite tail at +/- pi
        theta = np.linspace(-0.99 * np.pi, 0.99 * np.pi, 1000)
    else:
        n_theta = int(np.ceil((end_theta - start_theta) / theta_resolution)) + 1
        n_phi = int(np.ceil((end_phi - start_phi) / phi_resolution)) + 1

        theta = np.deg2rad(np.linspace(start_theta, end_theta, n_theta))
        phi = np.deg2rad(np.linspace(start_phi, end_phi, n_phi))
        theta, phi = np.meshgrid(theta, phi, indexing="ij")

    r0 = (10.22 + 1.29 * np.tanh(0.184 * (bz + 8.14))) * pdyn**(-1 / 6.6)
    alpha = (0.58 - 0.007 * bz) * (1 + 0.024 * np.log(pdyn))

    r = r0 * (2 / (1 + np.cos(theta)))**alpha

    x = r * np.cos(theta)
    if xy:
        return x, r * np.sin(theta)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.sin(theta) * np.cos(phi)

    return x, y, z

# Lin et al. (2010) magnetopause model
def lin10(pdyn=2.0, bx=0.0, by=0.0, bz=-0.1, tilt=0.0,
          start_theta=START_THETA_DEG, end_theta=END_THETA_DEG,
          theta_resolution=THETA_RESOLUTION_DEG,
          start_phi=START_PHI_DEG, end_phi=END_PHI_DEG,
          phi_resolution=PHI_RESOLUTION_DEG):
    """Lin10 magnetopause model. XYZ coordinates output in Earth radii"""
    tilt = np.deg2rad(tilt)

    a0, a1, a2, a3, a4 = 12.544, -0.194, 0.305, 0.0573, 2.178
    a5, a6, a7, a8, a9 = 0.0571, -0.999, 16.473, 0.00152, 0.382
    a10, a11, a12, a13, a14 = 0.0431, -0.00763, -0.210, 0.0405, -4.430
    a15, a16, a17, a18, a19 = -0.636, -2.600, 0.832, -5.328, 1.103
    a20, a21 = -0.907, 1.450

    mu0 = 4 * np.pi * 1e-7
    pm = (bx**2 + by**2 + bz**2) * 1e-18 / (2 * mu0) * 1e9
    pressure = pdyn + pm

    r0 = a0 * pressure**a1 * (1 + a2 * (np.exp(a3 * bz) - 1) / (np.exp(a4 * bz) + 1))

    bet0 = a6 + a7 * (np.exp(a8 * bz) - 1) / (np.exp(a9 * bz) + 1)
    bet2 = a11 + a12 * tilt

    c = a14 * pressure**a15
    dn = a16 + a17 * tilt + a18 * tilt**2
    ds = a16 - a17 * tilt + a18 * tilt**2
    theta_n = a19 + a20 * tilt
    theta_s = a19 - a20 * tilt

    n_theta = int(np.ceil((end_theta - start_theta) / theta_resolution)) + 1
    n_phi = int(np.ceil((end_phi - start_phi) / phi_resolution)) + 1

    theta = np.deg2rad(np.linspace(start_theta, end_theta, n_theta))
    phi = np.deg2rad(np.linspace(start_phi, end_phi, n_phi))
    theta, phi = np.meshgrid(theta, phi, indexing="ij")

    bet = (bet0 + a10 * np.cos(phi) + bet2 * np.sin(phi) + a13 * np.sin(phi)**2)

    psi_n = np.arccos(np.clip(
        np.cos(theta) * np.cos(theta_n)
        + np.sin(theta) * np.sin(theta_n) * np.cos(phi - np.pi / 2),
        -1, 1))
    psi_s = np.arccos(np.clip(
        np.cos(theta) * np.cos(theta_s)
        + np.sin(theta) * np.sin(theta_s) * np.cos(phi - 3 * np.pi / 2),
        -1, 1))

    fn = (np.cos(theta / 2) + a5 * np.sin(2 * theta) * (1 - np.exp(-theta)))**bet

    r = (r0 * fn + c * np.exp(dn * psi_n**a21) + c * np.exp(ds * psi_s**a21))

    x = r * np.cos(theta)
    y = r * np.sin(theta) * np.cos(phi)
    z = r * np.sin(theta) * np.sin(phi)

    return x, y, z

# Lu et al. (2011) magnetopause model
def lu11(pdyn=2.0, bz=-0.1,
         start_theta=START_THETA_DEG, end_theta=END_THETA_DEG,
         theta_resolution=THETA_RESOLUTION_DEG,
         start_phi=START_PHI_DEG, end_phi=END_PHI_DEG,
         phi_resolution=PHI_RESOLUTION_DEG):
    """
    Lu11 magnetopause model. XYZ coordinates output in Earth radii

    phi=0, 180: XZ plane.
    phi=90, 270: XY plane.
    """
    p_pow = pdyn**(-1 / 5.2)

    if bz >= 0:
        r0 = (11.494 + 0.0371 * bz) * p_pow
        rc = (-1.191 - 0.034 * bz) * p_pow
        alph = 0.543 - 0.0225 * bz + 0.00528 * pdyn + 0.00261 * bz * pdyn
        bet1 = -0.263 + 0.0045 * bz - 0.00924 * pdyn - 0.00059 * bz * pdyn
        bet2 = 0.0924 + 0.0121 * bz - 0.00115 * pdyn - 0.00115 * bz * pdyn
    else:
        r0 = (11.494 + 0.0983 * bz) * p_pow
        rc = (-1.191 - 0.189 * bz) * p_pow
        alph = 0.543 + 0.0079 * bz + 0.00528 * pdyn - 0.00019 * bz * pdyn
        bet1 = -0.263 - 0.0259 * bz - 0.00924 * pdyn + 0.00256 * bz * pdyn
        bet2 = 0.0924 - 0.0069 * bz - 0.00115 * pdyn + 0.00115 * bz * pdyn

    n_theta = int(np.ceil((end_theta - start_theta) / theta_resolution)) + 1
    n_phi = int(np.ceil((end_phi - start_phi) / phi_resolution)) + 1

    theta = np.deg2rad(np.linspace(start_theta, end_theta, n_theta))
    phi = np.deg2rad(np.linspace(start_phi, end_phi, n_phi))
    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing="ij")

    cosphi2 = np.cos(phi_grid)**2
    base = 2 / (1 + np.cos(theta_grid))

    r_dayside = r0 * base**(alph + bet1 * cosphi2)
    r_flank = (r0 + rc * cosphi2) * base**(alph + bet2 * cosphi2)
    r = np.where(theta_grid <= np.pi / 2, r_dayside, r_flank)

    x = r * np.cos(theta_grid)
    y = r * np.sin(theta_grid) * np.sin(phi_grid)
    z = r * np.sin(theta_grid) * np.cos(phi_grid)

    return x, y, z


# Chao et al. (2002) magnetopause model
def chao02(pdyn=2.0, bz=-0.1,
           start_theta=START_THETA_DEG, end_theta=END_THETA_DEG,
           theta_resolution=THETA_RESOLUTION_DEG,
           start_phi=START_PHI_DEG, end_phi=END_PHI_DEG,
           phi_resolution=PHI_RESOLUTION_DEG):
    """Chao02 magnetopause model. XYZ coordinates output in Earth radii"""
    a1, a2, a3, a4 = 11.646, 0.216, 0.122, 6.215
    a5, a6, a7 = 0.578, -0.009, 0.012

    if bz >= 0:
        # Original expression retained; the outer exponent needs verification.
        r0 = (a1 * pdyn**(-1 / a4))**(1 / a4)
    elif bz >= -8:
        r0 = (a1 + a2 * bz) * pdyn**(-1 / a4)
    else:
        r0 = (a1 + 8 * a3 - 8 * a2 + a3 * bz) * pdyn**(-1 / a4)

    alpha = (a5 + a6 * bz) * (1 + a7 * pdyn)

    n_theta = int(np.ceil((end_theta - start_theta) / theta_resolution)) + 1
    n_phi = int(np.ceil((end_phi - start_phi) / phi_resolution)) + 1

    theta = np.deg2rad(np.linspace(start_theta, end_theta, n_theta))
    phi = np.deg2rad(np.linspace(start_phi, end_phi, n_phi))
    theta, phi = np.meshgrid(theta, phi, indexing="ij")

    r = r0 * (2 / (1 + np.cos(theta)))**alpha

    x = r * np.cos(theta)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.sin(theta) * np.cos(phi)

    return x, y, z

# Jelinek et al. (2012) bow shock model
def jelinek12_2D(pdyn=2.0):
    """Jelínek bow shock model. XYZ coordinates output in Earth radii"""
    scale = 15.02 * pdyn**(-1 / 6.55)
    y = np.linspace(-70, 70, 1000)
    x = scale - (1.17**2 * y**2) / (4 * scale)
    return x, y
