import numpy as np
from scipy.special import ellipk, elliprf, elliprj
from scipy.fft import fft2
from scipy.interpolate import CubicSpline
from firm3d.field.boozermagneticfield import BoozerSplineField
from scipy.interpolate import RegularGridInterpolator



__all__ = [
    "check_expression_conditionals"
    "elliptic_pi",
    "jchi_finite_mu",
    "omegachi_finite_mu",
]

def elliptic_pi(n, m):
    """
    Computes the complete elliptic integral of the third kind, Pi(n, m),
    using Carlson symmetric forms. Matches Mathematica's EllipticPi[n, m].
    """
    # Pi(n, m) = R_F(0, 1 - m, 1) + (n/3) * R_J(0, 1 - m, 1, 1 - n)
    return elliprf(0, 1 - m, 1) + (n / 3.0) * elliprj(0, 1 - m, 1, 1 - n)

def jchi_finite_mu(A1, A2, A3, A4):
    """
    Computes Jchi in the analytical limit of a quasisymmetric near axis magnetic
    field. 
    """
    p = A2 + A3 * (A4 - 1)          # A2 + A3(-1 + A4)
    q = A2 - A3 * (1 + A4)          # A2 - A3(1 + A4)
    m1 = 2 * A3 * A4 / p
    m2 = 2 * A3 * A4 / (-q)

    num = (A3 * (A4**2 - 1) * np.sqrt(q) * ellipk(m1)
           + A3 * np.sqrt(p) * (A4**2 - 1) * ellipk(m2)
           + A2 * (1 + A4) * np.sqrt(q) * elliptic_pi(2 * A4 / (A4 - 1), m1)
           - A2 * np.sqrt(p) * (A4 - 1) * elliptic_pi(2 * A4 / (A4 + 1), m2))

    return -2 * A1 * num / ((A4**2 - 1) * np.sqrt(p * q))

def omegachi_taylor_test(A1, A2, A3, A4, H, Gbar, B, mu):
    s2 = np.sqrt(2.0)

    p = 1 + A2 * (A3 - 1)      # 1 + A2(-1 + A3)
    q = A2 + A2 * A3 - 1       # -1 + A2 + A2 A3
    r = 1 - A2 * (1 + A3)
    a = A3**2 - 1              # -1 + A3^2

    sp = np.sqrt(p)
    sr = np.sqrt(r)

    m1 = 2 * A2 * A3 / p
    m2 = 2 * A2 * A3 / q
    n1 = 2 * A3 / (A3 - 1)
    n2 = 2 * A3 / (A3 + 1)

    H32 = H**1.5
    c = s2 * A2 * Gbar * H32 - A1 * B * mu

    num = sp * a * sr * np.sqrt(1 + A2 * (A2 - 2 - A2 * A3**2)) * A4 * H**2

    den = (
        sp * q * a * c * ellipk(m1)
        - p * a * sr * c * ellipk(m2)
        + s2 * Gbar * H32 * (
            sp * (1 + A3) * q * elliptic_pi(n1, m1)
            + p * (A3 - 1) * sr * elliptic_pi(n2, m2)
        )
    )

    return num / den

def omegachi_finite_mu(A1, A2, A3, A4):
    """
    Computes omega_chi in the analytical limit of a quasisymmetric near axis 
    magnetic field.     
    """
    p = A2 + A3 * (A4 - 1)          # A2 + A3(-1 + A4)
    q = A2 - A3 * (1 + A4)          # A2 - A3(1 + A4)
    m1 = 2 * A3 * A4 / p
    m2 = 2 * A3 * A4 / (-q)

    num = (A4**2 - 1) * np.sqrt((A2 - A3)**2 - A3**2 * A4**2) * np.sqrt(q)

    den = A1 * ((1 + A4) * (-q) * elliptic_pi(2 * A4 / (A4 - 1), m1)
                    + np.sqrt(p) * (A4 - 1) * np.sqrt(q) * elliptic_pi(2 * A4 / (A4 + 1), m2))

    return (2 * np.pi) * (num / den)

def check_expression_conditionals(A2, A3):
    if A3 < 1 and (A2 + A2*A3 < 1):
        print("Checks Passed")
    else:
        if not (A3 < 1):
            print("Condition 1 failed")
            print(f"A3 = {A3}")
        if not (A2 + A2*A3 < 1):
            print("Condition 2 failed")
            print(f"A2 + A2*A3 = {A2 + A2*A3}")