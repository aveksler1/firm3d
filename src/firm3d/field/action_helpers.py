import numpy as np
from scipy.special import ellipk, elliprf, elliprj

__all__ = [
    "check_expression_conditionals"
    "check_expression_conditionals_finite_mu",
    "elliptic_pi",
    "jchi_finite_mu",
    "jchi_finite_mu_test",
    "omegachi_finite_mu_test"
]

def elliptic_pi(n, m):
    """
    Computes the complete elliptic integral of the third kind, Pi(n, m),
    using Carlson symmetric forms. Matches Mathematica's EllipticPi[n, m].
    """
    # Pi(n, m) = R_F(0, 1 - m, 1) + (n/3) * R_J(0, 1 - m, 1, 1 - n)
    return elliprf(0, 1 - m, 1) + (n / 3.0) * elliprj(0, 1 - m, 1, 1 - n)

def jchi_finite_mu_test(A1, A2, A3, A4):
    p = A2 + A3 * (A4 - 1)          # A2 + A3(-1 + A4)
    q = A2 - A3 * (1 + A4)          # A2 - A3(1 + A4)
    m1 = 2 * A3 * A4 / p
    m2 = 2 * A3 * A4 / (-q)

    num = (A3 * (A4**2 - 1) * np.sqrt(q) * ellipk(m1)
           + A3 * np.sqrt(p) * (A4**2 - 1) * ellipk(m2)
           + A2 * (1 + A4) * np.sqrt(q) * elliptic_pi(2 * A4 / (A4 - 1), m1)
           - A2 * np.sqrt(p) * (A4 - 1) * elliptic_pi(2 * A4 / (A4 + 1), m2))

    return -2 * A1 * num / ((A4**2 - 1) * np.sqrt(p * q))

def jchi_finite_mu(A1, A2, A3, A4):
    # Pre-compute common square root terms
    sqrt_term1 = np.sqrt(1 - A2 * (1 + A3))
    sqrt_term2 = np.sqrt(1 + A2 * (-1 + A3))
    
    # Pre-compute parameter 'm' for the elliptic functions
    m1 = (2 * A2 * A3) / (1 + A2 * (-1 + A3))
    m2 = (2 * A2 * A3) / (-1 + A2 + A2 * A3)
    
    # Pre-compute parameter 'n' for the elliptic Pi functions
    n1 = (2 * A3) / (-1 + A3)
    n2 = (2 * A3) / (1 + A3)
    
    # 1. Prefactor: -2 * A1 / ( (-1 + A3^2) * Sqrt[...] * A4 )
    denom_sqrt = np.sqrt(1 + A2 * (-2 + A2 - A2 * A3**2))
    prefactor = (-2 * A1) / ((-1 + A3**2) * denom_sqrt * A4)
    
    # 2. Terms inside the parenthesis
    # Term 1: A2 (-1 + A3^2) Sqrt[1 - A2 (1 + A3)] EllipticK[...]
    term1 = A2 * (-1 + A3**2) * sqrt_term1 * ellipk(m1)
    
    # Term 2: A2 Sqrt[1 + A2 (-1 + A3)] (-1 + A3^2) EllipticK[...]
    term2 = A2 * sqrt_term2 * (-1 + A3**2) * ellipk(m2)
    
    # Term 3: (1 + A3) * Sqrt[1 - A2 (1 + A3)] EllipticPi[...] 
    # (Simplified by factoring Sqrt and EllipticPi out of the original two terms)
    term3 = (1 + A3) * sqrt_term1 * elliptic_pi(n1, m1)
    
    # Term 4: (1 - A3) * Sqrt[1 + A2 (-1 + A3)] EllipticPi[...]
    # (Simplified by factoring Sqrt and EllipticPi out of the original two terms)
    term4 = (1 - A3) * sqrt_term2 * elliptic_pi(n2, m2)
    
    # Combine everything
    result = prefactor * (term1 + term2 + term3 + term4)
    
    return result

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
    p = 1 + A2 * (A3 - 1)
    r = 1 - A2 * (1 + A3)          # == -(-1 + A2 + A2*A3)
    sp, sr = np.sqrt(p), np.sqrt(r)

    m1 =  2 * A2 * A3 / p
    m2 = -2 * A2 * A3 / r
    n1 = 2 * A3 / (A3 - 1)
    n2 = 2 * A3 / (A3 + 1)

    num = 2 * np.pi * sp * sr * (A3**2 - 1) * A4
    den = A1 * (sp * (A3 - 1) * elliptic_pi(n2, m2)
                - sr * (1 + A3) * elliptic_pi(n1, m1))
    return num / den

def omegachi_finite_mu_test(A1, A2, A3, A4):
    p = A2 + A3 * (A4 - 1)          # A2 + A3(-1 + A4)
    q = A2 - A3 * (1 + A4)          # A2 - A3(1 + A4)
    m1 = 2 * A3 * A4 / p
    m2 = 2 * A3 * A4 / (-q)

    num = (A4**2 - 1) * np.sqrt((A2 - A3)**2 - A3**2 * A4**2) * np.sqrt(q)

    den = A1 * ((1 + A4) * (-q) * elliptic_pi(2 * A4 / (A4 - 1), m1)
                    + np.sqrt(p) * (A4 - 1) * np.sqrt(q) * elliptic_pi(2 * A4 / (A4 + 1), m2))

    return (2 * np.pi) * (num / den)

def check_expression_conditionals(A1, A2, A3):
    """
    A function used to check the conditional expression given by Mathematica to
    compute the Jchi^(1) integral. This can be ignored for now. 
    """
    if A3 == 0:
        return "Error: A3 cannot be 0 (division by zero)."
    
    # Calculate the shared square root term
    sqrt_term = np.sqrt(1 - A3**2)
    
    # Calculate T1 and T2. 
    T1 = abs(1 - sqrt_term) / A3
    T2 = abs(1 + sqrt_term) / A3
    
    print(f"\n--- Calculated Terms ---")
    print(f"T1 = {T1}")
    print(f"T2 = {T2}")

    # 1. Check the Outer ConditionalExpression
    outer_condition = not (T1 == 1) and not (T2 == 1)
    
    print(f"\n--- Condition Checks ---")
    print(f"Outer Condition Valid (T1 != 1 AND T2 != 1): {outer_condition}")
    
    if not outer_condition:
        raise Exception("Outer conditional expression is FALSE.")

    # 2. Check the Piecewise Conditionals
    pw_case1 = (T1 >= 1 and T2 >= 1) or (T1 < 1 and T2 < 1)
    pw_case2 = (T1 < 1)
    
    print(f"\n--- Piecewise Evaluation ---")
    if pw_case1:
        print("Branch Taken: Case 1")
        print("Resulting Expression: 0")
        
    elif pw_case2:
        print("Branch Taken: Case 2")
        if A2 == 0:
             print("Resulting Expression: Error (A2 is 0, division by zero in expression)")
        else:
             val = (2 * np.pi) / (A2 * sqrt_term)
             print(f"Resulting Expression: (2 * Pi) / (A2 * Sqrt[1 - A3^2])")
             print(f"Calculated Value: {A1 * val}")
             
    else:
        print("Branch Taken: Case 3 (Default)")
        if A2 == 0:
             print("Resulting Expression: Error (A2 is 0, division by zero in expression)")
        else:
             val = -(2 * np.pi) / (A2 * sqrt_term)
             print(f"Resulting Expression: -(2 * Pi) / (A2 * Sqrt[1 - A3^2])")
             print(f"Calculated Value: {A1 * val}")

def check_expression_conditionals_finite_mu(A2, A3):
    if A3 < 1 and (A2 + A2*A3 < 1):
        print("Checks Passed")
    else:
        if not (A3 < 1):
            print("Condition 1 failed")
            print(f"A3 = {A3}")
        if not (A2 + A2*A3 < 1):
            print("Condition 2 failed")
            print(f"A2 + A2*A3 = {A2 + A2*A3}")