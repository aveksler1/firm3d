import os

import numpy as np
import matplotlib.pyplot as plt

from firm3d.field.boozermagneticfield import (
    BoozerAnalytic,
    BoozerSplineField
)

from firm3d.field.tracing import (
    MaxToroidalFluxStoppingCriterion,
    trace_particles_boozer,
)

from firm3d.field.tracing_helpers import (
    initialize_position_uniform_s_chi_grid,
)

from firm3d.field.action_helpers import (
    jchi_finite_mu,
    omegachi_finite_mu,
)

from firm3d.field.trajectory_helpers import (
    compute_ptheta,
    compute_pzeta
)

from scipy.interpolate import CubicSpline
from scipy import optimize
from scipy.fft import fft2
from scipy.interpolate import RegularGridInterpolator


__all__ = [
    "QuasisymmetricNAETransformation",
    "OmnigenousTransformation"
]

class OmnigenousTransformation(object):
    r"""A class that computes the action J_theta and J_zeta given 
    the expressions provided by Lee (2026)
    """
    def __init__(self, Ekin, mass, q, mu_frac=0, outdir=None, subdir=None):
        self.Ekin = Ekin
        self.mass = mass
        self.q = q
        self.mu_frac = mu_frac
        
        self.outdir = outdir
        self.subdir = subdir
        if self.outdir:
            os.makedirs(self.outdir, exist_ok=True)
        else:
            self.outdir = "."
        if self.subdir:
            os.makedirs(os.path.join(self.outdir, self.subdir), exist_ok=True)

    def initField(self, fname, helicity_M=None, helicity_N=None):
        self.fname = fname

        self.field  = BoozerSplineField(
            equil=fname,
            mpol=32,
            ntor=32,
            ntheta=48,
            nzeta=48,
            helicity_M=helicity_M,
            helicity_N=helicity_N
        )   

        self.all_points = np.column_stack(
            (self.field.s_grid_3d.ravel(),
            self.field.theta_grid_3d.ravel(),
            self.field.zeta_grid_3d.ravel())
        )

        self.all_points = np.ascontiguousarray(self.all_points, dtype=np.float64)
        self.field.set_points(self.all_points)
        
        self.modB = self.field.modB()[:, 0]
        self.Bmax = np.max(self.field.modB()[:, 0])
        self.Bmin = np.min(self.field.modB()[:, 0])
        
        self.mumax = self.Ekin / self.Bmax
        self.mu = self.mu_frac * self.mumax

    def get_PsiInterp(self, ns, ntheta, nzeta, mmax=None, nmax=None):
        """
        Compute FosterLeePsi over grid with dimensions (ns, ntheta, nzeta). The
        number of modes should be specified such that no aliasing effects occur
        (i.e if mmax > (ntheta - 1) // 2, or nmax > (nzeta - 1) // 2)
        """
        nfp = self.field.nfp
        S = np.linspace(0, 1, ns, endpoint=True)
        TH = np.linspace(0, 2*np.pi, ntheta, endpoint=False)
        ZE = np.linspace(0, (2*np.pi) / nfp, nzeta, endpoint=False)

        S_3d, TH_3d, ZE_3d = np.meshgrid(S, TH, ZE, indexing='ij')

        target_shape= (ns, ntheta, nzeta)

        points = np.column_stack((S_3d.ravel(), TH_3d.ravel(), ZE_3d.ravel())) 
        points = np.ascontiguousarray(points, dtype=np.float64)
        self.field.set_points(points)

        modB = self.field.modB()[:, 0].reshape(target_shape)
        Bzeta = self.field.G()[:, 0].reshape(target_shape)
        Btheta = self.field.I()[:, 0].reshape(target_shape)
        iota = np.reshape(self.field.iota(), target_shape)[:, 0, 0] # Iota is only a function of psi, so this is okay?? 

        vpar = self.compute_vpar(points).reshape(target_shape) # only for co-passing
        rhopar = self.mass * vpar / (self.q * modB)

        # Converts our arrays to be fully periodic in theta from 0 to 2pi
        rhoparBzeta = rhopar * Bzeta
        rhoparBtheta = rhopar * Btheta

        rhoparBzeta_ft = fft2(rhoparBzeta, axes=(1, 2))
        rhoparBtheta_ft = fft2(rhoparBtheta, axes=(1, 2))

        if mmax is None:
            mmax = (ntheta - 1) // 2
        if nmax is None:
            nmax = (nzeta - 1) // 2

        partialS1partialtheta = np.zeros(target_shape, dtype=complex)

        for m in range(-mmax, mmax + 1): # Loop over all m modes
            for k in range(-nmax, nmax + 1):
                if m == 0: # Skips all m=0 modes as they are 0 when multiplying by m
                    continue
                # Accounts for the fact that zeta really runs from 0 to 2pi,
                # which means that the n'th mode is actually nfp times the k mode
                # on the zeta grid, as the mode number would repeat nfp times 
                n = nfp * k 
                
                denom = m * iota - n

                # The modulus here takes negative mode numbers and pushes them 
                # to the right hand side so that we don't have to do any 
                # shifts of the fft outputs.
                idx_m = m % ntheta 
                # -k here because scipy expects +n\zeta, but our series is
                # defined as -n\zeta
                idx_n = (-k) % nzeta 
                coef = (rhoparBzeta_ft[:, idx_m, idx_n] + iota * rhoparBtheta_ft[:, idx_m, idx_n]) / (ntheta * nzeta)
                term = -m * coef / denom

                partialS1partialtheta += term[:, None, None] * np.exp(1J * (m * TH_3d - n * ZE_3d))            

        # Here you could check that the imaginary parts are all almost machine precision small
        assert(np.all(np.abs(partialS1partialtheta.imag) < 1e-10))
        g1psi = partialS1partialtheta.real + rhopar * Btheta
        psi = S_3d*self.field.psi0

        psi = psi.reshape(target_shape)

        Psi = psi + g1psi
        
        Psi_interp = self._periodic_interp(S, TH, ZE, Psi, npad=3)
        return Psi_interp

    def get_Actions(self, s_tr, ns, ntheta, nzeta):

        nfp = self.field.nfp
        S = np.linspace(0, 1, ns, endpoint=True)
        TH = np.linspace(0, 2*np.pi, ntheta, endpoint=False)
        ZE = np.linspace(0, (2*np.pi) / nfp, nzeta, endpoint=False)

        S_3d, TH_3d, ZE_3d = np.meshgrid(S, TH, ZE, indexing='ij')
        target_shape = (ns, ntheta, nzeta)

        points_grid = np.vstack((S_3d.ravel(), TH_3d.ravel(), ZE_3d.ravel())).T # Might need another operation
        points_grid = np.ascontiguousarray(points_grid, dtype=np.float64)
        self.field.set_points(points_grid)
        modB = self.field.modB()[:, 0].reshape(target_shape)
        Bzeta = self.field.G()[:, 0].reshape(target_shape)
        Btheta = self.field.I()[:, 0].reshape(target_shape)
        iota = self.field.iota()[:, 0].reshape(target_shape)
        psi_p = self.field.psip()[:, 0].reshape(target_shape)

        # Converts our arrays to be fully periodic in theta from 0 to 2pi
        bzeta = Bzeta / modB
        btheta = Btheta / modB

        vpar = self.compute_vpar(points_grid).reshape(target_shape)

        integrand = self.mass * vpar * (bzeta + iota * btheta)
        integral_kernel = np.mean(integrand, axis=(1, 2))
        integral_interp = CubicSpline(S, integral_kernel)

        psi_p_interp = CubicSpline(S, psi_p[:, 0, 0])

        # Compute actions along trajectory
        S_tr = s_tr
        Psi = self.field.psi0*S_tr 
        Jtheta = self.q*Psi    
        # What should normalization here be?
        Jzeta = -self.q * psi_p_interp(S_tr) + integral_interp(S_tr)#*(1/(2*np.pi)**2)

        return Jtheta, Jzeta

    def compute_vpar(self, points):
        """
        Compute vpar given a particular point in space and the assigned mu.
        """
        self.field.set_points(np.atleast_2d(points))
        modB = self.field.modB()[:, 0]
        vpar = np.sqrt((2 * (self.Ekin - self.mu * modB)) / self.mass)

        return vpar

    def compute_S(self, s, theta, zeta, Psi_interp):
        """
        Evaluate the normalized invariant S = Psi / psi0 at (s, theta, zeta).
        Angles may be arbitrary; they are mapped onto the interpolation grid.
        """
        s = np.atleast_1d(np.asarray(s, dtype=np.float64))
        theta = np.atleast_1d(np.asarray(theta, dtype=np.float64)).copy()
        zeta = np.atleast_1d(np.asarray(zeta, dtype=np.float64)).copy()

        return Psi_interp(np.column_stack((s, theta, zeta))) / self.field.psi0

    def _solve_s_on_torus(self, S, theta, zeta, Psi_interp):
        """
        Find little s such that Psi(s, theta, zeta) / psi0 = S, i.e. the point
        at (theta, zeta) that lies on the invariant torus labelled by S.
        """
        def residual(s):
            return S - self.compute_S(s, theta, zeta, Psi_interp)[0]

        # Psi ~ psi0 * s to leading order, so S is a good initial guess
        x = optimize.root_scalar(residual, x0=S, x1=S * (1 + 1e-3))
        if not (x.converged and 0 < x.root < 1):
            raise Exception(
                f"Root solve failed for S = {S} at theta={theta}, zeta={zeta} "
                f"(converged={x.converged}, root={x.root})"
            )
        return x.root

    def _periodic_interp(self, S, TH, ZE, F, npad=3):
        """Cubic interpolator on (S, TH, ZE) with periodic padding in both angles."""
        dth, dze = TH[1] - TH[0], ZE[1] - ZE[0]
        k = np.arange(1, npad + 1)
        TH_p = np.concatenate((TH[0] - dth * k[::-1], TH, TH[-1] + dth * k))
        ZE_p = np.concatenate((ZE[0] - dze * k[::-1], ZE, ZE[-1] + dze * k))
        F_p = np.pad(F, ((0, 0), (npad, npad), (npad, npad)), mode="wrap")

        return RegularGridInterpolator(
            (S, TH_p, ZE_p), F_p, method="cubic", bounds_error=False, fill_value=np.nan
        )

    def getJThetaNumeric(self, S, theta, zeta, Psi_interp, npoints):
        r"""
        Computes J_theta = (1/2pi) \oint P_theta dtheta along a theta-loop at
        fixed zeta lying on the invariant torus Psi / psi0 = S.

        args:
            S (float): normalized invariant Psi / psi0 labelling the torus
            theta (float): unused (loop runs over all theta); kept for symmetry
            zeta (float): fixed zeta of the loop
            Psi_interp: interpolator of Psi on (s, theta, zeta) grid
            npoints (int): number of points along the loop
        """
        thetas = np.linspace(0, 2*np.pi, npoints, endpoint=False)
        ss = np.array([
            self._solve_s_on_torus(S, theta_val, zeta, Psi_interp)
            for theta_val in thetas
        ])

        points = np.column_stack((ss, thetas, np.full_like(thetas, zeta)))
        ptheta = self.compute_normalized_momenta(points)[0]

        return np.sum(ptheta) * (thetas[1] - thetas[0]) / (2*np.pi)

    def getJZetaNumeric(self, S, theta, zeta, Psi_interp, npoints):
        r"""
        Computes J_zeta = (1/2pi) \oint P_zeta dzeta along a zeta-loop at
        fixed theta lying on the invariant torus Psi / psi0 = S.

        args:
            S (float): normalized invariant Psi / psi0 labelling the torus
            theta (float): fixed theta of the loop
            zeta (float): unused (loop runs over all zeta); kept for symmetry
            Psi_interp: interpolator of Psi on (s, theta, zeta) grid
            npoints (int): number of points along the loop
        """
        zetas = np.linspace(0, (2*np.pi) / self.field.nfp, npoints, endpoint=False)
        ss = np.array([
            self._solve_s_on_torus(S, theta, zeta_val, Psi_interp)
            for zeta_val in zetas
        ])

        points = np.column_stack((ss, np.full_like(zetas, theta), zetas))
        pzeta = self.compute_normalized_momenta(points)[1]

        return (np.sum(pzeta) * (zetas[1] - zetas[0])) / ((2*np.pi) / self.field.nfp)

    def compute_normalized_momenta(self, points):
        """
        Computes the canonical momenta P_theta and P_zeta.

        args:
            points (np.array(npoints, 3)): s, theta, zeta coordinates

        returns:
            ptheta, pzeta
        """
        points = np.ascontiguousarray(np.atleast_2d(points), dtype=np.float64)
        
        vpar = self.compute_vpar(points)

        ptheta = compute_ptheta(self.field, points, vpar, self.mass, self.q)
        pzeta = compute_pzeta(self.field, points, vpar, self.mass, self.q)

        return ptheta, pzeta


class QuasisymmetricNAETransformation(object):
    r"""A class that computes the action $\J_\chi$.

    This class computes the action $J_\chi$ for a near-axis expansion magnetic
    field (Landreman & Sengupta, JPP 2018). The action is computed as an
    expansion in $\rho_\star$ at both 0th order and 1st order. The action is
    calculated by integrating the canonical momenta derived from the
    Littlejohn guiding center lagrangian.
    The momenta are dimensionless according to a length scale, time scale, and 
    mass scale. The mass scale should be the mass of an alpha particle, and the
    length scale should be the major radius of the device. The time scale is 
    determined by relating the mass and length scales to the birth energy of an 
    alpha particle.
    All calculations are done with the assuption that the particle is purely
    passing ($\mu = 0$).
    """
    def __init__(self, Ekin, mass, q, mu_frac=0, outdir=None, subdir=None):
        """
        ComputingJChi class is initialized with 3 physical parameters that 
        determine the type of particle and its energy. 

        The other two parameters determine the output directory for plots.

        Args:
            Ekin (float): The kinetic energy of the particles species
            mass (float): The mass of the species, and is also the normalizing
                mass scale.
            q (float): The charge of the species we are calculating the action
                for.
            outdir (string): The subdirectory created in the parent directory
                where this class is run. Plots are placed into this folder.
            subdir (string): Another subdirectory that may be created inside
                of 'outdir'. Useful if computing the action with varying 
                parameters.

        Returns:
            None
        """
        self.Ekin = Ekin
        self.mass = mass
        self.q = q
        self.mu_frac = mu_frac
        
        self.outdir = outdir
        self.subdir = subdir
        if self.outdir:
            os.makedirs(self.outdir, exist_ok=True)
        else:
            self.outdir = "."
        if self.subdir:
            os.makedirs(os.path.join(self.outdir, self.subdir), exist_ok=True)

    def initField(self, B0, R, a, iota0, helicity_M, helicity_N, helicity_Mp, helicity_Np):
        r"""
        Initializes the analytic field parameters for the near-axis form of the
        magnetic field. 

        The analytic form of the magnetic field is
            |B| = B_0 (1 - \sqrt{2\psi/\bar{B}} \bar{\eta} \cos(\chi))

        \psi is estimated fromm B0 as \psi = \pi a^2 B0
        \bar{B} is set to be B0

        Note that the combination of the above makes prefactor in front of 
        \cos(\chi) independent of B0.

        The mass and length normalization scales are set to be mass and major 
        radius at this point, and the time normalization scale based off the 
        energy as well. 

        Args:
            B0 (float): Magnitude of the magnetic field
            R (float): Major radius of the device
            a (float): Minor radius of the device
            iota0 (float): Rotational transform of the field
            helicity_M (int): Poloidal helicity of the magnetic field
            helicity_N (int): Toroidal helicity of the magnetic field
            helicity_Mp (int): Poloidal helicity of the mapping coordinate eta
            helicity_Np (int): Toroidal helicity of the mapping coordinate eta

        Returns:
            None
        """
        self.B0 = B0
        self.R = R
        self.a = a
        self.iota0 = iota0
        self.helicity_M = helicity_M
        self.helicity_N = helicity_N
        self.helicity_Mp = helicity_Mp
        self.helicity_Np = helicity_Np

        if (self.helicity_Mp * self.helicity_N) == (self.helicity_Np * self.helicity_M):
            raise ValueError(
                "Chosen helicities (N, M, N', M') do not create a well "
                "defined Jacobian."
            )
        
        self.jac = self.helicity_Mp*self.helicity_N - self.helicity_M*self.helicity_Np

        self.G0 = self.B0*self.R
        self.etabar = 1/self.R
        self.psi_b = (np.pi * a**2 * self.B0) / (2*np.pi) 

        self.m_norm = self.mass
        self.L_norm = self.R
        self.T_norm = np.sqrt((self.m_norm * self.L_norm**2) / self.Ekin) 
        self.Hnorm = self.m_norm * self.L_norm**2 / self.T_norm**2

        self.B_norm = self.m_norm / (self.q * self.T_norm)
        self.mu_norm = (self.q * self.L_norm**2) / self.T_norm
        self.G_norm = (self.m_norm * self.L_norm) / (self.q* self.T_norm)
        self.psi_norm = (self.m_norm * self.L_norm**2) / (self.q * self.T_norm)

        self.Bbar = self.B0 / self.B_norm
        self.Gbar = self.G0 / self.G_norm

        self.field = BoozerAnalytic(
            etabar = self.etabar,
            B0 = self.B0,
            N = self.helicity_N,
            G0 = self.G0,
            psi0 = self.psi_b,
            iota0 = self.iota0,
            Bbar = self.B0
        )     

        self.Bmax = self.B0 * (1 + np.sqrt(2*self.field.psi0 / self.field.Bbar)*self.field.etabar)
        self.Bmin = self.B0 * (1 - np.sqrt(2*self.field.psi0 / self.field.Bbar)*self.field.etabar)
        self.mumax = self.Ekin / self.Bmax
        self.mu = self.mu_frac * self.mumax
        self.mubar = self.mu / self.mu_norm


    def compute_vpar(self, points):
        """
        Compute vpar given a particular point in space and the assigned mu.
        """
        self.field.set_points(points)
        modB = self.field.modB()[:, 0]
        vpar = np.sqrt((2 * (self.Ekin - self.mu * modB)) / self.mass)

        return vpar


    def compute_normalized_momenta(self, points, vpar, terms=False):
        """
        Computes the normalized canonical momenta term by term.

        args:
            points (np.array(npoints, 3)): An numpy array (or list) of dimension
                (npoints, 3) representing s, theta, zeta coordinates
            vpar (np.array(npoints)): A numpy array (or list) of dimension 
                (npoints) representing the vpar value for the different
                locations corresponding to points.
            terms (bool): A flag which determines whether the individual terms
                making up the momenta or the full momenta are returned.
                if terms=False, the total $P_\chi$ and $P_\eta$ are returned.
                if terms=True, the individual terms making up $P_\chi$ and 
                $P_\eta$ are returned.
        
        returns:
            Normalized canonical momenta 
        """
        # Get field relevant values
        self.field.set_points(points)
        modB = self.field.modB()[:, 0]
        G = self.field.G()[:, 0]
        psi = self.field.psi0 * np.array(points)[:, 0]
        iota0 = self.field.iota0
        rhopar = self.mass * vpar / (self.q * modB)

        # Compute normalizations for G and psi
        G_norm = (self.m_norm * self.L_norm) / (self.q* self.T_norm)
        psi_norm = (self.m_norm * self.L_norm**2) / (self.q * self.T_norm)

        # Compute normalized quantities
        rhobar = rhopar / self.L_norm
        Gbar = G / G_norm
        psibar = psi / psi_norm

        # Compute rho_\parallel and \psi terms for Pchi and Peta
        denom = self.jac
        pchi_term1 =  -self.helicity_Mp * Gbar * rhobar / denom
        pchi_term2 = psibar * (self.helicity_Mp*iota0 - self.helicity_Np) / denom
        peta_term1 = self.helicity_M * Gbar * rhobar / denom
        peta_term2 = psibar * (self.helicity_N - self.helicity_M*iota0) / denom

        if terms:
            return pchi_term1, pchi_term2, peta_term1, peta_term2
        else:
            pchi = pchi_term1 + pchi_term2
            peta = peta_term1 + peta_term2
            return pchi, peta

    def getJEtaAnalytic(self, s, theta, zeta):
        """
        Returns J_\eta, the action corresponding to the canonical coordinate 
        \eta. Note that there is no first order contribution as we have set
        P_\eta^{(1)} = 0. 
        """
        init_point = np.ascontiguousarray(np.array([s, theta, zeta]), dtype=np.float64)
        init_vpar = self.compute_vpar([init_point]) # needs to be a list or else errors
        init_peta = self.compute_normalized_momenta(
            [init_point], 
            init_vpar, 
            terms=False
        )[1][0] 

        psi0 = (self.jac / (self.helicity_N - self.helicity_M*self.iota0)) * init_peta
        Jeta0_analytic = (
            (psi0 / self.jac) * (self.helicity_N - self.helicity_M * self.iota0) 
        )

        return Jeta0_analytic

    def getJEtaNumeric(self, s, theta, zeta, neta):
        """
        This function integrates over a contour of $\eta$ from 0 to 2\pi while 
        keeping H, $P_\chi$ and $\chi$ constant. 

        This function is very general and does not assume any dependence of the 
        momenta on one coordinate as opposed to another. 
        """

        # For the numeric computation, I want to travel over the P_eta contour
        # that corresponds to position s, theta, zeta. 
        init_chi = self.helicity_M * theta - self.helicity_N * zeta
        init_point = np.ascontiguousarray(np.array([s, theta, zeta]), dtype=np.float64)
        init_vpar = self.compute_vpar([init_point]) # needs to be a list or else errors
        init_pchi = self.compute_normalized_momenta(
            [init_point], 
            init_vpar, 
            terms=False
        )[0][0] 
        # Create evenly spaced points in etas, as well as s array to store
        # s values
        etas = np.linspace(0, 2*np.pi, neta, endpoint=False)
        ss = np.zeros(len(etas))

        pchi_target = init_pchi
        chi_val = init_chi
        # Iterate over eta values
        for i, eta_val in enumerate(etas):
            def root_pchi(s):
                theta = (1 / self.jac) * (
                    -self.helicity_Np * chi_val + self.helicity_N * eta_val
                )
                zeta = (1 / self.jac) * (
                    -self.helicity_Mp * chi_val + self.helicity_M * eta_val
                )
                # Save coordinates as a point
                point = np.ascontiguousarray(np.array([s, theta, zeta]), dtype=np.float64)

                # Extracts Peta and then extracts value from array
                vpar = self.compute_vpar([point]) # needs to be a list or else errors
                pchi = self.compute_normalized_momenta(
                    [point], 
                    vpar, 
                    terms=False
                )[0][0] 
                # The root of this function is when peta = peta_target
                return pchi_target - pchi
            
            x = optimize.root_scalar(
                root_pchi,
                x0 = 0.5, 
            )
            # If successful, save the root into an array
            if x.converged and x.root > 0:
                s_target = x.root
                ss[i] = s_target
            else:
                print(x.converged)
                print(x.root)
                raise Exception(f"Root solve failed for Pchi = {pchi_target}!")
        ss = np.array(ss)
        # Build the points out of the s, chi, eta arrays
        thetas = (1 / self.jac) * (
            -self.helicity_Np * init_chi + self.helicity_N * etas
        )
        zeta = (1 / self.jac) * (
            -self.helicity_Mp * init_chi + self.helicity_M * etas
        )
        points_constPchi = np.column_stack((ss, thetas, zeta))
        points_constPchi = np.ascontiguousarray(points_constPchi, dtype=np.float64)
        # vpar = np.full(shape=nchi, fill_value = self.vpar0)
        vpar = self.compute_vpar(points_constPchi)
        # Compute Pchi at constant Peta
        peta_constPchi = self.compute_normalized_momenta(
            points_constPchi, 
            vpar, 
            terms=False
        )[1]
        # Perform integration to compute Jchi
        Jeta_numeric =  (np.sum(peta_constPchi) * (etas[1]-etas[0])) / (2*np.pi)

        return Jeta_numeric

    def getJChiAnalytic(self, s, theta, zeta):
        """
        Note that field.psi0 is not the same as psibar0
        """

        init_point = np.ascontiguousarray(np.array([s, theta, zeta]), dtype=np.float64)
        init_vpar = self.compute_vpar([init_point]) # needs to be a list or else errors
        init_peta = self.compute_normalized_momenta(
            [init_point], 
            init_vpar, 
            terms=False
        )[1][0] 

        psibar0 = self.jac * init_peta / (self.helicity_N - self.helicity_M*self.iota0)

        self.Jchi0_analytic = (
            init_peta * (
                    (
                        (self.helicity_Mp * self.iota0 - self.helicity_Np) / 
                        (self.helicity_N - self.helicity_M * self.iota0)
                    )
                )
            )

        B_norm = self.m_norm / (self.q * self.T_norm)
        Bbar = self.B0 / B_norm
        mu_norm = (self.q * self.L_norm**2) / self.T_norm
        G_norm = (self.m_norm * self.L_norm) / (self.q* self.T_norm)
        Gbar = self.G0 / G_norm
        mubar = self.mu / mu_norm
        Hbar = 1

        A1 = np.sqrt(2) * Gbar / (Bbar * (self.helicity_M * self.iota0 - self.helicity_N))
        A2 = Hbar
        A3 = mubar * Bbar
        A4 = np.sqrt(2 * psibar0 / Bbar)

        self.Jchi1_analytic = jchi_finite_mu(A1, A2, A3, A4) / (2*np.pi)
        
        return self.Jchi0_analytic + self.Jchi1_analytic

    def getJChiNumeric(self, s, theta, zeta, nchi):
        """
        This function compute the numeric Jchi action by integrating over a
        contour of \chi while holding other canonical momenta and coordinates, 
        namely the energy E, P_\eta, and \eta constant.
        """
        # For the numeric computation, I want to travel over the P_eta contour
        # that corresponds to position s, theta, zeta. 
        init_eta = self.helicity_Mp * theta - self.helicity_Np * zeta
        init_point = np.ascontiguousarray(np.array([s, theta, zeta]), dtype=np.float64)
        init_vpar = self.compute_vpar([init_point]) # needs to be a list or else errors
        init_peta = self.compute_normalized_momenta(
            [init_point], 
            init_vpar, 
            terms=False
        )[1][0] 
        # Create evenly spaced points in chi, as well as s array to store
        # s values
        chis = np.linspace(0, 2*np.pi, nchi, endpoint=False)
        ss = np.zeros(len(chis))

        peta_target = init_peta 

        # Iterate over chi values
        for i, chi_val in enumerate(chis):
            # Define a function to pass into scipy.optimize.root_scalar
            # that takes in one argument s.
            # This could probably be simplified by defining it earlier and 
            # using a lambda function so that s can be passed in, in addition to
            # chi_val and eta_val, but instead we redefine the function every
            # time.
            def root_peta(s):
                theta = (1 / self.jac) * (
                    -self.helicity_Np * chi_val + self.helicity_N * init_eta
                )
                zeta = (1 / self.jac) * (
                    -self.helicity_Mp * chi_val + self.helicity_M * init_eta
                )
                # Save coordinates as a point
                point = np.ascontiguousarray(np.array([s, theta, zeta]), dtype=np.float64)
                # print(point)
                # Extracts Peta and then extracts value from array
                vpar = self.compute_vpar([point]) # needs to be a list or else errors
                peta = self.compute_normalized_momenta(
                    [point], 
                    vpar, 
                    terms=False
                )[1][0] 
                # The root of this function is when peta = peta_target
                return peta_target - peta
            
            x = optimize.root_scalar(
                root_peta,
                x0 = 0.5, 
            )
            # If successful, save the root into an array
            if x.converged and x.root > 0:
                s_target = x.root
                ss[i] = s_target
            else:
                print(x.converged)
                print(x.root)
                raise Exception(f"Root solve failed for Peta = {peta_target}!")
        # Built points out of s, theta, zeta arr
        thetas = (1 / self.jac) * (
            -self.helicity_Np * chis + self.helicity_N * init_eta
        )
        zeta = (1 / self.jac) * (
            -self.helicity_Mp * chis + self.helicity_M * init_eta
        )
        points_constPeta = np.column_stack((ss, thetas, zeta))
        points_constPeta = np.ascontiguousarray(points_constPeta, dtype=np.float64)
        vpar = self.compute_vpar(points_constPeta)
        # Compute Pchi at constant Peta
        pchi_constPeta = self.compute_normalized_momenta(
            points_constPeta, 
            vpar, 
            terms=False
        )[0]
        # Perform integration to compute Jchi
        Jchi_numeric =  (np.sum(pchi_constPeta) * (chis[1]-chis[0])) / (2*np.pi)

        return Jchi_numeric

    def getOmegaAnalytic(self, s, theta, zeta):
        init_point = np.ascontiguousarray(np.array([s, theta, zeta]), dtype=np.float64)
        init_vpar = self.compute_vpar([init_point]) # needs to be a list or else errors
        init_peta = self.compute_normalized_momenta(
            [init_point], 
            init_vpar, 
            terms=False
        )[1][0] 

        psibar0 = self.jac * init_peta / (self.helicity_N - self.helicity_M*self.iota0)
        G_norm = (self.m_norm * self.L_norm) / (self.q* self.T_norm)
        Gbar = self.G0 / G_norm
        B_norm = self.m_norm / (self.q * self.T_norm)
        Bbar = self.B0 / B_norm
        mu_norm = (self.q * self.L_norm**2) / self.T_norm
        mubar = self.mu / mu_norm
        Hbar = 1

        A1 = np.sqrt(2) * Gbar / (Bbar * (self.helicity_M * self.iota0 - self.helicity_N))
        A2 = Hbar
        A3 = mubar * Bbar
        A4 = np.sqrt(2 * psibar0 / Bbar)

        omega = omegachi_finite_mu(A1, A2, A3, A4)

        return omega

    def getOmegaNumeric(self, s, theta, zeta, dt=1e-8, plot=False):
        """
        Traces a particle at a given s value and computes its frequency by 
        averaging its chi trajectory. 

        Launches at chi = 0 so that P_\eta contour falls at the s value.
        """
        tmax = 5e-4
        point = np.ascontiguousarray(np.array([s, theta, zeta]), dtype=np.float64)
        vpar = self.compute_vpar([point])
        res_tys, _ = trace_particles_boozer(
            self.field,
            np.array([point]),
            [vpar],
            tmax=tmax,
            mass=self.mass,
            charge=self.q,
            comm=None,
            Ekin=self.Ekin,
            stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)],
            vpars=[0],
            vpars_stop=True,
            forget_exact_path=False,
            abstol=dt,
            reltol=dt,
            axis=2,
        )
        res_tys = res_tys[0]
        t = res_tys[:, 0]
        theta_tr = np.unwrap(res_tys[:, 2])
        zeta_tr = res_tys[:, 3]

        chi_tr = self.helicity_M*theta_tr - self.helicity_N*zeta_tr
        # omega = ((chi_tr - chi_tr[0]) / t[-1])[-1]
        # Gets an average of the frequency thats a bit closer than just picking
        # the last time value, which oscillates a bit.
        omega = np.polyfit(t, chi_tr, 1)[0]

        # Plot chi as a function of time
        if plot:
            fig, ax = plt.subplots(1, 2, figsize=(10, 5))
            ax[0].plot(t, chi_tr % (2*np.pi), label = "$\chi$ evolution")
            ax[1].axhline(omega, label="$\omega$ from polyfit", color='b')
            ax[1].plot(t, ((chi_tr - chi_tr[0]) / t), label='$\omega$ evolution', color='r')
            ax[0].set_xlabel("$t$ (s)")
            ax[1].set_xlabel("$t$ (s)")
            ax[0].set_ylabel("$\chi (t)$")
            ax[1].set_ylabel("$\omega_\chi$")
            fig.tight_layout()
            plt.savefig(os.path.join(self.outdir, f"chi_traj_{s}.pdf"))

        if not np.isclose(t[-1], tmax):
            print(f"tmax = {tmax}, but t[-1]={t[-1]}", flush=True)
            return np.nan
        else:
            return omega * self.T_norm

    def boozer_to_action_angle_analytic(self, s, theta, zeta, t):
        """
        Converts an alpha particle 
        """
        # Compute and save actions
        Jchi = self.getJChiAnalytic(s, theta, zeta)
        Jeta = self.getJEtaAnalytic(s, theta, zeta)
        # Compute the angle coordinate
        # First get the frequencies
        omega_chi = self.getOmegaAnalytic(s, theta, zeta)
        omega_chi = omega_chi / self.T_norm
        # Then evolve the angle by the frequency times the time. Note that this
        # does not have the initial angle condition, which is important.
        theta_chi = omega_chi * t
        theta_eta = None

        return Jchi, Jeta, theta_chi, theta_eta

    def initGrids(self, ns, nchi):
        r"""
        Initializes the grids over which plots of the canonical momenta and
        modB are generated. 

        A set of points evenly spaced in $(s, \chi)$ is generated, and used to 
        create 2D arrays in s and \chi used for plotting.

        Args:
            ns (int): The resolution in s
            nchi (int): The resolution in $\chi$

        Returns:
            None
        """
        self.ns = ns
        self.nchi = nchi
        self.points = initialize_position_uniform_s_chi_grid(
            self.field, self.ns, self.nchi, self.helicity_M, self.helicity_N
        )

        s_arr = self.points[:, 0]
        theta_arr = self.points[:, 1]
        zeta_arr = self.points[:, 2]

        self.s_mat = s_arr.reshape(self.ns, self.nchi)
        theta_mat = theta_arr.reshape(self.ns, self.nchi)
        zeta_mat = zeta_arr.reshape(self.ns, self.nchi)

        chi_arr = self.helicity_M*theta_arr - self.helicity_N*zeta_arr
        chi_arr = chi_arr % (2*np.pi)
        chi_mat = self.helicity_M*theta_mat - self.helicity_N*zeta_mat
        self.chi_mat = chi_mat % (2*np.pi)

        eta_mat = self.helicity_Mp*theta_mat - self.helicity_Np*zeta_mat
        self.eta_mat = eta_mat % (2*np.pi)
        