"""Symmetric, fixed-N–H-length NH3 inversion path; coordinates in angstrom."""
import numpy as np
BOND = 1.012
QMAX = 0.65
SYMBOLS = ('N', 'H', 'H', 'H')
BOHR_ANG = 0.529177210903
HA_KCAL = 627.5094740631

def geometry(q):
    if abs(q) >= BOND:
        raise ValueError('q must satisfy |q| < bond length')
    phi = np.arange(3) * 2*np.pi/3
    rho = np.sqrt(BOND**2-q**2)
    xyz = np.vstack(([0.,0.,q], np.column_stack((rho*np.cos(phi),rho*np.sin(phi),np.zeros(3)))))
    jac = np.vstack(([0.,0.,1.], np.column_stack((-q/rho*np.cos(phi),-q/rho*np.sin(phi),np.zeros(3)))))
    return xyz, jac

def project(force, q):
    return float(np.sum(force * geometry(q)[1]))
