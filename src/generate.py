"""Generate MMFF94 or PySCF RKS energies and forces."""
import argparse, csv, json, platform, time
from pathlib import Path
import numpy as np
from geometry import geometry, project, SYMBOLS, QMAX, BOND, BOHR_ANG, HA_KCAL
ROOT = Path(__file__).resolve().parents[1]

def make_backend(method, threads=2):
    if method == 'mmff':
        from rdkit import Chem, rdBase
        from rdkit.Chem import AllChem
        mol = Chem.AddHs(Chem.MolFromSmiles('N'))
        assert tuple(a.GetSymbol() for a in mol.GetAtoms()) == SYMBOLS
        if AllChem.EmbedMolecule(mol, randomSeed=5) != 0:
            raise RuntimeError('Embedding failed')
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant='MMFF94')
        if props is None: raise RuntimeError('MMFF94 parameters missing')
        ff = AllChem.MMFFGetMoleculeForceField(mol, props)
        if ff is None: raise RuntimeError('MMFF94 initialization failed')
        def calc(xyz):
            flat = tuple(xyz.ravel())
            return float(ff.CalcEnergy(flat)), -np.array(ff.CalcGrad(flat)).reshape(4,3)
        return calc, {'method':'MMFF94 molecular mechanics (NOT DFT)', 'software':'RDKit '+rdBase.rdkitVersion}
    if method == 'dft':
        import pyscf
        from pyscf import gto, dft, lib
        lib.num_threads(threads)
        def calc(xyz):
            mol = gto.M(atom=list(zip(SYMBOLS, xyz.tolist())), unit='Angstrom', basis='6-31g(d)', charge=0, spin=0, verbose=0)
            mf = dft.RKS(mol)
            mf.xc = 'b3lyp'; mf.grids.level = 4; mf.conv_tol = 1e-10; mf.max_cycle = 100
            e = mf.kernel()
            if not mf.converged:
                dm = mf.make_rdm1()
                mf = mf.newton(); e = mf.kernel(dm0=dm)
            if not mf.converged: raise RuntimeError('SCF did not converge')
            grad = mf.nuc_grad_method(); grad.grid_response = True
            f = -np.asarray(grad.kernel())*HA_KCAL/BOHR_ANG
            return float(e)*HA_KCAL, f
        return calc, {'method':'RKS B3LYP/6-31G(d), gas phase, neutral singlet', 'software':'PySCF '+pyscf.__version__, 'grid_level':4,'grid_response':True,'scf_tolerance_Ha':1e-10, 'threads':threads}
    raise ValueError(method)

def generate(method, threads=2):
    calc, meta = make_backend(method, threads)
    start = time.perf_counter(); rows=[]; out = ROOT/'data'/method; out.mkdir(parents=True,exist_ok=True)
    # Write to a temporary CSV until validation passes.
    tmp = out/'reference.partial.csv'
    names = ['q_A','energy_kcal_mol','force_q_kcal_mol_A']+[f'F_{s}{i}_{a}_kcal_mol_A' for i,s in enumerate(SYMBOLS) for a in 'xyz']
    with tmp.open('w',newline='') as handle:
        writer = csv.writer(handle); writer.writerow(names)
        for q in np.linspace(-QMAX,QMAX,53):
            q = float(np.round(q, 12)); xyz,_ = geometry(q); e,f = calc(xyz)
            if not np.isfinite(e) or not np.isfinite(f).all(): raise RuntimeError('Nonfinite labels')
            row=[q,e,project(f,q),*f.ravel()]; rows.append(row); writer.writerow(row); handle.flush()
            print(f'{method}: q={q:+.3f} A, E={e:.8f} kcal/mol',flush=True)
    a=np.asarray(rows)
    # Check projected forces against off-grid finite differences.
    checks=[]; h=1e-4
    for q in (0.137, 0.413, -0.287):
        e,f=calc(geometry(q)[0]); ep,_=calc(geometry(q+h)[0]); em,_=calc(geometry(q-h)[0]); fd=-(ep-em)/(2*h)
        checks.append({'q_A':q,'projected_force':project(f,q),'finite_difference_force':fd,'abs_error':abs(project(f,q)-fd)})
    symmetry_E=float(np.max(np.abs(a[:,1]-a[::-1,1]))); symmetry_F=float(np.max(np.abs(a[:,2]+a[::-1,2])))
    meta.update({'coordinate':'signed N height, fixed N-H distance, three H at 120 degrees', 'bond_A':BOND,'grid_points':53,'qmax_A':QMAX,'energy_unit':'kcal/mol','force_unit':'kcal/mol/angstrom','elapsed_s':time.perf_counter()-start,'python':platform.python_version(),'numpy':np.__version__,'finite_difference_checks':checks,'reflection_max_energy_error':symmetry_E,'reflection_max_force_error':symmetry_F})
    if max(c['abs_error'] for c in checks)>0.05 or symmetry_E>0.01 or symmetry_F>0.05:
        raise RuntimeError(f'Physical validation failed: {meta}')
    tmp.replace(out/'reference.csv'); (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    with (out/'geometries.xyz').open('w') as fh:
        for q in a[:,0]:
            fh.write(f'4\nq={q:+.3f} angstrom; fixed N-H={BOND}\n')
            for s,r in zip(SYMBOLS,geometry(q)[0]): fh.write(f'{s} {r[0]:.9f} {r[1]:.9f} {r[2]:.9f}\n')
    return meta

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--method',choices=['mmff','dft'],required=True); p.add_argument('--threads',type=int,default=2); a=p.parse_args(); print(json.dumps(generate(a.method,a.threads),indent=2))
