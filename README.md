# PhysMol

**Physics-guided molecular machine learning | Shubham Yadav, IISERB**

[Read the scientific report (PDF)](report/research_report.pdf) · [LaTeX source](report/main.tex) · [Reproduce in Colab](run_in_colab.ipynb)

**Key result:** Force supervision reduced mean held-out DFT energy MAE from 2.3567 to 0.1753 kcal/mol (92.56%) at a four-geometry training budget. This is a result for one constrained ammonia inversion path, not evidence of transfer to unseen molecules.

**Research question:** At a fixed number of molecular geometries, can derivative supervision improve a learned constrained potential-energy profile?

**Scope:** The MMFF94 and B3LYP/6-31G(d) benchmarks are complete. The DFT dataset was generated in Colab. Re-fitting the exported DFT data reproduced the reported metrics to numerical precision. Transfer learning on reactive molecular configurations is planned, not evaluated here.

## Reproduce

Use Python 3.11 or 3.12 on Linux/macOS, WSL on Windows, or the supplied standalone Colab notebook. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/generate.py --method mmff
python src/experiment.py --method mmff
python -m pytest -q
```

For DFT (requires internet to install PySCF):

```bash
python -m pip install -r requirements-dft.txt
python src/generate.py --method dft --threads 2
python src/experiment.py --method dft
```

The DFT script checks SCF convergence, finite values, reflection symmetry and finite-difference agreement before publishing a complete dataset. If it fails, inspect the exception and partial CSV; do not use the partial file. The DFT runtime depends on machine and convergence. Results are written to separate `data/dft/` and `results/dft/` folders. The existing MMFF results remain unchanged. The notebook creates the same scripts and runs the DFT commands; it does not require uploading the repository.

## Physical model

Neutral NH3, nitrogen at (0,0,q), H atoms in the xy plane at azimuths 0, 120, 240 degrees. Fixed N-H distance b=1.012 Å; H radial distance rho=sqrt(b²-q²). The scan has 53 signed q values, -0.65 to 0.65 Å in 0.025 Å increments. This chosen geometry path is not a relaxed scan. It is not a Hessian-confirmed transition state, nor a minimum-energy pathway. No ZPE, entropy, solvent, rates or experimental comparisons.

Forces are negative Cartesian energy gradients. Because H coordinates move with q, the generalized force is Fq = sum_i Fi · dRi/dq, NOT simply the nitrogen z-force. `geometry.py` implements the full chain rule. MMFF94 provides classical energies and analytical gradients through RDKit. PySCF RKS uses a neutral singlet, B3LYP, 6-31G(d), grid level 4, grid-response nuclear gradients, and SCF tolerance 1e-10 Ha. The script converts Ha to kcal/mol and Ha/Bohr to kcal/mol/Å. Both backends use the same geometry. DFT reference is approximate, not experimental truth.

## Controlled experiment

An even Gaussian radial-basis model E(q)=offset+s sum_j w_j phi_j(q) plus a constant enforces E(-q)=E(q). Each basis is the mean of Gaussians centered at +c and -c on x=q/0.65, width 0.22 in x; eight centers uniformly spaced in [0,1]. The force is -dE/dq analytically. An even energy implies an odd force. Same model features, ridge penalty 1e-5 (excluding intercept), training geometries and energy scaling for both arms. E uses energy loss alone; EF adds equally weighted normalized force loss. Energy scale s is the training energy range; force scale s/0.65 Å. Solve linear least squares directly, no neural network. No test-driven hyperparameter tuning.

The negative branch is a symmetry check, not independent examples. The nonnegative grid has 27 unique absolute-coordinate groups; 10 fixed test groups (indices 0,3,6,9,12,15,18,21,24,25) never enter training. Two near-boundary anchors (indices 1 and 26) are always trained; other training points sampled in nested budgets 4,6,9,13 across 10 paired seeds. 80 total fits. The test includes q=0 and the reference minimum for both reference methods. Report MAE on the 10 held-out coordinates. Grid-barrier estimate = E(0) − min E over the fixed nonnegative grid; this secondary metric uses the whole scan for reference/evaluation, not exclusively held-out coordinates. Mean ± sample SD across training draws is descriptive, not a population confidence interval.

## Results: MMFF94

Reference grid barrier: **6.6162 kcal/mol**, grid minimum at |q|=0.375 Å. This is a classical constrained-path value, not a DFT or experimental barrier.

| Training geometries | E energy MAE | EF energy MAE | E force MAE | EF force MAE | E barrier error | EF barrier error |
|---:|---:|---:|---:|---:|---:|---:|
|4|2.586|0.192|35.636|3.397|2.836|0.299|
|6|0.732|0.125|11.826|2.132|0.256|0.172|
|9|0.303|0.094|5.348|1.629|0.137|0.053|
|13|0.167|0.033|3.486|1.045|0.105|0.016|

Energy and barrier error: kcal/mol; projected-force error: kcal/mol/Å. Energy and force MAE were lower with EF in every paired draw at all four budgets. Mean barrier error was also lower in all four budgets, but not in every individual draw. At 4 geometries, mean energy MAE decreased by ~92.6%; this is evidence for this particular classical path and model, not a general statement about chemical reactivity. Extra force labels are additional supervision, not equal total label counts or equal computational cost. Test points are correlated on one path, not unseen molecules; no transfer learning, experimental validation or statistical generalization is demonstrated.

![Energy profile](results/mmff/01_energy_profile.png)
![Force profile](results/mmff/02_force_profile.png)
![Learning curves](results/mmff/03_learning_curves.png)

## Results: DFT (primary benchmark)

RKS B3LYP/6-31G(d), PySCF 2.11.0, 53 geometries, 153 seconds including off-grid validation. Constrained grid barrier **6.3980 kcal/mol**, grid minimum at |q|=0.375 Å.

| Training geometries | E energy MAE | EF energy MAE | E force MAE | EF force MAE | E barrier error | EF barrier error |
|---:|---:|---:|---:|---:|---:|---:|
|4|2.3567|0.1753|32.4736|3.1124|2.5860|0.2712|
|6|0.6657|0.1144|10.7558|1.9578|0.2333|0.1565|
|9|0.2753|0.0864|4.8609|1.4981|0.1244|0.0484|
|13|0.1520|0.0306|3.1690|0.9658|0.0980|0.0146|

Units as above. EF wins 40/40 paired draws on each held-out metric, and 30/40 on the grid barrier metric. Four-geometry energy MAE decreases by 92.56%. Six-geometry EF outperforms thirteen-geometry E on both held-out metrics. These are geometry-budget comparisons, not equal-cost or equal-label comparisons. The two reference methods are compared on the same geometries: MMFF94 gives a barrier 0.2182 kcal/mol higher than DFT; mean absolute difference in independently minimum-shifted profiles is 0.2774 kcal/mol (maximum 1.7492). Agreement here does not establish experimental accuracy or transfer between methods.

![DFT energy profile](results/dft/01_energy_profile.png)
![DFT force profile](results/dft/02_force_profile.png)
![DFT learning curves](results/dft/03_learning_curves.png)

## Physical validation

The DFT generator requires SCF convergence and finite labels before publishing. All 53 exported rows are finite. Reference SHA-256 matches run.json. Recorded maximum off-grid force/finite-difference discrepancy: 4.314e-5 kcal/mol/Å; reflection errors: 8.004e-11 kcal/mol (energy), 1.097e-11 kcal/mol/Å (projected force). Independent re-fitting from the exported CSV reproduced all 80 model fits to numerical precision. Five local software tests passed. The DFT electronic-structure calculations were not independently repeated during this verification.

All 53 reference rows contain finite energies and forces. The full signed MMFF scan has zero numerical difference in reflected energies and odd projected forces at saved precision. Central finite difference checks at three off-grid coordinates have maximum absolute discrepancy 5.34e-6 kcal/mol/Å. Tests cover bond lengths, coordinate Jacobian, feature derivatives, model force consistency, MMFF gradient projection and split integrity. These establish numerical checks, not chemical accuracy.

## Repository guide

- `src/geometry.py` — geometry, Jacobian and unit constants.
- `src/generate.py` — independent MMFF and DFT backends, validation and XYZ/CSV export.
- `src/experiment.py` — matched models, fixed split, evaluation and plots.
- `tests/test_physics.py` — executable checks.
- `data/dft/` and `data/mmff/` — computed reference energies, Cartesian forces, projected forces, XYZ and metadata.
- `results/dft/` and `results/mmff/` — per-seed metrics, splits, predictions, summary, paired gains and figures.
- `report/` — scientific report (PDF), editable LaTeX source and figures.
- `run_in_colab.ipynb` — standalone DFT reproduction workflow (executed in Colab).

## Future research: towards reactive molecular potentials

The next phase of PhysMol will investigate a broader research question: **Does pretraining on quantum-mechanical energies and atomic forces reduce the amount of reactive data required to predict activation barriers for previously unseen chemical reactions?**

Planned experiments:

1. Extend the ammonia study to relaxed geometry scans and verify candidate transition states using vibrational frequencies and reaction-path connectivity.
2. Prepare ANI-1x and Transition1x subsets with compatible reference methods, consistent units and leakage-controlled splits.
3. Implement a PaiNN equivariant neural interatomic potential with forces derived from the predicted energy. Compare random initialization, energy-only pretraining, and energy-and-force pretraining on identical source subsets for the two pretrained models.
4. Fine-tune on matched reactive-data budgets and evaluate held-out reaction activation-barrier MAE, force errors, uncertainty across seeds and computational cost. Use the official formula-disjoint splits and audit cross-dataset overlap.

The current study isolates derivative supervision. The proposed extension will test whether that information transfers to reactive configurations and improves data efficiency. No transfer-learning experiment has been completed yet.


## References

- PySCF DFT: https://pyscf.org/user/dft
- PySCF DFT gradients example: https://github.com/pyscf/pyscf/blob/master/examples/grad/02-dft_grad.py
- RDKit MMFF force field API: https://www.rdkit.org/docs/source/rdkit.Chem.rdForceFieldHelpers.html
- Halgren, T. A. Merck molecular force field. I. Basis, form, scope, parameterization, and performance of MMFF94. J. Comput. Chem. 17, 490–519 (1996).
- Transition1x: https://doi.org/10.1038/s41597-022-01870-w
- ANI-1x and ANI-1ccx: https://doi.org/10.1038/s41597-020-0473-z
- PaiNN: https://proceedings.mlr.press/v139/schutt21a.html
