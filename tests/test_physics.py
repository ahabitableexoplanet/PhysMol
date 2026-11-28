import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from geometry import geometry, BOND, project
from experiment import features, fit, predict, TEST, BUDGETS
from generate import make_backend

def test_geometry_and_jacobian():
    for q in [-.65,-.3,0,.3,.65]:
        r,j=geometry(q); h=1e-6
        assert np.allclose(np.linalg.norm(r[1:]-r[0],axis=1),BOND)
        assert np.allclose(j,(geometry(q+h)[0]-geometry(q-h)[0])/(2*h),atol=1e-8)

def test_basis_derivatives_and_reflection():
    q=np.linspace(-.65,.65,21); a,d=features(q); ar,dr=features(-q); h=1e-6
    assert np.allclose(a,ar) and np.allclose(d,-dr)
    assert np.allclose(d,(features(q+h)[0]-features(q-h)[0])/(2*h),atol=1e-8)

def test_prediction_is_conservative():
    q=np.array([.025,.2,.4,.65]); e=(q*q-.16)**2; f=-4*q*(q*q-.16)
    for weight in [0,1]:
        m=fit(q,e,f,weight); x=np.linspace(-.6,.6,17); h=1e-6
        assert np.allclose(predict(x,m)[1],-(predict(x+h,m)[0]-predict(x-h,m)[0])/(2*h),atol=1e-6)

def test_mmff_projected_force():
    calc,_=make_backend('mmff'); q=.231; h=1e-5
    _,f=calc(geometry(q)[0]); e1,_=calc(geometry(q+h)[0]); e0,_=calc(geometry(q-h)[0]);
    assert abs(project(f,q)+(e1-e0)/(2*h))<1e-5

def test_nested_split_manifest():
    import json
    root=Path(__file__).resolve().parents[1]; d=json.loads((root/'results/mmff/splits.json').read_text())
    for seed in range(10):
        rows=[v for v in d if v['seed']==seed]; prev=set()
        for row,n in zip(rows,BUDGETS):
            current=set(row['train_indices']); assert len(current)==n and prev<=current and not current&set(TEST); prev=current
