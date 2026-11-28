"""Matched energy-only vs energy + projected-force ridge regression."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from geometry import QMAX
ROOT = Path(__file__).resolve().parents[1]
# Fixed test split by absolute inversion coordinate.
TEST = np.array([0,3,6,9,12,15,18,21,24,25]); BUDGETS=(4,6,9,13); SEEDS=tuple(range(10))
CENTERS=np.linspace(0,1,8); WIDTH=.22; RIDGE=1e-5; LAMBDA=1.

def features(q):
    x=np.asarray(q,dtype=float).reshape(-1,1)/QMAX
    u=x-CENTERS; v=x+CENTERS
    a=np.exp(-.5*(u/WIDTH)**2); b=np.exp(-.5*(v/WIDTH)**2)
    phi=np.column_stack((np.ones(len(x)),(a+b)/2))
    dphi=np.column_stack((np.zeros(len(x)), -(u*a+v*b)/(2*WIDTH**2*QMAX)))
    return phi,dphi

def fit(q,e,f,force_weight):
    # Fit normalization on training energies only.
    offset=float(e[0]); scale=max(float(np.ptp(e)),1e-8); sf=scale/QMAX
    a,d=features(q); A=a/np.sqrt(len(q)); y=(e-offset)/scale/np.sqrt(len(q))
    if force_weight:
        A=np.vstack((A,-d*QMAX*np.sqrt(force_weight/len(q))))
        y=np.r_[y,f/sf*np.sqrt(force_weight/len(q))]
    penalty=np.eye(A.shape[1]); penalty[0,0]=0
    w=np.linalg.lstsq(np.vstack((A,np.sqrt(RIDGE)*penalty)),np.r_[y,np.zeros(len(penalty))],rcond=None)[0]
    return w,offset,scale

def predict(q, model):
    w,o,s=model; a,d=features(q); return o+s*(a@w),-s*(d@w)

def run(method):
    src=ROOT/'data'/method/'reference.csv'; meta=json.loads((src.parent/'metadata.json').read_text()); df=pd.read_csv(src)
    assert len(df)==53 and np.allclose(df.q_A,np.linspace(-QMAX,QMAX,53))
    # Use one branch to avoid duplicate symmetry-related samples.
    p=df[df.q_A>=0].reset_index(drop=True); q=p.q_A.to_numpy(); e=p.energy_kcal_mol.to_numpy(); f=p.force_q_kcal_mol_A.to_numpy()
    pool=np.setdiff1d(np.arange(len(q)),TEST); anchors=np.array([1,26]); assert np.all(np.isin(anchors,pool))
    remaining=np.setdiff1d(pool,anchors); reference_barrier=float(e[0]-e.min()); rows=[]; predictions=[]; splits=[]
    for seed in SEEDS:
        order=np.r_[anchors,np.random.default_rng(seed).permutation(remaining)]
        for n in BUDGETS:
            ids=order[:n]; assert len(set(ids)&set(TEST))==0
            splits.append({'seed':seed,'budget':n,'train_indices':ids.tolist(),'test_indices':TEST.tolist()})
            for name,weight in [('E',0.),('EF',LAMBDA)]:
                model=fit(q[ids],e[ids],f[ids],weight); ep,fp=predict(q,model); pred_barrier=float(ep[0]-ep.min())
                rows.append({'seed':seed,'budget':n,'model':name,'energy_mae':np.mean(np.abs(ep[TEST]-e[TEST])),'force_mae':np.mean(np.abs(fp[TEST]-f[TEST])),'barrier':pred_barrier,'barrier_abs_error':abs(pred_barrier-reference_barrier)})
                if seed==0 and n==6:
                    for i in range(len(q)): predictions.append({'model':name,'q_A':q[i],'energy_ref':e[i],'energy_pred':ep[i],'force_ref':f[i],'force_pred':fp[i],'split':'train' if i in ids else 'test' if i in TEST else 'unused'})
    r=pd.DataFrame(rows); out=ROOT/'results'/method; out.mkdir(parents=True,exist_ok=True)
    r.to_csv(out/'metrics_per_seed.csv',index=False); pd.DataFrame(predictions).to_csv(out/'example_predictions.csv',index=False)
    (out/'splits.json').write_text(json.dumps(splits,indent=2))
    cols=['energy_mae','force_mae','barrier_abs_error']; summary=r.groupby(['budget','model'])[cols].agg(['mean','std']); summary.to_csv(out/'summary.csv')
    wide=r.pivot(index=['seed','budget'],columns='model',values=cols)
    paired=pd.DataFrame({k:wide[k]['E']-wide[k]['EF'] for k in cols}).reset_index(); paired.to_csv(out/'paired_gains.csv',index=False)
    (out/'run.json').write_text(json.dumps({'reference':meta['method'],'reference_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'reference_grid_barrier_kcal_mol':reference_barrier,'reference_grid_minimum_abs_q_A':float(q[e.argmin()]),'test_indices':TEST.tolist(),'budgets':list(BUDGETS),'seeds':list(SEEDS),'width':WIDTH,'centers':CENTERS.tolist(),'ridge':RIDGE,'lambda':LAMBDA,'metrics_note':'Energy and force MAE use held-out nonnegative coordinates only. Grid barrier uses q=0 and minimum of the entire fixed scan. Seed variation reflects training selection, not independent molecules. No test-tuned parameters.'},indent=2))
    # Shift energies for plotting only.
    label=meta['method']; colors={'E':'#C16637','EF':'#147D80'}; plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    pred=pd.DataFrame(predictions); fig,ax=plt.subplots(figsize=(8,4.8)); ax.plot(df.q_A,df.energy_kcal_mol-e.min(),color='#26354A',lw=2,label='Reference')
    for name in ('E','EF'):
        d=pred[pred.model==name]; xp=np.r_[-d.q_A.to_numpy()[:0:-1],d.q_A]; yp=np.r_[d.energy_pred.to_numpy()[:0:-1],d.energy_pred]-e.min(); ax.plot(xp,yp,'--',color=colors[name],label=name+' model')
    d=pred[(pred.model=='E')&(pred.split=='train')]; ax.scatter(d.q_A,d.energy_ref-e.min(),facecolors='white',edgecolors='#26354A',s=45,zorder=5,label='Training geometries')
    ax.set(xlabel='Signed inversion coordinate q (Å)',ylabel='Energy relative to reference minimum (kcal/mol)',title='Ammonia inversion | 6 training geometries, seed 0'); ax.legend(frameon=False,ncol=2); fig.text(.12,.01,label,fontsize=9); fig.tight_layout(rect=[0,.045,1,1]); fig.savefig(out/'01_energy_profile.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.plot(q,f,color='#26354A',lw=2,label='Reference')
    for name in ('E','EF'):
        d=pred[pred.model==name]; ax.plot(d.q_A,d.force_pred,'--',color=colors[name],label=name+' model')
    ax.scatter(pred[(pred.model=='E')&(pred.split=='test')].q_A,pred[(pred.model=='E')&(pred.split=='test')].force_ref,s=24,color='#26354A',label='Held-out geometries'); ax.axhline(0,color='.75',lw=.8); ax.set(xlabel='q (Å)',ylabel='Generalized force (kcal/mol/Å)',title='Force consistency | 6 training geometries, seed 0'); ax.legend(frameon=False); fig.text(.12,.01,label,fontsize=9); fig.tight_layout(rect=[0,.045,1,1]); fig.savefig(out/'02_force_profile.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.9)); titles=['Held-out energy MAE','Held-out force MAE','Grid-barrier absolute error']; units=['kcal/mol','kcal/mol/Å','kcal/mol']
    for ax,k,t,u in zip(axes,cols,titles,units):
        for name in ('E','EF'):
            g=r[r.model==name].groupby('budget')[k]; mu=g.mean(); sd=g.std(); ax.errorbar(mu.index,mu,yerr=sd,marker='o',capsize=3,color=colors[name],label=name)
        ax.set(title=t,xlabel='Training geometries',ylabel=u,xticks=BUDGETS); ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False); fig.text(.07,.01,label+' | Mean ± SD over 10 nested training draws; fixed test set',fontsize=9); fig.tight_layout(rect=[0,.055,1,1]); fig.savefig(out/'03_learning_curves.png',dpi=180); plt.close(fig)
    print(summary.to_string()); print('Reference grid barrier:',reference_barrier); return r

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--method',choices=['mmff','dft'],required=True); a=p.parse_args(); run(a.method)
