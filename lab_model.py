import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import numpy as np
def number(label,default,lo,hi,step=None,integer=False):
    return dict(label=label,default=default,min=lo,max=hi,step=step,integer=integer)
def choice(label,default,choices):return dict(label=label,default=default,choices=choices)
def series(name,x,y):return dict(name=name,x=np.asarray(x,float).tolist(),y=np.asarray(y,float).tolist())
def result(metrics,xlabel,ylabel,curves,note):return dict(metrics=metrics,plot=dict(xlabel=xlabel,ylabel=ylabel,series=curves),note=note)

from functools import lru_cache
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsRegressor
from transmon_recovery.physics import transmon_f01
from transmon_recovery.spectroscopy import noisy_spectroscopy_features,noisy_feature_vector
from transmon_recovery.data import generate_dataset
TITLE="Transmon Hamiltonian recovery"
DESCRIPTION="A supervised nearest-neighbor benchmark using synthetic charge-sweep spectroscopy, independently held-out data, and a direct coupling reading."
PARAMS={"EJ":number("True EJ/h (GHz)",15,5,25,.1),"EC":number("True EC/h (GHz)",.25,.1,.5,.01),"g":number("True g (GHz)",.15,.05,.3,.01),"noise":choice("Spectral noise σ","0.01",["0","0.01","0.03"]),"seed":number("Query seed",123,0,99999,1,True)}
@lru_cache(maxsize=3)
def benchmark(noise):
    X,y=generate_dataset(160,noise_sigma=noise,seed=42)
    model=make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=5,weights="distance"))
    model.fit(X[:120],y[:120]);pred=model.predict(X[120:])
    mae=np.mean(np.abs(pred-y[120:]),axis=0);base=np.mean(np.abs(y[:120].mean(axis=0)-y[120:]),axis=0)
    return model,mae,base
def run(EJ,EC,g,noise,seed):
    sigma=float(noise);model,mae,base=benchmark(sigma);rng=np.random.default_rng(seed)
    features=noisy_feature_vector(EJ,EC,g,noise_sigma=sigma,rng=rng);pred=model.predict(features[None,:])[0]
    f,signal,true=noisy_spectroscopy_features(EJ,EC,noise_sigma=sigma,rng=rng)
    metrics={"Estimated EJ/h (GHz)":float(pred[0]),"Estimated EC/h (GHz)":float(pred[1]),"Estimated g (GHz)":float(pred[2]),"Held-out EJ MAE":float(mae[0]),"Mean baseline EJ MAE":float(base[0]),"Held-out EC MAE":float(mae[1]),"Mean baseline EC MAE":float(base[1]),"Held-out g MAE":float(mae[2]),"Direct noisy g input":float(features[-1])}
    return result(metrics,"Frequency (GHz)","Synthetic signal",[series("Independent spectrum at ng=0",f,signal)],"120 synthetic training and 40 held-out samples, fixed training seed. KNN is an additional baseline, not the original GP/MLP result. g is directly supplied with noise; it is not recovered from spectral data alone. High EJ/EC can be poorly identifiable.")
def verify():
    from transmon_recovery.physics import build_transmon_hamiltonian
    H=build_transmon_hamiltonian(15,.25,0);assert np.allclose(H,H.T)
    e=np.linalg.eigvalsh(H);assert abs(transmon_f01(15,.25)-(e[1]-e[0]))<1e-10
    model,mae,base=benchmark(.01);assert np.all(np.isfinite(mae)) and np.all(mae>=0)
    a=noisy_feature_vector(15,.25,.1,noise_sigma=0,rng=np.random.default_rng(1));b=noisy_feature_vector(15,.25,.2,noise_sigma=0,rng=np.random.default_rng(1))
    assert np.allclose(a[:-1],b[:-1]) and a[-1]!=b[-1]
