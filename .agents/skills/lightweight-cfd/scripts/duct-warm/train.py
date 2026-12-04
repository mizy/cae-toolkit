"""@entry Train a geometry-to-MAC residual predictor. Only training/validation poses enter here."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

start = time.perf_counter()
torch.manual_seed(731)
torch.set_num_threads(1)
out = Path(sys.argv[1])
groups = json.loads((out/"manifest.json").read_text())["groups"]
scale = np.array([.02, .02, .02, .05], np.float32)

def dataset(poses):
    residuals = []
    for y,a in poses:
        stem = out / f"y{y}a{a}"
        seed = np.fromfile(str(stem)+".f32", "<f4").reshape(-1,4)
        mapped = np.fromfile(str(stem)+".map", "<f4").reshape(-1,4)
        residuals.append(((seed-mapped)/scale).ravel())
    return np.asarray(residuals), torch.tensor(poses,dtype=torch.float32)/torch.tensor([20,4])

train,x = dataset(groups["training"])
val,vx = dataset(groups["validation"])
mean=train.mean(axis=0)
center=(train-mean).astype(np.float64)
eigen,vec=np.linalg.eigh(center@center.T)
# Fixed rank. Standardize each output to give the smaller modes training signal.
rank=12
vec=vec[:, -rank:][:, ::-1]
amp=np.sqrt(eigen[-rank:][::-1]/len(train))
modes=(vec.T@center/np.sqrt(len(train))).astype(np.float32)
targets=torch.tensor((vec*np.sqrt(len(train))).astype(np.float32))
net=torch.nn.Sequential(torch.nn.Linear(2,32),torch.nn.Tanh(),torch.nn.Linear(32,32),
                        torch.nn.Tanh(),torch.nn.Linear(32,rank))
adam=torch.optim.Adam(net.parameters(), lr=.005)
best=float("inf")
for epoch in range(1501):
    loss=((net(x)-targets)**2).mean()
    adam.zero_grad()
    loss.backward()
    adam.step()
    if epoch%25==0:
        with torch.no_grad():
            score=float(np.mean((net(vx).numpy()@modes+mean-val)**2))
        if score<best:
            best,chosen=score,epoch
            state={k:v.detach().clone() for k,v in net.state_dict().items()}
net.load_state_dict(state)
layers=[dict(weights=m.weight.detach().tolist(),bias=m.bias.detach().tolist(),
             activation="linear" if i==4 else "tanh") for i,m in enumerate(net) if isinstance(m,torch.nn.Linear)]
physical=(np.vstack([mean,modes]).reshape(rank+1,-1,4)*scale).astype("<f4")
physical.tofile(out/"modes.f32")
(out/"model.json").write_text(json.dumps(dict(layers=layers,rank=rank,epoch=chosen,seed=731,
    train_poses=groups["training"],validation_poses=groups["validation"],seconds=time.perf_counter()-start,
    validation_scaled_rms=np.sqrt(best),mapped_validation_scaled_rms=float(np.sqrt((val**2).mean())),
    training_pod_energy=float((amp**2).sum()*len(train)/eigen.sum()))))
print("epoch",chosen,"validation RMS",np.sqrt(best),"mapped",np.sqrt((val**2).mean()))
