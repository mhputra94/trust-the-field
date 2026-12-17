#!/usr/bin/env python3
"""Generate presentation figures from the simulator (no external data)."""
import sys, os
sys.path.insert(0, "src")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from holo_challenge import noise_sim as ns
from holo_challenge.core import reconstruct
from holo_challenge.reconstruct_v2 import reconstruct_stack

OUT = "results"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.facecolor":"#0a111e","savefig.facecolor":"#0a111e",
    "text.color":"#eaf1f9","axes.edgecolor":"#2a3b52","axes.labelcolor":"#cfe0f0",
    "xtick.color":"#9fb0c3","ytick.color":"#9fb0c3","font.size":13})
def al(p,t):
    s=float((p*t).sum()/((p**2).sum()+1e-12)); return p*s

# ---------- FIG 1: pipeline (truth -> hologram -> recon) ----------
seed=1; cfg=ns.NoiseConfig()
o,r,_,_=ns.simulate(seed,cfg); truth=ns.base_scene(seed)[0]; truth-=truth.mean()
rec1=reconstruct(o[0],r[0]).phase; rec1-=rec1.mean()      # single frame, shown raw (noisy)
rec16,_=reconstruct_stack(o,r,radius="auto",combine="coherent"); rec16=al(rec16,truth)
vl=float(np.percentile(np.abs(truth),99))
fig,ax=plt.subplots(1,4,figsize=(16,4.3))
panels=[("Ground-truth phase",truth,"twilight"),
        ("One raw hologram (fringes)",o[0],"gray"),
        ("Reconstructed · 1 frame",rec1,"twilight"),
        ("Reconstructed · 16 frames",rec16,"twilight")]
for a,(t,im,cm) in zip(ax,panels):
    vmin,vmax=(None,None) if cm=="gray" else (-vl,vl)
    a.imshow(im,cmap=cm,vmin=vmin,vmax=vmax); a.set_title(t,fontsize=14); a.axis("off")
fig.suptitle("From a noisy hologram to a trustworthy phase map",fontsize=17,y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_pipeline.png",dpi=120,bbox_inches="tight")
print("saved fig_pipeline.png")

# ---------- FIG 2: coherent vs phase at low dose ----------
cfg=ns.NoiseConfig(counts=6,visibility=0.20)
seed=2
o,r,_,_=ns.simulate(seed,cfg); truth=ns.base_scene(seed)[0]; truth-=truth.mean()
pa,_=reconstruct_stack(o,r,radius="auto",combine="phase")
co,_=reconstruct_stack(o,r,radius="auto",combine="coherent")
pa=al(pa,truth); co=al(co,truth)
B=16; inn=(slice(B,-B),slice(B,-B))
rms=lambda a,b:float(np.sqrt(((a-b)[inn]**2).mean()))
# rmse-vs-frames curve
ns_list=[1,2,4,8,16]; cp,cc=[],[]
for n in ns_list:
    mp,_=reconstruct_stack(o[:n],r[:n],radius="auto",combine="phase")
    mc,_=reconstruct_stack(o[:n],r[:n],radius="auto",combine="coherent")
    cp.append(rms(al(mp,truth),truth)); cc.append(rms(al(mc,truth),truth))
vl=float(np.percentile(np.abs(truth),99))
fig,ax=plt.subplots(1,4,figsize=(16,4.3))
for a,(t,im) in zip(ax[:3],[("Phase-average (16f)",pa),("Coherent (16f)",co),("Ground truth",truth)]):
    a.imshow(im,cmap="twilight",vmin=-vl,vmax=vl); a.axis("off")
    rr = rms(im,truth) if t!="Ground truth" else None
    a.set_title(t+(f"\nRMSE={rr:.3f}" if rr is not None else ""),fontsize=13)
ax[3].plot(ns_list,cp,"o-",color="#ef6b6b",lw=2.5,ms=7,label="phase-average")
ax[3].plot(ns_list,cc,"o-",color="#3ad6c7",lw=2.5,ms=7,label="coherent")
ax[3].set_xlabel("frames accumulated"); ax[3].set_ylabel("inner RMSE (rad)")
ax[3].set_title("Low-dose accumulation",fontsize=13)
ax[3].legend(frameon=False,fontsize=12); ax[3].set_facecolor("#0c1a30")
ax[3].grid(alpha=0.15)
fig.suptitle("Low dose: coherent accumulation avoids 2π branch cuts",fontsize=17,y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_coherent.png",dpi=120,bbox_inches="tight")
print("saved fig_coherent.png")
