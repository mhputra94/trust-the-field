#!/usr/bin/env python3
"""Larger-font, dark-theme figures for the 2-min video (readable when shown big)."""
import sys, os
sys.path.insert(0, "src")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from holo_challenge import noise_sim as ns
from holo_challenge.core import reconstruct
from holo_challenge.reconstruct_v2 import reconstruct_stack

OUT = "results"; os.makedirs(OUT, exist_ok=True)
BG="#0a111e"
plt.rcParams.update({"figure.facecolor":BG,"savefig.facecolor":BG,"axes.facecolor":"#0c1a30",
    "text.color":"#eaf1f9","axes.edgecolor":"#2a3b52","axes.labelcolor":"#cfe0f0",
    "xtick.color":"#cfe0f0","ytick.color":"#cfe0f0","font.size":20,"axes.titlesize":23})
def al(p,t):
    s=float((p*t).sum()/((p**2).sum()+1e-12)); return p*s

# ---------- FIG pipeline (big fonts) ----------
seed=1; cfg=ns.NoiseConfig()
o,r,_,_=ns.simulate(seed,cfg); truth=ns.base_scene(seed)[0]; truth-=truth.mean()
rec1=reconstruct(o[0],r[0]).phase; rec1-=rec1.mean()
rec16,_=reconstruct_stack(o,r,radius="auto",combine="coherent"); rec16=al(rec16,truth)
vl=float(np.percentile(np.abs(truth),99))
fig,ax=plt.subplots(1,4,figsize=(17,4.8))
for a,(t,im,cm) in zip(ax,[("Ground truth",truth,"twilight"),("Raw hologram",o[0],"gray"),
        ("1 frame",rec1,"twilight"),("16 frames",rec16,"twilight")]):
    vmin,vmax=(None,None) if cm=="gray" else (-vl,vl)
    a.imshow(im,cmap=cm,vmin=vmin,vmax=vmax); a.set_title(t,fontsize=26,pad=12); a.axis("off")
fig.tight_layout(); fig.savefig(f"{OUT}/vid_pipeline.png",dpi=120,bbox_inches="tight")
print("vid_pipeline"); plt.close(fig)

# ---------- FIG coherent (big) ----------
cfg=ns.NoiseConfig(counts=6,visibility=0.20); seed=2
o,r,_,_=ns.simulate(seed,cfg); truth=ns.base_scene(seed)[0]; truth-=truth.mean()
B=16; inn=(slice(B,-B),slice(B,-B)); rms=lambda a,b:float(np.sqrt(((a-b)[inn]**2).mean()))
pa,_=reconstruct_stack(o,r,radius="auto",combine="phase"); pa=al(pa,truth)
co,_=reconstruct_stack(o,r,radius="auto",combine="coherent"); co=al(co,truth)
nsl=[1,2,4,8,16]; cp,cc=[],[]
for n in nsl:
    mp,_=reconstruct_stack(o[:n],r[:n],radius="auto",combine="phase")
    mc,_=reconstruct_stack(o[:n],r[:n],radius="auto",combine="coherent")
    cp.append(rms(al(mp,truth),truth)); cc.append(rms(al(mc,truth),truth))
vl=float(np.percentile(np.abs(truth),99))
fig,ax=plt.subplots(1,4,figsize=(17,4.8))
for a,(t,im) in zip(ax[:3],[("phase-avg  RMSE %.3f"%rms(pa,truth),pa),
        ("coherent  RMSE %.3f"%rms(co,truth),co),("ground truth",truth)]):
    a.imshow(im,cmap="twilight",vmin=-vl,vmax=vl); a.set_title(t,fontsize=23,pad=10); a.axis("off")
ax[3].plot(nsl,cp,"o-",color="#ef6b6b",lw=3,ms=9,label="phase-avg")
ax[3].plot(nsl,cc,"o-",color="#3ad6c7",lw=3,ms=9,label="coherent")
ax[3].set_xlabel("frames"); ax[3].set_ylabel("RMSE (rad)"); ax[3].legend(frameon=False,fontsize=19)
ax[3].grid(alpha=0.15); ax[3].set_title("accumulation",fontsize=23)
fig.tight_layout(); fig.savefig(f"{OUT}/vid_coherent.png",dpi=120,bbox_inches="tight")
print("vid_coherent"); plt.close(fig)

# ---------- FIG eval (dark, ours highlighted) ----------
labels=["fixed-4","fixed-16","baseline","trust-gate\n(ours)"]
wrong=[82,92,6,2]; cov=[99,84,91,94]; frames=[8,32,30,25.6]
col=["#4a6079","#4a6079","#4a6079","#3ad6c7"]
fig,ax=plt.subplots(1,3,figsize=(17,5.2))
for a,(vals,ttl,ref) in zip(ax,[(wrong,"Confidently WRONG  (lower better)",None),
        (cov,"Interval coverage  (%)",95),(frames,"Frame cost  (obj+ref)",None)]):
    bars=a.bar(labels,vals,color=col,width=0.68)
    a.set_title(ttl,fontsize=22,pad=12)
    for b,v in zip(bars,vals):
        a.text(b.get_x()+b.get_width()/2,v+ (max(vals)*0.02),
               f"{v:g}",ha="center",va="bottom",fontsize=20,color="#eaf1f9",fontweight="bold")
    if ref: a.axhline(ref,ls="--",color="#54d08a",lw=2); a.text(2.6,ref+1,"95% target",color="#54d08a",fontsize=16)
    a.tick_params(axis="x",labelsize=17); a.set_ylim(0,max(vals)*1.18)
fig.tight_layout(); fig.savefig(f"{OUT}/vid_eval.png",dpi=120,bbox_inches="tight")
print("vid_eval"); plt.close(fig)
