"""Plot a physical z slice of the extrapolation case and the four measured solver timings."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

slice_data, summary = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
fig = plt.figure(figsize=(11.5,5.6),layout="constrained")
sub = fig.subfigures(1,2,width_ratios=[1,1])
ax=sub[0].subplots()
s=summary["protocols"]["steady"]["cases"]
y=np.arange(len(s))
for j,(method,color,label) in enumerate([("cold","#607587","Cold"),("old","#9d7141","Mapped prior"),
                                       ("coarse","#8183aa","Coarse solve"),("ai","#008974","AI + MAC")]):
    values=[v[method]["totalMs"] for v in s.values()]
    bars=ax.barh(y+(j-1.5)*.18,values,.17,color=color,label=label)
    ax.bar_label(bars,padding=3,fmt="%.0f",fontsize=8)
ax.set(yticks=y,yticklabels=[f"{p:+} mm\n{a:+}°" for p,a in summary["groups"]["heldout"]],
       xlabel="End-to-end wall time (ms)",xlim=(0,730))
ax.invert_yaxis()
ax.legend(loc="upper center",bbox_to_anchor=(.49,-.12),ncol=2,frameon=False)
ax.set_axisbelow(True)
ax.grid(axis="x",color="#dedede")
ax.spines[["right","top"]].set_visible(False)
sub[0].suptitle("Time to the same acceptance gates",fontsize=14,fontweight="bold")
sub[1].suptitle("Held-out plate at +22 mm, −4.5°",fontsize=14,fontweight="bold")
axes=sub[1].subplots(3,1,sharex=True)
fields=[np.asarray(slice_data["fields"][k],float).reshape(slice_data["shape"]) for k in ("old","ai","reference")]
cmap=plt.colormaps["viridis"].with_extremes(bad="#d4d8d8")
norm=Normalize(vmin=min(0,min(np.nanmin(x) for x in fields)),vmax=max(np.nanmax(x) for x in fields))
for ax,f,title in zip(axes,fields,["Mapped prior","AI initial field","Converged 10 mm MAC reference"]):
    im=ax.imshow(f,origin="lower",extent=(0,.96,0,.4),cmap=cmap,norm=norm,interpolation="nearest",aspect="auto")
    ax.set_ylabel("y (m)")
    ax.set_title(title,loc="left",fontsize=10)
axes[-1].set_xlabel("x (m)")
sub[1].colorbar(im,ax=axes,shrink=.84,label="Streamwise velocity at z = 0.045 m (m/s)")
fig.savefig(sys.argv[3],dpi=160,bbox_inches="tight")
