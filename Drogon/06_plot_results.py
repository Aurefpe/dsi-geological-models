"""Plot Drogon results locally. PNG only. Never mix one-epoch and full outputs."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from drogon_config import MASTER, REFERENCE, GENERATED, SEEDS

ACTION = "smoke"  # prior, smoke, full
RUN = "v01"
LOO_FOLDER = ""   # optional folder name inside generated/loocv; default latest complete run
DPI = 350
YMAX_A2 = (None, None)  # oil and water in m3/day; None for automatic limits
LABELS = [f"M{i}" for i in range(1,11)]


def read(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def save(fig, out, name):
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/(name+".png"),dpi=DPI,bbox_inches="tight",pad_inches=.09)
    plt.close(fig)
    print("Saved",out/(name+".png"))


def rates(m, ref, out, cycles=None, smoke=False):
    days = m["days"]
    truth = m["truth"][m["truth_realization"]==ref["r_true"]].squeeze(0)
    fig,axs = plt.subplots(4,5,figsize=(15,9.4),sharex=True,sharey="row")
    fig.subplots_adjust(left=.07,right=.99,top=.89 if smoke else .92,bottom=.08,hspace=.31,wspace=.12)
    if smoke:
        fig.suptitle("SMOKE TEST ONLY · One-epoch networks · Not scientific results",color="#ac2424",weight="bold")
    for p,phase in enumerate(("Oil","Water")):
        col = 1+4*p
        group = axs[2*p:2*p+2].ravel()
        for i,ax in enumerate(group):
            x = m["prior"][m["prior_concept"]==i+1,:,col]
            sets = [(x,"#303844","#dfe3e8","Prior")]
            if cycles is not None:
                sets.append((cycles[i,p,4,:,:,1],"#006998","#91c9e9","DSI"))
            for data,color,fill,label in sets:
                ax.fill_between(days,*np.percentile(data,[5,95],axis=0),color=fill,label=label+" P5–P95")
                ax.plot(days,data.mean(0),color=color,lw=1.6,label=label+" mean")
            ax.plot(days,truth[:,col],"--",color="#bb342c",lw=1.2,label="True response")
            ax.scatter(ref["days"],ref["d_obs"][:,col],color="#bb342c",edgecolors="white",
                       linewidths=.35,s=17,zorder=5,label="Observations",clip_on=False)
            ax.axvline(ref["days"][-1],color="#454545",ls=":",lw=1.2,label="End of history")
            ax.set_title(LABELS[i],loc="left",fontsize=11)
            ax.set_xticks([120,1124,1900,2677])
            ax.set_xlim(70,2730)
            ax.grid(alpha=.16)
            ax.set_axisbelow(True)
            if i%5==0:
                ax.set_ylabel(phase+" rate, A2 (m³/day)")
        top = YMAX_A2[p] or 1.07*max(ax.dataLim.ymax for ax in group)
        for ax in group:
            ax.set_ylim(0,top)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="upper center",
               bbox_to_anchor=(.5,.958 if smoke else .995),ncol=7,frameon=False)
    fig.supxlabel("Time (days)",fontsize=12)
    name = "Drogon_A2_prior" if cycles is None else ("SMOKE_A2" if smoke else "Drogon_A2_136")
    save(fig,out,name)


def selection(d,m,out):
    if d["lp"].shape!=(5,50,2,10,17) or d["weights"].shape!=(5,50,10):
        raise ValueError("Expected 5 seeds, 50 histories, 10 concepts and 17 folds")
    for key,expected in [("owner",m["truth_concept"]),("realization",m["truth_realization"]),
                         ("seeds",SEEDS),("days",m["days"][:17]),("names",m["names"])]:
        np.testing.assert_array_equal(d[key],expected)
    np.testing.assert_allclose(d["weights"].sum(-1),1)
    if not np.isfinite(d["lp"]).all():
        raise ValueError("Nonfinite predictive score")
    best = d["lp"].sum(2).sum(-1).argmax(-1)
    print("Generating concept ranked first:",f"{np.mean(best+1==d['owner']):.1%}")
    selected = np.stack([np.bincount(v,minlength=10) for v in best])
    fig,axs = plt.subplots(1,2,figsize=(13,4.6),sharey=True,layout="constrained")
    x = np.arange(10)
    top = 6
    for ax,v,title,col,lab in zip(axs,[selected,d["weights"].sum(1)],
            ["(a) Highest ELPD","(b) Stacking"],["#006c9a","#008269"],
            ["Number of histories","Sum of stacking weights"]):
        avg,err = v.mean(0),v.std(0,ddof=1)
        top = max(top,float((avg+err).max()))
        ax.bar(x,avg,yerr=err,capsize=3,color=col,width=.64)
        ax.axhline(5,ls="--",color="#383838",lw=1)
        for i,y in enumerate(avg):
            ax.text(i,y+err[i]+.35,f"{y:.1f}",ha="center",fontsize=9)
        ax.set_xticks(x,LABELS)
        ax.set_title(title,loc="left")
        ax.set_ylabel(lab)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    axs[0].set_ylim(0,top*1.14+1)
    fig.supxlabel("Conceptual model · Mean ± SD over five seeds · Dashed line indicates equal allocation",fontsize=10)
    save(fig,out,"Drogon_selection_136")


def distances(rows,out):
    mat = np.full((2,10,10),np.nan)
    for row in rows:
        p = ["oil","water"].index(row["phase"])
        a,b = int(row["A"])-1,int(row["B"])-1
        mat[p,a,b] = mat[p,b,a] = float(row["D"])
    if len(rows)!=90 or np.isfinite(mat).sum()!=180:
        raise ValueError("Expected 45 different pairs per phase")
    fig,axs = plt.subplots(1,2,figsize=(13,6),layout="constrained")
    for ax,v,title in zip(axs,mat,["(a) Oil","(b) Water"]):
        im = ax.imshow(np.ma.masked_invalid(v),vmin=0,vmax=max(.8,np.nanmax(mat)),cmap="viridis")
        ax.set_xticks(range(10),LABELS)
        ax.set_yticks(range(10),LABELS)
        ax.set_title(title,loc="left")
        for i,j in np.ndindex(10,10):
            ax.text(j,i,"–" if i==j else f"{v[i,j]:.2f}",ha="center",va="center",
                    fontsize=8,color="white" if v[i,j]<im.norm.vmax*.5 else "black")
    fig.colorbar(im,ax=axs,label=r"Permutation-adjusted $D_{\mathrm{WS}}$",shrink=.8)
    save(fig,out,"Drogon_Wasserstein")


def sensitivity(rows,out):
    keys = ["reference","history","intermediate","latent16","latent128","raw","first_encoder","second_encoder"]
    labels = ["Reference (34 times, 64 latent)","First 17 times","First 26 times","16 latent variables",
              "128 latent variables","Scaled responses","First model’s encoder","Second model’s encoder"]
    vals = {(r["phase"],r["setting"]):float(r["mean_D"]) for r in rows}
    y = np.arange(len(keys))
    fig,ax = plt.subplots(figsize=(9,5.3),layout="constrained")
    for phase,dy,color in [("oil",-.15,"#006998"),("water",.15,"#008269")]:
        v = [vals[phase,k] for k in keys]
        ax.barh(y+dy,v,height=.27,label=phase.title(),color=color)
        for i,value in enumerate(v):
            ax.text(value+.006,y[i]+dy,f"{value:.3f}",va="center",fontsize=8)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlim(0,max(vals.values())*1.2+.03)
    ax.set_xlabel(r"Mean $D_{\mathrm{WS}}$ over 45 model pairs")
    ax.legend(ncol=2,frameon=False,loc="lower right",bbox_to_anchor=(1,1))
    save(fig,out,"Drogon_sensitivity")


def main():
    if ACTION not in ("prior","smoke","full") or DPI<350:
        raise ValueError("Check ACTION and DPI")
    m,ref = load(MASTER),load(REFERENCE)
    np.testing.assert_array_equal(m["days"][:17],ref["days"])
    np.testing.assert_array_equal(m["names"],ref["names"])
    base = GENERATED/"figures"
    rates(m,ref,base/"prior")
    if ACTION=="prior":
        return
    tag = f"{ACTION}_both_{RUN}"
    folder = GENERATED/"dsi"/tag
    if not (folder/"COMPLETE").exists():
        raise FileNotFoundError(f"Complete step 02 first: {folder}")
    d = load(folder/"cycles34.npz")
    if d["action"].item()!=ACTION or d["cycles"].shape!=(10,2,5,95,34,4):
        raise ValueError("DSI run type or dimensions do not match")
    for key,expected in [("days",m["days"]),("names",m["names"]),("obs",ref["d_obs"])]:
        np.testing.assert_array_equal(d[key],expected)
    out = base/tag
    rates(m,ref,out,d["cycles"],ACTION=="smoke")
    if ACTION=="smoke":
        print("PLOT SMOKE PASSED. Steps 03–05 do not save smoke scores.")
        return
    root = GENERATED/"loocv"
    runs = sorted(p for p in root.glob(tag+"_*") if (p/"COMPLETE").is_file())
    loo = root/LOO_FOLDER if LOO_FOLDER else (runs[-1] if runs else None)
    if loo is None or not (loo/"COMPLETE").is_file() or not loo.name.startswith(tag+"_"):
        raise FileNotFoundError("Complete step 03 in full mode, or check LOO_FOLDER")
    print("LOO source:",loo)
    selection(load(loo/"Drogon_predictions.npz"),m,out)
    for name,file,draw in [("wasserstein","drogon_w2_pairs.csv",distances),
                           ("sensitivity","summary.csv",sensitivity)]:
        src = GENERATED/name/tag
        if not (src/"COMPLETE").is_file():
            raise FileNotFoundError(f"Missing full run: {src}")
        draw(read(src/file),out)
    print("PLOTS COMPLETE:",out)


if __name__=="__main__":
    main()
