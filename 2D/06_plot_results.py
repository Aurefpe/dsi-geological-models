"""Generate 2D PNG figures and tabular outputs from local workflow runs."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from config import ROOT, RUN, DAYS, STEPS, CONCEPTS, PHASES, PLOT_DPI
from prepare_inputs import load_observations, load_rates

# Spyder: smoke = 0-degree preview; prior = no training; run = paper outputs.
PLOT_ACTION = "smoke"
RAE_RUN = DSI_RUN = LOO_RUN = RUN
SENS_DIR = None  # Set to a completed sensitivity run if more than one exists.
GEN = ROOT / "generated"
COLORS = ["#34383e", "#358549", "#948627", "#426ac4"]
BLUE, RED = "#116789", "#ba2437"
END = DAYS[STEPS[-1]]
DPI = max(350, PLOT_DPI)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True})


def save(fig, out, name, smoke=False):
    if smoke:
        fig.suptitle("SMOKE TEST ONLY   /   0°   /   one training epoch",
                     color=RED, fontsize=11, fontweight="bold")
    fig.savefig(out / (name + ".png"), dpi=DPI, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
    print(name + ".png")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(out, name, headers, rows):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def axis(ax, p, obs=None):
    ax.axvline(END, color=RED, ls="--", lw=1)
    if obs is not None:
        take = obs["channel_index"] == 5*p
        ax.scatter(obs["obs_days"][take], obs["d_obs"][take], s=13, color=RED,
                   edgecolors="white", linewidths=.3, zorder=5)
    ax.set(xlim=(0, DAYS[-1]), xticks=[0, 1950, 3900, 5850, 7650], xlabel="Time (days)")
    ax.set_ylim(bottom=0,auto=True)
    ax.grid(alpha=.18)


def legend(fig, handles):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.01),
               frameon=False, ncol=len(handles) if fig.get_figwidth()>9 else 3, columnspacing=1.3)


def markers():
    return [Line2D([], [], color=RED, ls="--", label="End of history"),
            Line2D([], [], color=RED, marker="o", ls="", ms=5, label="Selected observations")]


def prior(out, obs):
    fig = plt.figure(figsize=(14, 8), layout="constrained")
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, .84])
    bars = fig.add_subplot(gs[2, :])
    rows, first = [], [None, None]
    for j, (c, color) in enumerate(zip(CONCEPTS, COLORS)):
        x = load_rates("prior_" + c)
        for p in range(2):
            ax = fig.add_subplot(gs[p, j], sharey=first[p])
            if j == 0:
                first[p] = ax
                ax.set_ylabel(f"{PHASES[p].capitalize()} rate, P1 (m³/day)")
            else:
                ax.tick_params(labelleft=False)
            y = x[:, :, 5*p]
            lo, hi = np.percentile(y, [5, 95], axis=0)
            ax.plot(DAYS, y.T, lw=.28, alpha=.045, color=color)
            ax.fill_between(DAYS, lo, hi, color=color, alpha=.21)
            ax.plot(DAYS, hi, color=color, lw=.9)
            axis(ax, p, obs)
            prefix = ("(a)  ", "(b)  ")[p] if j == 0 else ""
            ax.set_title(prefix+c+"°", loc="left")
        count = (x[:, STEPS, 5:] > 5.).any(axis=1).sum(axis=0)
        bars.bar(np.arange(5)+(j-1.5)*.18, 100*count/len(x), width=.175,
                 color=color, label=c+"°")
        rows.extend([c, "P"+str(k+1), v, len(x), 100*v/len(x)] for k,v in enumerate(count))
    bars.set(xticks=range(5), xticklabels=[f"P{k}" for k in range(1,6)],
             ylim=(0, 100), ylabel="Realizations with\nbreakthrough (%)")
    bars.set_title("(c)  Water breakthrough by day 3900", loc="left")
    bars.legend(ncol=4, frameon=False, loc="upper center")
    bars.grid(axis="y", alpha=.2)
    legend(fig, [Line2D([],[],color=".5",lw=.7,label="Prior realization"),
                 Patch(color=".65",alpha=.5,label="Prior P5–P95")] + markers())
    save(fig, out, "2D Prior well P1")
    table(out,"breakthrough",["concept","well","count","members","percent"],rows)


def reconstruction(out, folder, c, smoke):
    base = str(folder / "Oil_sep" / ("DIR-"+c.zfill(2)+"_oil_RAE"))
    x = load_rates("prior_"+c)[:, :, :5]
    rec = np.load(base+"_reconstructed_original.npy")
    z = np.load(base+"_latent.npy")
    with np.load(base+"_split.npz") as f:
        tr = f["train"]
    from sklearn.preprocessing import MinMaxScaler
    sc = MinMaxScaler((-1,1)).fit(x[tr].reshape(-1,5))
    scaled = sc.transform(x[:, STEPS[-1], :])[:,0]
    fig, ax = plt.subplots(2, 2, figsize=(10,6.8), layout="constrained")
    ax[0,1].sharey(ax[0,0])
    for j, (y, color) in enumerate(((x,"#555e64"), (rec,BLUE))):
        a = ax[0,j]
        a.plot(DAYS, y[:,:,0].T, color=color, alpha=.055, lw=.36)
        axis(a,0)
        a.set_ylabel("Oil rate, P1 (m³/day)")
        a.set_title(["(a) Original prior","(b) RAE reconstruction"][j],loc="left")
        a = ax[1,j]
        v = (scaled,z[:,0])[j].astype(float)
        a.hist(v,bins=30,density=True,color=color,alpha=.72,edgecolor="white",lw=.4)
        s, m = v.std(), v.mean()
        if s > 0:
            t = np.linspace(m-4*s,m+4*s,300)
            a.plot(t,np.exp(-.5*((t-m)/s)**2)/(s*np.sqrt(2*np.pi)),color=RED,label="Fitted normal")
            a.legend(frameon=False)
        a.set_title(["(c) Normalized P1 oil rate, day 3900","(d) Latent coordinate 1"][j],loc="left")
        a.set(xlabel=["Normalized oil rate","Latent value"][j],ylabel="Density")
    save(fig,out,"2D RAE",smoke)


def posterior(out, folder, obs, concepts, smoke):
    truth = load_rates("truth")
    for p, ph in enumerate(PHASES):
        for compare_truth in (False,True):
            n = len(concepts)
            fig, axes = plt.subplots(1,n,figsize=(14 if n>1 else 7,3.4),
                                     sharey=True,squeeze=False,layout="constrained")
            for j,c in enumerate(concepts):
                ax = axes[0,j]
                with np.load(folder/f"{ph}_{c}.npz") as f:
                    if bool(f["smoke"]) != smoke or len(f["observations"]) != (135,53)[p]:
                        raise ValueError("Unexpected DSI run")
                    np.testing.assert_array_equal(f["observations"],obs["d_obs"][obs["channel_index"]//5==p])
                    post = f["cycles"][-1,:,:,0]
                    if not compare_truth:
                        x = f["prior"][:,:,0]
                        lo,hi = np.percentile(x,[5,95],axis=0)
                        ax.fill_between(DAYS,lo,hi,color=COLORS[j],alpha=.24)
                        ax.plot(DAYS,x.mean(0),color="black",lw=1.3)
                lo,hi = np.percentile(post,[5,95],axis=0)
                ax.fill_between(DAYS,lo,hi,color=BLUE,alpha=.27)
                ax.plot(DAYS,post.mean(0),color=BLUE,lw=1.7)
                if compare_truth:
                    ax.plot(DAYS,truth[:,5*p],color=RED,lw=1.3)
                ax.set_title(c+"°",loc="left")
                axis(ax,p,obs)
            axes[0,0].set_ylabel(f"{ph.capitalize()} rate, P1 (m³/day)")
            handles = ([Line2D([],[],color=RED,label="True response")] if compare_truth else
                       [Patch(color=".55",alpha=.3,label="Prior P5–P95"),
                        Line2D([],[],color="black",label="Prior mean")])
            legend(fig, handles+[Patch(color=BLUE,alpha=.27,label="Posterior P5–P95"),
                         Line2D([],[],color=BLUE,label="Posterior mean")]+markers())
            name = "2D posterior_truth P1" if compare_truth else "2D posterior-prior-P1"
            save(fig,out,name+("_water" if p else ""),smoke)


def loo_table(out, folder):
    rows = read(folder/"summary.csv")
    if tuple(r["concept"] for r in rows) != CONCEPTS:
        raise ValueError("Unexpected LOO-CV concepts")
    shutil.copyfile(folder/"summary.csv",out/"Table_2.csv")
    lines = [r"\begin{tabular}{lccccc}",r"\toprule",
             r"Model & ELPD & $\Delta$ (SE) & Weight & 95\,\% interval & Coverage \\",
             r"\midrule"]
    for row in rows:
        c = row["concept"]
        def num(k):
            return float(row[k])
        d = "0" if c == row["reference"] else f"{num('delta'):.1f} ({num('mean_descriptive_paired_se'):.1f})"
        lines.append(f"Model \u0024{c}^\\circ$ & {num('elpd'):.1f} & {d} & {num('weight'):.4f} & "
                     f"{num('first_w_low'):.3f}--{num('first_w_high'):.3f} & {num('coverage'):.3f} "+r"\\")
    lines += [r"\bottomrule",r"\end{tabular}"]
    (out/"Table_2.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")


def separability(out):
    import hashlib
    def digest(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()
    def unique(paths):
        found = [p for p in paths if (p/"COMPLETE").is_file() and
                 (p/"COMPLETE").read_text().strip()=="run"]
        if len(found)!=1:
            raise ValueError("Select one completed full sensitivity folder in SENS_DIR or --sensitivity")
        return found[0]
    sens = unique([Path(SENS_DIR)] if SENS_DIR else (GEN/"sensitivity").glob("run_*"))
    meta = json.loads((sens/"protocol.json").read_text())
    ws = unique(p for p in (GEN/"wasserstein").glob("*") if (p/"protocol.json").is_file()
                and digest(p/"protocol.json")==meta["reference"] and (p/"pairs.csv").is_file()
                and digest(p/"pairs.csv")==meta["pairs"])
    data = read(ws/"pairs.csv")
    fig, axes = plt.subplots(1,2,figsize=(8.3,3.9),layout="constrained")
    mats = []
    for ph in PHASES:
        a = np.full((4,4),np.nan)
        for r in data:
            if r["view"]=="pooled" and r["phase"]==ph:
                i,j = CONCEPTS.index(r["first"]),CONCEPTS.index(r["second"])
                a[i,j]=a[j,i]=float(r["D"])
        if np.isfinite(a).sum()!=12:
            raise ValueError("Missing pairs")
        mats.append(a)
    top = max(float(np.nanmax(mats)),1e-8)
    for k,(ax,a) in enumerate(zip(axes,mats)):
        im=ax.imshow(a,cmap="Blues",vmin=0,vmax=top)
        labels=[c+"°" for c in CONCEPTS]
        ax.set(xticks=range(4),yticks=range(4),xticklabels=labels,yticklabels=labels)
        ax.set_title(["(a) Oil","(b) Water"][k],loc="left")
        for i,j in np.ndindex(a.shape):
            ax.text(j,i,"–" if i==j else f"{a[i,j]:.3f}",ha="center",va="center",
                    color="white" if a[i,j]>.62*top else "#16283a")
    fig.colorbar(im,ax=axes,label=r"$D_{\mathrm{WS}}$",shrink=.88)
    save(fig,out,"Wasserstein_C1_2D")
    shutil.copyfile(ws/"pairs.csv",out/"wasserstein_pairs.csv")
    vals = {}
    for r in read(sens/"sensitivity.csv"):
        key = tuple(int(r[k]) for k in ("latent","members","steps"))
        vals[key,r["phase"]]=float(r["mean_D"])
    for r in read(ws/"mean_D.csv"):
        vals[r["view"],r["phase"]]=float(r["mean_D"])
    settings = [("Latent dimension",str(i),(i,1000,55)) for i in (16,64,128)]
    settings += [("Members per model",str(i),(64,i,55)) for i in (95,500,1000)]
    settings += [("Report times",str(i),(64,1000,i)) for i in (30,43,55)]
    settings += [("Representation",v,v) for v in ("raw","pooled","first_encoder","second_encoder")
                 if (v,"oil") in vals]
    table(out,"Table_C1",["factor","setting","oil","water"],
          [[factor,label,vals[key,"oil"],vals[key,"water"]] for factor,label,key in settings])


def main():
    global SENS_DIR
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action",choices=["prior","smoke","run"],default=PLOT_ACTION)
    parser.add_argument("--sensitivity",default=SENS_DIR)
    args=parser.parse_args()
    SENS_DIR=args.sensitivity
    if args.action not in ("prior","smoke","run"):
        raise ValueError("Invalid PLOT_ACTION")
    smoke=args.action=="smoke"
    from datetime import datetime
    out=GEN/"figures"/(args.action+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    print("Output:",out)
    obs=load_observations()
    prior(out,obs)
    if args.action!="prior":
        mode="smoke" if smoke else "run"
        training="smoke" if smoke else "train"
        rae=GEN/"rae"/f"separate_{training}_{RAE_RUN}"
        ds=GEN/"dsi"/f"{mode}_{DSI_RUN}"
        loo=GEN/"loocv"/f"{mode}_{LOO_RUN}"
        for folder,expected in [(rae,training),(ds,mode),(loo,mode)]:
            marker=folder/"COMPLETE"
            if not marker.is_file() or marker.read_text().strip()!=expected:
                raise ValueError(f"Missing completed run: {folder}")
            if folder!=rae and json.loads((folder/"manifest.json").read_text())["networks"]!=rae.name:
                raise ValueError(f"RAE run mismatch in {folder}")
        reconstruction(out,rae,"0" if smoke else "45",smoke)
        posterior(out,ds,obs,CONCEPTS[:1] if smoke else CONCEPTS,smoke)
        shutil.copyfile(ds/"misfit.csv",out/"misfit.csv")
        if smoke:
            shutil.copyfile(loo/"smoke_only.csv",out/"smoke_only.csv")
        else:
            loo_table(out,loo)
            separability(out)
    (out/"COMPLETE").write_text(args.action,encoding="utf-8")
    print("PLOTS COMPLETE:",out)


if __name__=="__main__":
    main()
