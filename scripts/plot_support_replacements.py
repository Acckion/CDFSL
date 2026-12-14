"""Standalone scientific figures from completed paired observations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from support_replacement_metrics import rank_correlation


COLORS={"joint":"#2866b6","vision_only":"#ba7014","text_only":"#bd476e"}


def records(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def main(run):
    out=run/"analysis";assert (out/"summary.json").exists()
    dest=out/"figures";dest.mkdir()
    tasks=json.loads((run/"tasks.json").read_text());ends=records(out/"all_endpoints.csv")
    loaded={}
    for task in tasks:
        p=out/"tasks"/task["task_id"];data=np.load(p/"curves.npz")
        rows=records(p/"endpoints.csv");assert [r["fit_id"] for r in rows]==data["fit_ids"].tolist()
        loaded[task["task_id"]]=(data,rows,{n:i for i,n in enumerate(data["metric_names"].tolist())})
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.18,"savefig.facecolor":"white"})
    steps=np.arange(101)
    def panels():
        fig,axes=plt.subplots(4,2,figsize=(16,17));return fig,axes.ravel()
    def finish(fig,name,title,note):
        fig.suptitle(title,fontsize=18,y=.995);fig.text(.02,.012,note,fontsize=10)
        fig.tight_layout(rect=(.01,.04,.99,.965));fig.savefig(dest/(name+".png"),dpi=160);plt.close(fig)
    for metric,name,title in (("probability_tv","position_tv_heatmap","New-image probability response to replacing one support image"),
                              ("prediction_flip_pct","position_flip_heatmap","New-image prediction changes after one support replacement")):
        matrices=[]
        for task in tasks:
            data,rows,names=loaded[task["task_id"]]
            matrices.append(np.stack([data["query"][[i for i,r in enumerate(rows) if r["mode"]=="joint" and int(r["slot"])==s],:,names[metric]].mean(0) for s in range(25)]))
        vmax=max(float(m.max()) for m in matrices);fig,axes=panels()
        for ax,t,m in zip(axes,tasks,matrices):
            im=ax.imshow(m,aspect="auto",origin="lower",extent=[0,100,-.5,24.5],vmin=0,vmax=max(vmax,.001),cmap="Blues")
            ax.set_title(t["dataset"]+" / episode"+str(t["episode_id"]));ax.set_xlabel("Completed training updates");ax.set_ylabel("Original support slot (0-24)")
            ax.set_yticks([0,4,9,14,19,24]);fig.colorbar(im,ax=ax,label="Probability TV (0-1)" if metric=="probability_tv" else "Prediction changes (%)")
        finish(fig,name,title,"Joint adaptation; each row averages two candidates and two seeds. Eight development tasks; no independent confirmation.")
    fig,axes=panels()
    for ax,t in zip(axes,tasks):
        data,rows,names=loaded[t["task_id"]];mask=np.array([r["mode"]=="joint" for r in rows])
        for k,label,color,style in [(0,"Fixed query75","#2866b6","-"),(1,"Common training24","#ba7014","--"),(2,"Removed image","#bd476e",":"),(3,"Inserted image","#5d7d42","-.")]:
            series=data["roles"][mask,:,k];ax.plot(steps,np.median(series,axis=0),label=label,color=color,linestyle=style,lw=2)
        ax.set_title(t["dataset"]+" / episode"+str(t["episode_id"]));ax.set_xlabel("Completed updates");ax.set_ylabel("Median paired probability TV");ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=9)
    finish(fig,"role_response_trajectories","Where does the replacement change predictions?","Medians across all50 replacements and two joint seeds within each task. Groups overlap; their responses are not additive.")
    fig,axes=panels();xmax=max(float(r["query_centered_logit_rms"]) for r in ends if r["seed"]=="0")
    for ax,t in zip(axes,tasks):
        data,rows,names=loaded[t["task_id"]]
        for mode,color in COLORS.items():
            selected=[r for r in rows if r["mode"]==mode and r["seed"]=="0"]
            ax.scatter([float(r["query_centered_logit_rms"]) for r in selected],[float(r["query_prediction_flip_pct"]) for r in selected],s=22,alpha=.7,color=color,label=mode)
        ax.set_title(t["dataset"]+" / episode"+str(t["episode_id"]));ax.set_xlim(0,max(xmax,.001)*1.03);ax.set_ylim(0,100);ax.set_xlabel("Centered native score change: RMS");ax.set_ylabel("Query predictions changed (%)")
    axes[0].legend(fontsize=9)
    finish(fig,"score_vs_flip","Prediction flips and continuous score changes tell different things","Endpoint100; matched seed0 only. Each point is one same-class replacement. No query-selected checkpoint.")
    fig,axes=panels();consistency=[]
    for ax,t in zip(axes,tasks):
        data,rows,names=loaded[t["task_id"]]
        byseed=[]
        for seed in (0,1):byseed.append(np.array([np.mean([float(r["query_probability_tv"]) for r in rows if r["mode"]=="joint" and int(r["seed"])==seed and int(r["slot"])==s]) for s in range(25)]))
        rho=rank_correlation(*byseed);limit=max(float(a.max()) for a in byseed)*1.06
        ax.scatter(*byseed,s=35,color=COLORS["joint"]);ax.plot([0,limit],[0,limit],color="#536778",lw=1,ls="--");ax.set_xlim(0,max(limit,.001));ax.set_ylim(0,max(limit,.001))
        for slot,(x,y) in enumerate(zip(*byseed)):ax.annotate(str(slot),(x,y),fontsize=8,xytext=(3,2),textcoords="offset points")
        ax.set_title(t["dataset"]+" / episode"+str(t["episode_id"])+f" / rank correlation {rho:.2f}" if rho is not None else t["task_id"]+" / constant ranks")
        ax.set_xlabel("Seed0: mean probability TV");ax.set_ylabel("Seed1: mean probability TV")
        cand=[]
        for candidate in (0,1):cand.append(np.array([np.mean([float(r["query_probability_tv"]) for r in rows if r["mode"]=="joint" and int(r["candidate"])==candidate and int(r["slot"])==s]) for s in range(25)]))
        centered=[v-np.repeat(v.reshape(5,5).mean(1),5) for v in cand]
        rawrho=rank_correlation(*cand);within=rank_correlation(*centered)
        means=np.mean(np.stack(byseed),axis=0);sortedv=np.sort(means)[::-1]
        consistency.append({"dataset":t["dataset"],"task_id":t["task_id"],"joint_seed_rank_correlation":rho,"candidate_rank_correlation":rawrho,"candidate_within_class_centered_rank_correlation":within,"largest_position_tv":float(means.max()),"median_position_tv":float(np.median(means)),"top5_mean_over_all25_mean":float(sortedv[:5].mean()/means.mean()) if means.mean()>0 else None})
    finish(fig,"seed_repeatability","Does an influential support position remain influential under another seed?","Each point averages two replacement candidates for one original position. Ranks are descriptive; positions are nested within eight tasks.")
    with (out/"consistency_summary.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(consistency[0]));writer.writeheader();writer.writerows(consistency)
    fig,axes=panels()
    for ax,t in zip(axes,tasks):
        data,rows,names=loaded[t["task_id"]]
        for mode,color in COLORS.items():
            values=np.array([np.mean([float(r["query_probability_tv"]) for r in rows if r["mode"]==mode and r["seed"]=="0" and int(r["slot"])==s]) for s in range(25)])
            ax.plot(np.arange(1,26),np.sort(values)[::-1],marker="o",ms=3,color=color,label=mode)
        ax.set_title(t["dataset"]+" / episode"+str(t["episode_id"]));ax.set_xlabel("Position rank by its observed response");ax.set_ylabel("Mean query probability TV");ax.set_xlim(1,25);ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=9)
    finish(fig,"position_response_distribution","Is the observed response concentrated in a few support positions?","Candidate-averaged endpoint100 responses, seed0. Sorting is post-hoc description, not a rule for deleting training samples.")
    matrices=[]
    for t in tasks:
        sums=np.zeros((5,5));counts=np.zeros((5,5))
        with (out/"tasks"/t["task_id"]/"per_image_endpoint.csv").open() as stream:
            for r in csv.DictReader(stream):
                if r["mode"]!="joint" or r["role"]!="query":continue
                i,j=int(r["slot"])//5,int(r["class_index"]);sums[i,j]+=float(r["endpoint_tv"]);counts[i,j]+=1
        matrices.append(np.divide(sums,counts,out=np.zeros_like(sums),where=counts>0))
    fig,axes=panels();vmax=max(float(m.max()) for m in matrices)
    for ax,t,m in zip(axes,tasks,matrices):
        im=ax.imshow(m,vmin=0,vmax=max(vmax,.001),cmap="Blues");ax.set_xticks(range(5),["C"+str(i+1) for i in range(5)]);ax.set_yticks(range(5),["C"+str(i+1) for i in range(5)]);ax.set_xlabel("Query class");ax.set_ylabel("Class of replaced support")
        for i in range(5):
            for j in range(5):ax.text(j,i,f"{m[i,j]:.3f}",ha="center",va="center",color="white" if m[i,j]>vmax*.65 else "#20364a",fontsize=10)
        ax.set_title(t["dataset"]+" / episode"+str(t["episode_id"]));fig.colorbar(im,ax=ax,label="Mean probability TV")
    finish(fig,"class_influence","Does replacing one class affect only that class or many classes?","Joint adaptation, all replacements and both seeds. C1-C5 follow each task's class list in the report. Effects are not additive causal contributions.")
    fig,axes=panels()
    for ax,t in zip(axes,tasks):
        _,rows,_=loaded[t["task_id"]];s=[r for r in rows if r["mode"]=="joint" and r["both_common_correct_to_end_from_step"]!=""]
        ax.scatter([float(r["both_common_correct_to_end_from_step"]) for r in s],[float(r["query_tv_change_after_stable_fit"]) for r in s],s=22,alpha=.65,color=COLORS["joint"]);ax.axhline(0,color="#536778",lw=1)
        ax.set_title(t["dataset"]+" / episode"+str(t["episode_id"])+f" / {len(s)} fits");ax.set_xlabel("First step both models retain all24 common training images correct");ax.set_ylabel("Query TV change from that step to100");ax.set_xlim(0,100)
    finish(fig,"response_after_support_fit","What happens after both models fit the24 common training images?","Only cases satisfying the fixed stable-fit definition are included. A positive difference is divergence, not proof of harmful learning.")
    fig,axes=panels()
    for ax,t in zip(axes,tasks):
        _,rows,_=loaded[t["task_id"]];s=[r for r in rows if r["mode"]=="joint" and r["seed"]=="0"]
        ax.scatter([float(r["initial_outgoing_incoming_distance"]) for r in s],[float(r["query_probability_tv"]) for r in s],s=28,alpha=.7,color=COLORS["joint"])
        ax.set_title(t["dataset"]+" / episode"+str(t["episode_id"]));ax.set_xlabel("Initial image-feature distance: outgoing versus incoming");ax.set_ylabel("Endpoint100 query probability TV");ax.set_ylim(bottom=0)
    finish(fig,"initial_geometry_vs_response","How does the initial image difference relate to the learned response?","Descriptive association within each task, joint seed0. Feature distance does not identify the responsible visual attribute.")
    (dest/"renderer.json").write_text(json.dumps({"renderer":"matplotlib","matplotlib":matplotlib.__version__,"numpy":np.__version__,"python":__import__('sys').version,"figure_count":len(list(dest.glob('*.png')))},indent=2)+"\n")
    print('Scientific figures written to '+str(dest),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("run",type=Path);main(parser.parse_args().run.resolve())
