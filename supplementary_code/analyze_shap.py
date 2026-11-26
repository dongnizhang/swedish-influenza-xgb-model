"""Regenerate rolling validation forecasts and TreeSHAP from frozen settings and hub data.

Run from any directory, using an external folder for research outputs:
    python /path/to/model/supplementary_code/analyze_shap.py \
        --hub-root /path/to/swedish_forecasting_hub --output-dir /path/to/research/shap

No saved predictions or provenance folder are read. Hyperparameters are not retuned.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import xgboost as xgb


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen(root):
    """Load and verify the public model's frozen source, calendars, and software."""
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    import model
    if model.HERE != root:
        raise ValueError("A model from a different directory is already loaded")
    record, _, config = model.read_frozen()
    return model, config, record


def validation_rounds(seasons):
    """Use the 33 weekly reference Sundays from ISO week 40 through week 20."""
    rounds = []
    for season in seasons:
        first, last = map(int, season.split("-"))
        if last != first + 1:
            raise ValueError(f"Expected consecutive years for validation season: {season}")
        reference = date.fromisocalendar(first, 40, 7)
        end = date.fromisocalendar(last, 20, 7)
        while reference <= end:
            rounds.append((season, reference))
            reference += timedelta(days=7)
    if len({reference for _, reference in rounds}) != len(rounds):
        raise ValueError("Validation seasons contain duplicate reference dates")
    return sorted(rounds, key=lambda item: item[1])


LABELS = (
    "Latest cases", "Cases 1 week earlier", "Cases 2 weeks earlier", "Cases 3 weeks earlier",
    "Three-week mean cases", "Latest log change", "Previous log change",
    "Annual sine", "Annual cosine", "Sweden indicator", "Skåne indicator", "Västra Götaland indicator",
    "Sportlov: origin", "Sportlov: target", "Christmas fraction: origin", "Christmas fraction: target",
    "Until Christmas: origin", "Since Christmas: origin", "Until Christmas: target", "Since Christmas: target",
    "Transition era 2020-2022", "Era from 2022/23",
)
GROUPS = ("Case level",)*5 + ("Case changes",)*2 + ("Annual seasonality",)*2 + ("Location",)*3 + ("Sportlov",)*2 + ("Christmas fraction",)*2 + ("Christmas timing",)*4 + ("Calendar era",)*2


def aggregate(forecasts, phi, X, names):
    rows, group_rows = [], []
    masks = [("overall", "all", np.ones(len(forecasts), dtype=bool))]
    for dimension in ("horizon", "location", "season"):
        for value in sorted({r[dimension] for r in forecasts}, key=str):
            masks.append((dimension, str(value), np.array([r[dimension] == value for r in forecasts])))
    masks.extend([
        ("calendar_window", "sportlov_active", (X[:,12] > 0) | (X[:,13] > 0)),
        ("calendar_window", "christmas_near", (X[:,14] > 0) | (X[:,15] > 0) | (np.min(X[:,16:20], axis=1) <= 2)),
    ])
    for dimension, value, mask in masks:
        assert mask.any()
        importance = np.mean(np.abs(phi[mask]), axis=0)
        order = np.argsort(-importance, kind="stable")
        total = float(importance.sum())
        for rank, index in enumerate(order, 1):
            rows.append(dict(grouping=dimension, value=value, feature=names[index], label=LABELS[index],
                feature_group=GROUPS[index], rank=rank, n=int(mask.sum()),
                mean_abs_shap=float(importance[index]), mean_signed_shap=float(phi[mask,index].mean()),
                share_percent=float(100*importance[index]/total) if total else 0.,
                feature_value_min=float(X[mask,index].min()), feature_value_max=float(X[mask,index].max())))
        for group in dict.fromkeys(GROUPS):
            indices=[j for j,g in enumerate(GROUPS) if g==group]
            group_rows.append(dict(grouping=dimension, value=value, feature_group=group, n=int(mask.sum()),
                sum_mean_abs_feature_shap=float(importance[indices].sum()),
                mean_abs_net_group_shap=float(np.abs(phi[mask][:,indices].sum(axis=1)).mean())))
    return rows, group_rows


def plots(output, forecasts, phi, X, names, importance):
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/zhang-xgb-shap-matplotlib")
    os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/zhang-xgb-shap-font-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    global_rows=sorted([r for r in importance if r["grouping"]=="overall"],key=lambda r:r["rank"])
    order=[names.index(r["feature"]) for r in global_rows]
    palette=dict(zip(dict.fromkeys(GROUPS), ("#3676A6", "#E07B39", "#419B87", "#8A6BA8", "#C8A441", "#BC5D75", "#6D8C51", "#7C8085")))
    fig,ax=plt.subplots(figsize=(10,8),layout="constrained")
    ax.barh(range(22),[r["mean_abs_shap"] for r in global_rows],color=[palette[r["feature_group"]] for r in global_rows])
    ax.set_yticks(range(22),[r["label"] for r in global_rows])
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute SHAP value (log expected cases)")
    ax.set_title("zhang-xgb model: SHAP feature importance")
    ax.grid(axis="x",alpha=.18)
    fig.savefig(output/"importance-global.png",dpi=180)
    plt.close(fig)

    rng=np.random.default_rng(123)
    fig,ax=plt.subplots(figsize=(11,8),layout="constrained")
    cmap=plt.get_cmap("coolwarm")
    for y,j in enumerate(order):
        values=X[:,j]
        low,high=np.quantile(values,[.05,.95])
        if high<=low:
            low,high=float(values.min()),float(values.max())
        colors=cmap(np.clip((values-low)/(high-low),0,1)) if high>low else np.tile([.55,.55,.55,.45],(len(values),1))
        ax.scatter(phi[:,j],y+rng.uniform(-.28,.28,len(values)),c=colors,s=7,alpha=.45,linewidths=0,rasterized=True)
    ax.axvline(0,color="#555555",lw=.8)
    ax.set_yticks(range(22),[LABELS[j] for j in order])
    ax.invert_yaxis()
    ax.set_xlabel("SHAP value: negative lowers, positive raises the log forecast")
    ax.set_title("zhang-xgb model: SHAP contribution distribution")
    bar=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap=cmap),ax=ax,shrink=.6,pad=.02)
    bar.set_ticks([0,1],labels=["Low","High"])
    bar.set_label("Feature value (scaled separately for each feature)")
    fig.savefig(output/"shap-distribution.png",dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(13,8),layout="constrained",gridspec_kw={"width_ratios":[4,3]})
    vmax=max(r["mean_abs_shap"] for r in importance if r["grouping"] in ("horizon","location"))
    for ax,dimension,values in ((axes[0],"horizon",["0","1","2","3"]),(axes[1],"location",["SE","SE-M","SE-O"])):
        matrix=np.array([[next(r["mean_abs_shap"] for r in importance if r["grouping"]==dimension and r["value"]==v and r["feature"]==names[j]) for v in values] for j in order])
        im=ax.imshow(matrix,aspect="auto",cmap="YlGnBu",vmin=0,vmax=vmax)
        ax.set_xticks(range(len(values)),[f"h={v}" for v in values] if dimension=="horizon" else values)
        ax.set_yticks(range(22),[LABELS[j] for j in order] if dimension=="horizon" else [""]*22)
        ax.set_title("By Hub horizon" if dimension=="horizon" else "By location")
    fig.colorbar(im,ax=axes,shrink=.65,label="Mean absolute SHAP (log expected cases)")
    fig.suptitle("zhang-xgb model: SHAP importance by horizon and region")
    fig.savefig(output/"importance-horizon-region.png",dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    horizons=np.array([r["horizon"] for r in forecasts])
    for ax,j in zip(axes.flat,order[:4]):
        for h,color in enumerate(("#1674B4","#E07B39","#419B87","#8A6BA8")):
            mask=horizons==h
            ax.scatter(X[mask,j],phi[mask,j],s=9,alpha=.5,color=color,label=f"h={h}")
        ax.axhline(0,lw=.7,color="#555555")
        ax.set_xlabel(names[j])
        ax.set_ylabel("SHAP value (log expected cases)")
        ax.set_title(LABELS[j])
        ax.grid(alpha=.15)
    axes[0,0].legend(frameon=False,ncol=2)
    fig.suptitle("zhang-xgb model: feature dependence")
    fig.savefig(output/"dependence-top-four.png",dpi=180)
    plt.close(fig)

    # Use one fixed, reproducible example, chosen without looking at its forecast error.
    index=next(i for i,r in enumerate(forecasts) if r["location"]=="SE" and r["horizon"]==0 and r["reference_date"]=="2024-01-07")
    example=forecasts[index]
    ranked=np.argsort(-np.abs(phi[index]),kind="stable")
    chosen=list(ranked[:7])
    terms=[("Tree reference",example["tree_reference"])] + [(LABELS[j],float(phi[index,j])) for j in chosen]
    terms.append(("Other features",float(phi[index,ranked[7:]].sum())))
    labels=[label for label,_ in terms]+["Total log adjustment"]
    fig,ax=plt.subplots(figsize=(12,7),layout="constrained")
    running=0.
    for y,(label,value) in enumerate(terms):
        ax.barh(y,abs(value),left=min(running,running+value),color="#D95F02" if value>=0 else "#1674B4",height=.65)
        ax.text(running+value,y,f" {value:+.3f}" if value>=0 else f"{value:+.3f} ",va="center",ha="left" if value>=0 else "right",fontsize=9)
        running+=value
    adjustment=example["log_prediction"]-example["log_offset"]
    ax.barh(len(labels)-1,abs(adjustment),left=min(0,adjustment),color="#333333",height=.65)
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis()
    ax.axvline(0,color="#777777",lw=.8)
    ax.set_xlabel("Log adjustment relative to the latest-count offset")
    ax.set_title(f"zhang-xgb model: Sweden · reference {example['reference_date']} · h=0\nLatest cases {example['latest_cases']:.0f} × multiplier {np.exp(adjustment):.3f} = forecast {example['prediction']:.1f}; observed {example['observed']:.0f}")
    ax.grid(axis="x",alpha=.15)
    positions=np.r_[0.,np.cumsum([v for _,v in terms]),adjustment]
    lower,upper=float(positions.min()),float(positions.max())
    padding=.3*max(upper-lower,.01)
    ax.set_xlim(lower-padding,upper+padding)
    fig.savefig(output/"local-explanation.png",dpi=180)
    plt.close(fig)
    return example


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--hub-root",type=Path,required=True,help="Hub checkout containing the fixed 2025/26 round inputs")
    parser.add_argument("--output-dir",type=Path,required=True,help="Folder for regenerated predictions, explanations, and plots")
    parser.add_argument("--no-plots",action="store_true")
    args=parser.parse_args()
    root=args.model_root.expanduser().resolve()
    output=args.output_dir.expanduser().resolve()
    started=time.monotonic()
    model,config,record=load_frozen(root)
    cases=model.cases
    names=list(model.FEATURE_NAMES)
    rounds=validation_rounds(record["validation_seasons"])
    assert len(rounds)==99
    input_path=args.hub_root.expanduser().resolve()/"retrospective-data/2025-2026/rounds/2025-10-05.csv"
    if not input_path.is_file():
        parser.error(f"Missing fixed hub input: {input_path}")
    input_hash=digest(input_path)
    rows=cases.exclude_covid_rows(read_csv(input_path))
    # Outcomes are kept separately for scoring; training is cut off anew at each reference.
    truth=cases.load_series(rows,max(reference for _,reference in rounds)+3*cases.WEEK)
    missing=[(loc,str(reference+h*cases.WEEK)) for _,reference in rounds
             for loc in cases.LOCATIONS for h in cases.HORIZONS
             if reference+h*cases.WEEK not in truth[loc]]
    if missing:
        raise ValueError(f"Hub history is missing validation outcomes: {missing[:12]}")
    output.mkdir(parents=True,exist_ok=True)
    forecasts,contributions,feature_values,audits=[],[],[],[]
    maximum_margin_error=maximum_offset_error=0.
    for number,(season,reference) in enumerate(rounds,1):
        reference_string=str(reference)
        cutoff=reference-cases.WEEK
        series=cases.load_series(rows,cutoff)
        for h in cases.HORIZONS:
            samples=cases.training_samples(series,cutoff,h)
            counts=Counter(s.location for s in samples)
            assert all(counts[loc]>=config.min_training_rows_per_region for loc in cases.LOCATIONS)
            assert max(s.target_end_date for s in samples)<=cutoff
            train_X=np.asarray([s.features+model.extra_features(s.location,s.origin_end_date,s.target_end_date) for s in samples],dtype=np.float32)
            train=xgb.DMatrix(train_X,label=np.asarray([s.label for s in samples],dtype=np.float32),base_margin=np.log([s.baseline for s in samples]),feature_names=names,nthread=1)
            target=reference+h*cases.WEEK
            recent=[cases.recent_values(series,loc,cutoff) for loc in cases.LOCATIONS]
            assert all(v is not None for v in recent)
            X=np.asarray([cases.make_features(v,loc,target)+model.extra_features(loc,cutoff,target) for loc,v in zip(cases.LOCATIONS,recent)],dtype=np.float32)
            log_offset=np.log([max(v[0],1.) for v in recent])
            prediction=xgb.DMatrix(X,base_margin=log_offset,feature_names=names,nthread=1)
            booster=xgb.train(config.parameters(),train,num_boost_round=config.num_boost_round)
            values=booster.predict(prediction)
            if any(not math.isfinite(float(value)) or value<0 for value in values):
                raise ValueError("Invalid regenerated forecast")
            margins=booster.predict(prediction,output_margin=True)
            native=booster.predict(prediction,pred_contribs=True,approx_contribs=False)
            assert native.shape==(3,23)
            phis=native[:,:22].astype(float)
            bias=native[:,22].astype(float)
            reconstructed=bias+phis.sum(axis=1)
            margin_error=float(np.max(np.abs(reconstructed-margins)))
            assert margin_error<2e-5,margin_error
            maximum_margin_error=max(maximum_margin_error,margin_error)
            # The bias includes the supplied row-specific base margin. Remove it to expose the tree reference.
            no_offset=xgb.DMatrix(X,base_margin=np.zeros(3),feature_names=names,nthread=1)
            native_zero=booster.predict(no_offset,pred_contribs=True,approx_contribs=False)
            offset_error=float(np.max(np.abs(bias-log_offset-native_zero[:,22])))
            assert offset_error<2e-5 and np.allclose(native_zero[:,:22],native[:,:22],atol=1e-7,rtol=0),offset_error
            maximum_offset_error=max(maximum_offset_error,offset_error)
            audits.append(dict(reference_date=reference_string,horizon=h,training_rows=len(samples),
                latest_training_label=str(max(s.target_end_date for s in samples)),margin_reconstruction_max_error=margin_error,
                sample_identity_sha256=hashlib.sha256(json.dumps([(s.location,str(s.origin_end_date),str(s.target_end_date),s.label) for s in samples]).encode()).hexdigest()))
            for i,loc in enumerate(cases.LOCATIONS):
                forecasts.append(dict(season=season,reference_date=reference_string,data_cutoff=str(cutoff),target_end_date=str(target),
                    location=loc,horizon=h,latest_cases=recent[i][0],observed=truth[loc][target],prediction=float(values[i]),
                    log_prediction=float(margins[i]),log_offset=float(log_offset[i]),native_bias=float(bias[i]),
                    tree_reference=float(bias[i]-log_offset[i]),feature_shap_sum=float(phis[i].sum()),
                    reconstructed_prediction=float(np.exp(reconstructed[i]))))
                contributions.append(phis[i])
                feature_values.append(X[i])
        if number%11==0:
            print(f"Explained {number}/99 reference dates ({time.monotonic()-started:.1f}s)",flush=True)
    phi=np.asarray(contributions,dtype=float)
    X=np.asarray(feature_values,dtype=float)
    importance,group_importance=aggregate(forecasts,phi,X,names)
    write_csv(output/"validation-predictions.csv",[
        dict(candidate=record["selected_candidate"],season=r["season"],reference_date=r["reference_date"],
             data_cutoff=r["data_cutoff"],target_end_date=r["target_end_date"],location=r["location"],
             horizon=r["horizon"],value=r["prediction"],observed=r["observed"],error=r["prediction"]-r["observed"])
        for r in forecasts])
    write_csv(output/"forecasts.csv",forecasts)
    write_csv(output/"feature-importance.csv",importance)
    write_csv(output/"group-importance.csv",group_importance)
    write_csv(output/"shap-values.csv",[dict(reference_date=r["reference_date"],location=r["location"],horizon=r["horizon"],**dict(zip(names,values))) for r,values in zip(forecasts,phi)])
    write_csv(output/"feature-values.csv",[dict(reference_date=r["reference_date"],location=r["location"],horizon=r["horizon"],**dict(zip(names,values))) for r,values in zip(forecasts,X)])
    (output/"training-audit.json").write_text(json.dumps(audits,indent=2)+"\n")
    example=plots(output,forecasts,phi,X,names,importance) if not args.no_plots else None
    top=[r for r in importance if r["grouping"]=="overall"]
    summary=dict(model="zhang-xgb",features=22,reference_dates=99,forecasts=1188,booster_fits=396,
        validation_seasons=record["validation_seasons"],latest_validation_target=max(r["target_end_date"] for r in forecasts),
        method="XGBoost native exact TreeSHAP, pred_contribs=True, approx_contribs=False; tree-path cover reference",
        scale="Natural log expected cases",config=record["config"],
        validation_predictions_regenerated=True,max_margin_reconstruction_error=maximum_margin_error,
        max_offset_decomposition_error=maximum_offset_error,
        feature_names=names,input_file=str(input_path),input_sha256=input_hash,
        frozen_model_sha256=digest(root/"config/frozen-model.json"),
        regenerated_validation_sha256=digest(output/"validation-predictions.csv"),
        workflow_sha256=digest(Path(__file__)),elapsed_seconds=time.monotonic()-started,
        top_features=top[:10],local_example=example,
        notes=["Forecasts are regenerated from the frozen recipe and hub history, without saved validation predictions or retuning.",
               "Importance excludes the external latest-count offset and model bias.",
               "Each feature rank averages absolute contributions across rolling validation forecasts, with one explanation per forecast.",
               "The historical snapshot includes revisions; original publication vintages are not reconstructed.",
               "Correlated features can share attribution. SHAP describes the fitted prediction, not causal effects or the validation benefit of adding a feature.",
               "Both target era indicators are constant over these evaluation dates, although they vary within training history."])
    assert digest(input_path)==input_hash
    load_frozen(root)
    (output/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(dict(top_features=[(r["feature"],r["mean_abs_shap"]) for r in top[:8]],
        validation_predictions_regenerated=True,max_margin_reconstruction_error=maximum_margin_error),indent=2),flush=True)


if __name__=="__main__":
    main()
