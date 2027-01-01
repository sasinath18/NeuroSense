"""Research-only participant-held-out StressID benchmark.

Target: authors' task-level self-reported binary stress label (rating <5 => 0,
>=5 => 1 on a 0-10 scale). Face inputs are OpenFace AU/gaze summary features,
not NeuroSense MediaPipe blendshapes. Requires the signed StressID research
EULA and legitimately obtained local feature exports.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATASET_NAME="StressID: A Multimodal Dataset for Stress Identification"
DATASET_DOI="10.52202/075280-1297"
DATASET_URL="https://project.inria.fr/stressid/"

class StressIDSchemaError(ValueError):
    pass

def normalise_id(value: Any) -> str:
    key=str(value).strip()
    if not key or key.lower() in {"nan","none"} or "_" not in key:
        raise StressIDSchemaError(f"Invalid subject_task key: {value!r}")
    subject,task=key.split("_",1)
    if not subject or not task: raise StressIDSchemaError(f"Malformed subject_task key: {key}")
    return f"{subject}_{task}"

def read_features(path: Path, modality: str):
    if not path.is_file() or path.stat().st_size==0: raise FileNotFoundError(path)
    frame=pd.read_csv(path)
    if frame.empty: raise StressIDSchemaError(f"{modality} feature CSV is empty")
    id_col=next((c for c in ("id","record_id","subject/task","subject_task") if c in frame.columns),None)
    if id_col is None and str(frame.columns[0]).startswith("Unnamed:"): id_col=frame.columns[0]
    if id_col is None: raise StressIDSchemaError(f"{modality} file has no id/index column")
    frame=frame.rename(columns={id_col:"record_id"})
    frame["record_id"]=frame["record_id"].map(normalise_id)
    if frame.record_id.duplicated().any(): raise StressIDSchemaError(f"Duplicate {modality} record IDs")
    excluded={"record_id","id","subject/task","subject_task","subject","task","participant_id","phase"}
    cols=[str(c) for c in frame.columns if str(c).lower() not in excluded]
    if not cols: raise StressIDSchemaError(f"No {modality} features found")
    for col in cols: frame[col]=pd.to_numeric(frame[col],errors="coerce")
    frame[cols]=frame[cols].replace([np.inf,-np.inf],np.nan)
    empty=[c for c in cols if frame[c].notna().sum()==0]
    if empty: frame=frame.drop(columns=empty); cols=[c for c in cols if c not in empty]
    if not cols: raise StressIDSchemaError(f"All {modality} features are empty")
    return frame[["record_id",*cols]],cols

def read_labels(path: Path):
    if not path.is_file() or path.stat().st_size==0: raise FileNotFoundError(path)
    frame=pd.read_csv(path)
    id_col=next((c for c in ("subject/task","id","record_id") if c in frame.columns),None)
    y_col=next((c for c in ("binary-stress","binary_stress","stress_label") if c in frame.columns),None)
    if id_col is None or y_col is None: raise StressIDSchemaError("labels.csv needs subject/task and binary-stress")
    frame=frame.rename(columns={id_col:"record_id",y_col:"stress_target"})
    frame["record_id"]=frame.record_id.map(normalise_id)
    frame["stress_target"]=pd.to_numeric(frame.stress_target,errors="coerce")
    if frame.record_id.duplicated().any(): raise StressIDSchemaError("Duplicate label record IDs")
    valid=frame.stress_target.notna()
    if (~frame.loc[valid,"stress_target"].isin([0,1])).any(): raise StressIDSchemaError("binary-stress must be 0/1")
    missing=int((~valid).sum()); frame=frame.loc[valid].copy()
    frame["stress_target"]=frame.stress_target.astype(int)
    if set(frame.stress_target.unique())!={0,1}: raise StressIDSchemaError("Both stress classes are required")
    frame["participant_id"]=frame.record_id.map(lambda x:x.split("_",1)[0])
    frame["task_name"]=frame.record_id.map(lambda x:x.split("_",1)[1])
    return frame[["record_id","participant_id","task_name","stress_target"]],{
        "source_label_rows":int(len(pd.read_csv(path))),"valid_label_rows":int(len(frame)),
        "missing_labels_excluded":missing,
        "target_rule":"self-reported stress <5 => 0; >=5 => 1 on 0-10 scale"
    }

def build_tables(phys_path:Path,face_path:Path,labels_path:Path):
    phys,pc=read_features(phys_path,"physiological")
    face,fc=read_features(face_path,"face")
    labels,la=read_labels(labels_path)
    phys_all=phys.merge(labels,on="record_id",how="inner",validate="one_to_one").sort_values("record_id").reset_index(drop=True)
    face_all=face.merge(labels,on="record_id",how="inner",validate="one_to_one").sort_values("record_id").reset_index(drop=True)
    paired=phys.merge(face,on="record_id",how="inner",validate="one_to_one").merge(labels,on="record_id",how="inner",validate="one_to_one").sort_values("record_id").reset_index(drop=True)
    for name,frame in (("physiology",phys_all),("face",face_all),("paired",paired)):
        if frame.empty or frame.participant_id.nunique()<5 or set(frame.stress_target.unique())!={0,1}:
            raise StressIDSchemaError(f"{name} subset needs >=5 participants and both classes")
    audit={
        "labels":la,"physiological_rows":len(phys_all),"face_rows":len(face_all),"paired_rows":len(paired),
        "physiological_participants":phys_all.participant_id.nunique(),"face_participants":face_all.participant_id.nunique(),
        "paired_participants":paired.participant_id.nunique(),"paired_tasks":paired.task_name.nunique(),
        "labelled_rows_without_both_modalities":int(len(labels)-len(paired)),
        "participant_task_metadata_used_as_features":False
    }
    return {"physiological":phys_all,"face":face_all,"paired":paired},{"physiological":pc,"face":fc,"fusion":pc+fc},audit

def models(seed):
    imp=lambda:SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
    return {
      "dummy_prior":Pipeline([("imputer",imp()),("classifier",DummyClassifier(strategy="prior"))]),
      "logistic_regression":Pipeline([("imputer",imp()),("scaler",StandardScaler()),("classifier",LogisticRegression(C=.1,class_weight="balanced",max_iter=3000,random_state=seed))]),
      "extra_trees":Pipeline([("imputer",imp()),("classifier",ExtraTreesClassifier(n_estimators=300,max_depth=6,min_samples_leaf=3,max_features="sqrt",class_weight="balanced",random_state=seed,n_jobs=-1))])
    }

def grouped_splits(frame,seed=42,n_splits=5):
    y=frame.stress_target.to_numpy(dtype=int); groups=frame.participant_id.astype(str).to_numpy()
    if len(np.unique(groups))<n_splits: raise ValueError(f"At least {n_splits} participants required")
    last=None
    for offset in range(20):
        split=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=seed+offset)
        try: folds=list(split.split(frame,y,groups))
        except ValueError as exc: last=exc; continue
        valid=True
        for tr,te in folds:
            if set(groups[tr])&set(groups[te]): raise RuntimeError("Participant leakage detected")
            if set(np.unique(y[tr]))!={0,1} or set(np.unique(y[te]))!={0,1}: valid=False; break
        if valid:return folds
    raise ValueError(f"Cannot make class-valid grouped folds: {last}")

def metric(y,p):
    pred=(p>=.5).astype(int)
    return {"n_tasks":len(y),"accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),
      "stress_precision":float(precision_score(y,pred,zero_division=0)),"stress_recall":float(recall_score(y,pred,zero_division=0)),
      "stress_f1":float(f1_score(y,pred,zero_division=0)),"roc_auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
      "mcc":float(matthews_corrcoef(y,pred)),"confusion_matrix_labels_0_1":confusion_matrix(y,pred,labels=[0,1]).tolist()}

def evaluate(frame,cols,name,seed=42):
    X=frame[cols].replace([np.inf,-np.inf],np.nan).astype(float); y=frame.stress_target.to_numpy(dtype=int)
    groups=frame.participant_id.astype(str).to_numpy(); folds=grouped_splits(frame,seed)
    probs={k:np.full(len(frame),np.nan) for k in models(seed)}; fold_rows=[]
    for i,(tr,te) in enumerate(folds,1):
        for key in probs:
            clf=models(seed+i)[key]; clf.fit(X.iloc[tr],y[tr])
            idx=list(clf.named_steps["classifier"].classes_).index(1)
            probs[key][te]=clf.predict_proba(X.iloc[te])[:,idx]
        fold_rows.append({"fold":i,"train_participants":len(np.unique(groups[tr])),"test_participants":len(np.unique(groups[te])),
                          "metrics":{k:metric(y[te],v[te]) for k,v in probs.items() if np.isfinite(v[te]).all()}})
    if any(not np.isfinite(v).all() for v in probs.values()): raise RuntimeError("OOF predictions incomplete")
    report={"modality":name,"n_tasks":len(frame),"n_participants":frame.participant_id.nunique(),"n_features":len(cols),
            "class_counts":{"not_stressed":int((y==0).sum()),"self_reported_stressed":int((y==1).sum())},
            "validation":"5-fold StratifiedGroupKFold; participant held out",
            "models":{k:metric(y,v) for k,v in probs.items()},"folds":fold_rows,"probabilities_calibrated":False}
    digest=lambda x:hashlib.sha256(str(x).encode()).hexdigest()
    oof=pd.DataFrame({"modality":name,"record_id_sha256":frame.record_id.map(digest),
                      "participant_id_sha256":frame.participant_id.map(digest),
                      "task_name_metadata_only":frame.task_name,"self_reported_stress_target":y})
    for k,v in probs.items():oof[f"{k}_probability_stress"]=v
    return report,oof

def run_experiment(phys_path,face_path,labels_path,output_dir,seed=42):
    tables,cols,audit=build_tables(phys_path,face_path,labels_path)
    reports={}; outputs=[]
    for name,frame,features in [
      ("physiological_available",tables["physiological"],cols["physiological"]),
      ("face_available",tables["face"],cols["face"]),
      ("paired_physiological",tables["paired"],cols["physiological"]),
      ("paired_face",tables["paired"],cols["face"]),
      ("early_fusion",tables["paired"],cols["fusion"])
    ]:
      rep,oof=evaluate(frame,features,name,seed); reports[name]=rep; outputs.append(oof)
    output_dir.mkdir(parents=True,exist_ok=True)
    pd.concat(outputs,ignore_index=True).to_csv(output_dir/"stressid_oof_predictions.csv",index=False)
    X=tables["paired"][cols["fusion"]].replace([np.inf,-np.inf],np.nan).astype(float); y=tables["paired"].stress_target.to_numpy(dtype=int)
    fitted={}
    for name in ("logistic_regression","extra_trees"):
      clf=models(seed)[name]; clf.fit(X,y)
      fitted[name]={"pipeline":clf,"feature_names":cols["fusion"],"research_only":True,"production_eligible":False,
                    "target":"task self-report stress >=5/10","face_contract":"OpenFace AU/gaze, not MediaPipe parity","probabilities_calibrated":False}
    joblib.dump(fitted,output_dir/"stressid_multimodal_research.joblib")
    result={"dataset":{"name":DATASET_NAME,"doi":DATASET_DOI,"source":DATASET_URL,"access":ACCESS_REQUIREMENT,
                       "raw_dataset_committed":False,"row_level_results_uploaded_to_ci":False},
            "data_audit":audit,"evaluation":reports,
            "interpretation":{"target":"task-level self-reported stress (<5=0, >=5=1)","clinical_diagnosis":False,
             "participant_held_out":True,"task_or_participant_name_is_model_feature":False,
             "OpenFace_features_match_NeuroSense_MediaPipe_runtime":False,"production_eligible":False,"probabilities_calibrated":False}}
    (output_dir/"stressid_research_report.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"audit":audit,"models":{k:v["models"] for k,v in reports.items()},"production_eligible":False},indent=2))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physiology-features",type=Path,required=True); p.add_argument("--face-features",type=Path,required=True)
    p.add_argument("--labels",type=Path,required=True); p.add_argument("--output-dir",type=Path,default=Path("stressid_results"))
    p.add_argument("--seed",type=int,default=42); a=p.parse_args()
    run_experiment(a.physiology_features,a.face_features,a.labels,a.output_dir,a.seed)

if __name__=="__main__": main()
