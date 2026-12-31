from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, matthews_corrcoef, confusion_matrix)

parser=argparse.ArgumentParser(description='Nested participant-held-out WESAD architecture search: Transformer, 1D-CNN, GRU and LSTM.')
parser.add_argument('--data',type=Path,required=True,help='Local WESAD feature CSV; not bundled')
parser.add_argument('--output-dir',type=Path,default=Path('ml_model/transformer_candidate/artifacts/architecture_search'))
parser.add_argument('--seed',type=int,default=42)
parser.add_argument('--max-epochs',type=int,default=90)
parser.add_argument('--patience',type=int,default=12)
parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
args=parser.parse_args()
DATA=args.data
OUT=args.output_dir
SEED=args.seed
SEQ=4
STEP=30.0
MAX_EPOCHS=args.max_epochs
PATIENCE=args.patience
DEVICE=args.device
torch.set_num_threads(1)

df=pd.read_csv(DATA)
meta={'subject_id','window_start_sec','target_stress','condition'}
features=[c for c in df.columns if c not in meta]
if len(features)!=63: raise RuntimeError(f'Expected 63 features, found {len(features)}')
Xseq=[]; yseq=[]; groups=[]; starts=[]
df=df.sort_values(['subject_id','window_start_sec'],kind='stable')
for pid,g in df.groupby('subject_id',sort=True):
    g=g.reset_index(drop=True)
    times=g.window_start_sec.to_numpy(float)
    labels=g.target_stress.to_numpy(int)
    cond=g.condition.astype(str).to_numpy()
    vals=g[features].to_numpy(np.float32)
    if len(set(times))!=len(times): raise RuntimeError(f'duplicate times: {pid}')
    for i in range(len(g)-SEQ+1):
        sl=slice(i,i+SEQ)
        if not np.allclose(np.diff(times[sl]),STEP,rtol=0,atol=1e-6): continue
        if len(np.unique(labels[sl]))!=1 or len(np.unique(cond[sl]))!=1: continue
        Xseq.append(vals[sl]); yseq.append(int(labels[i])); groups.append(str(pid)); starts.append(float(times[i]))
X=np.stack(Xseq).astype(np.float32); y=np.asarray(yseq,dtype=np.int64); groups=np.asarray(groups); starts=np.asarray(starts)
print('DATA',df.shape,'FEATURES',len(features),'SEQUENCES',X.shape,'PARTICIPANTS',len(np.unique(groups)),flush=True)

class TransformerNet(nn.Module):
    def __init__(self,d=16,heads=2,layers=1,drop=.2):
        super().__init__(); self.proj=nn.Linear(63,d); self.pos=nn.Parameter(torch.randn(1,SEQ,d)*.02)
        layer=nn.TransformerEncoderLayer(d,heads,4*d,dropout=drop,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(d); self.head=nn.Sequential(nn.Dropout(drop),nn.Linear(d,1))
    def forward(self,x): return self.head(self.norm(self.encoder(self.proj(x)+self.pos).mean(1))).squeeze(-1)
class CNNNet(nn.Module):
    def __init__(self,drop=.25):
        super().__init__(); self.net=nn.Sequential(nn.Conv1d(63,32,2,padding='same'),nn.GELU(),nn.Conv1d(32,32,2,padding='same'),nn.GELU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Dropout(drop),nn.Linear(32,1))
    def forward(self,x): return self.net(x.transpose(1,2)).squeeze(-1)
class RNNNet(nn.Module):
    def __init__(self,kind='gru',hidden=32,drop=.25):
        super().__init__(); self.kind=kind
        cls=nn.GRU if kind=='gru' else nn.LSTM
        self.rnn=cls(63,hidden,num_layers=1,batch_first=True)
        self.head=nn.Sequential(nn.Dropout(drop),nn.Linear(hidden,1))
    def forward(self,x):
        out,state=self.rnn(x)
        h=state[0] if self.kind=='lstm' else state
        return self.head(h[-1]).squeeze(-1)

CONFIGS={
 'transformer_small':lambda:TransformerNet(d=16,heads=2,layers=1,drop=.2),
 'transformer_medium':lambda:TransformerNet(d=32,heads=4,layers=1,drop=.25),
 'cnn_1d':lambda:CNNNet(drop=.25),
 'gru':lambda:RNNNet('gru',hidden=32,drop=.25),
 'lstm':lambda:RNNNet('lstm',hidden=32,drop=.25),
}
def setseed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.use_deterministic_algorithms(True,warn_only=True)
def scaler_apply(xtr,xva=None):
    sc=StandardScaler().fit(xtr.reshape(-1,63))
    a=sc.transform(xtr.reshape(-1,63)).reshape(xtr.shape).astype(np.float32)
    b=None if xva is None else sc.transform(xva.reshape(-1,63)).reshape(xva.shape).astype(np.float32)
    return sc,a,b
def fit_early(name,xtr,ytr,xval,yval,seed):
    setseed(seed); sc,a,b=scaler_apply(xtr,xval)
    model=CONFIGS[name]().to(DEVICE)
    xt=torch.from_numpy(a); yt=torch.from_numpy(ytr.astype(np.float32)); xv=torch.from_numpy(b); yv=torch.from_numpy(yval.astype(np.float32))
    pos=max(1,int((ytr==1).sum())); neg=max(1,int((ytr==0).sum()))
    lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg/pos],dtype=torch.float32))
    opt=torch.optim.AdamW(model.parameters(),lr=7e-4 if name.startswith('transformer') else 1e-3,weight_decay=1e-2)
    best=float('inf'); best_epoch=1; stale=0
    for epoch in range(1,MAX_EPOCHS+1):
        model.train(); opt.zero_grad(set_to_none=True); loss=lossfn(model(xt),yt); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        model.eval()
        with torch.inference_mode(): vloss=float(lossfn(model(xv),yv).item())
        if vloss < best-1e-5:
            best=vloss; best_epoch=epoch; stale=0
        else:
            stale+=1
            if stale>=PATIENCE: break
    return {'best_epoch':best_epoch,'best_val_loss':best}
def fit_full(name,x,y,epochs,seed):
    setseed(seed); sc,a,_=scaler_apply(x)
    model=CONFIGS[name]().to(DEVICE); xt=torch.from_numpy(a); yt=torch.from_numpy(y.astype(np.float32))
    pos=max(1,int((y==1).sum())); neg=max(1,int((y==0).sum()))
    lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg/pos],dtype=torch.float32))
    opt=torch.optim.AdamW(model.parameters(),lr=7e-4 if name.startswith('transformer') else 1e-3,weight_decay=1e-2)
    for _ in range(max(1,epochs)):
        model.train(); opt.zero_grad(set_to_none=True); loss=lossfn(model(xt),yt); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    return model,sc
def pred(model,sc,x):
    a=sc.transform(x.reshape(-1,63)).reshape(x.shape).astype(np.float32)
    model.eval()
    with torch.inference_mode(): return torch.sigmoid(model(torch.from_numpy(a))).numpy().astype(float)
def metr(yt,p):
    ph=(p>=.5).astype(int)
    return {'accuracy':float(accuracy_score(yt,ph)),'balanced_accuracy':float(balanced_accuracy_score(yt,ph)),
      'precision_stress':float(precision_score(yt,ph,zero_division=0)),'recall_stress':float(recall_score(yt,ph,zero_division=0)),
      'f1_stress':float(f1_score(yt,ph,zero_division=0)),'roc_auc':float(roc_auc_score(yt,p)),
      'mcc':float(matthews_corrcoef(yt,ph)),'confusion_matrix':confusion_matrix(yt,ph,labels=[0,1]).tolist(),'n':int(len(yt))}

preds={k:[] for k in ['selected_deep','logistic_regression','random_forest']}
fold_reports=[]
participants=sorted(np.unique(groups).tolist())
start=time.time()
for fi,held in enumerate(participants):
    testmask=groups==held; trainmask=~testmask
    xt,yt,gt=X[trainmask],y[trainmask],groups[trainmask]
    xe,ye=X[testmask],y[testmask]
    split=GroupShuffleSplit(n_splits=1,test_size=max(2,round(.22*len(np.unique(gt)))),random_state=SEED+fi)
    fit_idx,val_idx=next(split.split(xt,yt,gt))
    xfit,yfit=xt[fit_idx],yt[fit_idx]; xval,yval=xt[val_idx],yt[val_idx]
    candidates={}; best_name=None; best_loss=float('inf')
    for ci,name in enumerate(CONFIGS):
        result=fit_early(name,xfit,yfit,xval,yval,SEED+fi*100+ci)
        candidates[name]=result
        if result['best_val_loss']<best_loss:
            best_name=name; best_loss=result['best_val_loss']
    selected,sc=fit_full(best_name,xt,yt,candidates[best_name]['best_epoch'],SEED+fi*100+75)
    ps=pred(selected,sc,xe)
    for ii,pp in enumerate(ps): preds['selected_deep'].append((held,starts[np.flatnonzero(testmask)[ii]],int(ye[ii]),float(pp)))
    flattr=xt.reshape(len(xt),-1); flate=xe.reshape(len(xe),-1)
    lsc=StandardScaler().fit(flattr); lr=LogisticRegression(max_iter=2000,class_weight='balanced',random_state=SEED).fit(lsc.transform(flattr),yt)
    pl=lr.predict_proba(lsc.transform(flate))[:,list(lr.classes_).index(1)]
    rf=RandomForestClassifier(n_estimators=150,max_depth=10,min_samples_leaf=2,class_weight='balanced_subsample',random_state=SEED,n_jobs=-1).fit(flattr,yt)
    pr=rf.predict_proba(flate)[:,list(rf.classes_).index(1)]
    for ii,pp in enumerate(pl): preds['logistic_regression'].append((held,starts[np.flatnonzero(testmask)[ii]],int(ye[ii]),float(pp)))
    for ii,pp in enumerate(pr): preds['random_forest'].append((held,starts[np.flatnonzero(testmask)[ii]],int(ye[ii]),float(pp)))
    fold_reports.append({'held_out_subject':held,'selected_deep_architecture':best_name,'selected_epoch':int(candidates[best_name]['best_epoch']),
      'inner_validation_loss':float(best_loss),'candidate_selection':{n:{'epoch':int(r['best_epoch']),'validation_bce':float(r['best_val_loss'])} for n,r in candidates.items()},
      'test_sequences':int(testmask.sum())})
    print(f'fold {fi+1:02d}/{len(participants)} held={held} selected={best_name} epoch={candidates[best_name]["best_epoch"]} elapsed={time.time()-start:.1f}s',flush=True)

summary={}; oof={}
for name,records in preds.items():
    rec=sorted(records,key=lambda z:(z[0],z[1]))
    yy=np.array([r[2] for r in rec]); pp=np.array([r[3] for r in rec])
    summary[name]=metr(yy,pp)
    oof[name]=pd.DataFrame({'subject_id':[r[0] for r in rec],'sequence_start_sec':[r[1] for r in rec],'actual_stress':yy,'stress_probability':pp,'predicted_stress':(pp>=.5).astype(int)})
from collections import Counter
selected_counts=Counter(fr['selected_deep_architecture'] for fr in fold_reports)
final_selected=selected_counts.most_common(1)[0][0]
OUT.mkdir(parents=True,exist_ok=True)
report={'dataset':DATA.name,'original_windows':int(len(df)),'feature_count':len(features),'sequence_count':int(len(y)),'sequence_length':SEQ,'window_step_seconds':STEP,'window_span_seconds':150,
 'participants':participants,'class_counts':{str(int(k)):int(v) for k,v in zip(*np.unique(y,return_counts=True))},
 'validation':'Nested 15-fold Leave-One-Subject-Out; inner participant-held-out validation selects the deep architecture and early-stopping epoch. The selected architecture is refit and scored on the untouched outer participant.',
 'inner_selection_metric':'minimum validation weighted BCE loss; preprocessing fit only on training participants.',
 'architectures':{'transformer_small':'1-layer Transformer Encoder, d_model=16, 2 heads','transformer_medium':'1-layer Transformer Encoder, d_model=32, 4 heads','cnn_1d':'two 1D convolution layers on sequence axis','gru':'one-layer GRU, hidden=32','lstm':'one-layer LSTM, hidden=32'},
 'overall_oof_metrics':summary,'inner_selected_architecture_counts':dict(selected_counts),'most_selected_architecture':final_selected,
 'per_outer_fold':fold_reports,'calibration':'Raw probabilities are uncalibrated; 0.5 threshold is exploratory.',
 'limitations':'883 overlapping 60-second windows from only 15 WESAD participants. Results are WESAD protocol generalization only, not NeuroSense hardware/user validation or a medical diagnostic claim.',
 'elapsed_seconds':round(time.time()-start,2)}
(OUT/'deep_comparison_report.json').write_text(json.dumps(report,indent=2))
for name,frame in oof.items(): frame.to_csv(OUT/f'oof_{name}.csv',index=False)
print('FINAL SUMMARY',json.dumps(summary,indent=2),flush=True)
print('SELECTED',dict(selected_counts),'ARTIFACTS',OUT,'ELAPSED',report['elapsed_seconds'],flush=True)

