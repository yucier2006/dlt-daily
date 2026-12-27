#!/usr/bin/env python3
"""DLT V2.2 · frozen next-draw probabilities, forward scoring, manual entry.
Uses dlt_model.py (V1.2) and dlt_history.csv in the same folder as the single database.
  python DLT_V22.py                      update from archives, score, freeze next draw
  python DLT_V22.py --add 26146 2026-12-21 1 2 3 4 5 6 7   enter a draw by hand first
Optional models (XGBoost, LSTM) run when installed; --basic skips them.
"""
from __future__ import annotations
import argparse, zlib, datetime as dt, html, io, json, math, os, secrets, tempfile, urllib.request, warnings, hashlib, importlib.metadata
from pathlib import Path
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits
import dlt_model as v1

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "v22_results"
DATA = ROOT / "dlt_history.csv"
LEGACY = ROOT / "v21_results"
MANUAL = OUT / "manual_issues.json"
# Sales close before the evening draw; freeze only before this Beijing time on draw day.
CUTOFF = dt.time(20, 0)
COLS = ["issue", "date", "f1", "f2", "f3", "f4", "f5", "b1", "b2"]
PRIMARY = "https://raw.githubusercontent.com/ashin005/chinese-lottery-open-data/main/data/dlt-history.csv"
CHECK = "https://raw.githubusercontent.com/gudaoxuri/lottery_history/main/data/dlt.json"
ZONE = ZoneInfo("Asia/Shanghai")
LABELS = {
    "Uniform":"等概率基准","Bayes_all":"贝叶斯历史频率","Hot30":"30期热号",
    "Cold30":"30期冷号","Omission":"遗漏假设","Markov":"马尔可夫",
    "Logistic":"逻辑回归","RandomForest":"随机森林",
    "HistGradientBoosting":"直方图梯度提升","LagMLP":"滞后序列MLP",
    "XGBoost":"XGBoost（可选）","LSTM":"LSTM（可选）",
    "Ensemble":"验证集收缩集成"
}

def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as fh:
        tmp=Path(fh.name);fh.write(text)
    try: os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)

def atomic_csv(df,path):
    atomic_text(path,df.to_csv(index=False))

def validate(path):
    d=v1.load(path)
    if list(d.columns)!=COLS: raise ValueError("数据字段必须为 "+",".join(COLS))
    if not d.issue.str.fullmatch(r"\d{5}").all(): raise ValueError("非法期号")
    dates=pd.to_datetime(d.date,format="%Y-%m-%d",errors="raise")
    if not dates.is_monotonic_increasing or not dates.is_unique: raise ValueError("日期顺序错误")
    if not (dates.dt.year.mod(100).astype(str).str.zfill(2)==d.issue.str[:2]).all(): raise ValueError("期号年份与日期不一致")
    if not d.issue.is_monotonic_increasing: raise ValueError("期号顺序错误")
    years=sorted(d.issue.str[:2].unique().astype(int))
    if years!=list(range(years[0],years[-1]+1)):raise ValueError("缺失开奖年份")
    return d

def manual_set():
    return set(json.loads(MANUAL.read_text())) if MANUAL.exists() else set()

def add_draw(values):
    issue,date=values[0],values[1]
    try: nums=[int(v) for v in values[2:]]
    except ValueError: raise ValueError("号码必须是整数")
    front,back=sorted(nums[:5]),sorted(nums[5:])
    for v,m,k in ((front,35,5),(back,12,2)):
        if len(set(v))!=k or min(v)<1 or max(v)>m: raise ValueError(f"号码不合法：{v}")
    if len(issue)!=5 or not issue.isdigit(): raise ValueError("期号应为5位数字，如 26146")
    try: day=dt.date.fromisoformat(date)
    except ValueError: raise ValueError("日期格式应为 2026-12-21")
    if day.isoformat()!=date: raise ValueError("日期格式应为 2026-12-21")
    if day>dt.datetime.now(ZONE).date(): raise ValueError("日期晚于今天（北京时间）")
    d=validate(DATA); last=d.iloc[-1]
    if issue in set(d.issue): raise ValueError(f"{issue} 已在数据中，未重复写入")
    same=issue[:2]==last.issue[:2] and int(issue)==int(last.issue)+1
    new=int(issue[:2])==int(last.issue[:2])+1 and issue[2:]=="001"
    if not (same or new): raise ValueError(f"期号不连续：最后一期是 {last.issue}")
    if date<=last.date: raise ValueError(f"日期应晚于 {last.date}")
    trial=pd.concat([d,pd.DataFrame([[issue,date,*front,*back]],columns=COLS)],ignore_index=True)
    OUT.mkdir(exist_ok=True)
    tmp=OUT/"_manual_check.csv"
    try:
        atomic_csv(trial,tmp); validate(tmp)
        atomic_csv(d,OUT/f"history_backup_{last.issue}.csv")
        os.replace(tmp,DATA)
    finally: tmp.unlink(missing_ok=True)
    atomic_text(MANUAL,json.dumps(sorted(manual_set()|{issue})))
    return issue

def fair_hit(p,x,k):
    # Rank by probability; equal probabilities (uniform, Hot30/Cold30 ties) are ordered at random,
    # so a tied model is scored like random picks instead of always favouring low numbers.
    rng=np.random.default_rng(v1.SEED)
    order=np.lexsort((rng.random(p.shape),-np.round(p,12)),axis=-1)[:,:k]
    return np.take_along_axis(x,order,axis=1).sum(axis=1)

def model_picks(issue,model,probs):
    # Top 5+2 by frozen probability; ties broken by a fixed per-issue/model/zone seed, so the
    # numbers shown before a draw are exactly the ones scored after it. None = no preference.
    out=[]
    for zone,(key,k) in enumerate((("front",5),("back",2))):
        p=np.asarray(probs[key],dtype=float)
        if np.ptp(p)<1e-9: out.append(None); continue
        rng=np.random.default_rng([int(issue),zlib.crc32(model.encode()),zone])
        out.append(sorted(int(i)+1 for i in np.lexsort((rng.random(len(p)),-np.round(p,12)))[:k]))
    return out

def get_bytes(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"DLTResearch/2.0"}),timeout=12) as f:
        return f.read()

def sources():
    with ThreadPoolExecutor(max_workers=2) as pool:
        a,b=list(pool.map(get_bytes,[PRIMARY,CHECK]))
    t=pd.read_csv(io.BytesIO(a),dtype={"期号":str})
    if not t["期号"].is_unique: raise ValueError("主档期号重复")
    p={str(r["期号"]):(str(r["开奖日期"]),*[int(r[f"前区{i}"]) for i in range(1,6)],*[int(r[f"后区{i}"]) for i in range(1,3)]) for _,r in t.iterrows()}
    rr=json.loads(b)
    s={str(r["issueNumber"]):(str(r["drawDate"]),*sorted(map(int,r["frontBalls"])),*sorted(map(int,r["backBalls"]))) for r in rr}
    if len(s)!=len(rr): raise ValueError("对照档期号重复")
    return p,s

def refresh(offline=False):
    OUT.mkdir(exist_ok=True)
    d=validate(DATA)
    manual=d.issue.iloc[-1] in manual_set()
    note=f"最后一期 {d.issue.iloc[-1]} 为手动录入，档案尚未核对。"
    if offline:return d,(note if manual else "离线模式：未核实是否有新开奖；保留已有数据。"),manual
    try:
        a,b=sources()
        local={r[0]:tuple(r[1:]) for r in d[COLS].itertuples(index=False,name=None)}
        bad=[i for i,v in local.items() if (i in a and a[i]!=v) or (i in b and b[i]!=v)]
        if bad: raise ValueError("已有期号与档案不一致："+", ".join(bad[:10]))
        last=d.issue.iloc[-1]
        fresh=sorted({i for i in set(a)|set(b) if i>last})
        if any(i not in a or i not in b or a[i]!=b[i] for i in fresh):
            raise ValueError("最新记录未同时获得两个档案一致支持，暂不追加。")
        if fresh:
            new=pd.DataFrame([(i,*a[i]) for i in fresh],columns=COLS)
            trial=pd.concat([d,new],ignore_index=True)
            path=OUT/"_update_check.csv"
            try:
                atomic_csv(trial,path)
                checked=validate(path)
                if len(checked)!=len(d)+len(fresh):raise ValueError("更新行数错误")
                if pd.Timestamp(checked.date.iloc[-1]).date()>dt.datetime.now(ZONE).date():raise ValueError("出现未来开奖日")
                atomic_csv(d,OUT/f"history_backup_{last}.csv")
                os.replace(path,DATA)
                d=checked
            finally:path.unlink(missing_ok=True)
        last=d.issue.iloc[-1]
        value=tuple(d.iloc[-1][COLS[1:]])
        if a.get(last)!=value or b.get(last)!=value:
            if last in manual_set() and last not in a and last not in b: return d,note,True
            return d,"两个档案尚未同时确认本地最后一期；保留原数据库。",False
        return d,f"双源核对通过；新增 {len(fresh)} 期；最新已确认 {last}。",True
    except Exception as e:
        if manual and "不一致" not in str(e): return d,f"联网核对未完成（{type(e).__name__}）。"+note,True
        return d,f"联网更新未完成：{type(e).__name__}: {e}。继续使用本地旧数据，不生成新期参考。",False

def optional_predictions(x,k,split,warmup,requested,notes):
    if not requested:return {}
    n,m=x.shape; results={}
    f,_=v1.features(x,k)
    train=f[warmup:split].reshape(-1,f.shape[-1]);y=x[warmup:split].reshape(-1)
    test=f[split:].reshape(-1,f.shape[-1])
    try:
        from xgboost import XGBClassifier
        model=XGBClassifier(n_estimators=70,max_depth=2,learning_rate=.04,reg_lambda=15,
                            min_child_weight=50,subsample=.8,colsample_bytree=.8,
                            n_jobs=2,random_state=v1.SEED,eval_metric="logloss")
        model.fit(train,y)
        results["XGBoost"]=v1.calibrate(model.predict_proba(test)[:,1].reshape(n-split,m),k)
        notes.append(f"{m}球 XGBoost 已运行")
    except Exception as e:
        notes.append(f"{m}球 XGBoost 跳过：{type(e).__name__}: {e}")
    try:
        import torch
        from torch import nn
        torch.set_num_threads(2);torch.manual_seed(v1.SEED)
        # One multivariate draw sequence per forecast; x[t] never enters features for t.
        lag=20
        X=np.stack([x[t-lag:t] for t in range(lag,n)]).astype("float32")
        Y=x[lag:].astype("float32")
        class Net(nn.Module):
            def __init__(self):
                super().__init__();self.lstm=nn.LSTM(m,16,batch_first=True);self.head=nn.Linear(16,m)
            def forward(self,z):
                a,_=self.lstm(z);return self.head(a[:,-1,:])
        model=Net();opt=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=.01)
        loss_fn=nn.BCEWithLogitsLoss()
        Xtr=torch.from_numpy(X[warmup-lag:split-lag])
        Ytr=torch.from_numpy(Y[warmup-lag:split-lag])
        generator=torch.Generator().manual_seed(v1.SEED)
        for _ in range(12):
            model.train()
            for idx in torch.randperm(len(Xtr),generator=generator).split(128):
                opt.zero_grad();loss=loss_fn(model(Xtr[idx]),Ytr[idx]);loss.backward();opt.step()
        model.eval()
        with torch.no_grad():pr=torch.sigmoid(model(torch.from_numpy(X[split-lag:]))).numpy()
        results["LSTM"]=v1.calibrate(pr,k)
        notes.append(f"{m}球 LSTM 已运行")
    except Exception as e:
        notes.append(f"{m}球 LSTM 跳过：{type(e).__name__}: {e}")
    return results

def ensemble(pred,actual,valid):
    # Fixed 80% uniform, up to 20% learned models. Validation is separate from final test.
    # Weight only positive validation improvements; if none, use uniform exactly.
    base=pred["Uniform"]
    baseline=((actual[:valid]-base[:valid])**2).mean()
    skill={key:max(0.,baseline-((actual[:valid]-p[:valid])**2).mean()) for key,p in pred.items() if key!="Uniform"}
    score=sum(skill.values())
    weights={key:(.2*val/score if score>0 else 0.) for key,val in skill.items()}
    weights["Uniform"]=1-sum(weights.values())
    return sum(weights[key]*p for key,p in pred.items()),weights

def evaluate(d,advanced=False):
    n=len(d); split=n-800; warmup=300;valid=300
    if split<=warmup:raise ValueError("历史数据不足以建立独立训练/验证/测试期")
    a=d[COLS[2:7]].to_numpy();b=d[COLS[7:]].to_numpy()
    f=v1.indicator(a,35);q=v1.indicator(b,12)
    # Append a placeholder outcome solely to create strictly past-only next-draw features.
    # Never use this placeholder in training, validation, or scoring.
    ext_f=np.vstack([f,np.zeros((1,35),dtype=f.dtype)])
    ext_q=np.vstack([q,np.zeros((1,12),dtype=q.dtype)])
    notes=[]
    with threadpool_limits(limits=2):
        fp=v1.zone_predictions(ext_f,5,split,warmup)
        bp=v1.zone_predictions(ext_q,2,split,warmup)
        fp.update(optional_predictions(ext_f,5,split,warmup,advanced,notes))
        bp.update(optional_predictions(ext_q,2,split,warmup,advanced,notes))
    common=[key for key in fp if key in bp]
    fp={key:fp[key] for key in common};bp={key:bp[key] for key in common}
    f=f[split:];q=q[split:]
    fp["Ensemble"],wf=ensemble(fp,f,valid)
    bp["Ensemble"],wb=ensemble(bp,q,valid)
    forward={k:{"front":fp[k][-1].tolist(),"back":bp[k][-1].tolist()} for k in fp}
    fp={k:v[:-1] for k,v in fp.items()};bp={k:v[:-1] for k,v in bp.items()}
    weights=pd.DataFrame([{"model":k,"front_weight":wf.get(k,0.),"back_weight":wb.get(k,0.)} for k in common])
    atomic_csv(weights,OUT/"model_weights.csv")
    base=(((f-5/35)**2).sum(axis=1)+((q-2/12)**2).sum(axis=1))/47
    rows=[]
    sims={w:v1.baseline_sim(w) for w in (100,300,500)}
    for key in fp:
        p=fp[key];r=bp[key]
        loss=(((f-p)**2).sum(axis=1)+((q-r)**2).sum(axis=1))/47
        matches=fair_hit(p,f,5)+fair_hit(r,q,2)
        for w,sim in sims.items():
            delta=base[-w:]-loss[-w:];mu=float(matches[-w:].mean())
            rng=np.random.default_rng(v1.SEED)
            starts=rng.integers(0,w,size=(3000,math.ceil(w/20)))
            ix=((starts[:,:,None]+np.arange(20)[None,None,:])%w).reshape(3000,-1)[:,:w]
            boots=delta[ix].mean(axis=1)
            rows.append({"model":key,"periods":w,"brier":float(loss[-w:].mean()),
            "skill_pct":100*float(1-loss[-w:].mean()/base[-w:].mean()),
            "ci_low":float(np.quantile(boots,.025)),"ci_high":float(np.quantile(boots,.975)),
            "mean_matches":mu,
            "match_p":float((1+(sim>=mu).sum())/(1+len(sim)))})
    bt=pd.DataFrame(rows)
    mask=(bt.periods==500)&(bt.model!="Uniform")
    bt["match_p_holm"]=np.nan
    bt.loc[mask,"match_p_holm"]=v1.holm(bt.loc[mask,"match_p"].to_numpy())
    atomic_csv(bt,OUT/"backtest.csv")
    fa=v1.indicator(a,35);ba=v1.indicator(b,12)
    tf,df=v1.structural(a,fa,35,5);tb,db=v1.structural(b,ba,12,2)
    tests=pd.DataFrame([{"zone":"前区",**r} for r in tf]+[{"zone":"后区",**r} for r in tb])
    tests["p_holm"]=v1.holm(tests.p);atomic_csv(tests,OUT/"randomness_tests.csv")
    meta={"n":n,"first":d.issue.iloc[0],"first_date":d.date.iloc[0],"last":d.issue.iloc[-1],
          "last_date":d.date.iloc[-1],"train_end":d.issue.iloc[split-1],
          "validation_start":d.issue.iloc[split],"validation_end":d.issue.iloc[split+valid-1],
          "holdout_start":d.issue.iloc[split+valid],"holdout_end":d.issue.iloc[-1],
          "train_n":split,"validation_n":valid,"test_n":500,
          "front_stats":df,"back_stats":db,"optional_notes":notes,"advanced_requested":advanced}
    atomic_text(OUT/"summary.json",json.dumps(meta,ensure_ascii=False,indent=2))
    return bt,weights,tests,meta,forward

def valid_groups(groups):
    if len(groups)!=6:return False
    normalized=[]
    for g in groups:
        f,b=g["front"],g["back"]
        if sorted(set(f))!=f or sorted(set(b))!=b or len(f)!=5 or len(b)!=2:return False
        if not all(1<=i<=35 for i in f) or not all(1<=i<=12 for i in b):return False
        normalized.append((tuple(f),tuple(b)))
    return len(set(normalized))==6

def log_references(d,verified,offline):
    file=OUT/"reference_log.json"
    log=json.loads(file.read_text()) if file.exists() else {"records":{}}
    records=log["records"]
    old=LEGACY/"reference_log.json"
    if old.exists():
        for issue,entry in json.loads(old.read_text())["records"].items():
            if issue not in records and valid_groups(entry["groups"]): records[issue]=entry
    # Retain the prior V1.1 reference, not falsely recreate it as a new V2 forecast.
    legacy=ROOT/"results"/"26146_reference.json"
    if legacy.exists():
        o=json.loads(legacy.read_text())
        if o["target_issue"] not in records and valid_groups(o["groups"]):
            records[o["target_issue"]]={**o,"created_at":"V1.1预先记录（时间未写入旧文件）","source":"V1.1","tentative_date":"2026-12-21"}
    actual={r[0]:(r[1],set(r[2:7]),set(r[7:])) for r in d[COLS].itertuples(index=False,name=None)}
    scored=[]
    for issue,entry in records.items():
        if not valid_groups(entry["groups"]):raise ValueError("参考日志包含非法号码")
        if issue in actual:
            day,f,b=actual[issue]
            for idx,g in enumerate(entry["groups"],1):
                scored.append({"issue":issue,"date":day,"group":idx,"front_hits":len(f&set(g["front"])),"back_hits":len(b&set(g["back"])),
                              "source":entry.get("source","V2"),"created_at":entry.get("created_at","")})
    day=dt.date.fromisoformat(d.date.iloc[-1])+dt.timedelta(days=1)
    while day.weekday() not in (0,2,5):day+=dt.timedelta(days=1)
    yr=int(d.issue.iloc[-1][:2]);num=int(d.issue.iloc[-1][2:])
    target=f"{day.year%100:02d}{(num+1 if day.year%100==yr else 1):03d}"
    now=dt.datetime.now(ZONE)
    cutoff=dt.datetime.combine(day,CUTOFF,tzinfo=ZONE)
    if target in records:note="已存在该期参考记录，保持原号码，不重新抽取。"
    elif verified and not offline and now<cutoff:
        r=secrets.SystemRandom();groups=[]
        while len(groups)<6:
            g={"front":sorted(r.sample(range(1,36),5)),"back":sorted(r.sample(range(1,13),2))}
            if g not in groups:groups.append(g)
        records[target]={"target_issue":target,"data_through":d.issue.iloc[-1],"method":"等概率随机基准；无经验证的预测优势",
            "groups":groups,"created_at":now.isoformat(),"source":"V2","tentative_date":str(day)}
        note="六组等概率随机基准已锁定，重复运行不会改号。"
    else:note="未确认双源最新数据，或预计截止时间已过；不补造新的前瞻记录。"
    atomic_text(file,json.dumps(log,ensure_ascii=False,indent=2))
    score_df=pd.DataFrame(scored,columns=["issue","date","group","front_hits","back_hits","source","created_at"])
    atomic_csv(score_df,OUT/"reference_scores.csv")
    return target,day,records.get(target),score_df,note

def freeze_forecast(d,verified,offline,target,day,meta,weights,forward):
    path=OUT/"forecast_log.json"
    log=json.loads(path.read_text()) if path.exists() else {"records":{}}
    records=log["records"]
    old=LEGACY/"forecast_log.json"
    if old.exists():
        for issue,entry in json.loads(old.read_text())["records"].items():
            records.setdefault(issue,{**entry,"source":"V2.1"})
    now=dt.datetime.now(ZONE)
    cutoff=dt.datetime.combine(day,CUTOFF,tzinfo=ZONE)
    if target in records:
        note="本期概率预测已冻结，不因重新运行改动。"
    elif not verified or offline or now>=cutoff:
        note="未通过双源核对或已过预计截止时间，不追补前瞻预测。"
    else:
        versions={}
        for name in ("numpy","pandas","scipy","scikit-learn","xgboost","xgboost-cpu","torch"):
            try:versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:pass
        for probabilities in forward.values():
            for key,k,n in (("front",5,35),("back",2,12)):
                p=np.asarray(probabilities[key])
                if p.shape!=(n,) or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or abs(p.sum()-k)>1e-6:
                    raise ValueError("非法前瞻边际概率")
        records[target]={"target_issue":target,"tentative_date":str(day),"data_through":d.issue.iloc[-1],"created_at":now.isoformat(),
            "dataset_sha256":hashlib.sha256(DATA.read_bytes()).hexdigest(),
            "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "v1_sha256":hashlib.sha256((ROOT/"dlt_model.py").read_bytes()).hexdigest(),
            "versions":versions,"seed":v1.SEED,"training_end":meta["train_end"],
            "weights":weights.to_dict(orient="records"),"probabilities":forward,"source":"V2.2",
            "missing_models":sorted({"XGBoost","LSTM"}-set(forward)),
            "note":"47个边际出现概率用于前瞻Brier评分；不是完整组合中奖概率。"}
        miss=sorted({"XGBoost","LSTM"}-set(forward))
        note="已冻结本期47个边际概率；下次开奖只对照评分，不重写概率。"+(f"未安装、未纳入：{'、'.join(miss)}。" if miss else "")
    atomic_text(path,json.dumps(log,ensure_ascii=False,indent=2))
    actual={r[0]:(r[1],set(r[2:7]),set(r[7:])) for r in d[COLS].itertuples(index=False,name=None)}
    scored=[]
    for issue,entry in records.items():
        if issue not in actual:continue
        day0,f,b=actual[issue];y=np.array([i in f for i in range(1,36)]+[i in b for i in range(1,13)])
        for model,p in entry["probabilities"].items():
            prob=np.array(p["front"]+p["back"])
            scored.append({"issue":issue,"date":day0,"model":model,"brier":float(np.mean((y-prob)**2)),"frozen_at":entry["created_at"]})
    score=pd.DataFrame(scored,columns=["issue","date","model","brier","frozen_at"])
    atomic_csv(score,OUT/"forecast_scores.csv")
    return note,score

AI_JS="""{const b=document.getElementById('copyai'),m=document.getElementById('copymsg'),box=document.getElementById('aibox');
b.addEventListener('click',async()=>{const t=JSON.parse(document.getElementById('aictx').textContent);
try{await navigator.clipboard.writeText(t);m.textContent='已复制！打开 AI，长按输入框粘贴，再写上你的问题。';box.hidden=true}
catch(e){box.hidden=false;box.value=t;box.focus();box.select();m.textContent='自动复制没成功：请在下面的框里全选，再复制。'}});}"""

def make_html(d,status,bt,weights,tests,meta,target,day,entry,scored,note,forecast_note,forecast_scores):
    E=lambda x:html.escape(str(x))
    def tab(headers,rows):
        return "<div class='scroll'><table><thead><tr>"+"".join("<th>"+E(i)+"</th>" for i in headers)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+E(x)+"</td>" for x in row)+"</tr>" for row in rows)+"</tbody></table></div>"
    skill=bt.pivot(index="model",columns="periods",values="skill_pct").sort_values(500,ascending=False)
    r500=bt[bt.periods==500].set_index("model")
    models=tab(["模型","100期改善","300期改善","500期改善","500期命中均值","校正命中p值"],
        [[LABELS.get(i,i),*[f"{skill.loc[i,j]:+.4f}%" for j in (100,300,500)],
         f"{r500.loc[i,'mean_matches']:.3f}","—" if i=="Uniform" else f"{r500.loc[i,'match_p_holm']:.4f}"] for i in skill.index])
    weight_table=tab(["模型","前区权重","后区权重"],[[LABELS.get(r.model,r.model),f"{r.front_weight:.2%}",f"{r.back_weight:.2%}"] for r in weights.itertuples()])
    s=tab(["区域","检验","原始p","Holm校正p"],[[r.zone,r.test,f"{r.p:.5g}",f"{r.p_holm:.5g}"] for r in tests.itertuples()])
    picks=""
    if entry:
        for i,g in enumerate(entry["groups"],1):
            picks+="<div class='draw'><span class='num'>"+str(i)+"</span>"+"".join(f"<b class='ball front'>{n:02}</b>" for n in g["front"])+ "<span class='sep'></span>"+"".join(f"<b class='ball back'>{n:02}</b>" for n in g["back"])+"</div>"
        picks+=f"<p class='muted'>来源：{E(entry.get('source','V2'))}；记录时间：{E(entry.get('created_at',''))}</p>"
    else:picks="<p>暂无新参考组合。</p>"
    score_html=(f"<p>累计 {scored.issue.nunique()} 期，平均每组命中 {(scored.front_hits+scored.back_hits).mean():.3f} 个；随机理论值 {25/35+4/12:.3f} 个。</p>"+tab(["期号","日期","组别","前区命中","后区命中","来源"],[[r.issue,r.date,r.group,r.front_hits,r.back_hits,r.source] for r in scored.itertuples()])) if len(scored) else "<p class='muted'>已有参考记录尚无对应开奖，或暂无记录。</p>"
    if len(forecast_scores):
        u=forecast_scores[forecast_scores.model=="Uniform"].set_index("issue").brier
        g=forecast_scores.assign(base=forecast_scores.issue.map(u)).groupby("model")
        summ=pd.DataFrame({"n":g.size(),"brier":g.brier.mean(),"skill":100*(1-g.brier.sum()/g.base.sum())}).sort_values("skill",ascending=False)
        forecast_html=tab(["模型","已评分期数","平均Brier","相对等概率改善"],[[LABELS.get(i,i),int(r.n),f"{r.brier:.6f}",f"{r.skill:+.3f}%"] for i,r in summ.iterrows()])
        forecast_html+="<p class='muted'>期数少时这些数字主要是运气，至少累积几百期才有参考意义。逐期明细见 forecast_scores.csv。</p>"
    else: forecast_html="<p class='muted'>尚无冻结概率对应的开奖结果。</p>"
    model_html="<p class='muted'>本期预测尚未冻结（需先收录上一期开奖）。</p>"
    flog=OUT/"forecast_log.json"
    frozen=json.loads(flog.read_text())["records"].get(target) if flog.exists() else None
    def balls(v,cls,hits=()): return "<span class='muted'>无偏好</span>" if v is None else "".join(f"<b class='ball {cls}{' hit' if n in hits else ''}'>{n:02}</b>" for n in v)
    skill500=bt[bt.periods==500].set_index("model").skill_pct
    if frozen:
        order=sorted(frozen["probabilities"],key=lambda m:-skill500.get(m,-99))
        model_html=""
        for m in order:
            pf,pb=model_picks(target,m,frozen["probabilities"][m])
            sk=f"{skill500[m]:+.3f}%" if m in skill500 else "—"
            model_html+=f"<div class='draw'><span class='mname'>{E(LABELS.get(m,m))}<br><span class='muted'>回测 {sk}</span></span>{balls(pf,'front')}<span class='sep'></span>{balls(pb,'back')}</div>"
        model_html+=f"<p class='muted'>冻结时间：{E(frozen['created_at'][:16].replace('T',' '))}（北京）。每个模型取概率最高的5+2个号码；概率相同时随机取。“回测”是最近500期相对随机的表现，全部为负或接近0，即没有模型胜过随机。这些号码与任意号码的中奖概率完全相同。</p>"
    tickets=[]
    five_html="<p class='muted'>本期号码尚未冻结（需先收录上一期开奖），收录后自动出现。</p>"
    if frozen:
        tickets=[];seen=set()
        for m in sorted(frozen["probabilities"],key=lambda m:-skill500.get(m,-99)):
            if m in ("Uniform","Ensemble"):continue
            pf,pb=model_picks(target,m,frozen["probabilities"][m])
            if pf is None or pb is None or (tuple(pf),tuple(pb)) in seen:continue
            seen.add((tuple(pf),tuple(pb)));tickets.append((LABELS.get(m,m),pf,pb))
            if len(tickets)==5:break
        five_html="".join(f"<div class='draw'><span class='mname'><b>第{i}注</b><br><span class='muted'>{E(src)}</span></span>{balls(pf,'front')}<span class='sep'></span>{balls(pb,'back')}</div>" for i,(src,pf,pb) in enumerate(tickets,1))
        five_html+="<p class='muted'>取回测最近500期表现最好的5个模型，各出1注；开奖后在“历史对照”里自动对奖。这些模型回测都没有胜过随机，每注中奖概率与任意号码相同（一等奖 1/21,425,712）。仅供娱乐，请量力而行。</p>"
    recent=d.iloc[::-1].head(20)
    recent_html="".join(f"<div class='draw'><span class='mname'><b>{E(x.issue)}</b><br><span class='muted'>{E(x.date)}</span></span>"+"".join(f"<b class='ball front'>{int(getattr(x,c)):02}</b>" for c in COLS[2:7])+"<span class='sep'></span>"+"".join(f"<b class='ball back'>{int(getattr(x,c)):02}</b>" for c in COLS[7:])+"</div>" for x in recent.itertuples())
    res={r[0]:(r[1],set(r[2:7]),set(r[7:])) for r in d[COLS].itertuples(index=False,name=None)}
    allrec=json.loads(flog.read_text())["records"] if flog.exists() else {}
    hist=[];blocks=[]
    for issue in sorted((i for i in allrec if i in res),reverse=True):
        dday,fset,bset=res[issue]; rows=[]
        for m in sorted(allrec[issue]["probabilities"],key=lambda m:-skill500.get(m,-99)):
            pf,pb=model_picks(issue,m,allrec[issue]["probabilities"][m])
            hf=None if pf is None else len(fset&set(pf)); hb=None if pb is None else len(bset&set(pb))
            hist.append({"issue":issue,"date":dday,"model":m,"front":" ".join(f"{n:02}" for n in pf) if pf else "",
                         "back":" ".join(f"{n:02}" for n in pb) if pb else "","front_hits":hf,"back_hits":hb})
            hit_txt="—" if hf is None and hb is None else f"{hf if hf is not None else '-'}+{hb if hb is not None else '-'}"
            rows.append(f"<div class='draw'><span class='mname'>{E(LABELS.get(m,m))}</span>{balls(pf,'front',fset)}<span class='sep'></span>{balls(pb,'back',bset)}<span class='hits'>{hit_txt}</span></div>")
        if len(blocks)<20:
            win="".join(f"<b class='ball front'>{n:02}</b>" for n in sorted(fset))+"<span class='sep'></span>"+"".join(f"<b class='ball back'>{n:02}</b>" for n in sorted(bset))
            blocks.append(f"<details{' open' if not blocks else ''}><summary><b>{E(issue)}</b> · {E(dday)}</summary><div class='draw'><span class='mname'><b>开奖号码</b></span>{win}</div>{''.join(rows)}</details>")
    hdf=pd.DataFrame(hist,columns=["issue","date","model","front","back","front_hits","back_hits"])
    hdf[["front_hits","back_hits"]]=hdf[["front_hits","back_hits"]].astype("Int64")
    atomic_csv(hdf,OUT/"model_picks.csv")
    if blocks:
        full=hdf.dropna(subset=["front_hits","back_hits"])
        g=full.assign(t=full.front_hits+full.back_hits).groupby("model").t.agg(["size","mean"]).sort_values("mean",ascending=False)
        summary=tab(["模型","已对奖期数","平均命中","随机理论值"],[[LABELS.get(i,i),int(r["size"]),f"{r['mean']:.2f}",f"{25/35+4/12:.2f}"] for i,r in g.iterrows()])
        history_html=summary+"<p class='muted'>只统计前后区都有号码的模型。期数少时高低全凭运气。</p>"+"".join(blocks)+"<p class='muted'>红框为命中号码；右侧为命中个数（前区+后区）。网页显示最近20期，全部记录见 v22_results/model_picks.csv。</p>"
    else: history_html="<p class='muted'>暂无已开奖的冻结记录。</p>"
    nn=lambda v:" ".join(f"{n:02}" for n in v)
    L=[f"以下是“大乐透研究网页”的资料（更新：{dt.datetime.now(ZONE).strftime('%Y-%m-%d %H:%M')} 北京时间）。请只根据这些资料，用简单的中文回答我的问题，不要编造号码或成绩。",
       "背景：超级大乐透前区35选5、后区12选2，每注一等奖概率都是1/21,425,712。网页用十几种模型做研究，最近500期回测里没有一个模型胜过随机（等概率基准）。号码只供娱乐，不代表更容易中奖。",
       f"\n【第{target}期 模型5注参考号码】预计开奖日 {day}"]
    L+=[f"第{i}注（{src}）：{nn(pf)} + {nn(pb)}" for i,(src,pf,pb) in enumerate(tickets,1)] or ["尚未生成（需先收录上一期开奖）"]
    if entry: L+=[f"\n【第{target}期 随机对照号码（6组机选，作对照组）】"]+[f"{i}：{nn(g['front'])} + {nn(g['back'])}" for i,g in enumerate(entry['groups'],1)]
    L+=["\n【最近20期开奖】"]+[f"{x.issue}（{x.date}）：{nn([int(getattr(x,c)) for c in COLS[2:7]])} + {nn([int(getattr(x,c)) for c in COLS[7:]])}" for x in recent.itertuples()]
    L+=["\n【各模型最近500期回测】skill为相对随机的改善百分比，负数表示不如随机；命中为平均每期命中个数（随机理论约1.05）"]
    L+=[f"{LABELS.get(r.model,r.model)}：skill {r.skill_pct:+.3f}%，命中 {r.mean_matches:.3f}" for r in bt[bt.periods==500].sort_values('skill_pct',ascending=False).itertuples()]
    if blocks:
        L+=["\n【历史对照：开奖前锁定的号码与实际开奖，命中=前区+后区】"]
        for issue in sorted(hdf.issue.unique(),reverse=True)[:10]:
            dd,fs,bs=res[issue]; L.append(f"{issue}（{dd}）开奖：{nn(sorted(fs))} + {nn(sorted(bs))}")
            for x in hdf[hdf.issue==issue].itertuples():
                if x.front and x.back: L.append(f"  {LABELS.get(x.model,x.model)}：{x.front} + {x.back}，命中 {x.front_hits}+{x.back_hits}")
    L+=["\n【模型说明】等概率基准=每个号码机会相同（相当于机选，作标尺）；热号/冷号30期、遗漏=彩民经验法则；贝叶斯频率、马尔可夫=统计方法；逻辑回归、随机森林、梯度提升、XGBoost=机器学习；MLP、LSTM=神经网络；集成=按验证期表现加权组合。",
        "【网页】https://yucier2006.github.io/dlt-daily/ ，每天自动更新两次。","\n请回答我的问题："]
    ai_text=json.dumps("\n".join(L),ensure_ascii=False).replace("<","\\u003c")
    latest=d.iloc[-1];actual=" ".join(f"{int(latest[c]):02}" for c in COLS[2:7])+" + "+" ".join(f"{int(latest[c]):02}" for c in COLS[7:])
    optional="；".join(meta["optional_notes"]) if meta["optional_notes"] else "未运行 XGBoost / LSTM（--basic）。"
    description=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>大乐透 V2.2 研究报告</title>
<style>
*{{box-sizing:border-box}}body{{font:15px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#172033;background:#f5f6fa;margin:0}}main{{max-width:1000px;margin:auto;padding:28px 18px 50px}}h1{{font-size:30px;line-height:1.2;margin:8px 0}}h2{{font-size:19px;margin:0 0 14px}}p{{margin:8px 0}}.muted{{color:#64748b;font-size:13px}}.eyebrow{{font-size:13px;color:#47657b;font-weight:700}}.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:24px 0}}.kpi,section{{background:#fff;border:1px solid #e1e5ed;border-radius:15px;padding:18px}}.kpi strong{{display:block;font-size:25px;line-height:1.35}}section{{margin:16px 0}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;text-align:left;font-size:14px;font-variant-numeric:tabular-nums}}th,td{{padding:9px 10px;border-bottom:1px solid #e9ecf2}}th{{background:#f1f4f8;color:#465569}}.draw{{display:flex;align-items:center;gap:7px;padding:10px 0;border-bottom:1px solid #edf0f4}}.ball{{width:34px;height:34px;display:inline-grid;place-items:center;color:white;border-radius:50%;font-variant-numeric:tabular-nums}}.front{{background:#bd4149}}.back{{background:#306bb3}}.sep{{width:6px}}.num{{width:24px;color:#64748b}}.ask{{background:#b8f5d0;border-radius:15px;padding:14px 18px;margin:16px 0}}.ask a{{color:#0b2a19;font-weight:700}}.askt{{font-size:19px;color:#0b2a19}}.ask p{{color:#0b2a19}}#copyai{{background:#0b2a19;color:#fff;border:0;border-radius:12px;padding:12px 18px;font-size:16px;font-weight:700;min-height:44px;cursor:pointer}}#copymsg{{color:#0b2a19;font-weight:700}}#aibox{{width:100%;margin-top:10px;font-size:14px;border-radius:10px;padding:8px}}.ask .muted{{color:#2d5a40}}.guide{{background:#fff;border:1px solid #e1e5ed;border-radius:15px;padding:14px 18px;margin:16px 0}}.guide ol{{padding-left:20px;margin:8px 0}}.guide li{{margin:4px 0}}.mname{{width:118px;font-size:13px;line-height:1.3}}.hit{{outline:3px solid #f2b200;outline-offset:1px}}.hits{{margin-left:8px;font-weight:700;color:#334155;font-variant-numeric:tabular-nums}}details{{border-top:1px solid #e9ecf2;padding:8px 0}}summary{{cursor:pointer;padding:4px 0}}.note{{border-left:3px solid #547590;padding:5px 12px;background:#edf3f7}}@media(max-width:500px){{.ball{{width:29px;height:29px}}.draw{{gap:4px}}main{{padding:18px 12px}}}}
</style></head><body><main>
<header><div class="eyebrow">历史统计 · 独立留出检验</div><h1>超级大乐透 V2.2</h1><p class="muted">更新：{E(dt.datetime.now(ZONE).strftime('%Y-%m-%d %H:%M 北京'))} · {E(dt.datetime.now(ZoneInfo('America/Toronto')).strftime('%m-%d %H:%M 多伦多'))}</p></header>
<div class="kpis"><div class="kpi"><span class="muted">当前期数</span><strong>{len(d):,}</strong></div><div class="kpi"><span class="muted">最后开奖</span><strong>{E(latest.issue)}</strong><span>{E(latest.date)}</span></div><div class="kpi"><span class="muted">最新号码</span><div>{E(actual)}</div></div></div>
<p class="muted" id="busuanzi_container_site_uv" style="display:none">访问统计：累计访客 <b id="busuanzi_value_site_uv"></b> 人（与股票日报合计）· 本页累计打开 <b id="busuanzi_value_page_pv"></b> 次</p>
<script async src="https://busuanzi.ibruce.info/busuanzi/2.3/busuanzi.pure.mini.js"></script>
<div class="ask"><b class="askt">有问题？问 AI</b>
<p>点下面的按钮，把本页资料复制下来，打开 <b>DeepSeek、豆包、Kimi</b> 等任何 AI，粘贴后再写你的问题。国内也能用，不用注册新账号。</p>
<button type="button" id="copyai">复制本页资料，去问 AI</button> <span id="copymsg" class="muted" role="status"></span>
<textarea id="aibox" hidden readonly rows="6" aria-label="本页资料"></textarea>
<p class="muted">在加拿大也可以直接 <a href="https://claude.ai/artifact/MzaJLC1f7k4vqPJ6RQpezB">问 Claude</a>（需要登录 Claude 账号）。</p>
</div>
<details class="guide" open><summary><b>怎么看这个网页</b>（点这里可收起）</summary>
<ol>
<li><b>模型5注参考号码</b>：下一期开奖前自动生成并锁定，开奖后不会改。想买的话看这一栏。</li>
<li><b>随机对照号码（6组机选）</b>：电脑随机抽的，相当于机选，只用来和模型5注比较，不用管它。</li>
<li><b>各模型号码</b>：每个模型各自挑出的5+2个号码。“回测”是它在过去500期的表现，负数表示不如随机。</li>
<li><b>历史对照</b>：每期开奖后自动对奖。黄框是中了的号码，右边“2+1”表示前区中2个、后区中1个。上面的汇总表比较各模型平均每期中几个，随机理论值约 1.05 个。</li>
<li><b>最近20期开奖号码</b>：近期开奖结果。</li>
<li>再往下是技术数据（回测、统计检验），可以不看。</li>
</ol>
<p><b>什么时候更新：</b>每天自动检查两次（多伦多约晚上8点、凌晨4点）。页面顶部的“更新”时间每天都会变；如果超过两天没变，说明自动运行出了问题。</p>
<p><b>怎么判断模型有没有用：</b>看“历史对照”汇总表，累积几百期后，如果模型5注的平均命中明显高于 1.05、也高于机选，才说明有用。头几期谁高谁低都是运气。</p>
<p><b>开奖了但还没更新：</b>公开档案有时晚一两天收录。可在 GitHub 的 Actions → 更新大乐透 → Run workflow，输入“期号 日期 前区5个 后区2个”手动录入，例如 26150 2026-12-30 1 2 3 4 5 6 7（数字换成官方开奖号码）。</p>
<p class="muted">中奖请以中国体育彩票官方公告为准。每注一等奖概率都是 1/21,425,712，任何方法都改变不了，请理性购彩。</p>
</details>
<details class="guide"><summary><b>常见问题</b>（点开）</summary>
<p><b>问：5注号码是怎么来的？</b><br>答：取最近500期回测成绩排前5的模型，各自挑概率最高的5+2个号码，在开奖前锁定，开奖后自动对奖。</p>
<p><b>问：哪个模型最准？</b><br>答：目前没有一个模型胜过随机。回测成绩“最好”的模型，恰恰是最接近“每个号码都一样”的模型。前瞻成绩要累积几百期才看得出来。</p>
<p><b>问：买这5注中奖机会更大吗？</b><br>答：不会。每注一等奖概率都是 1/21,425,712，和机选一样。只当娱乐，请量力而行。</p>
<p><b>问：为什么还有6组机选号码？</b><br>答：作为“对照组”。长期比较模型5注和机选的命中，才知道模型到底有没有用。</p>
<p><b>问：“2+1”是什么意思？</b><br>答：前区中了2个、后区中了1个。随机选号平均每注约中1.05个。</p>
<p><b>问：开奖后多久更新？</b><br>答：每天自动检查两次。公开档案有时晚一两天收录，所以偶尔要等一下，或者手动录入。</p>
<p><b>问：模型会越来越准吗？</b><br>答：每期新开奖都会自动加入数据。模型方法计划累积约100期（约2027年8月）再评估一次，中途不改，以保证对奖记录公平可信。</p>
</details>
<details class="guide"><summary><b>为什么有这么多模型？</b>（点开）</summary>
<p>彩票号码有没有规律、规律藏在哪里，事先没人知道。所以我们不押宝在一种方法上，而是让十几种思路不同的方法同时找，再用同样的标准比较：</p>
<ul>
<li><b>等概率基准</b>：认为每个号码机会相同，相当于机选。它是比较的标尺，其他模型都要和它比。</li>
<li><b>热号、冷号、遗漏</b>：彩民常用的经验法则，分别押“最近常出的”“最近少出的”“很久没出的”号码。</li>
<li><b>贝叶斯频率、马尔可夫</b>：统计方法，看长期出现频率，以及上一期出没出会不会影响下一期。</li>
<li><b>逻辑回归、随机森林、梯度提升、XGBoost</b>：机器学习，从频率、遗漏、最近几期等大量特征里自动找组合规律。</li>
<li><b>MLP、LSTM</b>：神经网络，专门找按时间顺序排列的数据里的模式。</li>
<li><b>集成模型</b>：把在验证期表现好的模型按权重合起来。</li>
</ul>
<p>每个模型都在过去500期上做过回测，网页里的“回测”数字就是成绩；正数表示比机选好，负数表示不如机选。从下一期起，所有模型的号码都会在开奖前锁定，开奖后自动对奖，记在“历史对照”里。模型5注取的是回测成绩排前5的模型。</p>
</details>
<p class="note">{E(status)}</p>
<section><h2>第 {E(target)} 期 模型5注参考号码</h2><p class='muted'>预计开奖日：{E(day)}（以官方为准）</p>{five_html}</section>
<section><h2>第 {E(target)} 期 随机对照号码（6组机选）</h2><p>预计开奖日：{E(day)}（以官方为准）。{E(note)}</p>{picks}<p class="muted">这6组是电脑随机抽的，相当于机选，作为“对照组”：长期比较模型5注与机选的命中，就能看出模型有没有用。单注一等奖概率 1/21,425,712。</p></section>
<section><h2>第 {E(target)} 期 各模型号码</h2>{model_html}</section>
<section><h2>历史对照：每期各模型号码与开奖</h2>{history_html}</section>
<section><h2>最近20期开奖号码</h2>{recent_html}</section>
<section><h2>样本外回测</h2><p>训练 {meta['train_n']} 期（前300期暖机）；验证期 {E(meta['validation_start'])}–{E(meta['validation_end'])}；独立留出 {E(meta['holdout_start'])}–{E(meta['holdout_end'])}（500期）。100/300期为重叠子集；与V1.1已经检查过的500期大量重叠，不构成新的独立前瞻验证。Brier 改善为正表示概率误差低于均匀基准，不等于中奖概率改善。</p>{models}<p class="muted">模型间命中p值作Holm校正。概率相同的号码按随机顺序取，等概率基准因此等同随机选号。理论平均命中 {25/35+4/12:.4f}。</p><p class="note">仅比较历史留出结果，未确认可重复预测优势。{E(optional)}</p></section>
<section><h2>验证集收缩集成权重</h2><p>单独验证窗口决定权重，至少80%保留均匀基准，其余最多20%分给验证期改善的模型。绝不使用最后500期拟合权重。</p>{weight_table}</section>
<section><h2>冻结概率的前瞻验证</h2><p>{E(forecast_note)}</p>{forecast_html}<p class="muted">冻结47球边际概率用于下期Brier评分。不能据此声称完整组合中奖概率提高；未来不改写历史预测。</p></section>
<section><h2>前瞻命中核对</h2>{score_html}<p class="muted">仅记录前后区命中个数，不计算奖金，也不表示有实际投注。旧参考保持原样。</p></section>
<section><h2>随机性统计检验</h2>{s}<p class="muted">历史分布偏离不证明未来可预测。第三方档案需逐期官方核实；自动更新需两个公开档案一致；手动录入的期号会单独标记，档案收录后自动核对。数据源：公开历史CSV（ashin005）及JSON（gudaoxuri）。</p></section>
<script type="application/json" id="aictx">{ai_text}</script>
<script>{AI_JS}</script>
</main></body></html>"""
    atomic_text(OUT/"DLT_V22_Report.html",description)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline",action="store_true",help="do not fetch archives; no new reference")
    parser.add_argument("--basic",action="store_true",help="skip XGBoost and PyTorch LSTM")
    parser.add_argument("--add",nargs=9,metavar="V",help="issue date f1 f2 f3 f4 f5 b1 b2")
    args=parser.parse_args()
    if args.add:
        try: print(f"已录入 {add_draw(args.add)}",flush=True)
        except ValueError as e: raise SystemExit(f"录入失败：{e}")
    print("大乐透 V2.2：正在检查历史档案…",flush=True)
    d,status,verified=refresh(args.offline);print(status,flush=True)
    target,day,entry,scored,note=log_references(d,verified,args.offline)
    print("正在进行训练、验证集权重拟合和最后500期独立测试……",flush=True)
    bt,weights,tests,meta,forward=evaluate(d,not args.basic)
    forecast_note,forecast_scores=freeze_forecast(d,verified,args.offline,target,day,meta,weights,forward)
    make_html(d,status,bt,weights,tests,meta,target,day,entry,scored,note,forecast_note,forecast_scores)
    print(forecast_note,flush=True)
    print("完成！报告：",OUT/"DLT_V22_Report.html",flush=True)
    print("参考记录：",note,flush=True)

if __name__=="__main__":main()
