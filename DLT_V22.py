#!/usr/bin/env python3
"""DLT V2.2 · frozen next-draw probabilities, forward scoring, manual entry.
Uses dlt_model.py (V1.2) and dlt_history.csv in the same folder as the single database.
  python DLT_V22.py                      update from archives, score, freeze next draw
  python DLT_V22.py --add 26146 2026-12-21 1 2 3 4 5 6 7   enter a draw by hand first
Optional models (XGBoost, LSTM) run when installed; --basic skips them.
"""
from __future__ import annotations
import argparse, re, zlib, datetime as dt, html, io, json, math, os, secrets, tempfile, urllib.request, warnings, hashlib, importlib.metadata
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
# V2.3 (decided 2026-12-30): models train only on draws from 2014 on. Reason: the bias test found the
# 2007-2013 front zone heavily favoured 29-35, which stopped in late 2013. Chosen from that test,
# not from any model's score. Forecasts frozen before the change keep their old version.
TRAIN_FROM = "2014-01-01"
MODEL_VERSION = "V2.3"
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

# Rules in force since Feb 2026: seven tiers. Fixed amounts are the base values from the official
# draw notices (pool under 800M); they rise 20-40% when the pool is over 800M.
PRIZES=[("一等奖",{(5,2)},"浮动"),("二等奖",{(5,1)},"浮动"),("三等奖",{(5,0),(4,2)},"5000元"),("四等奖",{(4,1)},"300元"),
        ("五等奖",{(4,0),(3,2)},"150元"),("六等奖",{(3,1),(2,2)},"15元"),("七等奖",{(3,0),(2,1),(1,2),(0,2)},"5元")]
OFFICIAL={}   # issue -> official prize notice (filled by check_rules); used to show that draw's real amounts
FIXED_BASE={"三等奖":5000,"四等奖":300,"五等奖":150,"六等奖":15,"七等奖":5}
FIXED_HIGH={"三等奖":6666,"四等奖":380,"五等奖":200,"六等奖":18,"七等奖":7}
def prize(f,b,issue=None):
    for name,cond,amt in PRIZES:
        if (f,b) in cond:
            real=OFFICIAL.get(issue,{}).get("amounts",{}).get(name)
            return f"{name}（{real:,}元）" if isinstance(real,int) else f"{name}（{amt}）"
    return None

JS_SITES=["https://www.js-lottery.com","https://api.js-lottery.com"]
def _rows(text):
    for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>",text,re.I|re.S):
        cells=[html.unescape(re.sub("<[^>]*>","",c)).strip() for c in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>",tr,re.I|re.S)]
        if cells:yield cells,tr

def fetch_notice(issue,draw,index):
    """Official prize table for one draw from Jiangsu Sports Lottery's site (same notices ChatGPT's model reads)."""
    if not index.get("_tried"):
        index["_tried"]=True
        for site in JS_SITES:
            try:
                for c,tr in _rows(get_bytes(site+"/wfzq/dlt/data").decode("utf-8","replace")):
                    link=re.search(r"href=[\"\'](/cms/post-\d+\.html)",tr)
                    num=next((x for x in c if re.fullmatch(r"\d{5}",x)),None)
                    if link and num:index[num]=link[1]
                if len(index)>1:break
            except Exception as e:print("江苏体彩列表读取失败：",site,e,flush=True)
    if issue not in index:return None
    for site in JS_SITES:
        url=site+index[issue]
        try:text=get_bytes(url).decode("utf-8","replace")
        except Exception:continue
        if f"超级大乐透第{issue}期" not in text:return None
        tiers=[];amounts={}
        nums=None
        for c,_ in _rows(text):
            if "开奖号码" in c[0] and len(c)>=3:nums=[int(x) for v in c[1:3] for x in v.split() if x.isdigit()]
            if c[0].endswith("等奖") and c[0] not in amounts:
                tiers.append(c[0]);v=c[-2].replace(",","").replace(" ","")
                m=re.fullmatch(r"(\d+)元?",v);amounts[c[0]]=int(m[1]) if m else None
        if nums and nums!=list(draw):raise ValueError(f"官方公告第{issue}期号码与本站不符")
        if not tiers:return None
        return {"issue":issue,"source":url,"tiers":tiers,"amounts":amounts,"checked_at":dt.datetime.now(ZONE).isoformat()}
    return None

def check_rules(d):
    """Read official notices for recent draws; flag any change in tiers or fixed amounts."""
    path=OUT/"official_prizes.json"
    log=json.loads(path.read_text()) if path.exists() else {}
    index={};gpt=Path(os.environ.get("CHATGPT_DIR","/nonexistent")).parent/"official"
    for row in d[COLS].tail(3).itertuples(index=False,name=None):
        issue,draw=row[0],list(row[2:])
        if issue in log:continue
        rec=None
        try:rec=fetch_notice(issue,draw,index)
        except Exception as e:print("官方奖金公告读取失败：",issue,e,flush=True)
        if rec is None and (gpt/f"{issue}.json").exists():
            g=json.loads((gpt/f"{issue}.json").read_text())
            if g.get("issue")==issue and g.get("draw")==draw:
                rec={"issue":issue,"source":g["source"],"tiers":list(g["amounts"]),"amounts":g["amounts"],
                     "checked_at":dt.datetime.now(ZONE).isoformat(),"via":"ChatGPT 网站转存"}
        if rec:log[issue]=rec;print(f"已读取第 {issue} 期官方奖金公告",flush=True)
    if log:atomic_text(path,json.dumps(log,ensure_ascii=False,indent=2))
    OFFICIAL.clear();OFFICIAL.update(log)
    names=[n for n,_,_ in PRIZES];alerts=[]
    latest=max(log) if log else None
    for issue in sorted(log)[-3:]:
        rec=log[issue]
        if rec["tiers"]!=names:alerts.append(f"第{issue}期官方公告的奖级是：{'、'.join(rec['tiers'])}，与本站的7个奖级不同。")
        a={k:rec["amounts"].get(k) for k in FIXED_BASE}
        if a!=FIXED_BASE and a!=FIXED_HIGH and all(isinstance(v,int) for v in a.values()):
            alerts.append(f"第{issue}期官方固定奖金为 "+"、".join(f"{k}{v}元" for k,v in a.items())+"，与本站规则表不同。")
    return latest,alerts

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

UA={"User-Agent":"Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
SRC_NAMES={"ashin":"开源档案A","gudaoxuri":"开源档案B","163":"网易彩票","ydniu":"一定牛"}

def get_text(url):
    with urllib.request.urlopen(urllib.request.Request(url,headers=UA),timeout=20) as f:
        return f.read().decode("utf-8","replace")

def valid_row(v):
    f,b=v[1:6],v[6:]
    return (len(set(f))==5 and all(1<=x<=35 for x in f) and list(f)==sorted(f)
            and len(set(b))==2 and all(1<=x<=12 for x in b) and list(b)==sorted(b)
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}",v[0]) is not None)

def src_ashin():
    t=pd.read_csv(io.BytesIO(get_bytes(PRIMARY)),dtype={"期号":str})
    if not t["期号"].is_unique: raise ValueError("期号重复")
    return {str(r["期号"]):(str(r["开奖日期"]),*[int(r[f"前区{i}"]) for i in range(1,6)],*[int(r[f"后区{i}"]) for i in range(1,3)]) for _,r in t.iterrows()}

def src_gudaoxuri():
    rr=json.loads(get_bytes(CHECK))
    s={str(r["issueNumber"]):(str(r["drawDate"]),*sorted(map(int,r["frontBalls"])),*sorted(map(int,r["backBalls"]))) for r in rr}
    if len(s)!=len(rr): raise ValueError("期号重复")
    return s

def src_ydniu():
    # Results table on ydniu's DLT page: issue, date, 5 front + 2 back balls.
    h=get_text("https://www.ydniu.com/open/dlt.aspx"); out={}
    for i,day,body in re.findall(r'<td>\s*(\d{5})期\s*</td>\s*<td>\s*(\d{4}-\d{2}-\d{2})日[^<]*</td>\s*<td>\s*<p class="number dlt-number">(.*?)</p>',h,re.S):
        n=[int(x) for x in re.findall(r'<span[^>]*>\s*(\d{1,2})\s*</span>',body)]
        if len(n)==7: out[i]=(day,*sorted(n[:5]),*sorted(n[5:]))
    return out

def parse_163(h):
    t=re.search(r"超级大乐透第(\d{5})期开奖",h); day=re.search(r"开奖日期[:：]\s*(\d{4}-\d{2}-\d{2})",h)
    k=h.find('开奖号码</div>')
    if not (t and day and k>0): return None
    seg=h[max(0,k-3000):k]
    f=[int(x) for x in re.findall(r'lottery-ball bg-blue-1">(\d{1,2})<',seg)][-5:]
    b=[int(x) for x in re.findall(r'lottery-ball bg-yellow">(\d{1,2})<',seg)][-2:]
    if len(f)!=5 or len(b)!=2: return None
    return t.group(1),(day.group(1),*sorted(f),*sorted(b))

def src_163(issues):
    out={}
    for u in ["https://sports.163.com/caipiao/lottery/dlt/"]+[f"https://sports.163.com/caipiao/lottery/dlt/{i}" for i in issues]:
        try: r=parse_163(get_text(u))
        except Exception: r=None
        if r: out[r[0]]=r[1]
    return out

def sources(last):
    # Four independent sources; any that fails or parses nothing is simply left out.
    got,errs={},[]
    for name,fn in (("ashin",src_ashin),("gudaoxuri",src_gudaoxuri),("ydniu",src_ydniu)):
        try:
            v={i:x for i,x in fn().items() if valid_row(x)}
            if v: got[name]=v
            else: errs.append(name)
        except Exception as e: errs.append(name)
    wanted=sorted({i for s in got.values() for i in s if i>last})[:6]
    try:
        v={i:x for i,x in src_163(wanted).items() if valid_row(x)}
        if v: got["163"]=v
        else: errs.append("163")
    except Exception: errs.append("163")
    if not got: raise ValueError("所有数据来源都连不上")
    return got,errs

def refresh(offline=False):
    OUT.mkdir(exist_ok=True)
    d=validate(DATA)
    manual=d.issue.iloc[-1] in manual_set()
    note=f"最后一期 {d.issue.iloc[-1]} 为手动录入，尚无第二个来源核对。"
    if offline:return d,(note if manual else "离线模式：未核实是否有新开奖；保留已有数据。"),manual
    try:
        last=d.issue.iloc[-1]
        src,errs=sources(last)
        local={r[0]:tuple(r[1:]) for r in d[COLS].itertuples(index=False,name=None)}
        bad=[f"{i}（{SRC_NAMES[n]}）" for i,v in local.items() for n,sv in src.items() if i in sv and sv[i]!=v]
        if bad: raise ValueError("已有期号与来源不一致："+"，".join(bad[:10]))
        # Add new draws in order; each needs at least two sources that agree and none that disagrees.
        fresh=[]
        for i in sorted({i for sv in src.values() for i in sv if i>last}):
            vals=[sv[i] for sv in src.values() if i in sv]
            if len(vals)<2 or len(set(vals))!=1: break
            fresh.append((i,vals[0]))
        if fresh:
            new=pd.DataFrame([(i,*v) for i,v in fresh],columns=COLS)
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
        agree=[SRC_NAMES[n] for n,sv in src.items() if sv.get(last)==value]
        down=("；暂时连不上："+"、".join(SRC_NAMES[n] for n in errs)) if errs else ""
        if len(agree)>=2:
            return d,f"核对通过（{'、'.join(agree)}一致）；新增 {len(fresh)} 期；最新 {last}{down}。",True
        if last in manual_set():
            return d,(f"最后一期 {last} 为手动录入，已有 {agree[0]} 核对一致{down}。" if agree else note+down),True
        return d,f"最新一期 {last} 只有 {len(agree)} 个来源确认，暂不生成新记录{down}。",False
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
            "weights":weights.to_dict(orient="records"),"probabilities":forward,"source":MODEL_VERSION,"training_from":TRAIN_FROM,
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

def chatgpt_groups(issue,ens):
    """Same rule as ChatGPT's DLT_Picks.groups(): rank Ensemble probabilities, issue-seeded tiebreak."""
    import random
    rng=random.Random(int(issue))
    def rank(area):
        p=ens[area]
        return sorted(range(1,len(p)+1),key=lambda i:(-p[i-1],rng.random()))
    front=rank("front");back=rank("back")[:6]
    return [{"front":sorted(front[5*i:5*i+5]),"back":sorted([back[i],back[(i+1)%6]])} for i in range(6)]

def sync_chatgpt(d):
    """Copy ChatGPT's pre-draw records (public repo yucier2006/DLT) once; first copy is kept forever."""
    path=OUT/"chatgpt_log.json"
    log=json.loads(path.read_text()) if path.exists() else {}
    src=Path(os.environ.get("CHATGPT_DIR","/nonexistent"))
    drawn=set(d.issue)
    now=dt.datetime.now(ZONE)
    found=[]
    for f in sorted(src.glob("*/*.json")) if src.is_dir() else []:
        try:
            rec=json.loads(f.read_text(encoding="utf-8"))
            ver=str(rec.get("version",""))
            if not re.fullmatch(r"V2\.2\.[2-9]\d*",ver):continue
            body=json.dumps({k:v for k,v in rec.items() if k!="checksum"},indent=2,ensure_ascii=False,allow_nan=False).encode("utf-8")
            if hashlib.sha256(body).hexdigest()!=rec["checksum"]:print("ChatGPT 记录校验失败：",f.name);continue
            issue=rec["target_issue"];ens=rec["probabilities"]["Ensemble"]
            if not re.fullmatch(r"\d{5}",issue) or len(ens["front"])!=35 or len(ens["back"])!=12:continue
            if not rec["data_through"]<issue:continue
            found.append((issue,rec["created_at"],ver,rec,ens))
        except Exception as e:print("ChatGPT 记录无法读取：",f.name,e)
    for issue,created,ver,rec,ens in sorted(found,key=lambda x:(x[0],x[1])):
        if issue in log:continue
        day=dt.date.fromisoformat(rec["tentative_date"])
        on_time=issue not in drawn and now<dt.datetime.combine(day,CUTOFF,tzinfo=ZONE)
        log[issue]={"version":ver,"created_at":created,"data_through":rec["data_through"],"checksum":rec["checksum"],
                    "first_seen":now.isoformat(),"on_time":on_time,"groups":chatgpt_groups(issue,ens),
                    "source":"https://github.com/yucier2006/DLT"}
        print(f"已收录 ChatGPT 第 {issue} 期六组（{'开奖前' if on_time else '开奖后才收到'}）",flush=True)
    if log:atomic_text(path,json.dumps(log,ensure_ascii=False,indent=2))
    return log

# ---------------------------------------------------------------- physical bias + live pass line
# Both are fixed in advance and rerun on every update; neither depends on how any model has scored.
PASS_MIN_ISSUES=100   # a player must have at least this many pre-draw locked issues
PASS_ALPHA=0.05       # Holm-adjusted one-sided p across every player

def _uniformity(x,m,k):
    """Pearson statistic corrected for drawing k of m without replacement; chi2(m-1) under H0."""
    n=len(x);p=k/m;c=x.sum(axis=0)
    q=float(np.sum((c-n*p)**2)/(n*p*(1-p)*m/(m-1)))
    return q,float(stats.chi2.sf(q,m-1)),c

def _lag1(x,m,k):
    """Numbers repeated from the previous draw vs the exact hypergeometric mean; two-sided z test."""
    ov=(x[1:]*x[:-1]).sum(axis=1)
    z=(ov.mean()-k*k/m)/math.sqrt(stats.hypergeom.var(m,k,k)/len(ov))
    return float(ov.mean()),k*k/m,float(2*stats.norm.sf(abs(z)))

def bias_tests(d):
    a=d[COLS[2:7]].to_numpy();b=d[COLS[7:]].to_numpy()
    f=v1.indicator(a,35);q=v1.indicator(b,12)
    year=d.date.str[:4].astype(int).to_numpy()
    eras=[("2007–2013年",year<=2013),("2014年至今",year>=2014),("最近500期",np.arange(len(d))>=len(d)-500),("全部历史",np.ones(len(d),bool))]
    rows=[]
    for name,mask in eras:
        qf,pf,cf=_uniformity(f[mask],35,5);qb,pb,cb=_uniformity(q[mask],12,2)
        rows.append({"era":name,"n":int(mask.sum()),"front_p":pf,"back_p":pb,"front_counts":cf.tolist(),"back_counts":cb.tolist()})
    now=year>=2014
    lf=_lag1(f[now],35,5);lb=_lag1(q[now],12,2)
    # current-regime family: uniformity (2014+, last 500) and lag-1 independence (2014+), both zones
    fam=[("2014年至今·前区均匀",rows[1]["front_p"]),("2014年至今·后区均匀",rows[1]["back_p"]),
         ("最近500期·前区均匀",rows[2]["front_p"]),("最近500期·后区均匀",rows[2]["back_p"]),
         ("2014年至今·前区相邻两期独立",lf[2]),("2014年至今·后区相邻两期独立",lb[2])]
    adj=v1.holm(np.array([p for _,p in fam]))
    # per-number tests since 2014: Binomial(n, k/m) for each of the 47 numbers, Holm over all 47
    n=int(now.sum());per=[]
    for zone,x,m,k in (("前区",f[now],35,5),("后区",q[now],12,2)):
        for i,c in enumerate(x.sum(axis=0),1):
            per.append((zone,i,int(c),n*k/m,float(stats.binomtest(int(c),n,k/m).pvalue)))
    padj=v1.holm(np.array([r[4] for r in per]))
    worst=int(np.argmin(padj))
    old=rows[0];e=old["n"]*5/35
    over=[i+1 for i,c in enumerate(old["front_counts"]) if (c-e)/math.sqrt(old["n"]*(5/35)*(30/35))>3]
    hi_old=float((a[year<=2013]>=29).sum(axis=1).mean());hi_now=float((a[now]>=29).sum(axis=1).mean())
    flagged=[name for (name,_),p in zip(fam,adj) if p<0.05]+([f"{per[worst][0]}{per[worst][1]:02d}号出现次数"] if padj[worst]<0.05 else [])
    out={"eras":rows,"family":[{"test":t,"p":p,"p_holm":float(h)} for (t,p),h in zip(fam,adj)],
         "lag1":{"front":lf,"back":lb},"worst_number":{"zone":per[worst][0],"number":per[worst][1],"count":per[worst][2],
         "expected":per[worst][3],"p_holm":float(padj[worst])},"old_over":over,"high_share":(hi_old,hi_now),"flagged":flagged}
    atomic_csv(pd.DataFrame([{"test":r["test"],"p":r["p"],"p_holm":r["p_holm"]} for r in out["family"]]+
                            [{"test":f"{z}{i:02d}号次数（2014年至今，Holm覆盖47个号码）","p":p,"p_holm":float(h)} for (z,i,_,_,p),h in zip(per,padj)]),OUT/"bias_tests.csv")
    return out

from functools import lru_cache
@lru_cache(maxsize=None)
def hits_pmf(counts,k):
    """Exact distribution of total hits when k of len(counts) numbers are drawn uniformly at random.
    counts[i] = how many of the player's tickets contain number i (order irrelevant, so pass it sorted)."""
    top=sum(sorted(counts,reverse=True)[:k])
    ways=np.zeros((k+1,top+1));ways[0,0]=1
    for c in counts:
        for j in range(k-1,-1,-1):
            if c==0:ways[j+1]+=ways[j]
            else:ways[j+1,c:]+=ways[j,:top+1-c]
    return ways[k]/ways[k].sum()

def live_test(items):
    """items: [(front_draw, back_draw, [(front,back), ...tickets locked before that draw])].
    Exact one-sided p-value that the total hits are at least the observed total under pure chance."""
    dist=np.array([1.0]);obs=0;nt=0
    for fs,bs,tks in items:
        cf=[0]*35;cb=[0]*12
        for fr,bk in tks:
            for x in fr:cf[x-1]+=1
            for x in bk:cb[x-1]+=1
            obs+=len(fs&set(fr))+len(bs&set(bk));nt+=1
        dist=np.convolve(dist,np.convolve(hits_pmf(tuple(sorted(cf)),5),hits_pmf(tuple(sorted(cb)),2)))
    return obs,nt,float(min(1.0,max(0.0,dist[obs:].sum())))

def make_html(d,status,bt,weights,tests,meta,target,day,entry,scored,note,forecast_note,forecast_scores,glog=None,rules=(None,[]),bias=None):
    glog=glog or {}
    latest_rule,alerts=rules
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
            model_html+=f"<div class='draw'><span class='mname'>{E(LABELS.get(m,m))}<br><span class='muted'>回测（参考） {sk}</span></span>{balls(pf,'front')}<span class='sep'></span>{balls(pb,'back')}</div>"
        model_html+=f"<p class='muted'>冻结时间：{E(frozen['created_at'][:16].replace('T',' '))}（北京）。每个模型取概率最高的5+2个号码；概率相同时随机取。“回测”是最近500期相对随机的表现，全部为负或接近0，即没有模型胜过随机。这些号码与任意号码的中奖概率完全相同。</p>"
    FIVE=OUT/"five_log.json"
    five_log=json.loads(FIVE.read_text()) if FIVE.exists() else {}
    tickets=[]
    five_html="<p class='muted'>本期号码尚未冻结（需先收录上一期开奖），收录后自动出现。</p>"
    if frozen:
        tickets=[];seen=set()
        for m in sorted(frozen["probabilities"],key=lambda m:-skill500.get(m,-99)):
            if m in ("Uniform","Ensemble"):continue
            pf,pb=model_picks(target,m,frozen["probabilities"][m])
            if pf is None or pb is None or (tuple(pf),tuple(pb)) in seen:continue
            seen.add((tuple(pf),tuple(pb)));tickets.append((LABELS.get(m,m),pf,pb,m))
            if len(tickets)==5:break
        five_html="".join(f"<div class='draw'><span class='mname'><b>第{i}注</b><br><span class='muted'>{E(src)}</span></span>{balls(pf,'front')}<span class='sep'></span>{balls(pb,'back')}</div>" for i,(src,pf,pb,_) in enumerate(tickets,1))
        if target not in five_log and tickets:
            five_log[target]=[m for *_,m in tickets]; atomic_text(FIVE,json.dumps(five_log,ensure_ascii=False,indent=2))
        five_html+="<p class='muted'>取回测最近500期表现最好的5个模型，各出1注（选法事先定好；回测只用来挑模型，不算成绩）；开奖后自动对奖，成绩记在“实时成绩与及格线”。这些模型回测都没有胜过随机，每注中奖概率与任意号码相同（一等奖 1/21,425,712）。仅供娱乐，请量力而行。</p>"
    def gpt_lines(groups,fs=(),bs=(),score=False,issue=None):
        out=""
        for i,g in enumerate(groups,1):
            extra=""
            if score:
                hf,hb=len(set(fs)&set(g["front"])),len(set(bs)&set(g["back"]));pz=prize(hf,hb,issue)
                extra=f"<span class='hits'>{hf}+{hb}</span>"+(f" <b class='win'>中{pz}</b>" if pz else "")
            out+=f"<div class='draw'><span class='mname'><span class='by gpt'>ChatGPT</span> 第{i}组</span>{balls(g['front'],'front',fs)}<span class='sep'></span>{balls(g['back'],'back',bs)}{extra}</div>"
        return out
    ge=glog.get(target)
    if ge:
        gpt_html=gpt_lines(ge["groups"])+f"<p class='muted'>ChatGPT 模型（V2.2.2，21个模型合成）锁定时间：{E(ge['created_at'][:16].replace('T',' '))}（北京）；本站收到时间：{E(ge['first_seen'][:16].replace('T',' '))}。做法：35个前区号码按它的综合模型估计值排序，取前30个每5个一组；后区取前6个两两配对。6组前区互不重复。它自己的回测同样没有胜过随机。</p>"
    else:
        gpt_html="<p class='muted'>本期 ChatGPT 号码尚未收到。网页每次更新时会去 ChatGPT 的网站（yucier2006/DLT）读取它开奖前锁定的记录；开奖前没收到的期次不计入比较。</p>"
    recent=d.iloc[::-1].head(20)
    recent_html="".join(f"<div class='draw'><span class='mname'><b>{E(x.issue)}</b><br><span class='muted'>{E(x.date)}</span></span>"+"".join(f"<b class='ball front'>{int(getattr(x,c)):02}</b>" for c in COLS[2:7])+"<span class='sep'></span>"+"".join(f"<b class='ball back'>{int(getattr(x,c)):02}</b>" for c in COLS[7:])+"</div>" for x in recent.itertuples())
    res={r[0]:(r[1],set(r[2:7]),set(r[7:])) for r in d[COLS].itertuples(index=False,name=None)}
    rlog=json.loads((OUT/"reference_log.json").read_text())["records"] if (OUT/"reference_log.json").exists() else {}
    allrec=json.loads(flog.read_text())["records"] if flog.exists() else {}
    ver=lambda i:"新版" if allrec.get(i,{}).get("training_from") else "旧版"
    new_start=min((i for i,e in allrec.items() if e.get("training_from")),default=None)
    hist=[];blocks=[];gpt_rows=[]
    first=min(allrec) if allrec else None
    for issue in sorted((i for i in res if first and i>=first),reverse=True):
        if issue not in allrec:
            if len(blocks)<20:
                dday,fset,bset=res[issue]
                win="".join(f"<b class='ball front'>{n:02}</b>" for n in sorted(fset))+"<span class='sep'></span>"+"".join(f"<b class='ball back'>{n:02}</b>" for n in sorted(bset))
                blocks.append(f"<details><summary><b>{E(issue)}</b> · {E(dday)} <span class='muted'>（开奖前未冻结，无对奖记录）</span></summary><div class='draw'><span class='mname'><b>开奖号码</b></span>{win}</div><p class='muted'>这一期开奖前没有运行程序，没有锁定号码；开奖后不补做，以保证对奖记录可信。</p></details>")
            continue
        dday,fset,bset=res[issue]; rows=[]
        for m in sorted(allrec[issue]["probabilities"],key=lambda m:-skill500.get(m,-99)):
            pf,pb=model_picks(issue,m,allrec[issue]["probabilities"][m])
            hf=None if pf is None else len(fset&set(pf)); hb=None if pb is None else len(bset&set(pb))
            hist.append({"issue":issue,"date":dday,"model":m,"front":" ".join(f"{n:02}" for n in pf) if pf else "",
                         "back":" ".join(f"{n:02}" for n in pb) if pb else "","front_hits":hf,"back_hits":hb})
            hit_txt="—" if hf is None and hb is None else f"{hf if hf is not None else '-'}+{hb if hb is not None else '-'}"
            pz=prize(hf,hb,issue) if hf is not None and hb is not None else None
            tag=" <b class='win'>中"+pz+"</b>" if pz else ""
            five_mark=" <span class='muted'>（5注之一）</span>" if m in five_log.get(issue,[]) else ""
            rows.append(f"<div class='draw'><span class='mname'><span class='by cl'>Claude</span> {E(LABELS.get(m,m))}{five_mark}</span>{balls(pf,'front',fset)}<span class='sep'></span>{balls(pb,'back',bset)}<span class='hits'>{hit_txt}</span>{tag}</div>")
        gx=glog.get(issue);gpart=""
        if gx:
            for i,g in enumerate(gx["groups"],1):
                hf,hb=len(fset&set(g["front"])),len(bset&set(g["back"]))
                gpt_rows.append({"issue":issue,"date":dday,"group":i,"front":" ".join(f"{n:02}" for n in g["front"]),"back":" ".join(f"{n:02}" for n in g["back"]),
                                 "front_hits":hf,"back_hits":hb,"on_time":gx["on_time"]})
            late="" if gx["on_time"] else f"<p class='muted'>这一期的 ChatGPT 记录是开奖后才收到的（它的记录写明 {E(gx['created_at'][:16].replace('T',' '))} 锁定，校验通过），仅作参考，不计入下面的统计。</p>"
            gpart="<h3 class='sub'><span class='by gpt'>ChatGPT</span> 模型6组</h3>"+gpt_lines(gx["groups"],fset,bset,True,issue)+late
        if len(blocks)<20:
            win="".join(f"<b class='ball front'>{n:02}</b>" for n in sorted(fset))+"<span class='sep'></span>"+"".join(f"<b class='ball back'>{n:02}</b>" for n in sorted(bset))
            blocks.append(f"<details{' open' if not blocks else ''}><summary><b>{E(issue)}</b> · {E(dday)}</summary><div class='draw'><span class='mname'><b>开奖号码</b></span>{win}</div><h3 class='sub'><span class='by cl'>Claude</span> 各模型号码 <span class='ver'>{ver(issue)}</span></h3>{''.join(rows)}{gpart}</details>")
    hdf=pd.DataFrame(hist,columns=["issue","date","model","front","back","front_hits","back_hits"])
    hdf[["front_hits","back_hits"]]=hdf[["front_hits","back_hits"]].astype("Int64")
    atomic_csv(hdf,OUT/"model_picks.csv")
    if blocks:
        full=hdf.dropna(subset=["front_hits","back_hits"])
        g=full.assign(t=full.front_hits+full.back_hits).groupby("model").t.agg(["size","mean"]).sort_values("mean",ascending=False)
        gdf=pd.DataFrame(gpt_rows,columns=["issue","date","group","front","back","front_hits","back_hits","on_time"])
        atomic_csv(gdf,OUT/"chatgpt_picks.csv")
        ok=gdf[gdf.on_time.astype(bool)] if len(gdf) else gdf
        parse=lambda v:[int(x) for x in v.split()]
        players=[]
        for vv in ("新版","旧版"):
            it=[]
            for issue in sorted(five_log):
                if issue not in res or ver(issue)!=vv:continue
                r5=full[(full.issue==issue)&(full.model.isin(five_log[issue]))]
                if len(r5):it.append((issue,[(parse(x.front),parse(x.back)) for x in r5.itertuples()]))
            if it:players.append((f"<span class='by cl'>Claude</span> 模型5注 <span class='ver'>{vv}</span>",f"Claude 模型5注（{vv}）",it,""))
        it=[(i,[(parse(x.front),parse(x.back)) for x in grp.itertuples()]) for i,grp in ok.groupby("issue")] if len(ok) else []
        if it:players.append(("<span class='by gpt'>ChatGPT</span> 模型6组","ChatGPT 模型6组",it,""))
        it=[(i,[(g["front"],g["back"]) for g in e["groups"]]) for i,e in sorted(rlog.items()) if i in res]
        if it:players.append(("6组机选（随机对照）","6组机选",it,""))
        for vv in ("新版","旧版"):
            for mname,grp in full[full.issue.map(ver)==vv].groupby("model"):
                players.append((f"<span class='by cl'>Claude</span> {E(LABELS.get(mname,mname))} <span class='ver'>{vv}</span>",f"{mname}（{vv}）",[(x.issue,[(parse(x.front),parse(x.back))]) for x in grp.itertuples()],"old" if vv=="旧版" else ""))
        lt=[]
        for who,key,it,grp in players:
            obs,nt,pv=live_test([(res[i][1],res[i][2],t) for i,t in it])
            lt.append({"who":who,"key":key,"start":min(i for i,_ in it),"end":max(i for i,_ in it),"issues":len(it),"tickets":nt,"hits":obs,"mean":obs/nt,"p":pv,"group":grp})
        adj=v1.holm(np.array([x["p"] for x in lt]))
        for x,h in zip(lt,adj):
            x["p_holm"]=float(h);x["passed"]=bool(x["issues"]>=PASS_MIN_ISSUES and h<PASS_ALPHA)
        atomic_csv(pd.DataFrame([{k:v for k,v in x.items() if k not in ("who","group")} for x in lt]),OUT/"live_tests.csv")
        live_k=len(lt);passed=[x for x in lt if x["passed"]]
        def verdict(x):
            if x["passed"]:return "<b class='pass'>达标</b>"
            if x["issues"]<PASS_MIN_ISSUES:return f"未达标<br><span class='muted'>期数不够 {x['issues']}/{PASS_MIN_ISSUES}</span>"
            return "未达标<br><span class='muted'>和随机无显著差别</span>"
        def tr(x):
            span=f"{E(x['start'])}–{E(x['end'])} 期" if x["group"] or x["key"].endswith("（旧版）") else f"从 {E(x['start'])} 期起"
            return f"<tr><td>{x['who']}<br><span class='muted'>{span}</span></td><td>{x['issues']} 期<br><span class='muted'>{x['tickets']} 注</span></td><td><b>{x['mean']:.2f}</b></td><td>{verdict(x)}<br><span class='muted'>校正p {x['p_holm']:.2f}</span></td></tr>"
        thead="<div class='scroll'><table class='compact'><thead><tr><th>谁出的号码</th><th>已对奖</th><th>每注平均命中</th><th>及格线</th></tr></thead><tbody>"
        trs="".join(tr(x) for x in lt if x["group"]!="old")
        old_rows=[x for x in lt if x["group"]=="old"]
        new_note=("" if any(x["key"].endswith("（新版）") and x["key"]!="Claude 模型5注（新版）" for x in lt) else
                  f"<p class='muted'>Claude 的新版模型（只用2014年以后的数据训练）从 {E(new_start or '下一')} 期起计分，开奖后出现在这里。</p>")
        old_html=(f"<details><summary>Claude 各模型 旧版成绩（用全部历史训练，已停用；点开）</summary>{thead}{''.join(tr(x) for x in old_rows)}</tbody></table></div><p class='muted'>旧版成绩单独保留，不和新版混算。</p></details>" if old_rows else "")
        head=(f"<p class='alertline'><b>及格线结论：</b>有 {len(passed)} 个号码来源达标："+"、".join(x["key"] for x in passed)+"。这是重要信号，但仍需继续观察，确认不是偶然。</p>") if passed else \
             "<p class='okline'><b>及格线结论：</b>目前没有任何号码来源达标。两家模型和机选一样，都还看不出比随机好。</p>"
        live_html=(head+thead+trs+"</tbody></table></div>"+new_note+old_html
            +f"<p class='muted'>每注平均命中的随机理论值是 {25/35+4/12:.2f}。“校正p”是校正后的p值（见下面解释）。只统计开奖前锁定的号码，开奖后才收到的不算。</p>"
            +f"<p><b>及格线是事先定好的，以后不会改：</b>① 至少有 {PASS_MIN_ISSUES} 期开奖前锁定的号码；② “比随机好”的校正后p值小于 {PASS_ALPHA}。两条都满足才算达标。</p>"
            +f"<ul class='muted'><li><b>p值</b>是“纯靠运气也能拿到这么好（或更好）成绩的机会”。越小，越说明不是运气。表里的p值是按号码精确算出来的，不是估计。</li>"
            +f"<li><b>校正</b>：我们同时比较了 {live_k} 个号码来源，比的越多，越容易有一个碰巧冒尖。校正（Holm法）把这一点算进去，所以校正后p值会比单看一个时大。</li>"
            +"<li><b>为什么这么严</b>：就算某个模型真能让每注多中5%，单注也要约3600期（约23年）、5注合计也要约700多期（约5年）才能被确认。这正是为了不被短期运气骗。</li></ul>")
        history_html="".join(blocks)+"<p class='muted'>黄框为命中号码；右侧为命中个数（前区+后区）。网页显示最近20期，全部记录见 v22_results/model_picks.csv。</p>"
    else:
        history_html="<p class='muted'>暂无已开奖的冻结记录。</p>"
        live_html="<p class='muted'>暂无已开奖的锁定号码。</p>";live_k=0;passed=[]
    banner_items=[];checked_issues=[]
    for issue in sorted((i for i in set(allrec)|set(rlog)|set(glog) if i in res),reverse=True)[:3]:
        dday,fset,bset=res[issue]; checked_issues.append(issue)
        for i,m in enumerate(five_log.get(issue,[]),1):
            if m not in allrec.get(issue,{}).get("probabilities",{}):continue
            pf,pb=model_picks(issue,m,allrec[issue]["probabilities"][m])
            if pf is None or pb is None:continue
            hf,hb=len(fset&set(pf)),len(bset&set(pb)); pz=prize(hf,hb,issue)
            if pz: banner_items.append((issue,dday,f"<span class='by cl'>Claude</span> 第{i}注（{LABELS.get(m,m)}）",pf,pb,hf,hb,pz,fset,bset))
        for i,g in enumerate(glog.get(issue,{}).get("groups",[]),1):
            hf,hb=len(fset&set(g["front"])),len(bset&set(g["back"])); pz=prize(hf,hb,issue)
            if pz: banner_items.append((issue,dday,f"<span class='by gpt'>ChatGPT</span> 第{i}组",g["front"],g["back"],hf,hb,pz,fset,bset))
        for i,g in enumerate(rlog.get(issue,{}).get("groups",[]),1):
            hf,hb=len(fset&set(g["front"])),len(bset&set(g["back"])); pz=prize(hf,hb,issue)
            if pz: banner_items.append((issue,dday,f"机选第{i}组（随机对照）",g["front"],g["back"],hf,hb,pz,fset,bset))
    if banner_items:
        deadline=lambda dd:(dt.date.fromisoformat(dd)+dt.timedelta(days=60)).isoformat()
        banner="<section class='winbox'><h2>中奖提醒</h2>"+"".join(f"<div class='draw'><span class='mname'><b>{E(iss)}期</b><br>{who}</span>{balls(pf,'front',fs)}<span class='sep'></span>{balls(pb,'back',bs)}<span class='hits'>{hf}+{hb}</span> <b class='win'>中{pz}</b></div><p class='muted'>开奖日 {E(dd)}；兑奖期限一般为开奖后60天（约到 {deadline(dd)}）。</p>" for iss,dd,who,pf,pb,hf,hb,pz,fs,bs in banner_items)
        banner+="<p class='muted'>只有真的按这些号码买了彩票才算中奖。奖级按2026年2月起的新规则（共七个奖级）判断；括号内是奖池低于8亿时的固定奖金，奖池超过8亿时三至七等奖上调20%–40%。中奖与金额请以中国体育彩票官方公告和彩票店核验为准。<a href='#prizes'>查看中奖条件和奖金表</a></p></section>"
    elif checked_issues:
        banner=f"<p class='nowin'>最近 {checked_issues[0]} 期：Claude 5注、ChatGPT 6组和6组机选都没有中奖。</p>"
    else: banner=""
    if alerts:
        alert_html="<section class='alert'><h2>奖级规则可能有变化</h2>"+"".join(f"<p>{E(a)}</p>" for a in alerts)+"<p>网页上的中奖标注和奖金表可能已经不准，请以官方公告为准。我们会尽快核实并更新规则表。</p></section>"
    else:alert_html=""
    if latest_rule:
        rec=OFFICIAL[latest_rule];a=rec["amounts"]
        pool="奖池8亿及以上（三至七等奖已上调）" if all(a.get(k)==v for k,v in FIXED_HIGH.items()) else ("奖池不到8亿" if all(a.get(k)==v for k,v in FIXED_BASE.items()) else "")
        amt="、".join(f"{k} {v:,}元" if isinstance(v,int) else f"{k} 无人中" for k,v in a.items())
        rule_html=(f"<p class='{'alertline' if alerts else 'okline'}'><b>自动核对：</b>最近一期（第{E(latest_rule)}期）<a href='{E(rec['source'])}'>官方开奖公告</a>的单注奖金：{E(amt)}。{E(pool+'。' if pool else '')}"
                   +("<b>与本站规则不一致，见页面顶部提醒。</b>" if alerts else "奖级与本站规则一致。")+"</p><p class='muted'>每次网页更新都会读取最新的官方开奖公告（江苏体彩网站），如果奖级或固定奖金变了，页面顶部会出现红色提醒；中奖标注里的金额也会按当期官方公告显示。</p>")
    else:
        rule_html="<p class='muted'>暂时读不到官方开奖公告，下表按2026年2月起的规则。网页每次更新都会再试，读到后会自动核对奖级是否变化。</p>"
    if bias:
        er={e["era"]:e for e in bias["eras"]}
        fp=lambda p:"&lt;0.0001" if p<1e-4 else f"{p:.2f}"
        vd=lambda p:(f"<b class='bad'>明显不均匀</b><br><span class='muted'>p {fp(p)}</span>" if p<0.001 else (f"可能不均匀<br><span class='muted'>p {fp(p)}</span>" if p<0.05 else f"均匀<br><span class='muted'>p {fp(p)}</span>"))
        era_rows="".join(f"<tr><td>{E(e['era'])}</td><td>{e['n']:,}</td><td>{vd(e['front_p'])}</td><td>{vd(e['back_p'])}</td></tr>" for e in bias["eras"])
        w=bias["worst_number"];hi_old,hi_now=bias["high_share"];lf,lb=bias["lag1"]["front"],bias["lag1"]["back"]
        if bias["flagged"]:
            now_line=f"<p class='alertline'><b>结论：</b>最近的数据里发现可能的偏差：{E('、'.join(bias['flagged']))}。需要更多期数确认，网页每次更新都会重新检查。</p>"
        else:
            now_line=(f"<p class='okline'><b>结论：2014年以来没有发现偏差。</b>35个前区号码、12个后区号码出现的次数都在随机波动范围内，相邻两期也互不影响。"
                      f"偏离最大的是{E(w['zone'])}{w['number']:02d}号：出现 {w['count']} 次，理论约 {w['expected']:.0f} 次，校正后p值 {w['p_holm']:.2f}，仍属正常波动。</p>")
        over="、".join(f"{i:02d}" for i in bias["old_over"])
        bias_html=(now_line+"<div class='scroll'><table class='compact'><thead><tr><th>时期</th><th>期数</th><th>前区<br><span class='muted'>35个号码</span></th><th>后区<br><span class='muted'>12个号码</span></th></tr></thead><tbody>"+era_rows+"</tbody></table></div>"
            +f"<p><b>历史上的发现：</b>2007–2013年，前区的大号（{E(over)}号）出得明显偏多：平均每期开出 {hi_old:.2f} 个 29–35 号，理论上应是 1.00 个，纯属巧合的可能性几乎为零。大约从2013年下半年起，这个现象消失了，2014年以来平均每期 {hi_now:.2f} 个，完全正常。原因无从得知，可能和当时的摇奖设备或号码球有关，也不排除早期档案有误。</p>"
            +"<p><b>这对模型意味着什么：</b>部分模型（例如“贝叶斯历史频率”，以及拿它当特征的机器学习模型）用的是全部历史，所以一直偏爱 29–35 号。这是2013年以前的旧偏差留下的影响，不代表这些号码现在更容易出。因此从 "+E(new_start or "下一")+" 期起，Claude 的模型改为只用2014年以后的数据训练（新版）；旧版成绩单独保留。</p>"
            +f"<p class='muted'>检验方法：每个号码的出现次数和理论次数比（卡方检验，已按“一期5个号码不重复”修正）；相邻两期重复的号码个数和理论值比（2014年以来前区平均 {lf[0]:.3f} 个、理论 {lf[1]:.3f} 个；后区平均 {lb[0]:.3f} 个、理论 {lb[1]:.3f} 个）。“2014年以来”的6项检验一起做 Holm 校正，47个号码单独检验时也一起校正。2013/2014 这条分界是看数据发现的，属于事后发现。中国体彩会轮换使用多套号码球和摇奖机，我们不知道每期用的是哪一套，所以只能检验整体。</p>")
    else:bias_html="<p class='muted'>暂无</p>"
    latest=d.iloc[-1];actual=" ".join(f"{int(latest[c]):02}" for c in COLS[2:7])+" + "+" ".join(f"{int(latest[c]):02}" for c in COLS[7:])
    optional="；".join(meta["optional_notes"]) if meta["optional_notes"] else "未运行 XGBoost / LSTM（--basic）。"
    description=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>大乐透 V2.2 研究报告</title><meta name="build" content="{E(dt.datetime.now(ZONE).strftime('%Y%m%d%H%M%S'))}">
<script>(function(){{try{{var b=document.querySelector('meta[name=build]').content;fetch(location.pathname+'?nc='+Date.now(),{{cache:'no-store'}}).then(function(r){{return r.text()}}).then(function(t){{var m=t.match(/<meta name="build" content="([0-9]+)"/);if(m&&m[1]>b){{location.replace(location.pathname+'?v='+m[1]+location.hash)}}}}).catch(function(){{}})}}catch(e){{}}}})();</script>
<style>
*{{box-sizing:border-box}}body{{font:15px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#172033;background:#f5f6fa;margin:0}}main{{max-width:1000px;margin:auto;padding:28px 18px 50px}}h1{{font-size:30px;line-height:1.2;margin:8px 0}}h2{{font-size:19px;margin:0 0 14px}}p{{margin:8px 0}}.muted{{color:#64748b;font-size:13px}}.eyebrow{{font-size:13px;color:#47657b;font-weight:700}}.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:24px 0}}.kpi,section{{background:#fff;border:1px solid #e1e5ed;border-radius:15px;padding:18px}}.kpi strong{{display:block;font-size:25px;line-height:1.35}}section{{margin:16px 0}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;text-align:left;font-size:14px;font-variant-numeric:tabular-nums}}th,td{{padding:9px 10px;border-bottom:1px solid #e9ecf2}}th{{background:#f1f4f8;color:#465569}}.draw{{display:flex;align-items:center;gap:7px;padding:10px 0;border-bottom:1px solid #edf0f4}}.ball{{width:34px;height:34px;display:inline-grid;place-items:center;color:white;border-radius:50%;font-variant-numeric:tabular-nums}}.front{{background:#bd4149}}.back{{background:#306bb3}}.sep{{width:6px}}.num{{width:24px;color:#64748b}}.ask .muted{{color:#2d5a40}}.guide{{background:#fff;border:1px solid #e1e5ed;border-radius:15px;padding:14px 18px;margin:16px 0}}.guide ol{{padding-left:20px;margin:8px 0}}.guide li{{margin:4px 0}}.winbox{{background:#fff4d6;border:3px solid #e0a100;border-radius:15px;padding:16px 18px;margin:16px 0}}.winbox h2{{color:#9a5b00;font-size:22px}}.win{{background:#d93025;color:#fff;border-radius:8px;padding:2px 8px;margin-left:8px;font-size:14px;white-space:nowrap}}.nowin{{background:#fff;border:1px solid #e1e5ed;border-radius:12px;padding:10px 14px}}.mname{{width:118px;font-size:13px;line-height:1.3}}.hit{{outline:3px solid #f2b200;outline-offset:1px}}.hits{{margin-left:8px;font-weight:700;color:#334155;font-variant-numeric:tabular-nums}}details{{border-top:1px solid #e9ecf2;padding:8px 0}}summary{{cursor:pointer;padding:4px 0}}.alert{{background:#fde8e8;border:3px solid #d93025;border-radius:15px}}.alert h2{{color:#b3261e}}.okline{{background:#e8f5ee;border-radius:10px;padding:8px 12px}}.alertline{{background:#fde8e8;border-radius:10px;padding:8px 12px}}table.compact{{white-space:normal}}table.compact td,table.compact th{{padding:8px 7px;vertical-align:top}}@media(max-width:500px){{table.compact{{font-size:13px}}}}.ver{{display:inline-block;border:1px solid #c96442;color:#c96442;border-radius:6px;padding:0 5px;font-size:12px;font-weight:600;line-height:1.5}}.pass{{background:#137333;color:#fff;border-radius:6px;padding:1px 8px}}.bad{{color:#b3261e}}.by{{display:inline-block;border-radius:6px;padding:0 6px;font-size:12px;font-weight:700;color:#fff;line-height:1.6}}.by.cl{{background:#c96442}}.by.gpt{{background:#10a37f}}h3.sub{{font-size:15px;margin:14px 0 2px;color:#334155}}.mname{{width:150px}}.note{{border-left:3px solid #547590;padding:5px 12px;background:#edf3f7}}@media(max-width:500px){{.mname{{width:96px;flex-shrink:0}}.ball{{width:29px;height:29px}}.draw{{gap:4px}}main{{padding:18px 12px}}}}
</style></head><body><main>
<header><div class="eyebrow">历史统计 · 独立留出检验</div><h1>超级大乐透 V2.2</h1><p class="muted">更新：{E(dt.datetime.now(ZONE).strftime('%Y-%m-%d %H:%M 北京'))} · {E(dt.datetime.now(ZoneInfo('America/Toronto')).strftime('%m-%d %H:%M 多伦多'))}</p></header>
<div class="kpis"><div class="kpi"><span class="muted">当前期数</span><strong>{len(d):,}</strong></div><div class="kpi"><span class="muted">最后开奖</span><strong>{E(latest.issue)}</strong><span>{E(latest.date)}</span></div><div class="kpi"><span class="muted">最新号码</span><div>{E(actual)}</div></div><div class="kpi"><span class="muted">及格线（比随机好）</span><strong>{len(passed)} 个达标</strong><span class="muted">共比较 {live_k} 个号码来源</span></div></div>
<p class="muted" id="busuanzi_container_site_uv" style="display:none">访问统计：累计访客 <b id="busuanzi_value_site_uv"></b> 人（与股票日报合计）· 本页累计打开 <b id="busuanzi_value_page_pv"></b> 次</p>
<script async src="https://busuanzi.ibruce.info/busuanzi/2.3/busuanzi.pure.mini.js"></script>
<details class="guide" open><summary><b>怎么看这个网页</b>（点这里可收起）</summary>
<ol>
<li>网页上有两家的号码：橙色 <span class='by cl'>Claude</span> 标签是 Claude 做的模型出的号码；绿色 <span class='by gpt'>ChatGPT</span> 标签是 ChatGPT 做的模型出的号码（从它的网站 yucier2006.github.io/DLT 读取）。</li>
<li><b><span class='by cl'>Claude</span> 模型5注参考号码</b>：下一期开奖前自动生成并锁定，开奖后不会改。</li>
<li><b><span class='by gpt'>ChatGPT</span> 模型6组参考号码</b>：ChatGPT 的模型在开奖前锁定的6组，本站照它的规则原样显示，开奖后一起对奖。</li>
<li><b>随机对照号码（6组机选）</b>：本站程序随机抽的，相当于机选，用来和两家模型比较，不用管它。</li>
<li><b><span class='by cl'>Claude</span> 各模型号码</b>：Claude 的每个模型各自挑出的5+2个号码。“回测（参考）”是它在过去500期的模拟成绩，只作参考，负数表示不如随机。</li>
<li><b>实时成绩与及格线</b>：只算开奖前锁定的号码，自动判断有没有哪个模型真的比随机好。“达标”才算有用，目前都没有达标。</li>
<li><b>号码球是否均匀</b>：检验历史开奖里有没有号码出得特别多（物理偏差）。这是唯一理论上可能存在的规律。</li>
<li><b>历史对照</b>：每期开奖后自动对奖，Claude 和 ChatGPT 的号码分开列出。黄框是中了的号码，右边“2+1”表示前区中2个、后区中1个。</li>
<li><b>最近20期开奖号码</b>：近期开奖结果。</li>
<li><b>中奖条件、奖级和奖金</b>：在下面单独一栏，点开就能查。</li>
<li>再往下是技术数据（回测仅供参考，以及统计检验），可以不看。</li>
</ol>
<p><b>什么时候更新：</b>每3小时自动检查一次，开奖当晚每小时检查一次。GitHub 的定时任务有时会晚几个小时启动，一般开奖后几小时内会更新。开奖号码取自网易彩票、一定牛和两个开源档案，至少两个来源一致才写入。页面顶部的“更新”时间每天都会变；如果超过两天没变，说明自动运行出了问题。</p>
<p><b>怎么判断模型有没有用：</b>看“实时成绩与及格线”。及格线是事先定好的：至少100期开奖前锁定的号码，并且经过统计校正后仍明显好于随机，才算“达标”。头几期谁高谁低都是运气，不用当真。</p>
<p><b>开奖了但还没更新：</b>一般开奖后一两个小时内会更新；如果超过一天还没更新，说明来源网站出了问题。可在 GitHub 的 Actions → 更新大乐透 → Run workflow，输入“期号 日期 前区5个 后区2个”手动录入，例如 26150 2026-12-30 1 2 3 4 5 6 7（数字换成官方开奖号码）。</p>
<p class="muted">中奖请以中国体育彩票官方公告为准。每注一等奖概率都是 1/21,425,712，任何方法都改变不了，请理性购彩。</p>
</details>
<details class="guide" id="prizes"><summary><b>中奖条件、奖级和奖金</b>（点开查看）</summary>{rule_html}<p>“前+后”表示中了几个号码：例如 <b>4+1</b> 就是前区5个号码里中了4个、后区2个号码里中了1个。号码顺序不用对上。</p><div class="scroll"><table><thead><tr><th>奖级</th><th>中奖条件（前区+后区）</th><th>单注奖金<br>奖池不到8亿</th><th>单注奖金<br>奖池8亿及以上</th><th>中奖机会</th></tr></thead><tbody><tr><td><b>一等奖</b></td><td>5+2</td><td>浮动，最高 1000 万元</td><td>浮动</td><td>约 2143 万注中 1 注</td></tr><tr><td><b>二等奖</b></td><td>5+1</td><td>浮动</td><td>浮动</td><td>约 107 万注中 1 注</td></tr><tr><td><b>三等奖</b></td><td>5+0、4+2</td><td>5000 元</td><td>6666 元</td><td>约 11 万注中 1 注</td></tr><tr><td><b>四等奖</b></td><td>4+1</td><td>300 元</td><td>380 元</td><td>约 7142 注中 1 注</td></tr><tr><td><b>五等奖</b></td><td>4+0、3+2</td><td>150 元</td><td>200 元</td><td>约 1930 注中 1 注</td></tr><tr><td><b>六等奖</b></td><td>3+1、2+2</td><td>15 元</td><td>18 元</td><td>约 168 注中 1 注</td></tr><tr><td><b>七等奖</b></td><td>3+0、2+1、1+2、0+2</td><td>5 元</td><td>7 元</td><td>约 17 注中 1 注</td></tr></tbody></table></div><ul><li>每注任意一个奖级都算上，中奖机会约 1/15（6.67%），绝大多数是七等奖。</li><li>一、二等奖是浮动奖金，按当期中奖人数分；追加投注（每注多花1元，共3元）只对一、二等奖加奖，一等奖追加后最高共 1800 万元。三至七等奖是固定奖金。</li><li>兑奖期限：开奖之日起 60 天内，过期作废。</li><li>这是 2026年2月起执行的新规则（共7个奖级）。网上有些网站还在用旧的9个奖级的表，请以中国体育彩票官方公告为准。</li></ul></details>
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
<p>每个模型都在过去500期上做过回测，网页里的“回测”数字只作参考；正数表示比机选好，负数表示不如机选。所有模型的号码都在开奖前锁定，开奖后自动对奖，记在“实时成绩与及格线”和“历史对照”里。模型5注取的是回测成绩排前5的模型。</p>
<p><b>版本记录：</b></p>
<ul>
<li><b>旧版（V2.1/V2.2，26146–27001期）</b>：用全部历史（2007年起）训练。</li>
<li><b>新版（V2.3，2026年12月30日决定，27002期起）</b>：只用2014年以后的数据训练。理由：物理偏差检验发现，2007–2013年前区的大号明显偏多，2013年下半年以后消失；继续用旧数据，模型会一直偏爱现在已经不再偏多的大号。这个改动来自偏差检验，不是看哪个模型成绩好挑的。模型种类和设置都没变。</li>
</ul>
<p><b>我们的规矩（2026年12月30日起）：</b></p>
<ol>
<li><b>只看实时成绩</b>：只有开奖前锁定、开奖后对奖的号码才算成绩；回测只作参考。</li>
<li><b>及格线事先定好</b>：至少100期，并且校正后p值小于0.05。不会因为成绩不好看就改标准。</li>
<li><b>不随意加减模型</b>：要加新模型，必须写明理由和加入日期，只从加入后的下一期开始计分。不会因为某个模型最近成绩好或坏，就删掉、调参或换掉它，以免挑出“碰巧好看”的结果。</li>
<li><b>两家同一标准</b>：ChatGPT 的号码只要在开奖前锁定，就按同样的规则对奖、同样过及格线。</li>
</ol>
</details>
{alert_html}{banner}
<p class="note">{E(status)}</p>
<section><h2>第 {E(target)} 期 <span class='by cl'>Claude</span> 模型5注参考号码 <span class='ver'>{ver(target) if frozen else '新版'}</span></h2><p class='muted'>预计开奖日：{E(day)}（以官方为准）</p>{five_html}</section>
<section><h2>第 {E(target)} 期 <span class='by gpt'>ChatGPT</span> 模型6组参考号码</h2>{gpt_html}</section>
<section><h2>第 {E(target)} 期 随机对照号码（6组机选）</h2><p>预计开奖日：{E(day)}（以官方为准）。{E(note)}</p>{picks}<p class="muted">这6组是电脑随机抽的，相当于机选，作为“对照组”：长期比较模型5注与机选的命中，就能看出模型有没有用。单注一等奖概率 1/21,425,712。</p></section>
<section><h2>第 {E(target)} 期 <span class='by cl'>Claude</span> 各模型号码 <span class='ver'>{ver(target) if frozen else '新版'}</span></h2>{model_html}</section>
<section id="live"><h2>实时成绩与及格线</h2>{live_html}</section>
<section id="bias"><h2>号码球是否均匀（物理偏差检验）</h2>{bias_html}</section>
<section><h2>历史对照：每期各模型号码与开奖</h2>{history_html}</section>
<section><h2>最近20期开奖号码</h2>{recent_html}</section>
<section><h2>回测成绩（用历史数据模拟，仅供参考）</h2><p class="note">回测不算实时成绩：回测时模型能“看到”历史，成绩再好看也可能只是过拟合（碰巧适应了过去）。实时成绩只看开奖前锁定的号码，见上面的“实时成绩与及格线”。</p><p>用2014年以来的数据：训练 {meta['train_n']} 期（前300期暖机）；验证期 {E(meta['validation_start'])}–{E(meta['validation_end'])}；独立留出 {E(meta['holdout_start'])}–{E(meta['holdout_end'])}（500期）。100/300期为重叠子集；与V1.1已经检查过的500期大量重叠，不构成新的独立前瞻验证。Brier 改善为正表示概率误差低于均匀基准，不等于中奖概率改善。</p>{models}<p class="muted">模型间命中p值作Holm校正。概率相同的号码按随机顺序取，等概率基准因此等同随机选号。理论平均命中 {25/35+4/12:.4f}。</p><p class="note">仅比较历史留出结果，未确认可重复预测优势。{E(optional)}</p></section>
<section><h2>验证集收缩集成权重</h2><p>单独验证窗口决定权重，至少80%保留均匀基准，其余最多20%分给验证期改善的模型。绝不使用最后500期拟合权重。</p>{weight_table}</section>
<section><h2>实时概率评分（Brier，技术指标）</h2><p>{E(forecast_note)}</p>{forecast_html}<p class="muted">冻结47球边际概率用于下期Brier评分。不能据此声称完整组合中奖概率提高；未来不改写历史预测。</p></section>
<section><h2>6组机选逐期命中</h2>{score_html}<p class="muted">仅记录前后区命中个数，不计算奖金，也不表示有实际投注。旧参考保持原样。</p></section>
<section><h2>随机性统计检验（2014年以来）</h2>{s}<p class="muted">历史分布偏离不证明未来可预测。第三方档案需逐期官方核实；自动更新需至少两个来源（网易彩票、一定牛、两个开源档案）号码一致；手动录入的期号会单独标记，之后自动核对。数据来源：网易彩票、一定牛、开源档案（ashin005、gudaoxuri）。</p></section>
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
    bt,weights,tests,meta,forward=evaluate(d[d.date>=TRAIN_FROM].reset_index(drop=True),not args.basic)
    forecast_note,forecast_scores=freeze_forecast(d,verified,args.offline,target,day,meta,weights,forward)
    glog=sync_chatgpt(d)
    rules=check_rules(d)
    bias=bias_tests(d)
    make_html(d,status,bt,weights,tests,meta,target,day,entry,scored,note,forecast_note,forecast_scores,glog,rules,bias)
    print(forecast_note,flush=True)
    print("完成！报告：",OUT/"DLT_V22_Report.html",flush=True)
    print("参考记录：",note,flush=True)

if __name__=="__main__":main()
