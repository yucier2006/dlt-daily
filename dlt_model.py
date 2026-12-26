#!/usr/bin/env python3
"""DLT V1.2: reproducible research; outputs historical metrics only, no picks."""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

SEED = 20261219
ROOT = Path(__file__).resolve().parent
# Chosen after inspecting the data (front 29-35 excess fades during 2013), so exploratory.
RECENT_START = '2014-01-01'
OMISSION_TRIALS = 5000

def load(path):
    d = pd.read_csv(path, dtype={'issue':str})
    cols = ['f1','f2','f3','f4','f5','b1','b2']
    if d[['issue','date']+cols].isna().any().any(): raise ValueError('Missing data')
    d = d.sort_values('date').reset_index(drop=True)
    if not d.issue.is_unique or not d.date.is_unique: raise ValueError('Duplicate issue/date')
    for year,g in d.groupby(d.issue.str[:2]):
        observed = g.issue.str[2:].astype(int).tolist()
        if observed != list(range(1,max(observed)+1)): raise ValueError(f'Issue gap {year}')
    for c,m,k in [(cols[:5],35,5),(cols[5:],12,2)]:
        arr=d[c].to_numpy(dtype=int)
        if not ((arr>=1)&(arr<=m)).all() or not (np.diff(arr,axis=1)>0).all(): raise ValueError('Invalid/unsorted balls')
    return d

def indicator(arr,m):
    x=np.zeros((len(arr),m),dtype=np.int8)
    np.put_along_axis(x,arr-1,1,axis=1)
    return x

def holm(p):
    p=np.asarray(p); order=np.argsort(p); z=np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order])
    out=np.empty(len(p)); out[order]=np.minimum(z,1); return out

def shape_metrics(a,m,k):
    span=a[:,-1]-a[:,0]; s=a.sum(axis=1)
    odd=(a%2).sum(axis=1); big=(a>m//2).sum(axis=1)
    con=np.minimum((np.diff(a,axis=1)==1).sum(axis=1),3)
    tail=np.zeros(len(a),dtype=int)
    for i,j in itertools.combinations(range(k),2): tail+=(a[:,i]%10==a[:,j]%10)
    tail=np.minimum(tail,2)
    zone=(a<=m//3).sum(axis=1)*(k+1)+(a<=2*m//3).sum(axis=1)-(a<=m//3).sum(axis=1)
    if m==35:
        sum_bins=np.digitize(s,[60,75,90,105,120]); span_bins=np.digitize(span,[15,20,25,30])
    else:
        sum_bins=np.digitize(s,[7,11,15,19]); span_bins=np.digitize(span,[3,6,9])
    return {'sum':sum_bins,'odd':odd,'large':big,'zones':zone,'span':span_bins,'consecutive':con,'same_tail':tail}

def chi_cat(obs,ref):
    n=len(obs); size=int(max(obs.max(),ref.max()))+1
    counts=np.bincount(obs,minlength=size)
    expected=np.bincount(ref,minlength=size)*n/len(ref)
    return chi_counts(counts,expected)

def chi_counts(counts,expected):
    counts=np.asarray(counts); expected=np.asarray(expected)
    mask=expected>0
    counts=counts[mask];expected=expected[mask]
    rare=expected<5
    if rare.any():
        cs=counts[rare].sum(); es=expected[rare].sum()
        counts=counts[~rare];expected=expected[~rare]
        if es>=5 or not len(counts): counts=np.append(counts,cs);expected=np.append(expected,es)
        else: idx=np.argmin(expected); counts[idx]+=cs;expected[idx]+=es
    test=stats.chisquare(counts,expected)
    return {'statistic':float(test.statistic),'p':float(test.pvalue)}

def longest_absence(x):
    # Longest run of draws without a ball, over all balls, incl. runs touching either end.
    n,m=x.shape; ball,t=np.nonzero(x.T)
    best=0
    for j in range(m):
        hits=t[ball==j]
        best=max(best,int(np.diff(np.concatenate([[-1],hits,[n]])).max())-1)
    return best

def omission_mc(n,m,k,observed,trials=OMISSION_TRIALS):
    # Simulated null distribution of the longest absence under fair independent draws.
    rng=np.random.default_rng(SEED); sims=np.empty(trials,dtype=int)
    for s in range(trials):
        picks=np.argpartition(rng.random((n,m),dtype=np.float32),k,axis=1)[:,:k]
        key=np.sort((picks.astype(np.int64)*(n+1)+np.arange(n)[:,None]).ravel())
        ball,t=key//(n+1),key%(n+1)
        new=np.r_[True,ball[1:]!=ball[:-1]]
        prev=np.where(new,-1,np.r_[0,t[:-1]])
        last=t[np.r_[new[1:],True]]
        sims[s]=max((t-prev).max(),(n-last).max())-1
        if len(last)<m: sims[s]=n
    return (1+(sims>=observed).sum())/(trials+1),float(np.median(sims))

def structural(arr,x,m,k):
    n=len(x); p=k/m; counts=x.sum(axis=0)
    # Pearson statistic corrected for without-replacement covariance.
    # On the zero-sum subspace, variance is n*p*(1-p)*m/(m-1).
    q=np.sum((counts-n*p)**2)/(n*p*(1-p)*m/(m-1))
    out=[{'test':'number_uniformity','statistic':float(q),'p':float(stats.chi2.sf(q,m-1))}]
    combinations=np.array(list(itertools.combinations(range(1,m+1),k)),dtype=np.int16)
    om=shape_metrics(arr,m,k); em=shape_metrics(combinations,m,k)
    for key in om: out.append({'test':key,**chi_cat(om[key],em[key])})
    # Cross-time overlap: mean under H0, compared to exact hypergeometric moments.
    mean=k*k/m; variance=stats.hypergeom.var(m,k,k)
    for lag in [1,2,5,10,20]:
        overlaps=(x[lag:]*x[:-lag]).sum(axis=1)
        z=(overlaps.mean()-mean)/math.sqrt(variance/len(overlaps))
        out.append({'test':f'lag{lag}_overlap','statistic':float(z),'p':float(2*stats.norm.sf(abs(z)))})
    # Pair co-occurrence: each fixed same-draw pair has Binomial(n,k(k-1)/(m(m-1))) count.
    ps=[]
    for i,j in itertools.combinations(range(m),2):
        count=int((x[:,i]*x[:,j]).sum())
        ps.append(stats.binomtest(count,n,k*(k-1)/(m*(m-1))).pvalue)
    out.append({'test':'pair_cooccurrence_global_bonferroni','statistic':float(min(ps)), 'p':float(min(1,len(ps)*min(ps)))})
    maxrun=longest_absence(x); p_run,median_run=omission_mc(n,m,k,maxrun)
    out.append({'test':'max_omission_mc','statistic':float(maxrun),'p':float(p_run)})
    desc={'expected_number_count':n*p,'least_count':int(counts.min()),'most_count':int(counts.max()),
          'mean_sum':float(arr.sum(axis=1).mean()),'theory_mean_sum':k*(m+1)/2,
          'mean_span':float((arr[:,-1]-arr[:,0]).mean()),'theory_mean_span':(k-1)*(m+1)/(k+1),
          'any_consecutive':float((np.diff(arr,axis=1)==1).any(axis=1).mean()),
          'theory_any_consecutive':1-math.comb(m-k+1,k)/math.comb(m,k),
          'mean_overlap':float((x[1:]*x[:-1]).sum(axis=1).mean()),'theory_mean_overlap':mean,
          'max_omission':maxrun,'null_median_max_omission':median_run}
    return out,desc

def features(x,k):
    n,m=x.shape; p=k/m; cum=np.vstack([np.zeros(m),np.cumsum(x,axis=0)])
    feat=[]; rules={key:[] for key in ['Bayes_all','Hot30','Cold30','Omission','Markov']}
    miss=np.zeros(m); last=np.zeros(m); trans_count=np.zeros((2,m)); trans_hits=np.zeros((2,m))
    for t in range(n):
        fr=[(cum[t]-cum[max(0,t-w)]+20*p)/(min(w,t)+20) for w in [10,30,50,100,300]]
        bay=(cum[t]+100*p)/(t+100)
        idx=last.astype(int); j=np.arange(m)
        mark=(trans_hits[idx,j]+100*p)/(trans_count[idx,j]+100)
        past=[x[t-l] if t>=l else np.zeros(m) for l in [1,2,3,4,5,10,20]]
        feat.append(np.column_stack([*fr,bay,mark,np.log1p(miss),*past]))
        rules['Bayes_all'].append(bay)
        rules['Hot30'].append(p+.5*(fr[1]-p))
        rules['Cold30'].append(p-.5*(fr[1]-p))
        # Explicit gambler's-fallacy heuristic to test, not endorsed.
        rules['Omission'].append(expit(logit(p)+.15*(np.log1p(miss)-np.log1p(miss).mean())))
        rules['Markov'].append(mark)
        if t>0:
            trans_count[idx,j]+=1; trans_hits[idx,j]+=x[t]
        miss=np.where(x[t]==1,0,miss+1); last=x[t]
    return np.array(feat),{key:np.asarray(val) for key,val in rules.items()}

def calibrate(p,k):
    # Shift log-odds to enforce the exact sum of marginal probabilities each draw.
    a=logit(np.clip(p,.00001,.99999)); low=np.full((len(p),1),-30.); high=-low
    for _ in range(40):
        mid=(low+high)/2; s=expit(a+mid).sum(axis=1,keepdims=True)
        low=np.where(s<k,mid,low);high=np.where(s>=k,mid,high)
    return expit(a+(low+high)/2)

def zone_predictions(x,k,split,warmup):
    n,m=x.shape; feat,rules=features(x,k)
    preds={name:calibrate(r[split:],k) for name,r in rules.items()}
    train=feat[warmup:split].reshape(-1,feat.shape[-1]); y=x[warmup:split].reshape(-1)
    test=feat[split:].reshape(-1,feat.shape[-1])
    models={
        'Logistic':make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=200,random_state=SEED)),
        'RandomForest':RandomForestClassifier(n_estimators=80,max_depth=5,min_samples_leaf=100,n_jobs=2,random_state=SEED),
        'HistGradientBoosting':HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=8,min_samples_leaf=100,l2_regularization=10,learning_rate=.05,early_stopping=False,random_state=SEED),
        'LagMLP':make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(12,),alpha=5,max_iter=40,batch_size=512,random_state=SEED,early_stopping=False))}
    for name,model in models.items():
        print(f'Fit {m}-ball {name}',flush=True)
        model.fit(train,y)
        preds[name]=calibrate(model.predict_proba(test)[:,1].reshape(n-split,m),k)
    preds['Uniform']=np.full((n-split,m),k/m)
    return preds

def hit(p,x,k):
    # diagnostic only: rank historical probabilities; no output of ticket numbers.
    inds=np.argsort(-p,axis=1,kind='stable')[:,:k]
    return np.take_along_axis(x,inds,axis=1).sum(axis=1)

def baseline_sim(n=500,trials=100000):
    rng=np.random.default_rng(SEED)
    pf=stats.hypergeom.pmf(np.arange(6),35,5,5)
    pb=stats.hypergeom.pmf(np.arange(3),12,2,2)
    prob=np.convolve(pf,pb); values=np.arange(len(prob))
    samples=rng.multinomial(n,prob,size=trials)@values
    return samples/n

def backtest(f,b,split,warmup,training):
    with threadpool_limits(limits=2):
        pf=zone_predictions(f,5,split,warmup); pb=zone_predictions(b,2,split,warmup)
    f=f[split:];b=b[split:]; n=len(f)
    base=((f-5/35)**2).sum(axis=1)+((b-2/12)**2).sum(axis=1);base=base/47
    sims={w:baseline_sim(w) for w in [100,300,500] if w<=n}
    rows=[]
    for name in pf:
        p,q=pf[name],pb[name]
        loss=(((f-p)**2).sum(axis=1)+((b-q)**2).sum(axis=1))/47
        # Uniform probabilities are all tied, so it has no ranking: only the theoretical mean applies.
        matches=None if name=='Uniform' else hit(p,f,5)+hit(q,b,2)
        for w,sim in sims.items():
            delta=base[-w:]-loss[-w:]
            # IID assumption approximate; block bootstrap CI for mean improvement (block length 20).
            rng=np.random.default_rng(SEED)
            block=20; starts=rng.integers(0,w,size=(3000,math.ceil(w/block)))
            ix=(starts[:,:,None]+np.arange(block)[None,None,:])%w
            boots=delta[ix.reshape(3000,-1)[:,:w]].mean(axis=1)
            mu=25/35+4/12 if matches is None else float(matches[-w:].mean())
            rows.append({'training':training,'model':name,'periods':w,'brier':loss[-w:].mean(),'skill_vs_uniform_pct':100*(1-loss[-w:].mean()/base[-w:].mean()),
                         'brier_improvement':float(delta.mean()),'improvement_ci_low':float(np.quantile(boots,.025)),'improvement_ci_high':float(np.quantile(boots,.975)),
                         'mean_total_matches':mu,'random_match_mean':25/35+4/12,
                         'random_match_95_low':float(np.quantile(sim,.025)),'random_match_95_high':float(np.quantile(sim,.975)),
                         'hit_p_one_sided_mc':np.nan if matches is None else float((1+(sim>=mu).sum())/(len(sim)+1))})
    return pd.DataFrame(rows)

def add_holm(df):
    # One family: every model under every training regime at 500 draws.
    mask=(df.periods==500)&(df.model!='Uniform')
    df['hit_p_holm_500']=np.nan
    df.loc[mask,'hit_p_holm_500']=holm(df.loc[mask,'hit_p_one_sided_mc'].to_numpy())
    return df

def temporal_diagnostics(d,arr,x,split):
    # Exploratory: overlapping periods, p-values not corrected for multiple comparisons.
    year=d.date.str[:4].astype(int); recent=d.date>=RECENT_START
    periods=[('before 2014',~recent),('2014 onward',recent)]
    periods+=[(str(y),year==y) for y in sorted(year.unique())]
    periods+=[('training',np.arange(len(d))<split),('holdout',np.arange(len(d))>=split)]
    rows=[]
    for label,ix in periods:
        ix=np.asarray(ix); z=x[ix]; n=len(z); p=5/35
        if n<1: continue
        q=np.sum((z.sum(0)-n*p)**2)/(n*p*(1-p)*35/34)
        rows.append({'period':label,'n':n,'frequency_chi2':float(q),'p_exploratory':float(stats.chi2.sf(q,34)),
                     'mean_sum':float(arr[ix].sum(1).mean()),'ratio_29_35':float(z[:,28:].mean()/p)})
    return pd.DataFrame(rows),float(np.corrcoef(x[:split].mean(0),x[split:].mean(0))[0,1])

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,default=ROOT/'dlt_history.csv');parser.add_argument('--out',type=Path,default=ROOT/'results');args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    d=load(args.data); n=len(d)
    if n<1000: raise ValueError('Need at least 1000 draws')
    a=d[['f1','f2','f3','f4','f5']].to_numpy(); c=d[['b1','b2']].to_numpy()
    f=indicator(a,35);b=indicator(c,12)
    tf,df=structural(a,f,35,5);tb,db=structural(c,b,12,2)
    tests=pd.DataFrame([{'zone':'front',**i} for i in tf]+[{'zone':'back',**i} for i in tb]);tests['p_holm']=holm(tests.p)
    tests.to_csv(args.out/'randomness_tests.csv',index=False)
    split=n-500; warmup=300
    temporal,corr=temporal_diagnostics(d,a,f,split);temporal.to_csv(args.out/'temporal_diagnostics.csv',index=False)
    start=int((d.date<RECENT_START).sum())
    if split-start<warmup+500: raise ValueError('Too few draws after RECENT_START')
    # Second run discards all earlier draws, for both features and training. Same 500-draw holdout.
    bt=add_holm(pd.concat([backtest(f,b,split,warmup,'all_history'),
                           backtest(f[start:],b[start:],split-start,warmup,'since_2014')],ignore_index=True))
    bt.to_csv(args.out/'backtest.csv',index=False,float_format='%.10g')
    meta={'n':n,'first_issue':d.issue.iloc[0],'first_date':d.date.iloc[0],'last_issue':d.issue.iloc[-1],'last_date':d.date.iloc[-1],
          'train_end_issue':d.issue.iloc[split-1],'train_end_date':d.date.iloc[split-1],'holdout_start_issue':d.issue.iloc[split],
          'holdout_start_date':d.date.iloc[split],'holdout_n':500,'recent_start':RECENT_START,'recent_train_n':split-start,'warmup_n':warmup,'front':df,'back':db,
          'first_prize_combinations':math.comb(35,5)*math.comb(12,2),'mc_trials_per_window':100000,'train_holdout_front_frequency_correlation':corr,
          'note':'Training uses only earlier draws, test features update as draws become known; learned models fixed. Uniform hit count is the theoretical mean, since tied probabilities give no ranking. Tests approximate where noted.'}
    (args.out/'summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    print(json.dumps(meta,ensure_ascii=False,indent=2))
    print(tests.to_string(index=False))
    print(bt[bt.periods==500][['training','model','skill_vs_uniform_pct','mean_total_matches','hit_p_one_sided_mc','hit_p_holm_500']].to_string(index=False))

if __name__=='__main__':
    main()
