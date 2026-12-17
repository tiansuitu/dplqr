"""Core reproducible Gaussian experiment; full diagnostics version in local ZIP."""
import argparse, math, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, kstest, skew, kurtosis
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
NS=[500,1000,2000,4000,8000,16000,32000]
SEED=20261214; TH0=1.; M0=.25; A=3.

def theory(d):
    p=np.array([.1,.9]); sig=np.array([2.,.1] if d=='hetero' else [.1,.1]); f=norm.pdf(0)/sig
    c=np.mean(f*p)/np.mean(f); v=p*(1-p); j=np.mean(f*v); h=np.mean(f*(v+(p-c)**2)); k=np.mean(v+(p-c)**2)
    return c,j,h,.25*np.mean(v)/j**2,.25*k/h**2

def run(n,rep,d):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,n,rep])); z=rng.random(n); p=np.where(z<.5,.1,.9); x=rng.random(n)<p
    sig=np.where(z<.5,2.,.1) if d=='hetero' else np.full(n,.1); e=rng.standard_normal(n)*sig; y=TH0*x+M0+e
    if not x.any() or x.all(): raise RuntimeError('empty treatment arm')
    a=float(np.median(y[~x])); b=float(np.median(y[x])); th=b-a
    if not (abs(a)<=1 and abs(th)<A): raise RuntimeError(f'uncertified {d} {n} {rep}')
    r=y-a-th*x; loss=.5*np.mean(abs(r)); lower=.5*(abs(y[~x]-a).sum()+abs(y[x]-b).sum())/n
    c,j,h,vzw,vact=theory(d); f=norm.pdf(0)/sig; score=.5-(e<0); root=np.sqrt(n); T=root*(th-TH0)
    W=np.sum((x-p)*score)/root/j; Wa=np.sum((x-c)*score)/root/h
    vemp=.25*np.mean((x-p)**2)/np.mean(f*(x-p)**2)**2
    ph=np.empty(n); fh=np.empty(n)
    for mask in (z<.5,z>=.5):
        rr=r[mask]; ph[mask]=x[mask].mean(); bw=.9*min(rr.std(ddof=1),np.subtract(*np.quantile(rr,[.75,.25]))/1.349)*len(rr)**(-.2)
        if bw<=0: raise RuntimeError('zero bandwidth')
        fh[mask]=np.mean(norm.pdf(rr/bw))/bw
    vv=(x-ph)**2; vf=.25*vv.mean()/np.mean(fh*vv)**2
    pop=0.
    for pp,ss in [(.1,2. if d=='hetero' else .1),(.9,.1)]:
        for xx,prob in [(0,1-pp),(1,pp)]: pop+=.5*prob*(xx-pp)*(ndtr((a-M0+xx*(th-TH0))/ss)-.5)
    fitted=np.mean((x-p)*((r<0)-.5)); true=np.mean((x-p)*((e<0)-.5)); S=root*fitted; E=root*(fitted-true-pop); Taylor=root*(pop-j*(th-TH0))
    assert abs((S-E-Taylor)/j-(T-W))<1e-8
    row=dict(design=d,n=n,rep=rep,theta=th,intercept=a,T=T,U=T/np.sqrt(vzw),U_actual=T/np.sqrt(vact),IF_ZW=W,IF_actual=Wa,R_ZW=T-W,R_actual=T-Wa,score=S,empirical_increment=E,taylor=Taylor,V_ZW=vzw,V_actual=vact,V_empirical=vemp,V_feasible_strata=vf,loss=loss,lower_bound=lower,gap=abs(loss-lower),n_gap=n*abs(loss-lower),ties=int(np.sum(abs(r)<1e-12)),depth=math.ceil(math.log(n))+1,sparsity=math.ceil(math.log(n)),hidden_width=math.ceil(n**(1/3)))
    for lev in (90,95,99):
        for name,v in [('ZW',vzw),('actual',vact),('empirical',vemp),('feasible_strata',vf)]: row[f'cover_{name}_{lev}']=int(abs(T)<=norm.ppf((1+lev/100)/2)*np.sqrt(v))
    return row

def summarize(df):
    out=[]
    for (d,n),g in df.groupby(['design','n']):
        t=g['T'].to_numpy(); u=g.U.to_numpy(); Q=len(t); a=t/np.sqrt(n); se=t.std(ddof=1)/np.sqrt(Q)
        row=dict(design=d,n=n,Q=Q,bias=a.mean(),abs_bias=abs(a.mean()),mae=abs(a).mean(),sd=a.std(ddof=1),rmse=np.sqrt(np.mean(a*a)),scaled_bias=t.mean(),scaled_bias_mcse=se,scaled_bias_lo=t.mean()-1.96*se,scaled_bias_hi=t.mean()+1.96*se,scaled_sd=t.std(ddof=1),scaled_rmse=np.sqrt(np.mean(t*t)),scaled_abs_q95=np.quantile(abs(t),.95),abs_q95=np.quantile(abs(a),.95),tail_U_3=np.mean(abs(u)>3),KS_ZW=kstest(u,'norm').statistic,DKW95=np.sqrt(np.log(40)/(2*Q)),skew=skew(u),excess_kurtosis=kurtosis(u),U_q025=np.quantile(u,.025),U_q50=np.quantile(u,.5),U_q975=np.quantile(u,.975),R_ZW_rmse=np.sqrt(np.mean(g.R_ZW**2)),R_actual_rmse=np.sqrt(np.mean(g.R_actual**2)),R_ZW_abs_q95=np.quantile(abs(g.R_ZW),.95),R_actual_abs_q95=np.quantile(abs(g.R_actual),.95),V_ZW=g.V_ZW.iloc[0],V_actual=g.V_actual.iloc[0],max_n_gap=g.n_gap.max())
        for col in [c for c in g if c.startswith('cover_')]:
            v=g[col].mean(); z=1.96; den=1+z*z/Q; mid=(v+z*z/(2*Q))/den; rad=z*np.sqrt(v*(1-v)/Q+z*z/(4*Q*Q))/den
            row.update({col:v,col+'_mcse':np.sqrt(v*(1-v)/Q),col+'_lo':mid-rad,col+'_hi':mid+rad})
        out.append(row)
    return pd.DataFrame(out)

def figures(df,s):
    (ROOT/'figures').mkdir(exist_ok=True)
    for d,g in df.groupby('design'):
        z=s[s.design==d]; fig,ax=plt.subplots(1,3,figsize=(13,4)); ax[0].loglog(z.n,z.rmse,'o-',label='RMSE'); ax[0].loglog(z.n,np.sqrt(z.V_actual/z.n),'--',label='actual asymptotic'); ax[0].legend(); ax[0].set_title('Consistency'); ax[1].semilogx(z.n,z.cover_ZW_95,'o-',label='ZW'); ax[1].semilogx(z.n,z.cover_actual_95,'o-',label='actual'); ax[1].axhline(.95,ls='--'); ax[1].set_ylim(.5,1.02); ax[1].legend(); ax[1].set_title('95% coverage'); ax[2].loglog(z.n,z.R_ZW_rmse,'o-',label='ZW'); ax[2].loglog(z.n,z.R_actual_rmse,'o-',label='actual'); ax[2].legend(); ax[2].set_title('IF remainder RMSE')
        for a in ax:a.set_xlabel('n')
        fig.tight_layout(); fig.savefig(ROOT/'figures'/f'{d}_rates.png',dpi=150); plt.close(fig)
        grid=np.linspace(-5,5,400); fig,ax=plt.subplots(2,len(z),figsize=(3*len(z),6),squeeze=False)
        for k,(n,h) in enumerate(g.groupby('n')):
            u=h.U.to_numpy(); ax[0,k].hist(u,bins=25,density=True,alpha=.6); ax[0,k].plot(grid,norm.pdf(grid)); ax[0,k].set_title(f'n={n}'); q=norm.ppf((np.arange(len(u))+.5)/len(u)); ax[1,k].plot(q,np.sort(u),'.',ms=2); ax[1,k].plot([-4,4],[-4,4],'--')
        fig.tight_layout(); fig.savefig(ROOT/'figures'/f'{d}_hist_qq.png',dpi=130); plt.close(fig)
        fig,ax=plt.subplots(); ax.plot(grid,norm.cdf(grid),'k--',label='N(0,1)')
        for n,h in g.groupby('n'):ax.step(np.sort(h.U),np.arange(1,len(h)+1)/len(h),where='post',label=str(n),alpha=.65)
        ax.legend(); ax.set_xlim(-5,5); fig.tight_layout(); fig.savefig(ROOT/'figures'/f'{d}_ecdf.png',dpi=150); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--reps',type=int,default=500); ap.add_argument('--n',type=int,nargs='+',default=NS); args=ap.parse_args(); path=ROOT/'replication_results.csv'; old=pd.read_csv(path) if path.exists() else pd.DataFrame(); done=set(zip(old.design,old.n,old.rep)) if len(old) else set()
    for n in args.n:
        rows=[run(n,r,d) for r in range(args.reps) for d in ('homo','hetero') if (d,n,r) not in done]
        if rows:
            old=pd.concat([old,pd.DataFrame(rows)],ignore_index=True); tmp=path.with_suffix('.tmp'); old.to_csv(tmp,index=False); os.replace(tmp,path)
        print(f'completed n={n}',flush=True)
    s=summarize(old); s.to_csv(ROOT/'summary_by_n.csv',index=False); old[['design','n','rep','loss','lower_bound','gap','n_gap','ties','depth','sparsity','hidden_width']].to_csv(ROOT/'optimization_diagnostics.csv',index=False); figures(old,s)
    print(s[['design','n','Q','scaled_bias','scaled_sd','V_ZW','V_actual','cover_ZW_95','cover_actual_95','R_ZW_rmse','R_actual_rmse','KS_ZW']].to_string(index=False))
if __name__=='__main__':main()
