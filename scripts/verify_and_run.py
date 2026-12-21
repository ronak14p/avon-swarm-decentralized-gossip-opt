"""Deterministic numerical companion. Run from the repository root."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  MPLCONFIGDIR=str(ROOT/".cache/mpl"), SOURCE_DATE_EPOCH="1797724800")
import hashlib
import json
import math
import numpy as np
import sympy as sp
from scipy.special import expit
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size":9, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.grid":True, "grid.alpha":.2, "pdf.fonttype":42,
                     "axes.prop_cycle":plt.cycler(color=["#006b74","#c24821","#544697","#947012"])})
for directory in ["data","figures"]:
    Path(directory).mkdir(exist_ok=True)

def save(fig, name):
    fig.tight_layout(pad=.7)
    fig.savefig("figures/"+name+".pdf", metadata={"Author":"Ronak Patel (Avon Labs)"})
    plt.close(fig)

def ring(n, p_scale=1.):
    eye=np.eye(n)
    return (1-p_scale/2)*eye+p_scale/4*(np.roll(eye,1,0)+np.roll(eye,-1,0))

def graphs():
    n=16
    torus=(np.kron(ring(4),np.eye(4))+np.kron(np.eye(4),ring(4)))/2
    rng=np.random.default_rng(741)
    pool=[]
    while len(pool)<4:
        perm=rng.permutation(n)
        other=ring(n)[np.ix_(perm,perm)]
        W=(ring(n)+other)/2
        if W.max()<=.5 and np.count_nonzero(W)==5*n and 1-np.linalg.eigvalsh(W)[-2]>.15:
            pool.append(W)
    return {"ring":[ring(n)],"torus":[torus],"expander":pool}

def gap(W):
    assert np.allclose(W,W.T) and np.allclose(W.sum(0),1) and W.min()>=0
    e=np.linalg.eigvalsh(W)
    assert e[0]>-1e-12 and e[-2]<1
    return 1-e[-2]

def budget():
    # Independent cross-checks: analytic maximization, scalar minimization, integer enumeration.
    N,L,delta,sig,z,p,tau,eps=16,1.,.8,.5,.01,.4,2,.01
    C=L*sig**2/N
    def cost(k, numeric=False):
        A=(k+tau)/p+tau
        B=(k+tau)/(p*(2-p))+tau
        D=4*L**2*(A*z+math.sqrt(B)*sig)**2
        cap=1/(2*L*A)
        gain=lambda u:u*(eps-C*u-D*u*u)
        step=min(cap,eps/(C+math.sqrt(C*C+3*D*eps)))
        if numeric:
            opt=minimize_scalar(lambda u:-gain(u),bounds=(0,cap),method="bounded",options={"xatol":1.e-15})
            assert abs(gain(step)+opt.fun)<1.e-10
        return step,math.ceil(2*delta/gain(step))
    rows=[]
    for c in [0,2,8,32,128]:
        def score(k):
            step,t=cost(k,True)
            return dict(K=k,eta=step,T=t,time=t+c*(t//(k+tau)))
        first=score(1)
        end=max(1,math.floor(p*eps*first["time"]/(4*delta*L)-tau*(1+p)))
        # Also prune with the monotone compute-only bound.
        trials=[]
        for k in range(1,end+2):
            row=score(k)
            if trials and row["T"]>min(r["time"] for r in trials):
                break
            trials.append(row)
        best=min(trials,key=lambda r:r["time"])
        assert best==min([score(j) for j in range(1,max(501,len(trials)+50))],key=lambda r:r["time"])
        rows.append(dict(c=c,best=best,limit=end,checked=len(trials),curve=[score(j) for j in range(1,81)]))
    u,e,c,d=sp.symbols("u e c d",positive=True)
    assert sp.simplify(sp.diff(u*(e-c*u-d*u**2),u).subs(u,e/(c+sp.sqrt(c*c+3*d*e))))==0
    return dict(N=N,L=L,delta=delta,sigma=sig,zeta=z,p=p,tau=tau,eps=eps,rows=rows)

def lg(x):
    return .45*x+.50*np.sin(x)+expit(x)-.5

def logistic_grad(x,sign):
    return lg(x)+sign*(.33*np.clip(x,-2,2)-.32)

def edge(k,d,lmin):
    # Supremum of the stable set for fixed d (possible isolated neutral point).
    if d%2:
        return 2.
    if k==1 and lmin==0:
        return 1.
    return 1+brentq(lambda r:r**(k-1)*(1-lmin+r**(d+1))-1,0,1)

def boundary():
    x,a,g=sp.symbols("x a g")
    checks=[]
    for k in [1,2,4,9]:
        for d in [0,1,2,4,7]:
            y=a**(k-1)*x
            cur=y
            for _ in range(d+1):
                cur=a*cur
            assert sp.expand(cur-g*y-x*a**(k-1)*(a**(d+1)-g))==0
            for lo in [0.,.3,.8]:
                limit=edge(k,d,lo)
                def radius(u):
                    r=1-u
                    return max(abs(r**(k-1)*(r**(d+1)-b)) for b in [0,1-lo])
                assert radius(limit-.002)<1 and radius(limit+.002)>1
                assert abs(radius(limit)-1)<1e-10
                # Build the whole block by applying the update to a basis.
                mixer=lo*np.eye(4)+(1-lo)*np.ones((4,4))/4
                for u in [limit-.002,limit,limit+.002]:
                    state=np.eye(4)
                    for j in range(k+d):
                        if j==k-1:
                            snap=state.copy()
                        state-=u*state
                    state+=mixer@snap-snap
                    assert abs(max(abs(np.linalg.eigvalsh(state)))-radius(u))<1e-12
                checks.append([k,d,lo,limit])
    # Logistic tail test, independent one-time mean-zero perturbation at worker zero.
    W=ring(4)
    s=np.array([1,1,-1,-1])
    v=np.array([1,-1,1,-1])
    k,d=2,2
    limit=edge(k,d,0)/.45
    rows=[]
    for factor in [.95,1.05]:
        eta=limit*factor
        rng=np.random.default_rng(341)
        state=np.full(4,rng.choice([-.35,.35]))
        series=[]
        for j in range(60):
            state-=eta*logistic_grad(state,s)
            snap=state.copy()
            for _ in range(3):
                state-=eta*logistic_grad(state,s)
            state+=W@snap-snap
            if j==0:
                state[0]+=rng.choice([-1000.,1000.])
            series.append(abs(state@v)/4)
        r=eta*.45-1
        gain=r*(1+r**3)
        barrier=eta*1.98*(2+r+r*r+r**3)/abs(gain-1)
        if factor>1:
            assert series[0]>barrier and series[-1]>1e8
        else:
            assert series[-1]<50
        rows.append(dict(eta=eta,gain=gain,barrier=barrier,projection=series))
    return dict(checks=checks,logistic_limit=limit,logistic=rows)

def crossover():
    # The affine predictor uses exact second moments of the projected two-mode model.
    n,k,d,p,sigma=4,4,2,.10,.25
    W=ring(n,2*p)
    signs=np.array([1,1,-1,-1])
    assert np.allclose(W@signs,(1-p)*signs)
    rows=[]
    reps=128
    for power in range(5,17):
        T=2**power
        eta=.4*math.sqrt(n/T)
        h=1.2
        F=np.eye(2)-eta*np.array([[h,.33],[.33,h]])
        b=eta*np.array([0,.32])
        mean=np.zeros(2)
        cov=np.diag([.35**2,0])
        central=.35**2
        total=np.zeros(2)
        noise=eta**2*sigma**2/n
        rng=np.random.default_rng(100+power)
        u=rng.choice([-.35,.35],size=reps)
        X=np.repeat(u[:,None],n,axis=1)
        observed=np.zeros((reps,2))
        for t in range(T):
            j=t%(k+d)
            if j==k-1:
                snap=X.copy()
                ref=mean.copy()
                old=cov.copy()
                cross=cov.copy()
            total+=h*h*np.array([cov[0,0]+mean[0]**2,central])
            observed[:,0]+=lg(X.mean(1))**2
            observed[:,1]+=lg(u)**2
            rnd=(2*rng.integers(0,2,X.shape)-1)*sigma
            X-=eta*(logistic_grad(X,signs)+rnd)
            u-=eta*(lg(u)+rnd.mean(1))
            mean=F@mean+b
            cov=F@cov@F.T+noise*np.eye(2)
            central=(1-eta*h)**2*central+noise
            if j>=k-1:
                cross=F@cross
            if j==k+d-1:
                X+=snap@W-snap
                P=np.diag([0,p])
                mean-=P@ref
                cov+=P@old@P-cross@P-P@cross.T
        obs=observed.mean(0)/T
        ratio=obs[0]/obs[1]
        se=np.std(observed[:,0]-ratio*observed[:,1],ddof=1)/(T*obs[1]*math.sqrt(reps))
        rows.append(dict(T=T,eta=eta,predicted=(total/T).tolist(),observed=obs.tolist(),
                         prediction_ratio=total[0]/total[1],ratio=ratio,paired_se=se))
    # Conservative certificate with the actual schedule eta=s/sqrt(T).
    L,z,s,D=1.53,.98,.8,1.53*.35**2/2
    A=(k+d)/p+d
    B=(k+d)/(p*(2-p))+d
    net=4*L**2*(A*z+math.sqrt(B)*sigma)**2
    cert=math.ceil(max((2*L*A*s)**2,(net*s*s/(2*D/s+L*s*sigma**2/n))**2))
    assert rows[-1]["ratio"]<2
    for field, expected in [("ratio",32768),("prediction_ratio",16384)]:
        crossing=next(row["T"] for row in rows if row["T"]>max(
            r["T"] for r in rows if r[field]>2))
        assert crossing==expected
    return dict(N=n,K=k,tau=d,p=p,sigma=sigma,replicates=reps,certificate=cert,rows=rows)

def witness():
    rows=[]
    h,b,z=1.,.5,1.
    sign=np.array([1,1,-1,-1])
    for p in [.05,.1,.2]:
        W=ring(4,2*p)
        for k,d in [(1,0),(4,0),(4,2),(4,6)]:
            eta=.0005
            H=k+d
            # Exact block affine map in coordinates (m,y).
            F=np.eye(2)-eta*np.array([[h,b],[b,h]])
            C=np.array([0.,eta*z])
            power=lambda n:np.linalg.matrix_power(F,n)
            shift=lambda n:sum((power(i)@C for i in range(n)),np.zeros(2))
            P=np.diag([0.,p])
            start=np.linalg.solve(np.eye(2)-power(H)+P@power(k-1),shift(H)-P@shift(k-1))
            cycle=np.array([power(j)@start+shift(j) for j in range(H)])
            val=np.mean((h*cycle[:,0])**2)
            lower=(b*eta*H*z/(3*p))**2
            assert val>=lower
            X=np.zeros(4)
            for t in range(40000):
                if t%H==k-1:
                    snap=X.copy()
                X-=eta*(h*X+sign*(b*np.clip(X,-2,2)-z))
                if t%H==H-1:
                    X+=W@snap-snap
            m,y=cycle[40000%H]
            error=np.max(abs(X-m-sign*y))
            assert error<1e-7
            rows.append(dict(p=p,K=k,tau=d,stationarity=val,lower=lower,error=error))
    W=ring(4,.2)
    grad=lambda x:h*x+sign*(b*np.clip(x,-2,2)-z)
    X=np.zeros(4)
    Y=grad(X)
    alpha=.0005
    for _ in range(50000):
        new=W@X-alpha*Y
        Y=W@Y+(grad(new)-grad(X))
        X=new
    assert np.linalg.norm(X)<1e-10
    return dict(rows=rows,tracker_norm=np.linalg.norm(X),alpha=alpha)

def mlp():
    # A shared finite support eliminates data-generation drift between designs.
    rng=np.random.default_rng(91)
    n,width,batch=16,8,12
    feat=np.vstack([rng.normal((i,j),.30,size=(32,2)) for i,j in
                    [(-1,-1),(1,1),(-1,1),(1,-1)]])
    feat=np.column_stack([feat,np.ones(128)])
    labels=np.repeat([1.,0.],64)
    signs=np.repeat([1,-1],8)
    init=rng.normal(0,.42,size=4*width+1)
    def evaluate(X,F,Y):
        w=X[:,:3*width].reshape(-1,3,width)
        v=X[:,3*width:-1]
        a=np.tanh(F@w)
        logits=(a*v[:,None,:]).sum(2)+X[:,-1,None]
        err=(expit(logits)-Y)/F.shape[1]
        dh=err[:,:,None]*v[:,None,:]*(1-a*a)
        grad=np.concatenate([(F.transpose(0,2,1)@dh).reshape(len(X),-1),
                             (err[:,:,None]*a).sum(1),err.sum(1)[:,None]],axis=1)
        return grad,(np.logaddexp(0,logits)-Y*logits).mean(),((logits>0)==Y).mean()
    F=feat[None,:,:]
    Y=labels[None,:]
    G0,loss0,_=evaluate(init[None,:],F,Y)
    direction=rng.normal(size=init.size)
    diff=(evaluate((init+1e-6*direction)[None,:],F,Y)[1]-
          evaluate((init-1e-6*direction)[None,:],F,Y)[1])/2e-6
    assert abs(diff-(G0@direction).item())<1e-8
    rows=[]
    pools=graphs()
    for name,Ws in pools.items():
        for k in [1,8]:
            for tau in [0,4]:
                for skew in [0.,.9]:
                    Gplus=evaluate(init[None,:],F[:,:64],Y[:,:64])[0]
                    z2=skew**2*np.sum((Gplus-G0)**2)
                    for seed in [17,18,19]:
                        data=np.random.default_rng(seed)
                        X=np.tile(init,(n,1))
                        t=0
                        block=0
                        history=[]
                        while t<512:
                            d=(block*3+seed)%(tau+1)
                            W=Ws[block%len(Ws)]
                            for j in range(k+d):
                                if t>=512:
                                    break
                                if j==k-1:
                                    snap=X.copy()
                                idx=data.integers(0,64,(n,batch))+64*(data.random((n,batch))>
                                       ((1+skew*signs[:,None])/2))
                                grad=evaluate(X,feat[idx],labels[idx])[0]
                                active=data.random((n,1))<.8
                                X-=.075*active*grad/.8
                                if j==k+d-1:
                                    X+=W@snap-snap
                                t+=1
                                if t%16==0:
                                    U=X.mean(0,keepdims=True)
                                    g,loss,acc=evaluate(U,F,Y)
                                    history.append([t,loss,acc,np.sum(g*g),np.mean(np.sum((X-U)**2,axis=1))])
                            block+=1
                        assert np.isfinite(history).all()
                        rows.append(dict(graph=name,K=k,tau=tau,skew=skew,zeta2_init=z2,seed=seed,
                                         history=history))
    return dict(rows=rows,initial_loss=loss0,gaps={a:[gap(W) for W in ws] for a,ws in pools.items()},
                matrices={a:[W.tolist() for W in ws] for a,ws in pools.items()},
                columns=["tick","loss","accuracy","global_grad2","disagreement"])

def actual_cost():
    # Rational polynomial feasibility on the unmodified four-node quadratic.
    x=sp.Symbol("eta")
    rows=[]
    for z in (0,1):
        tested=[]
        for K in range(1,12):
            pair=[(sp.Rational(i*7,20),sp.S.Zero) for i in (-1,1)]
            total=0
            for T in range(1,11):
                cost=T+T//K
                if cost>10:
                    break
                total=sp.expand(total+sum(m*m for m,y in pair)/2)
                poly=sp.Poly(total-sp.Rational(T,20),x)
                if poly.eval(0)<=0 or poly.count_roots(0,sp.Rational(2,5)):
                    tested.append([cost,T,K])
                pair=[(sp.expand(m-x*(m+y/2)),sp.expand(y-x*(m/2+y-z)-int(T%K==0)*y/2))
                      for m,y in pair]
        best=min(tested)[0]
        rows.append(dict(z=z,cost=best,solutions=[r for r in tested if r[0]==best]))
    assert [r["cost"] for r in rows]==[4,10]
    assert rows[0]["solutions"]==[[4,4,k] for k in range(5,12)]
    assert rows[1]["solutions"]==[[10,7,2]]
    return rows

def matched_work():
    # Equal total worker samples. The baseline uses one pooled stochastic gradient per tick.
    reps,total=64,65536
    rows=[]
    for n in [1,4,16]:
        for skew in ([0.] if n==1 else [0.,1.]):
            T=total//n
            eta=.4*math.sqrt(n/T)
            rng=np.random.default_rng(190+n)
            X=np.repeat(rng.choice([-.35,.35],size=(reps,1)),n,axis=1)
            s=skew*np.tile([1,1,-1,-1],n//4) if n>1 else np.zeros(1)
            W=ring(n,.2)
            score=np.zeros(reps)
            for t in range(T):
                if t%6==3:
                    snap=X.copy()
                score+=lg(X.mean(1))**2
                X-=eta*(logistic_grad(X,s)+.25*(2*rng.integers(0,2,X.shape)-1))
                if t%6==5:
                    X+=snap@W-snap
            rows.append(dict(N=n,T=T,eta=eta,skew=skew,avg=score.mean()/T,
                             se=score.std(ddof=1)/(T*math.sqrt(reps))))
    return rows

def figures(out):
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7,2.65))
    for row in out["budget"]["rows"][1:]:
        points=row["curve"]
        line=ax.plot([r["K"] for r in points],[r["time"]/1000 for r in points],
                     label=f'c = {row["c"]}')[0]
        ax.scatter(row["best"]["K"],row["best"]["time"]/1000,color=line.get_color(),s=21)
    ax.set(xlabel="Nominal period K",ylabel="Cost (thousands of ticks)",yscale="log")
    ax.legend(frameon=False,ncol=2,fontsize=8)
    for p in [.05,.1,.2]:
        sample=[r for r in out["witness"]["rows"] if r["p"]==p]
        bx.loglog([(r["K"]+r["tau"])/p for r in sample],[r["stationarity"] for r in sample],
                  "o-",label=f"p = {p}",ms=4)
    ab=np.array([5,200])
    bx.loglog(ab,(.0005*.5*ab/3)**2,"k--",lw=1,label="Lower bound")
    bx.set(xlabel="Effective interval H / p",ylabel="Cycle mean squared gradient")
    bx.legend(frameon=False,fontsize=8)
    save(fig,"design")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7,2.75))
    rows=out["crossover"]["rows"]
    xx=[r["T"] for r in rows]
    ax.plot(xx,[r["prediction_ratio"] for r in rows],label="Affine prediction")
    ax.errorbar(xx,[r["ratio"] for r in rows],yerr=[2*r["paired_se"] for r in rows],
                fmt="o",ms=3,label="Logistic ± 2 SE")
    ax.axhline(2,ls=":",color="black",lw=1)
    ax.set(xscale="log",xlabel="Horizon T",ylabel="Network / central")
    ax.legend(frameon=False,fontsize=8,loc="lower right")
    for row in out["boundary"]["logistic"]:
        bx.semilogy(range(1,61),row["projection"],label=f'η = {row["eta"]:.3f}')
    bx.set(xlabel="Completed blocks",ylabel="Absolute alternating mode")
    bx.legend(frameon=False)
    save(fig,"logistic")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7,2.55))
    for name in out["mlp"]["gaps"]:
        paths=np.array([r["history"] for r in out["mlp"]["rows"] if r["graph"]==name
                        and r["K"]==8 and r["tau"]==4 and r["skew"]>.5])
        for node,column in [(ax,1),(bx,4)]:
            xx=paths[0,:,0]
            vals=paths[:,:,column]
            node.plot(xx,vals.mean(0),label=name.capitalize())
            node.fill_between(xx,vals.min(0),vals.max(0),alpha=.13)
    for node,title in [(ax,"Pooled training loss"),(bx,"Mean squared disagreement")]:
        node.set(xlabel="Logical ticks",ylabel=title,yscale="log")
    ax.legend(frameon=False,fontsize=8)
    save(fig,"swarm")

def manifest():
    files=[Path(n) for n in [".gitignore","README.md","scripts/verify_and_run.py",
                              "paper/main.tex","paper/main.pdf","data/results.json"]]
    files+=sorted(Path("figures").glob("*.pdf"))
    Path("SHA256SUMS.txt").write_text("".join(hashlib.sha256(f.read_bytes()).hexdigest()+"  "+str(f)+"\n"
                                           for f in files if f.is_file()))

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--manifest-only"]:
        manifest()
    else:
        assert len(sys.argv)==1
        results={}
        for fn in [budget,actual_cost,boundary,witness,crossover,matched_work,mlp]:
            print(fn.__name__,flush=True)
            results[fn.__name__]=fn()
        figures(results)
        Path("data/results.json").write_text(json.dumps(results,indent=2,sort_keys=True,allow_nan=False)+"\n")
        manifest()
