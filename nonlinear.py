"""Textbook model I, equations 6.5–6.18, with exact area."""
import math
import pandas as pd
import tempfile
from pathlib import Path

def solve_nonlinear(data, fixed=True, ratio=False, clearance=False):
    from pyscipopt import Model, quicksum
    b=data['Building'].set_index('Parameter').Value.astype(float)
    X,Y=float(b.B_x),float(b.B_y)
    if not all(math.isfinite(v) for v in (X,Y,b.Time_limit,b.Relative_gap)) or min(X,Y,b.Time_limit)<=0 or not 0<=b.Relative_gap<=1: raise ValueError('Invalid building or solver settings.')
    d=data['Departments'].copy(); ids=d.ID.astype(str).tolist(); n=len(ids); I=range(n); pairs=[(i,j) for i in I for j in I if i!=j]
    if len(set(ids))!=n or not all(ids): raise ValueError('Department IDs must be unique and nonempty.')
    mats=[]
    for k in ['Flow','Cost','Clearance_X','Clearance_Y']:
        if k.startswith('Clearance') and not clearance:
            mats.append([[0.]*n for _ in I]); continue
        t=data[k].copy(); t.index=t.index.astype(str); t.columns=t.columns.astype(str)
        if t.shape!=(n,n) or set(t.index)!=set(ids) or set(t.columns)!=set(ids): raise ValueError(f'{k}: IDs must match departments.')
        arr=t.loc[ids,ids].astype(float).values.tolist()
        if any(not math.isfinite(v) or v<0 for row in arr for v in row): raise ValueError(f'Invalid {k} values.')
        mats.append(arr)
    f,c,dx,dy=mats
    m=Model('Textbook_Model_I'); m.hideOutput(); m.setRealParam('limits/time',float(b.Time_limit)); m.setRealParam('limits/gap',float(b.Relative_gap))
    def v(name,keys,ub=None,binary=False):
        return {k:m.addVar(name=f'{name}_{k}' if isinstance(k,int) else f'{name}_{k[0]}_{k[1]}',lb=0,ub=ub,vtype='B' if binary else 'C') for k in keys}
    xl,xr,yb,yt,a,beta=[v(k,I,u) for k,u in [('x_prime',X),('x_double',X),('y_prime',Y),('y_double',Y),('alpha',X),('beta',Y)]]
    zx,zy=[v(k,pairs,1,True) for k in ['z_x','z_y']]
    # Exact epigraph representation of equation 6.5 for nonnegative costs.
    ax,ay=v('abs_x',pairs,X),v('abs_y',pairs,Y)
    m.setObjective(quicksum(f[i][j]*c[i][j]*(ax[i,j]+ay[i,j]) for i,j in pairs),'minimize')
    for i in I:
        r=d.iloc[i]; L=xr[i]-xl[i]; W=yt[i]-yb[i]
        A,lmin,lmax,wmin,wmax=map(float,[r.Area,r.L_min,r.L_max,r.W_min,r.W_max])
        if not all(math.isfinite(t) for t in (A,lmin,lmax,wmin,wmax)) or not (A>0 and 0<lmin<=lmax and 0<wmin<=wmax): raise ValueError(f'Invalid area/dimension bounds for {ids[i]}')
        m.addCons(L>=lmin); m.addCons(L<=lmax); m.addCons(W>=wmin); m.addCons(W<=wmax)
        m.addCons(L*W==A,name=f'Exact_area_{i}')
        m.addCons(a[i]==(xl[i]+xr[i])/2); m.addCons(beta[i]==(yb[i]+yt[i])/2)
        if ratio:
            R=float(r.Ratio)
            if not math.isfinite(R) or R<1: raise ValueError(f'Invalid ratio for {ids[i]}')
            m.addCons(L<=R*W); m.addCons(W<=R*L)
        if fixed and str(r.Fixed).strip().lower() in ('true','1','1.0','yes'):
            for var,col in [(xl,'x_left'),(xr,'x_right'),(yb,'y_bottom'),(yt,'y_top')]:
                value=float(r[col]);
                if not math.isfinite(value): raise ValueError(f'Invalid fixed coordinate {ids[i]}')
                m.addCons(var[i]==value)
    for i,j in pairs:
        m.addCons(ax[i,j]>=a[i]-a[j]); m.addCons(ax[i,j]>=a[j]-a[i]); m.addCons(ay[i,j]>=beta[i]-beta[j]); m.addCons(ay[i,j]>=beta[j]-beta[i])
        m.addCons(xr[j]+dx[i][j]<=xl[i]+(X+dx[i][j])*(1-zx[i,j]))
        m.addCons(yt[j]+dy[i][j]<=yb[i]+(Y+dy[i][j])*(1-zy[i,j]))
        if i<j: m.addCons(zx[i,j]+zx[j,i]+zy[i,j]+zy[j,i]>=1)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'model.cip'; m.writeProblem(str(path)); formulation=path.read_text()
    m.optimize(); status=str(m.getStatus()); meta={'gap':None,'bound':None,'time':m.getSolvingTime(),'formulation':formulation}
    if m.getNSols()==0: return status,'No feasible incumbent',None,None,None,meta
    sol=m.getBestSol(); val=lambda v:m.getSolVal(sol,v)
    meta.update(gap=m.getGap(),bound=m.getDualbound())
    rows=[]
    for i in I:
        l=val(xr[i])-val(xl[i]); w=val(yt[i])-val(yb[i]); target=float(d.iloc[i].Area)
        rows.append([ids[i],d.iloc[i].Name,val(xl[i]),val(xr[i]),val(yb[i]),val(yt[i]),val(a[i]),val(beta[i]),l,w,target,l*w,100*(l*w-target)/target])
    out=pd.DataFrame(rows,columns=['ID','Name','x_prime','x_double','y_prime','y_double','alpha','beta','Length','Width','Target area','Actual area','Area error %'])
    if out['Area error %'].abs().max()>0.001: return status,'Incumbent failed area tolerance check',None,None,None,meta
    pair=pd.DataFrame([[ids[i],ids[j],val(zx[i,j]),val(zy[i,j]),abs(val(a[i])-val(a[j])),abs(val(beta[i])-val(beta[j])),abs(val(a[i])-val(a[j]))+abs(val(beta[i])-val(beta[j]))] for i,j in pairs],columns=['i','j','z_x','z_y','abs_x','abs_y','Distance'])
    obj=sum(f[i][j]*c[i][j]*(abs(val(a[i])-val(a[j]))+abs(val(beta[i])-val(beta[j]))) for i,j in pairs)
    return status,'Optimal within solver tolerances' if status=='optimal' else 'Feasible incumbent; optimality not proven',obj,out,pair,meta
