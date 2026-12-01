import math
import pandas as pd
import pulp as p

COLS=['ID','Name','Area','Grids','L_min','L_max','W_min','W_max','P_min','P_max','Ratio','Fixed','x_left','x_right','y_bottom','y_top']

def defaults(n=8, example=True):
    ids=[chr(65+i) if i<26 else f'D{i+1}' for i in range(n)]
    bx,by=360.,200.
    names=['Receiving','Milling','Press','Screw machine','Assembly','Plating','Shipping','Dummy']
    areas=[12000,8000,6000,12000,8000,12000,12000,2000]
    rows=[]
    for i,k in enumerate(ids):
        a=areas[i] if example and n==8 else bx*by/n*.8
        # Bounds are illustrative, not recovered textbook parameters.
        s=math.sqrt(a); r=6.; fixed=example and n==8 and i in (0,6)
        rows.append([k,names[i] if example and n==8 else k,a,a/400,s/math.sqrt(r),min(bx,s*math.sqrt(r)),s/math.sqrt(r),min(by,s*math.sqrt(r)),2*s, s*(math.sqrt(r)+1/math.sqrt(r)),r,fixed,180. if i==6 and fixed else 0.,360. if i==6 and fixed else 180. if fixed else 0.,by-12000/180 if fixed else 0.,by if fixed else 0.])
    d=pd.DataFrame(rows,columns=COLS)
    f=[[0]*n for _ in ids]
    if example and n==8: f=[[0,45,15,25,10,5,0,0],[0,0,0,30,25,15,0,0],[0,0,0,0,5,10,0,0],[0,20,0,0,35,0,0,0],[0,0,0,0,0,65,35,0],[0,5,0,0,25,0,65,0],[0]*8,[0]*8]
    mat=lambda v:pd.DataFrame(v,index=ids,columns=ids)
    return {'Building':pd.DataFrame({'Parameter':['B_x','B_y','Time_limit','Relative_gap'],'Value':[bx,by,60,.01]}),'Departments':d,'Flow':mat(f),'Cost':mat([[int(i!=j) for j in range(n)] for i in range(n)]),'Clearance_X':mat([[0]*n for _ in ids]),'Clearance_Y':mat([[0]*n for _ in ids])}

def solve(data):
    b=data['Building'].set_index('Parameter').Value.astype(float); X,Y=b['B_x'],b['B_y']; d=data['Departments'].copy(); d.ID=d.ID.astype(str)
    ids=d.ID.tolist(); n=len(ids); I=range(n); pairs=[(i,j) for i in I for j in I if i!=j]
    if len(set(ids))!=n or not all(ids): raise ValueError('Department IDs must be unique and nonempty.')
    if not all(math.isfinite(v) for v in b) or min(X,Y,b.Time_limit)<=0 or not 0<=b.Relative_gap<=1: raise ValueError('Invalid building or solver settings.')
    for c in COLS[2:12]+COLS[12:]:
        d[c]=pd.to_numeric(d[c],errors='raise')
        if not d[c].map(math.isfinite).all(): raise ValueError(f'Invalid {c}')
    mats={}
    for k in ['Flow','Cost','Clearance_X','Clearance_Y']:
        m=data[k].copy(); m.index=m.index.astype(str); m.columns=m.columns.astype(str)
        if set(m.index)!=set(ids) or set(m.columns)!=set(ids) or m.shape!=(n,n): raise ValueError(f'{k}: IDs must match departments.')
        m=m.loc[ids,ids].astype(float)
        if not all(math.isfinite(v) and v>=0 for v in m.to_numpy().ravel()): raise ValueError(f'{k}: values must be finite and nonnegative.')
        mats[k]=m.to_numpy()
    f,c,dx,dy=[mats[k] for k in ['Flow','Cost','Clearance_X','Clearance_Y']]
    m=p.LpProblem('Facility_layout',p.LpMinimize)
    def v(name,keys,upper=None,cat='Continuous'): return p.LpVariable.dicts(name,keys,lowBound=0,upBound=upper,cat=cat)
    xl,xr,yb,yt,a,beta=[v(k,I,u) for k,u in [('x_prime',X),('x_double',X),('y_prime',Y),('y_double',Y),('alpha',X),('beta',Y)]]
    ap,am,bp,bm=[v(k,pairs,u) for k,u in [('alpha_plus',X),('alpha_minus',X),('beta_plus',Y),('beta_minus',Y)]]
    zx,zy=[v(k,pairs,1,'Binary') for k in ['z_x','z_y']]
    m+=p.lpSum(f[i,j]*c[i,j]*(ap[i,j]+am[i,j]+bp[i,j]+bm[i,j]) for i,j in pairs)
    for i in I:
        r=d.iloc[i]; L=xr[i]-xl[i]; W=yt[i]-yb[i]
        if not (0<r.L_min<=r.L_max and 0<r.W_min<=r.W_max and 0<=r.P_min<=r.P_max and r.Ratio>=1 and r.Area>0): raise ValueError(f'Invalid bounds for {ids[i]}')
        m+=L>=r.L_min; m+=L<=r.L_max; m+=W>=r.W_min; m+=W<=r.W_max
        m+=L+W>=r.P_min; m+=L+W<=r.P_max
        m+=a[i]==(xl[i]+xr[i])/2; m+=beta[i]==(yb[i]+yt[i])/2
        m+=L<=r.Ratio*W; m+=W<=r.Ratio*L
        if str(r.Fixed).strip().lower() in ('true','1','1.0','yes'):
            for var,col in [(xl,'x_left'),(xr,'x_right'),(yb,'y_bottom'),(yt,'y_top')]: m+=var[i]==r[col]
    for i,j in pairs:
        m+=a[i]-a[j]==ap[i,j]-am[i,j]; m+=beta[i]-beta[j]==bp[i,j]-bm[i,j]
        m+=xr[j]+dx[i,j]<=xl[i]+(X+dx[i,j])*(1-zx[i,j])
        m+=yt[j]+dy[i,j]<=yb[i]+(Y+dy[i,j])*(1-zy[i,j])
        if i<j: m+=zx[i,j]+zx[j,i]+zy[i,j]+zy[j,i]>=1
    m.solve()
    status=p.LpStatus[m.status]; sol=p.LpSolution.get(m.sol_status,'Unknown')
    if m.sol_status not in (p.LpSolutionOptimal,p.LpSolutionIntegerFeasible): return status,sol,None,None,None,m
    if any(not con.valid(1e-4) for con in m.constraints.values()) or any(not var.valid(1e-4) for var in m.variables()): return status,'Returned solution failed feasibility check',None,None,None,m
    val=p.value; rows=[]
    for i in I:
        l=val(xr[i])-val(xl[i]); w=val(yt[i])-val(yb[i]); target=d.iloc[i].Area
        rows.append([ids[i],d.iloc[i].Name,val(xl[i]),val(xr[i]),val(yb[i]),val(yt[i]),val(a[i]),val(beta[i]),l,w,target,l*w,100*(l*w-target)/target])
    out=pd.DataFrame(rows,columns=['ID','Name','x_prime','x_double','y_prime','y_double','alpha','beta','Length','Width','Target area','Actual area','Area error %'])
    pair=pd.DataFrame([[ids[i],ids[j],*[val(vv[i,j]) for vv in (ap,am,bp,bm,zx,zy)],abs(val(a[i])-val(a[j]))+abs(val(beta[i])-val(beta[j]))] for i,j in pairs],columns=['i','j','alpha_plus','alpha_minus','beta_plus','beta_minus','z_x','z_y','Distance'])
    obj=sum(f[i,j]*c[i,j]*(abs(val(a[i])-val(a[j]))+abs(val(beta[i])-val(beta[j]))) for i,j in pairs)
    return status,sol,obj,out,pair,m
