import numpy as np
from itertools import combinations

EXAMPLE='\n'.join(['AAAAAAAAAAGGGGGGGG']*3+['BBBBBCCCCCEEGGGGGG','BBBBBCCCCCEEEEEEEE','BBBBBCCCCCEEEEEEEE','BBBBBDDDDFFFFFFFFEE','DDDDDDDDDFFFFFFFFF','DDDDDDDDDFFFFFFFFF','DDDDDDDDHHHHHFFFFF'])
# Row 7 has five B, four D, seven F, two E.
EXAMPLE=EXAMPLE.replace('BBBBBDDDDFFFFFFFFEE','BBBBBDDDDFFFFFFFEE')

def connected(mask):
    cells=set(map(tuple,np.argwhere(mask)))
    if not cells:return False
    todo=[cells.pop()]
    while todo:
        r,c=todo.pop()
        for p in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
            if p in cells: cells.remove(p);todo.append(p)
    return not cells

def centers(g,ids,dx,dy):
    return np.array([[(np.argwhere(g==i)[:,1].mean()+.5)*dx,(g.shape[0]-.5-np.argwhere(g==i)[:,0].mean())*dy] for i in ids])

def objective(c,w):return float(np.sum(w*np.abs(c[:,None,:]-c[None,:,:]).sum(axis=2)))

def exchange(g,a,b):
    na,nb=np.sum(g==a),np.sum(g==b)
    if na==nb:
        h=g.copy();h[g==a]=b;h[g==b]=a;return h
    if na>nb:a,b=b,a;na,nb=nb,na
    small=g==a;large=g==b
    adjacent=any(np.any(x&y) for x,y in [(small[1:],large[:-1]),(small[:-1],large[1:]),(small[:,1:],large[:,:-1]),(small[:,:-1],large[:,1:])])
    if not adjacent:return None
    cells=list(map(tuple,np.argwhere(large)))
    for key in (lambda p:(p[1],-p[0]),lambda p:(-p[1],p[0]),lambda p:(p[0],p[1]),lambda p:(-p[0],p[1]),lambda p:(p[1],-p[0]),lambda p:(-p[1],-p[0]),lambda p:(p[0],-p[1]),lambda p:(-p[0],-p[1])):
        h=g.copy();h[small]=b
        for p in sorted(cells,key=key)[:na]:h[p]=a
        if connected(h==a) and connected(h==b):return h
    return None

def solve(g,ids,w,dx,dy,fixed=(),limit=100):
    g=g.copy(); c=centers(g,ids,dx,dy); z=objective(c,w); layouts=[g.copy()]; history=[dict(Iteration=0,Exchange='Initial',Estimated_reduction=0,Actual_reduction=0,Objective=z)]; seen={g.tobytes()}; reason='Iteration limit'
    for it in range(1,limit+1):
        candidates=[]
        for i,j in combinations(range(len(ids)),2):
            if ids[i] in fixed or ids[j] in fixed:continue
            cc=c.copy();cc[[i,j]]=cc[[j,i]]; gain=z-objective(cc,w)
            if gain>1e-7:candidates.append((gain,i,j))
        chosen=None
        for gain,i,j in sorted(candidates,key=lambda x:-x[0]):
            h=exchange(g,ids[i],ids[j])
            if h is not None:chosen=(gain,i,j,h);break
        if chosen is None:reason='No feasible estimated improving exchange found';break
        gain,i,j,h=chosen
        if h.tobytes() in seen:reason='Repeated layout prevented';break
        seen.add(h.tobytes());c=centers(h,ids,dx,dy);new=objective(c,w)
        history.append(dict(Iteration=it,Exchange=f'{ids[i]}–{ids[j]}',Estimated_reduction=gain,Actual_reduction=z-new,Objective=new));g=h;z=new;layouts.append(g.copy())
    return layouts,history,reason
