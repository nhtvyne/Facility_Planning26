import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import streamlit as st
from craft import EXAMPLE, connected, centers, solve
from cad_export import number, quoted

def edges(g,dx,dy):
    R,C=g.shape
    for r in range(R):
        for c in range(C):
            x,y=c*dx,(R-r-1)*dy
            if r==0 or g[r-1,c]!=g[r,c]:yield (x,y+dy,x+dx,y+dy)
            if c==0 or g[r,c-1]!=g[r,c]:yield (x,y,x,y+dy)
            if r==R-1:yield (x,y,x+dx,y)
            if c==C-1:yield (x+dx,y,x+dx,y+dy)

def cad(g,ids,names,dx,dy,height):
    commands=['(command "_UCS" "_World")']
    for x,y,X,Y in edges(g,dx,dy):
        commands.append(f'(entmake (list \'(0 . "LINE") \'(10 {number(x)} {number(y)} 0) \'(11 {number(X)} {number(Y)} 0)))')
    for i,(x,y) in zip(ids,centers(g,ids,dx,dy)):
        pt=f'({number(x)} {number(y)} 0)'
        commands.append(f'(entmake (list \'(0 . "TEXT") \'(10 {number(x)} {number(y)} 0) \'(11 {number(x)} {number(y)} 0) \'(40 . {number(height)}) (cons 1 {quoted(i+" - "+names[i])}) \'(72 . 1) \'(73 . 2)))')
    return '\n'.join(['(progn', *commands, '(command "_ZOOM" "_Extents")', '(princ)', ')'])

def show(data,rev):
    st.subheader('CRAFT — textbook two-way exchanges')
    st.caption('Estimated centroid exchanges; actual grid reallocation. Fixed departments retain their initial cells. Clearance and aspect-ratio constraints are not applied.')
    d=data['Departments'];ids=d.ID.astype(str).tolist();names=dict(zip(ids,d.Name.astype(str)));b=data['Building'].set_index('Parameter').Value
    dx=st.number_input('Grid cell size (drawing units)',min_value=.01,value=20.,key='craft_dx');dy=dx
    fixed=st.multiselect('Fixed departments (CRAFT)',ids,default=d.loc[d.Fixed.astype(bool),'ID'].astype(str).tolist(),key=f'craft_fixed_{rev}')
    initial=st.text_area('Initial layout — one row per line; separate multi-character IDs with spaces',EXAMPLE if ids==list('ABCDEFGH') else '',height=240,key=f'craft_grid_{rev}')
    limit=st.number_input('Maximum CRAFT iterations',1,1000,100)
    if st.button('Run CRAFT',type='primary'):
        st.session_state.pop('craft_result',None)
        try:
            g=np.array([line.split() if ' ' in line.strip() else list(line.strip()) for line in initial.strip().splitlines()])
            if g.ndim!=2 or g.size>20000:raise ValueError('Use a rectangular grid of at most 20,000 cells.')
            if not np.allclose([g.shape[1]*dx,g.shape[0]*dy],[float(b.B_x),float(b.B_y)]):raise ValueError('Grid dimensions must match building dimensions.')
            if set(g.flat)!=set(ids):raise ValueError('Grid IDs must match department IDs.')
            for i,a in zip(ids,d.Area):
                if not np.isclose(np.sum(g==i)*dx*dy,float(a)) or not connected(g==i):raise ValueError(f'{i}: area mismatch or disconnected cells.')
            w=data['Flow'].loc[ids,ids].to_numpy(float)*data['Cost'].loc[ids,ids].to_numpy(float)
            if not np.isfinite(w).all() or (w<0).any():raise ValueError('Invalid flow-cost weights.')
            st.session_state.craft_result=(solve(g,ids,w,dx,dy,fixed,int(limit)),ids,names,dx,dy,rev)
        except Exception as e:st.error(str(e))
    result=st.session_state.get('craft_result')
    if not result or result[-1]!=rev:return
    (layouts,history,reason),ids,names,dx,dy,_=result
    st.caption('Results correspond to the last Run CRAFT click. Re-run after editing.')
    z0=history[0]['Objective'];z=history[-1]['Objective'];st.write(reason)
    a,b,c=st.columns(3);a.metric('Initial objective',f'{z0:,.2f}');b.metric('Final objective',f'{z:,.2f}');c.metric('Improvement',f'{(z0-z)/z0:.2%}' if z0 else 'N/A')
    step=st.selectbox('Display iteration',range(len(layouts)),index=len(layouts)-1,key=f'craft_step_{rev}_{len(layouts)}');g=layouts[step]
    fig,ax=plt.subplots(figsize=(11,7));ax.imshow(np.vectorize(ids.index)(g),extent=(0,g.shape[1]*dx,0,g.shape[0]*dy),cmap=ListedColormap(plt.get_cmap('tab20').colors[:len(ids)] if len(ids)<=20 else plt.get_cmap('hsv')(np.linspace(0,1,len(ids)))),vmin=-.5,vmax=len(ids)-.5,alpha=.65)
    for x,y,X,Y in edges(g,dx,dy):ax.plot([x,X],[y,Y],color='black',lw=.8)
    for i,(x,y) in zip(ids,centers(g,ids,dx,dy)):ax.text(x,y,i+' - '+names[i],ha='center',va='center',fontsize=8);ax.plot(x,y,'k.',ms=3)
    ax.set(xlabel='X',ylabel='Y',title=f'CRAFT iteration {step}');st.pyplot(fig);plt.close(fig)
    hist=pd.DataFrame(history);st.dataframe(hist);st.line_chart(hist.set_index('Iteration').Objective)
    st.subheader('AutoCAD export — displayed iteration');height=st.number_input('CRAFT label height',min_value=.01,value=4.);code=cad(g,ids,names,dx,dy,height);st.caption('Recommended: download the LSP file and load it with APPLOAD, or save it to a trusted folder and paste the short command below.');st.code('(load '+quoted('C:/Layouts/facility_craft.lsp')+')',language='lisp');st.download_button('Download CRAFT AutoLISP',code+'\n','facility_craft.lsp');
    with st.expander('Full AutoLISP source'):
        st.code(code,language='lisp')
    buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine='openpyxl') as writer:
        hist.to_excel(writer,sheet_name='Iterations',index=False)
        for k,h in enumerate(layouts):pd.DataFrame(h).to_excel(writer,sheet_name=f'Layout_{k}',index=False,header=False)
    st.download_button('Download CRAFT results Excel',buf.getvalue(),'craft_results.xlsx')
