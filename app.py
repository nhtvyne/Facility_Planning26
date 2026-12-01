import io
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from model import defaults,solve,COLS
from nonlinear import solve_nonlinear
from cad_export import show_cad_export
from craft_ui import show as show_craft

st.set_page_config(page_title='Facility Layout Optimization',layout='wide')
st.title('Facility Layout Optimization')
st.caption('Continuous rectangular layout • PuLP and SCIP • Textbook models I and II')
KEYS=['Building','Departments','Flow','Cost','Clearance_X','Clearance_Y']
def excel(data):
    buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine='openpyxl') as w:
        for k,v in data.items(): v.to_excel(w,sheet_name=k,index=k in KEYS[2:])
    return buf.getvalue()
def load(raw):
    x=pd.ExcelFile(raw); data={k:pd.read_excel(x,sheet_name=k,index_col=0 if k in KEYS[2:] else None) for k in KEYS}
    if list(data['Departments'].columns)!=COLS: raise ValueError('Department columns must match template.')
    if not 1<=len(data['Departments'])<=50: raise ValueError('Use 1–50 departments.')
    for k in KEYS[2:]:
        data[k].index=data[k].index.astype(str); data[k].columns=data[k].columns.astype(str)
    data['Departments']['ID']=data['Departments']['ID'].astype(str)
    data['Departments']['Fixed']=data['Departments']['Fixed'].map(lambda v:str(v).lower() in ('true','1','1.0','yes'))
    return data

def reset(data):
    st.session_state.data=data; st.session_state.latest=data; st.session_state.rev=st.session_state.get('rev',0)+1; st.session_state.n=len(data['Departments']); st.session_state.pop('result',None); st.session_state.pop('nonlinear_result',None)
if 'data' not in st.session_state: reset(defaults())
st.sidebar.download_button('Download example Excel',excel(defaults()),'example.xlsx')
up=st.sidebar.file_uploader('Upload Excel inputs',type=['xlsx'])
if up is not None:
    import hashlib
    sig=hashlib.sha256(up.getvalue()).hexdigest()
    if sig!=st.session_state.get('upload_sig'):
        try: reset(load(io.BytesIO(up.getvalue()))); st.session_state.upload_sig=sig; st.sidebar.success('Workbook loaded')
        except Exception as e: st.sidebar.error(str(e))
else: st.session_state.pop('upload_sig',None)
if st.sidebar.button('Restore textbook example'): reset(defaults())
n=st.sidebar.number_input('Number of departments',1,50,key='n')
if n!=len(st.session_state.data['Departments']):
    old=st.session_state.get('latest',st.session_state.data); new=defaults(n,False); new['Building']=old['Building'].copy(); keep=min(n,len(old['Departments']))
    new['Departments'].iloc[:keep]=old['Departments'].iloc[:keep].to_numpy(); ids=new['Departments'].ID.tolist()
    for k in KEYS[2:]:
        new[k].index=ids; new[k].columns=ids
        common=[i for i in ids if i in old[k].index and i in old[k].columns]; new[k].loc[common,common]=old[k].loc[common,common]
    st.session_state.data=new; st.session_state.rev+=1; st.session_state.pop('result',None); st.session_state.pop('nonlinear_result',None)
st.info('For the MILP, area and grid count are reference inputs; the MILP controls size through length, width, semi-perimeter and aspect ratio bounds. Default bounds are illustrative, not verified textbook values.')
rev=st.session_state.rev; data=st.session_state.data; edited={}
tabs=st.tabs(['Building','Departments','From–to flows','Unit costs','X clearance','Y clearance'])
for k,tab in zip(KEYS,tabs):
    with tab:
        if k=='Departments': st.caption('P_min / P_max are semi-perimeters (length + width). Fixed coordinates apply only when Fixed is checked. IDs are stable; change names instead.')
        if k.startswith('Clearance'): st.caption('Row i, column j: clearance when i is east (X) or north (Y) of j.')
        edited[k]=st.data_editor(data[k],key=f'{k}_{rev}',num_rows='fixed',disabled=['ID'] if k=='Departments' else ['Parameter'] if k=='Building' else [],use_container_width=True)
st.download_button('Download current inputs',excel(edited),'facility_inputs.xlsx')
# Preserve edits for resize, but keep widget baseline stable across ordinary reruns.
st.session_state.latest=edited
linear_tab, nonlinear_tab, craft_tab = st.tabs(['Linear optimization (MILP)', 'Nonlinear optimization (MINLP)', 'CRAFT'])
with linear_tab:
    if st.button('Optimize facility layout',type='primary'):
        st.session_state.pop('result',None)
        try:
            with st.spinner('Solving MILP…'): st.session_state.result=(solve(edited),excel(edited))
        except Exception as e: st.error(str(e))
    if 'result' in st.session_state:
        (status,sol,obj,out,pair,model),snapshot=st.session_state.result
        st.subheader('Optimization results'); st.write(f'Solver status: {status} | Solution: {sol}')
        if out is None: st.warning('No validated feasible solution. Check bounds, fixed locations, clearances or increase time limit.')
        else:
            st.caption('Results correspond to the last Optimize click. Re-optimize after editing. The default PuLP solver is used; the time and gap settings do not apply to this tab.')
            st.metric('Material handling objective',f'{obj:,.2f}'); st.metric('Maximum absolute area deviation',f'{out["Area error %"].abs().max():.2f}%')
            b=pd.read_excel(io.BytesIO(snapshot),sheet_name='Building').set_index('Parameter').Value
            fig,ax=plt.subplots(figsize=(11,7)); colors=plt.get_cmap('tab20')
            for i,r in out.iterrows():
                ax.add_patch(Rectangle((r.x_prime,r.y_prime),r.Length,r.Width,facecolor=colors(i%20),edgecolor='black',alpha=.65)); ax.text(r.alpha,r.beta,f'{r.ID}: {r.Name}\n{r.Length:.1f} × {r.Width:.1f}\nArea {r["Actual area"]:.0f}',ha='center',va='center',fontsize=8,clip_on=True); ax.plot(r.alpha,r.beta,'.',color='black',markersize=3)
            ax.set(xlim=(0,b.B_x),ylim=(0,b.B_y),xlabel='X',ylabel='Y',title='Optimized facility layout'); ax.set_aspect('equal'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            show_cad_export(out, 'linear')
            st.subheader('Department decision variables'); st.dataframe(out,use_container_width=True)
            st.subheader('Pairwise decision variables'); st.dataframe(pair,use_container_width=True)
            st.download_button('Download results Excel',excel({'Departments':out,'Pair_variables':pair,'Summary':pd.DataFrame({'Objective':[obj],'Status':[status],'Solution':[sol]})}),'facility_results.xlsx')
            st.download_button('Download LP formulation',str(model),'facility_model.lp')
with nonlinear_tab:
    st.subheader('Textbook Model I — exact area (SCIP)')
    st.latex(r"(x_i''-x_i')(y_i''-y_i')=A_i")
    st.caption('Equations 6.5–6.18. Semi-perimeter bounds and grid counts are not used. Absolute distances use an equivalent linear epigraph.')
    fixed=st.checkbox('Apply fixed department locations (Example 6.5)',value=True)
    ratio=st.checkbox('Apply optional aspect-ratio constraints',value=False)
    clearance=st.checkbox('Apply optional clearance constraints',value=False)
    if st.button('Optimize nonlinear facility layout',type='primary'):
        st.session_state.pop('nonlinear_result',None)
        try:
            with st.spinner('Solving exact-area MINLP with SCIP…'):
                st.session_state.nonlinear_result=(solve_nonlinear(edited,fixed,ratio,clearance),excel(edited),(fixed,ratio,clearance))
        except Exception as e: st.error(str(e))
    if 'nonlinear_result' in st.session_state:
        (status,sol,obj,out,pair,meta),snapshot,options=st.session_state.nonlinear_result
        st.subheader('Nonlinear optimization results'); st.write(f'Solver status: {status} | Solution: {sol}')
        st.caption(f'Last solve: fixed locations={options[0]}, aspect ratio={options[1]}, clearance={options[2]}. Re-optimize after editing.')
        st.write(f'Solving time: {meta["time"]:.2f} seconds')
        st.download_button('Download SCIP formulation',meta['formulation'],'facility_nonlinear.cip')
        if out is None: st.warning('No validated feasible solution. Check area and dimension bounds, fixed locations, or increase time limit.')
        else:
            st.metric('Material handling objective',f'{obj:,.2f}')
            st.metric('Maximum absolute area deviation',f'{out["Area error %"].abs().max():.6f}%')
            st.write(f'SCIP dual bound: {meta["bound"]:,.2f} | SCIP relative gap: {meta["gap"]:.4%}')
            b=pd.read_excel(io.BytesIO(snapshot),sheet_name='Building').set_index('Parameter').Value
            fig,ax=plt.subplots(figsize=(11,7)); colors=plt.get_cmap('tab20')
            for i,r in out.iterrows():
                ax.add_patch(Rectangle((r.x_prime,r.y_prime),r.Length,r.Width,facecolor=colors(i%20),edgecolor='black',alpha=.65))
                ax.text(r.alpha,r.beta,f'{r.ID}: {r.Name}\n{r.Length:.1f} × {r.Width:.1f}\nArea {r["Actual area"]:.0f}',ha='center',va='center',fontsize=8,clip_on=True)
                ax.plot(r.alpha,r.beta,'.',color='black',markersize=3)
            ax.set(xlim=(0,b.B_x),ylim=(0,b.B_y),xlabel='X',ylabel='Y',title='Exact-area facility layout (SCIP)'); ax.set_aspect('equal'); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            show_cad_export(out, 'nonlinear')
            st.subheader('Department decision variables'); st.dataframe(out,use_container_width=True)
            st.subheader('Pairwise decision variables and distances'); st.dataframe(pair,use_container_width=True)
            st.download_button('Download nonlinear results Excel',excel({'Departments':out,'Pair_variables':pair,'Summary':pd.DataFrame({'Objective':[obj],'Status':[status],'Solution':[sol],'Gap':[meta['gap']],'Dual bound':[meta['bound']]})}),'facility_nonlinear_results.xlsx')

with craft_tab:
    show_craft(edited,rev)
