"""Generate single-line AutoLISP from a solved department table."""
import math


def number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('CAD coordinates must be finite.')
    return format(value, '.12f').rstrip('0').rstrip('.') or '0'


def quoted(value):
    value = str(value).replace('\r', ' ').replace('\n', ' ').replace('\t', ' ')
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'


def generate_autolisp(out, text_height=4.0):
    if not math.isfinite(float(text_height)) or float(text_height) <= 0:
        raise ValueError('Label height must be positive.')
    rows = []
    for r in out.itertuples(index=False):
        coords = ' '.join(number(v) for v in (r.x_prime, r.y_prime, r.x_double, r.y_double))
        rows.append(f'({quoted(f"{r.ID} - {r.Name}")} {coords})')
    if not rows:
        raise ValueError('No departments to export.')
    return (
        '(progn (command "_UCS" "_World") '
        "(foreach d '(" + ' '.join(rows) + ') '
        '(command "_RECTANG" "_non" (list (nth 1 d) (nth 2 d)) '
        '"_non" (list (nth 3 d) (nth 4 d))) '
        '(setq pt (list (/ (+ (nth 1 d) (nth 3 d)) 2.0) '
        '(/ (+ (nth 2 d) (nth 4 d)) 2.0) 0.0)) '
        '(entmake (list \'(0 . "TEXT") (cons 10 pt) (cons 11 pt) '
        "'(40 . " + number(text_height) + ') '
        '(cons 1 (car d)) \'(50 . 0.0) \'(72 . 1) \'(73 . 2)))) '
        '(command "_ZOOM" "_Extents") (princ))'
    )


def show_cad_export(out, key):
    import streamlit as st
    st.subheader('Export facility layout to AutoCAD')
    st.caption('Uses the last solved layout, in its original drawing units. Paste the single-line code into a blank AutoCAD drawing and press Enter.')
    height = st.number_input('Department label height (drawing units)', min_value=0.01, value=4.0, step=0.5, key=f'cad_height_{key}')
    code = generate_autolisp(out, height)
    st.code(code, language='lisp')
    st.download_button('Download AutoLISP (.lsp)', code + '\n', file_name=f'facility_{key}.lsp', mime='text/plain', key=f'cad_download_{key}')
