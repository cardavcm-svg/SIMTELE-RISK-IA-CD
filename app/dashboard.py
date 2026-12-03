import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import sqlite3
import pandas as pd
from datetime import datetime
import joblib

# --- CONFIGURACIÓN DE RUTAS ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.numerical_engine.edos import rk2_heun, rk4
from src.numerical_engine.otros_metodos import biseccion, newton_raphson, secante, trapecio, simpson_13, romberg, lagrange, spline_cubico_natural
from src.numerical_engine.sistemas_lineales import jacobi, gauss_seidel, lu_doolittle, gradiente_conjugado

# --- BASE DE DATOS (SQLite) ---
def init_db():
    conn = sqlite3.connect('simtele_risk.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS simulaciones
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, fecha TEXT, escenario TEXT, v0 REAL, tr REAL, a REAL, d_disp REAL, d_analitica REAL, d_numerica REAL, error_rel REAL)''')
    c.execute('''CREATE TABLE IF NOT EXISTS lineas_teleferico
                 (id_linea INTEGER PRIMARY KEY, nombre TEXT, longitud_km REAL, pendiente_promedio REAL, estado_frenos TEXT, ultimo_mantenimiento TEXT)''')
    
    c.execute('SELECT COUNT(*) FROM lineas_teleferico')
    if c.fetchone()[0] == 0:
        lineas = [
            (1, "Línea Roja (16 de Julio)", 4.5, 25.0, "Bueno", "2026-09-15"),
            (2, "Línea Amarilla (Ciudad Satélite)", 3.8, 22.0, "Desgastado", "2026-08-10"),
            (3, "Línea Verde (Irpavi)", 3.2, 15.0, "Óptimo", "2026-10-20"),
            (4, "Línea Celeste (El Alto)", 2.9, 12.0, "Bueno", "2026-10-05"),
            (5, "Línea Naranja (Villa Fátima)", 4.1, 18.0, "Regular", "2026-09-01"),
            (6, "Línea Blanca (San Rafael)", 2.5, 10.0, "Óptimo", "2026-11-01"),
        ]
        c.executemany('INSERT INTO lineas_teleferico VALUES (?, ?, ?, ?, ?, ?)', lineas)
    conn.commit()
    conn.close()

def guardar_simulacion(escenario, v0, tr, a, d_disp, d_ana, d_num, err):
    conn = sqlite3.connect('simtele_risk.db')
    c = conn.cursor()
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute('''INSERT INTO simulaciones (fecha, escenario, v0, tr, a, d_disp, d_analitica, d_numerica, error_rel)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''', (fecha, escenario, v0, tr, a, d_disp, d_ana, d_num, err))
    conn.commit()
    conn.close()

init_db()

st.set_page_config(page_title="SIMTELE-RISK", page_icon="🛰️", layout="wide")

# ==========================================
# CSS TÁCTICO / SCI-FI
# ==========================================
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&display=swap');
    
    /* Fondo táctico con cuadrícula */
    .stApp { 
        background-color: #050a15;
        background-image: 
            linear-gradient(rgba(0, 255, 204, 0.05) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 255, 204, 0.05) 1px, transparent 1px);
        background-size: 40px 40px;
        color: #e0e0e0; 
        font-family: 'Rajdhani', sans-serif; 
    }
    
    /* Sidebar oscuro */
    [data-testid="stSidebar"] { background-color: #0a1226; border-right: 2px solid #00FFCC; }
    [data-testid="stSidebar"] * { color: #00FFCC !important; font-weight: 600; }

    /* Títulos */
    h1, h2, h3 { color: #00FFCC !important; text-transform: uppercase; letter-spacing: 2px; font-weight: 700;}
    
    /* Paneles de métricas (Glassmorphism táctico) */
    div[data-testid="metric-container"] {
        background: rgba(10, 18, 38, 0.8); 
        backdrop-filter: blur(10px);
        border: 1px solid #00FFCC; 
        border-left: 4px solid #FF0055;
        border-radius: 4px; 
        padding: 15px; 
        box-shadow: 0 0 15px rgba(0, 255, 204, 0.2);
    }
    div[data-testid="metric-container"] label { color: #8892b0 !important; font-size: 12px; }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] { color: #FFFFFF !important; font-size: 24px; font-weight: bold;}
    
    /* Botones */
    .stButton>button {
        background: transparent; 
        color: #00FFCC; 
        border: 1px solid #00FFCC;
        border-radius: 4px; 
        font-family: 'Rajdhani', sans-serif; 
        font-weight: bold;
        transition: all 0.3s; 
        width: 100%;
        text-transform: uppercase;
    }
    .stButton>button:hover { 
        background: #00FFCC; 
        color: #050a15; 
        box-shadow: 0 0 15px #00FFCC;
    }
    
    /* Contenedores tácticos */
    .tactical-card {
        background: rgba(10, 18, 38, 0.6); 
        border: 1px solid rgba(0, 255, 204, 0.3); 
        border-radius: 8px;
        padding: 20px; 
        text-align: center; 
        margin-bottom: 15px;
        transition: all 0.3s;
    }
    .tactical-card:hover { border-color: #00FFCC; box-shadow: 0 0 20px rgba(0, 255, 204, 0.3); transform: translateY(-5px); }
    .tactical-icon { font-size: 40px; margin-bottom: 10px; }
    .tactical-title { font-weight: bold; font-size: 18px; color: #FFFFFF; text-transform: uppercase;}
    .tactical-desc { font-size: 14px; color: #8892b0; }
    
    /* Expanders */
    .streamlit-expanderHeader { color: #FF0055 !important; font-weight: bold; font-size: 14px; text-transform: uppercase;}
    .streamlit-expanderContent { background-color: rgba(10, 18, 38, 0.9); border: 1px solid #00FFCC; }
    </style>
""", unsafe_allow_html=True)

# --- MENÚ LATERAL ---
if 'menu' not in st.session_state:
    st.session_state.menu = "Inicio"

opciones_menu = ["Inicio", "Módulo 1: Detención", "Módulo 2: Deterioro", "Módulo 3: Oscilaciones", "Módulo 4: Sensores", "🚠 Gestión de Líneas", "🤖 Predicción IA", "Historial"]
menu = st.sidebar.radio("Navegación", opciones_menu, index=opciones_menu.index(st.session_state.menu))
st.session_state.menu = menu

# ==========================================
# INICIO
# ==========================================
if menu == "Inicio":
    st.markdown("<h1>🛰️ SIMTELE-RISK: CENTRO DE COMANDOS</h1>", unsafe_allow_html=True)
    st.markdown("<h4 style='color: #FF0055; margin-top: -10px;'>SISTEMA OPERATIVO | MONITOREO EN TIEMPO REAL</h4>", unsafe_allow_html=True)
    st.divider()

    st.subheader("📊 Telemetría Global")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Estado", "OPERATIVO", "Normal", delta_color="normal")
    col2.metric("Cabinas", "24/24", "Estable", delta_color="off")
    col3.metric("Viento", "12 km/h", "Moderado", delta_color="inverse")
    col4.metric("Alertas", "0", "Sin riesgos", delta_color="normal")

    st.divider()
    st.subheader("🖥️ Consolas Tácticas")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="tactical-card"><div class="tactical-icon">🛑</div><div class="tactical-title">Detención de Emergencia</div><div class="tactical-desc">Evaluación de frenado (RK4).</div></div>', unsafe_allow_html=True)
        if st.button("Abrir Consola 01", use_container_width=True):
            st.session_state.menu = "Módulo 1: Detención"; st.rerun()

        st.markdown('<div class="tactical-card"><div class="tactical-icon">🌪️</div><div class="tactical-title">Oscilaciones por Viento</div><div class="tactical-desc">Integración numérica.</div></div>', unsafe_allow_html=True)
        if st.button("Abrir Consola 03", use_container_width=True):
            st.session_state.menu = "Módulo 3: Oscilaciones"; st.rerun()

        st.markdown('<div class="tactical-card"><div class="tactical-icon">🚠</div><div class="tactical-title">Gestión de Líneas</div><div class="tactical-desc">Administración de flotas.</div></div>', unsafe_allow_html=True)
        if st.button("Abrir Gestión de Líneas", use_container_width=True):
            st.session_state.menu = "🚠 Gestión de Líneas"; st.rerun()

    with col_b:
        st.markdown('<div class="tactical-card"><div class="tactical-icon">⚙️</div><div class="tactical-title">Deterioro y Calibración</div><div class="tactical-desc">Raíces y Sistemas Lineales.</div></div>', unsafe_allow_html=True)
        if st.button("Abrir Consola 02", use_container_width=True):
            st.session_state.menu = "Módulo 2: Deterioro"; st.rerun()

        st.markdown('<div class="tactical-card"><div class="tactical-icon">📡</div><div class="tactical-title">Reconstrucción de Sensores</div><div class="tactical-desc">Lagrange y Splines Cúbicos.</div></div>', unsafe_allow_html=True)
        if st.button("Abrir Consola 04", use_container_width=True):
            st.session_state.menu = "Módulo 4: Sensores"; st.rerun()

        st.markdown('<div class="tactical-card"><div class="tactical-icon">🤖</div><div class="tactical-title">Predicción IA</div><div class="tactical-desc">Machine Learning (Random Forest).</div></div>', unsafe_allow_html=True)
        if st.button("Abrir Consola IA", use_container_width=True):
            st.session_state.menu = "🤖 Predicción IA"; st.rerun()

# ==========================================
# MÓDULO 1
# ==========================================
elif menu == "Módulo 1: Detención":
    st.markdown("<h1>🛑 MÓDULO 01: DETENCIÓN</h1>", unsafe_allow_html=True)
    
    with st.expander("📚 Ver Fundamento Numérico y Fórmulas Matemáticas", expanded=False):
        st.markdown("""
        ### 🧮 Herramientas Numéricas en esta Consola
        
        **¿Por qué EDOs e Integración aquí?**
        El frenado es un fenómeno dinámico modelado por EDOs. Se usa **RK4** por su precisión. 
        
        **Efecto de la Gravedad**
        Si va de **bajada**, la gravedad empuja (\(a_{efectiva} = a_{freno} - g \cdot \sin(\theta)\)). Si va de **subida**, la gravedad ayuda (\(a_{efectiva} = a_{freno} + g \cdot \sin(\theta)\)). En recta, no afecta.
        
        **1. Ecuaciones Diferenciales Ordinarias (EDOs):**
        """)
        st.latex(r"\frac{dx}{dt} = v(t), \quad \frac{dv}{dt} = -(a \pm g \sin\theta)")
        st.markdown("""
        **2. Teoría de Errores:**
        """)
        st.latex(r"E_r = \frac{|D_{analitica} - D_{numerica}|}{D_{analitica}} \times 100\%")
        st.markdown("""
        **3. Mal Condicionamiento:**
        Un paso \(h\) inadecuado (muy grande) amplifica el error de truncamiento.
        """)
    
    st.divider()

    st.sidebar.subheader("Parámetros del Tramo")
    tipo_tramo = st.sidebar.radio("Dirección:", ["Bajada (Gravedad en contra)", "Subida (Gravedad a favor)", "Recta (Sin gravedad)"])
    pendiente = st.sidebar.slider("Pendiente (°)", 0.0, 30.0, 15.0)
    
    st.sidebar.subheader("Parámetros Operativos")
    escenario = st.sidebar.selectbox("Escenario", ["NORMAL", "ESTRÉS", "MAL CONDICIONADO"])
    
    if escenario == "NORMAL": v0_def, tr_def, a_def, d_def = 5.0, 1.0, 1.0, 30.0
    elif escenario == "ESTRÉS": v0_def, tr_def, a_def, d_def = 10.0, 2.0, 0.8, 85.0
    else: v0_def, tr_def, a_def, d_def = 12.0, 3.0, 0.5, 50.0
    
    v0 = st.sidebar.number_input("Velocidad inicial (m/s)", value=v0_def)
    tr = st.sidebar.number_input("Tiempo de reacción (s)", value=tr_def)
    a_freno = st.sidebar.number_input("Desaceleración de frenos (m/s²)", value=a_def)
    d_disp = st.sidebar.number_input("Distancia disponible (m)", value=d_def)
    
    ejecutar = st.sidebar.button("▶ GUARDAR EN HISTORIAL", type="primary", use_container_width=True)

    g = 9.81; theta = np.radians(pendiente)
    if "Bajada" in tipo_tramo: a_efectiva = max(0.1, a_freno - g * np.sin(theta)); gravedad_texto = "en contra"
    elif "Subida" in tipo_tramo: a_efectiva = a_freno + g * np.sin(theta); gravedad_texto = "a favor"
    else: a_efectiva = a_freno; gravedad_texto = "nula"

    d_ana = (v0 * tr) + (v0**2 / (2*a_efectiva))
    t_ana = tr + (v0/a_efectiva)
    
    def f_x(t, x, v): return v
    def f_v(t, x, v): return -a_efectiva if t > tr else 0.0
    
    paso = 0.01 if escenario != "MAL CONDICIONADO" else 0.5
    t_vals, x_vals, v_vals = rk4(f_x, f_v, 0, 0, v0, t_ana + 2.0, paso)
    idx = np.where(v_vals <= 0)[0]
    d_num = x_vals[idx[0]] if len(idx) > 0 else x_vals[-1]
    t_num = t_vals[idx[0]] if len(idx) > 0 else t_vals[-1]
    
    err_rel = abs(d_ana - d_num) / d_ana * 100
    margen = d_disp - d_num

    if ejecutar: 
        guardar_simulacion(f"{escenario} - {tipo_tramo.split()[0]}", v0, tr, a_efectiva, d_disp, d_ana, d_num, err_rel)
        st.toast("✅ Guardado", icon="💾")

    st.info(f"**Análisis Físico:** La gravedad actúa {gravedad_texto}. Desaceleración efectiva: **{a_efectiva:.2f} m/s²**.")
    
    # Semáforos tácticos
    if margen > 5.0: st.markdown(f'<div style="background: rgba(0, 255, 204, 0.1); border: 1px solid #00FFCC; padding:20px; border-radius:8px; border-left:8px solid #00FFCC; font-weight:bold; color:#00FFCC; margin-bottom:20px;">🟢 SISTEMA SEGURO // Margen: {margen:.2f} m</div>', unsafe_allow_html=True)
    elif margen > 0: st.markdown(f'<div style="background: rgba(255, 204, 0, 0.1); border: 1px solid #FFCC00; padding:20px; border-radius:8px; border-left:8px solid #FFCC00; font-weight:bold; color:#FFCC00; margin-bottom:20px;">🟡 PRECAUCIÓN // Margen: {margen:.2f} m</div>', unsafe_allow_html=True)
    else: st.markdown(f'<div style="background: rgba(255, 0, 85, 0.1); border: 1px solid #FF0055; padding:20px; border-radius:8px; border-left:8px solid #FF0055; font-weight:bold; color:#FF0055; margin-bottom:20px;">🔴 PELIGRO // Déficit: {abs(margen):.2f} m</div>', unsafe_allow_html=True)
        
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Distancia Analítica", f"{d_ana:.2f} m"); c2.metric("Distancia RK4", f"{d_num:.2f} m"); c3.metric("Tiempo", f"{t_num:.2f} s"); c4.metric("Error", f"{err_rel:.4f} %")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    for ax in [ax1, ax2]:
        ax.set_facecolor('#050a15'); ax.grid(color='#00FFCC', linestyle=':', alpha=0.2)
        ax.tick_params(colors='#8892b0')
        for spine in ax.spines.values(): spine.set_color('#00FFCC')
    ax1.plot(t_vals, v_vals, color='#00FFCC', linewidth=2); ax1.set_title('Perfil de Velocidad (RK4)', color='#FFFFFF')
    ax2.plot(t_vals, x_vals, color='#FF0055', linewidth=2); ax2.axhline(y=d_disp, color='#FFFF00', linestyle='--', label='Límite'); ax2.set_title('Perfil de Posición', color='#FFFFFF'); ax2.legend()
    st.pyplot(fig)

    with st.expander("📋 Ver Tabla de Discretización (Iteraciones del Método)"):
        st.write(f"Método: Runge-Kutta 4 | Paso de integración (h) = {paso}")
        df_pasos = pd.DataFrame({
            "Iteración": range(1, 11),
            "Tiempo t (s)": t_vals[:10],
            "Posición x (m)": x_vals[:10],
            "Velocidad v (m/s)": v_vals[:10]
        })
        st.dataframe(df_pasos, use_container_width=True, hide_index=True)

# ==========================================
# MÓDULO 2
# ==========================================
elif menu == "Módulo 2: Deterioro":
    st.markdown("<h1>⚙️ MÓDULO 02: DETERIORO Y CALIBRACIÓN</h1>", unsafe_allow_html=True)
    
    with st.expander("📚 Ver Fundamento Numérico (Raíces y Sistemas)", expanded=False):
        st.markdown("""
        ### 🧮 Herramientas Numéricas en esta Consola
        
        **¿Por qué Raíces aquí?**
        Para predecir cuándo una cabina necesita mantenimiento, buscamos el instante exacto \(t\) donde el deterioro \(D(t)\) iguala al umbral permitido.
        """)
        st.latex(r"f(t) = D_0 + \alpha t + \beta t^2 - D_{umbral} = 0")
        st.markdown("""
        **Métodos implementados:**
        *   **Bisección:** Cierra el intervalo a la mitad.
        *   **Newton-Raphson:** Usa la derivada \(f'(t)\).
        *   **Secante:** Aproxima la derivada usando dos puntos.
        
        **Mal Condicionamiento:** Raíz múltiple, la derivada \(f'(t)\) se vuelve casi cero.
        
        ---
        **¿Por qué Sistemas Lineales aquí?**
        Los coeficientes \(\\alpha\) y \(\\beta\) se calibran con datos de sensores. Eso forma un sistema \(Ax=b\).
        **Métodos:** Jacobi, Gauss-Seidel, LU, Gradiente Conjugado.
        """)
    
    st.divider()
    herramienta = st.radio("Herramienta:", ["Predicción de Mantenimiento (Raíces)", "Calibración de Sensores (Sistemas Lineales)"], horizontal=True)
    st.divider()

    if herramienta == "Predicción de Mantenimiento (Raíces)":
        escenario = st.sidebar.selectbox("Escenario", ["NORMAL", "ESTRÉS", "MAL CONDICIONADO"])
        D0, alpha, beta, umbral = (10.0, 0.5, 0.05, 50.0) if escenario=="NORMAL" else ((10.0, 0.8, 0.1, 50.0) if escenario=="ESTRÉS" else (10.0, 0.0, 0.0001, 50.0))
        
        D0 = st.sidebar.number_input("D_0", value=D0); alpha = st.sidebar.number_input("alpha", value=alpha)
        beta = st.sidebar.number_input("beta", value=beta); umbral = st.sidebar.number_input("Umbral", value=umbral)
        metodo = st.sidebar.selectbox("Método", ["Bisección", "Newton-Raphson", "Secante"])
        
        f = lambda t: (D0 + alpha*t + beta*t**2) - umbral; df = lambda t: alpha + 2*beta*t
        if metodo == "Bisección": raiz, it, hist = biseccion(f, 0, 100, tol=1e-5)
        elif metodo == "Newton-Raphson": raiz, it, hist = newton_raphson(f, df, 50, tol=1e-5)
        else: raiz, it, hist = secante(f, 0, 100, tol=1e-5)
        
        st.session_state['ultimo_mantenimiento_dias'] = raiz if isinstance(raiz, (int, float)) else 50.0
        
        if isinstance(hist, str): st.error(f"🔴 FALLO: {hist}")
        else:
            if raiz < 20.0: st.markdown(f'<div style="background: rgba(255, 0, 85, 0.1); border: 1px solid #FF0055; padding:20px; border-radius:8px; border-left:8px solid #FF0055; font-weight:bold; color:#FF0055; margin-bottom:20px;">🔴 ALERTA: Inspección en {raiz:.2f} días.</div>', unsafe_allow_html=True)
            elif raiz < 60.0: st.markdown(f'<div style="background: rgba(255, 204, 0, 0.1); border: 1px solid #FFCC00; padding:20px; border-radius:8px; border-left:8px solid #FFCC00; font-weight:bold; color:#FFCC00; margin-bottom:20px;">🟡 PRECAUCIÓN: Inspección en {raiz:.2f} días.</div>', unsafe_allow_html=True)
            else: st.markdown(f'<div style="background: rgba(0, 255, 204, 0.1); border: 1px solid #00FFCC; padding:20px; border-radius:8px; border-left:8px solid #00FFCC; font-weight:bold; color:#00FFCC; margin-bottom:20px;">🟢 ÓPTIMO: Margen de {raiz:.2f} días.</div>', unsafe_allow_html=True)
                
            c1, c2, c3 = st.columns(3)
            c1.metric("Tiempo al Umbral", f"{raiz:.4f} días"); c2.metric("Iteraciones", it); c3.metric("Método", metodo)
            
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.set_facecolor('#050a15'); ax.grid(color='#00FFCC', linestyle=':', alpha=0.2)
            ax.tick_params(colors='#8892b0'); ax.spines['bottom'].set_color('#00FFCC'); ax.spines['left'].set_color('#00FFCC'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
            t_plot = np.linspace(0, max(100, raiz + 20), 200)
            ax.plot(t_plot, f(t_plot), color='#00FFCC', linewidth=2); ax.axhline(y=0, color='#FF0055', linestyle='--'); ax.scatter([raiz], [0], color='#FFFF00', s=150, zorder=5); ax.set_title('Convergencia de la Raíz', color='#FFFFFF')
            st.pyplot(fig)

            with st.expander("📋 Ver Tabla de Iteraciones"):
                st.dataframe(pd.DataFrame(hist, columns=["Iteración", "t (aprox)", "f(t)", "Error Absoluto"]), use_container_width=True, hide_index=True)

    else:
        st.markdown("### Calibración de Sensores (\(Ax = b\))")
        A = np.array([[4.0, 1.0, 0.0, 0.0], [1.0, 5.0, 1.0, 0.0], [0.0, 1.0, 6.0, 1.0], [0.0, 0.0, 1.0, 7.0]])
        b = np.dot(A, np.array([1.0, 2.0, 3.0, 4.0]))
        escenario_sl = st.sidebar.selectbox("Escenario", ["NORMAL", "ESTRÉS", "MAL CONDICIONADO"])
        
        if escenario_sl == "MAL CONDICIONADO": 
            A[3,3] = A[3,2] + 0.00001
            st.error("🚨 Matriz casi singular (Mal Condicionamiento).")
            
        col_mat1, col_mat2 = st.columns(2)
        col_mat1.dataframe(pd.DataFrame(A, columns=[f"S{i+1}" for i in range(4)]), use_container_width=True)
        col_mat2.dataframe(pd.DataFrame(b, columns=["Lecturas"]), use_container_width=True)
        
        x_jacobi, it_jacobi = jacobi(A, b); x_gs, it_gs = gauss_seidel(A, b)
        x_lu = lu_doolittle(A, b); x_gc, it_gc = gradiente_conjugado(A, b)
            
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Iter. Jacobi", it_jacobi); c2.metric("Iter. Gauss-Seidel", it_gs); c3.metric("Iter. G. Conjugado", it_gc); c4.metric("Residuo LU", f"{np.linalg.norm(np.dot(A, x_lu) - b):.2e}")

# ==========================================
# MÓDULO 3
# ==========================================
elif menu == "Módulo 3: Oscilaciones":
    st.markdown("<h1>🌪️ MÓDULO 03: OSCILACIONES POR VIENTO</h1>", unsafe_allow_html=True)
    
    with st.expander("📚 Ver Fundamento Numérico y Fórmulas Matemáticas", expanded=False):
        st.markdown("""
        ### 🧮 Herramientas Numéricas en esta Consola
        
        **¿Por qué Integración aquí?**
        El desplazamiento acumulado es el área bajo la curva del viento.
        
        **1. Integral Definida:**
        """)
        st.latex(r"Desplazamiento = \int_{0}^{T} |A \cdot \sin(w \cdot t)| dt")
        st.markdown("""
        **2. Teoría de Errores:**
        """)
        st.latex(r"E_r = |Valor_{metodo} - Valor_{referencia}|")
        st.markdown("""
        **3. Mal Condicionamiento:**
        La función de viento es una onda cuadrada (discontinua). Simpson y Romberg fallan ante discontinuidades.
        """)
    
    st.divider()
    escenario = st.sidebar.selectbox("Escenario", ["NORMAL", "ESTRÉS", "MAL CONDICIONADO"])
    A, w, T = (2.0, 1.5, 10.0) if escenario=="NORMAL" else ((5.0, 3.0, 20.0) if escenario=="ESTRÉS" else (2.0, 1.5, 10.0))
    
    A = st.sidebar.number_input("Amplitud", value=A); w = st.sidebar.number_input("Frecuencia", value=w)
    T = st.sidebar.number_input("Tiempo", value=T); n = st.sidebar.slider("Subintervalos", 10, 1000, 100)
    
    f_viento = (lambda t: np.sign(np.sin(w*t))*A) if escenario=="MAL CONDICIONADO" else (lambda t: abs(A*np.sin(w*t)))
    val_trap = trapecio(f_viento, 0, T, n); val_simp = simpson_13(f_viento, 0, T, n); val_romb, _ = romberg(f_viento, 0, T, 5)
        
    if val_romb > 40.0: st.markdown(f'<div style="background: rgba(255, 0, 85, 0.1); border: 1px solid #FF0055; padding:20px; border-radius:8px; border-left:8px solid #FF0055; font-weight:bold; color:#FF0055; margin-bottom:20px;">🔴 ALERTA: Balanceo crítico ({val_romb:.2f} m).</div>', unsafe_allow_html=True)
    elif val_romb > 20.0: st.markdown(f'<div style="background: rgba(255, 204, 0, 0.1); border: 1px solid #FFCC00; padding:20px; border-radius:8px; border-left:8px solid #FFCC00; font-weight:bold; color:#FFCC00; margin-bottom:20px;">🟡 PRECAUCIÓN: Oscilación moderada ({val_romb:.2f} m).</div>', unsafe_allow_html=True)
    else: st.markdown(f'<div style="background: rgba(0, 255, 204, 0.1); border: 1px solid #00FFCC; padding:20px; border-radius:8px; border-left:8px solid #00FFCC; font-weight:bold; color:#00FFCC; margin-bottom:20px;">🟢 SEGURO: Desplazamiento controlado ({val_romb:.2f} m).</div>', unsafe_allow_html=True)
        
    c1, c2, c3 = st.columns(3)
    c1.metric("Trapecio", f"{val_trap:.5f} m"); c2.metric("Simpson", f"{val_simp:.5f} m"); c3.metric("Romberg", f"{val_romb:.5f} m")
    
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_facecolor('#050a15'); ax.grid(color='#00FFCC', linestyle=':', alpha=0.2)
    ax.tick_params(colors='#8892b0'); ax.spines['bottom'].set_color('#00FFCC'); ax.spines['left'].set_color('#00FFCC'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    t_plot = np.linspace(0, T, 500); y_plot = f_viento(t_plot)
    ax.plot(t_plot, y_plot, color='#00FFCC', linewidth=2); ax.fill_between(t_plot, y_plot, color='#00FFCC', alpha=0.2); ax.set_title('Perfil de Viento y Área Integrada', color='#FFFFFF')
    st.pyplot(fig)

    with st.expander("📋 Ver Tabla de Errores (Convergencia)"):
        ref = val_romb if escenario != "MAL CONDICIONADO" else val_trap
        df_err = pd.DataFrame({
            "Método": ["Trapecio", "Simpson 1/3", "Romberg"],
            "Valor Calculado": [val_trap, val_simp, val_romb],
            "Error Absoluto": [abs(val_trap - ref), abs(val_simp - ref), abs(val_romb - ref)]
        })
        st.dataframe(df_err, use_container_width=True, hide_index=True)

# ==========================================
# MÓDULO 4 (CON SPLINES)
# ==========================================
elif menu == "Módulo 4: Sensores":
    st.markdown("<h1>📡 MÓDULO 04: RECONSTRUCCIÓN DE SENSORES</h1>", unsafe_allow_html=True)
    
    with st.expander("📚 Ver Fundamento Numérico y Fórmulas Matemáticas", expanded=False):
        st.markdown("""
        ### 🧮 Herramientas Numéricas en esta Consola
        
        **¿Por qué Interpolación aquí?**
        Reconstruye el dato perdido de un sensor creando un polinomio.
        
        **1. Polinomio de Lagrange:**
        """)
        st.latex(r"P(x) = \sum_{i=0}^{n} y_i \prod_{j \neq i} \frac{x - x_j}{x_i - x_j}")
        st.markdown("""
        **2. Splines Cúbicos:**
        Los splines dividen la curva en segmentos de grado 3, garantizando suavidad y evitando el fenómeno de Runge (oscilaciones) que sufre Lagrange.
        
        **3. Mal Condicionamiento:**
        Nodos duplicados (\(x_i = x_j\)) causan división por cero.
        """)
        
    st.divider()
    escenario = st.sidebar.selectbox("Escenario", ["NORMAL", "ESTRÉS", "MAL CONDICIONADO"])
    if escenario == "NORMAL": x_p = np.array([0, 1, 2, 4, 5]); y_p = np.array([0, 0.84, 0.91, -0.75, -0.95]); x_real = 3.0
    elif escenario == "ESTRÉS": x_p = np.array([0, 0.1, 0.2, 4.8, 5.0]); y_p = np.array([0, 0.1, 0.2, -0.99, -0.95]); x_real = 3.0
    else: x_p = np.array([0, 1, 1, 4, 5]); y_p = np.array([0, 0.84, 0.91, -0.75, -0.95]); x_real = 3.0
        
    y_real = np.sin(x_real)
    x_faltante = st.sidebar.slider("Sensor perdido (x)", 0.0, 5.0, float(x_real))
    
    if len(np.unique(x_p)) != len(x_p): y_est = None; error = None
    else: 
        y_lag = lagrange(x_p, y_p, x_faltante)
        y_spl = spline_cubico_natural(x_p, y_p, x_faltante)
        error_lag = abs(y_real - y_lag) / abs(y_real) * 100 if y_real != 0 else 0
        error_spl = abs(y_real - y_spl) / abs(y_real) * 100 if y_real != 0 else 0
            
    if y_est is None: st.markdown('<div style="background: rgba(255, 0, 85, 0.1); border: 1px solid #FF0055; padding:20px; border-radius:8px; border-left:8px solid #FF0055; font-weight:bold; color:#FF0055; margin-bottom:20px;">🔴 FALLO: Nodos duplicados.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div style="background: rgba(0, 255, 204, 0.1); border: 1px solid #00FFCC; padding:20px; border-radius:8px; border-left:8px solid #00FFCC; font-weight:bold; color:#00FFCC; margin-bottom:20px;">🟢 RECONSTRUCCIÓN EXITOSA en x={x_faltante:.2f}</div>', unsafe_allow_html=True)
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Valor Real", f"{y_real:.4f}"); c2.metric("Valor Lagrange", f"{y_lag:.4f}"); c3.metric("Valor Spline", f"{y_spl:.4f}")
        
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.set_facecolor('#050a15'); ax.grid(color='#00FFCC', linestyle=':', alpha=0.2)
        ax.tick_params(colors='#8892b0'); ax.spines['bottom'].set_color('#00FFCC'); ax.spines['left'].set_color('#00FFCC'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        
        x_plot = np.linspace(0, 5, 200)
        y_plot_lag = [lagrange(x_p, y_p, xi) for xi in x_plot]
        y_plot_spl = [spline_cubico_natural(x_p, y_p, xi) for xi in x_plot]
        
        ax.plot(x_plot, y_plot_lag, color='#FF0055', linewidth=2, label='Curva Lagrange')
        ax.plot(x_plot, y_plot_spl, color='#00FFCC', linewidth=2, linestyle='--', label='Curva Spline')
        ax.scatter(x_p, y_p, color='#FFFF00', s=100, zorder=5, label='Sensores')
        ax.scatter([x_faltante], [y_spl], color='#FFFFFF', s=200, marker='*', zorder=6, label='Reconstruido')
        ax.legend()
        ax.set_title('Comparativa: Lagrange vs Spline Cúbico', color='#FFFFFF')
        st.pyplot(fig)

        with st.expander("📋 Ver Tabla de Nodos de los Sensores"):
            df_nodos = pd.DataFrame({
                "Sensor": [f"Sensor {i+1}" for i in range(len(x_p))],
                "Tiempo (x)": x_p,
                "Lectura (y)": y_p
            })
            st.dataframe(df_nodos, use_container_width=True, hide_index=True)

# ==========================================
# GESTIÓN DE LÍNEAS
# ==========================================
elif menu == "🚠 Gestión de Líneas":
    st.markdown("<h1>🚠 GESTIÓN DE LÍNEAS</h1>", unsafe_allow_html=True)
    conn = sqlite3.connect('simtele_risk.db')
    df_lineas = pd.read_sql_query("SELECT * FROM lineas_teleferico", conn)
    conn.close()
    st.dataframe(df_lineas, use_container_width=True)
    st.info("Módulo de administración de flotas en desarrollo.")

# ==========================================
# PREDICCIÓN IA
# ==========================================
elif menu == "🤖 Predicción IA":
    st.markdown("<h1>🤖 CONSOLA DE IA</h1>", unsafe_allow_html=True)
    st.info("Módulo de Random Forest entrenado con 5,000 escenarios.")
    try:
        modelo = joblib.load(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src', 'numerical_engine', 'ml_models', 'modelo_rf.pkl')))
        v0_ia = st.sidebar.number_input("Velocidad (m/s)", value=7.5)
        tr_ia = st.sidebar.number_input("Reacción (s)", value=1.5)
        a_ia = st.sidebar.number_input("Desaceleración", value=1.2)
        d_disp_ia = st.sidebar.number_input("Distancia", value=50.0)
        pred = modelo.predict(np.array([[v0_ia, tr_ia, a_ia, d_disp_ia]]))[0]
        st.metric("Distancia Predicha", f"{pred:.2f} m")
    except: st.warning("Modelo no encontrado.")

# ==========================================
# HISTORIAL
# ==========================================
elif menu == "Historial":
    st.markdown("<h1>HISTORIAL DE OPERACIONES</h1>", unsafe_allow_html=True)
    conn = sqlite3.connect('simtele_risk.db')
    df = pd.read_sql_query("SELECT * FROM simulaciones", conn)
    conn.close()
    st.dataframe(df, use_container_width=True)
