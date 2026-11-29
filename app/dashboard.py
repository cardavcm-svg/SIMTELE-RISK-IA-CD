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
from src.numerical_engine.otros_metodos import biseccion, newton_raphson, secante, trapecio, simpson_13, romberg, lagrange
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

st.set_page_config(page_title="SIMTELE-RISK", page_icon="🚡", layout="wide")

# ==========================================
# CSS GLOBAL: ESTILO GLASSMORPHISM OSCURO
# ==========================================
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap');
    
    /* Fondo general oscuro con gradiente sutil */
    .stApp { 
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #e2e8f0; 
        font-family: 'Share Tech Mono', monospace; 
    }
    
    /* Sidebar estilo cristal */
    [data-testid="stSidebar"] { 
        background-color: rgba(15, 23, 42, 0.8); 
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.1); 
    }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

    /* Títulos principales */
    h1, h2, h3 { 
        font-family: 'Share Tech Mono', monospace; 
        color: #38bdf8 !important; 
        text-transform: uppercase; 
        letter-spacing: 1px;
    }
    
    /* Tarjetas de métricas Glassmorphism */
    div[data-testid="metric-container"] {
        background: rgba(30, 41, 59, 0.7); 
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1); 
        border-radius: 12px; 
        padding: 15px; 
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    div[data-testid="metric-container"] label, 
    div[data-testid="metric-container"] div[data-testid="stMetricValue"],
    div[data-testid="metric-container"] div[data-testid="stMetricDelta"] > div {
        color: #FFFFFF !important;
    }
    
    /* Botones estilo Neón moderno */
    .stButton>button {
        background: rgba(56, 189, 248, 0.1); 
        color: #38bdf8; 
        border: 1px solid #38bdf8;
        border-radius: 8px; 
        font-family: 'Share Tech Mono', monospace; 
        font-weight: bold;
        transition: all 0.3s ease; 
        width: 100%;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.2);
    }
    .stButton>button:hover { 
        background: #38bdf8; 
        color: #0f172a; 
        box-shadow: 0 0 20px rgba(56, 189, 248, 0.6);
    }
    
    /* Tarjetas de Inicio */
    .module-card {
        background: rgba(30, 41, 59, 0.6); 
        backdrop-filter: blur(10px);
        padding: 25px; 
        border-radius: 16px; 
        border: 1px solid rgba(255, 255, 255, 0.05);
        transition: transform 0.3s, box-shadow 0.3s; 
        text-align: center; 
        margin-bottom: 20px; 
        height: 100%;
    }
    .module-card:hover { 
        transform: translateY(-8px); 
        box-shadow: 0 15px 30px rgba(0, 0, 0, 0.5); 
    }
    
    /* Colores de módulos */
    .modulo-detencion .module-card { border-top: 4px solid #ef4444; }
    .modulo-deterioro .module-card { border-top: 4px solid #f59e0b; }
    .modulo-oscilacion .module-card { border-top: 4px solid #10b981; }
    .modulo-sensores .module-card { border-top: 4px solid #8b5cf6; }
    .modulo-lineas .module-card { border-top: 4px solid #0ea5e9; }
    .modulo-ia .module-card { border-top: 4px solid #d946ef; }

    .module-icon { font-size: 50px; margin-bottom: 15px; }
    .module-title { font-weight: bold; font-size: 20px; color: #FFFFFF; margin-bottom: 8px; }
    .module-desc { font-size: 14px; color: #94a3b8; }
    
    /* Banner Principal */
    .banner {
        background: linear-gradient(rgba(15, 23, 42, 0.7), rgba(15, 23, 42, 0.9)), url('https://images.unsplash.com/photo-1542385262-cdf830755216?auto=format&fit=crop&w=1500&q=80');
        background-size: cover; 
        background-position: center; 
        border-radius: 16px; 
        padding: 60px;
        margin-bottom: 30px; 
        border: 1px solid rgba(255,255,255,0.1);
        text-align: center;
        box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    }
    
    /* Expanders estilo cristal */
    .streamlit-expanderHeader { color: #38bdf8 !important; font-size: 16px; font-weight: bold; }
    .streamlit-expanderContent { background: rgba(30, 41, 59, 0.7); border-radius: 8px; border: 1px solid rgba(255,255,255,0.1); }
    
    /* Dataframes estilo oscuro */
    [data-testid="stDataFrame"] { background-color: rgba(30, 41, 59, 0.7); border-radius: 8px; }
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
    st.markdown('<div class="banner"><h1 style="color: #FFFFFF; text-shadow: 0 0 15px #38bdf8;">🚡 Centro de Comandos: SIMTELE-RISK</h1><h3 style="color: #38bdf8; margin-top: 10px;">SISTEMA OPERATIVO | MONITOREO EN TIEMPO REAL</h3></div>', unsafe_allow_html=True)
    
    st.subheader("📊 Telemetría General")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(label="Estado del Sistema", value="OPERATIVO", delta="Normal", delta_color="normal")
    col2.metric(label="Cabinas en Línea", value="24/24", delta="Estable", delta_color="off")
    col3.metric(label="Velocidad del Viento", value="12 km/h", delta="Moderado", delta_color="inverse")
    col4.metric(label="Alertas Activas", value="0", delta="Sin riesgos", delta_color="normal")
    st.divider()

    st.subheader("🖥️ Consolas de Diagnóstico")
    st.write("Haz clic en una tarjeta para acceder al módulo correspondiente.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="modulo-detencion"><div class="module-card"><div class="module-icon">🛑</div><div class="module-title">Módulo 1: Detención</div><div class="module-desc">Evaluación de frenado (Subida/Bajada/Recta).</div></div></div>', unsafe_allow_html=True)
        if st.button("Abrir Consola de Detención", use_container_width=True):
            st.session_state.menu = "Módulo 1: Detención"; st.rerun()

        st.markdown('<div class="modulo-oscilacion"><div class="module-card"><div class="module-icon">🌬️</div><div class="module-title">Módulo 3: Oscilaciones</div><div class="module-desc">Análisis de viento y desplazamiento.</div></div></div>', unsafe_allow_html=True)
        if st.button("Abrir Consola de Viento", use_container_width=True):
            st.session_state.menu = "Módulo 3: Oscilaciones"; st.rerun()
            
        st.markdown('<div class="modulo-lineas"><div class="module-card"><div class="module-icon">🚠</div><div class="module-title">Gestión de Líneas</div><div class="module-desc">Administración de flotas.</div></div></div>', unsafe_allow_html=True)
        if st.button("Abrir Gestión de Líneas", use_container_width=True):
            st.session_state.menu = "🚠 Gestión de Líneas"; st.rerun()

    with col_b:
        st.markdown('<div class="modulo-deterioro"><div class="module-card"><div class="module-icon">⚙️</div><div class="module-title">Módulo 2: Deterioro</div><div class="module-desc">Mantenimiento y calibración.</div></div></div>', unsafe_allow_html=True)
        if st.button("Abrir Consola de Deterioro", use_container_width=True):
            st.session_state.menu = "Módulo 2: Deterioro"; st.rerun()

        st.markdown('<div class="modulo-sensores"><div class="module-card"><div class="module-icon">📡</div><div class="module-title">Módulo 4: Telemetría</div><div class="module-desc">Reconstrucción de datos.</div></div></div>', unsafe_allow_html=True)
        if st.button("Abrir Consola de Telemetría", use_container_width=True):
            st.session_state.menu = "Módulo 4: Sensores"; st.rerun()

        st.markdown('<div class="modulo-ia"><div class="module-card"><div class="module-icon">🤖</div><div class="module-title">Predicción IA</div><div class="module-desc">Machine Learning (Random Forest).</div></div></div>', unsafe_allow_html=True)
        if st.button("Abrir Consola IA", use_container_width=True):
            st.session_state.menu = "🤖 Predicción IA"; st.rerun()

    st.divider()
    st.subheader("📜 Registro de Eventos Reciente")
    logs = pd.DataFrame({
        "Hora": ["12:00:01", "12:01:15", "12:05:30", "12:10:00"],
        "Evento": ["Sistema iniciado correctamente.", "Sincronización de sensores completada.", "Simulación de frenado (Módulo 1) ejecutada.", "Modelo de IA cargado en memoria."],
        "Estado": ["OK", "OK", "ÉXITO", "OK"]
    })
    st.dataframe(logs, use_container_width=True, hide_index=True)

# ==========================================
# MÓDULO 1: DETENCIÓN
# ==========================================
elif menu == "Módulo 1: Detención":
    st.markdown("<h1 style='color: #ef4444 !important; text-shadow: 0 0 10px rgba(239,68,68,0.5);'>🛑 Consola 01 // Detención de Emergencia</h1>", unsafe_allow_html=True)
    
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

    g = 9.81
    theta = np.radians(pendiente)
    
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
    
    # Semáforos Glassmorphism
    if margen > 5.0: st.markdown(f'<div style="background: rgba(16, 185, 129, 0.2); backdrop-filter: blur(5px); border: 1px solid #10b981; padding:20px; border-radius:8px; border-left:8px solid #10b981; font-weight:bold; color:#10b981; margin-bottom:20px;">🟢 SISTEMA SEGURO // Margen: {margen:.2f} m</div>', unsafe_allow_html=True)
    elif margen > 0: st.markdown(f'<div style="background: rgba(245, 158, 11, 0.2); backdrop-filter: blur(5px); border: 1px solid #f59e0b; padding:20px; border-radius:8px; border-left:8px solid #f59e0b; font-weight:bold; color:#f59e0b; margin-bottom:20px;">🟡 PRECAUCIÓN // Margen: {margen:.2f} m</div>', unsafe_allow_html=True)
    else: st.markdown(f'<div style="background: rgba(239, 68, 68, 0.2); backdrop-filter: blur(5px); border: 1px solid #ef4444; padding:20px; border-radius:8px; border-left:8px solid #ef4444; font-weight:bold; color:#ef4444; margin-bottom:20px;">🔴 PELIGRO // Déficit: {abs(margen):.2f} m</div>', unsafe_allow_html=True)
        
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Distancia Analítica", f"{d_ana:.2f} m"); c2.metric("Distancia RK4", f"{d_num:.2f} m"); c3.metric("Tiempo", f"{t_num:.2f} s"); c4.metric("Error", f"{err_rel:.4f} %")
    
    # Gráficos
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    fig.patch.set_facecolor('#0f172a')
    ax1.set_facecolor('#1e293b'); ax2.set_facecolor('#1e293b')
    ax1.plot(t_vals, v_vals, color='#ef4444', linewidth=3); ax1.set_title('Perfil de Velocidad (RK4)', fontweight='bold'); ax1.grid(True, linestyle='--', alpha=0.3)
    ax2.plot(t_vals, x_vals, color='#38bdf8', linewidth=3); ax2.axhline(y=d_disp, color='#ef4444', linestyle='--', linewidth=2, label='Límite'); ax2.set_title('Perfil de Posición', fontweight='bold'); ax2.grid(True, linestyle='--', alpha=0.3); ax2.legend()
    st.pyplot(fig)

    # TABLA RECUPERADA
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
# MÓDULO 2: DETERIORO
# ==========================================
elif menu == "Módulo 2: Deterioro":
    st.markdown("<h1 style='color: #f59e0b !important; text-shadow: 0 0 10px rgba(245,158,11,0.5);'>⚙️ Consola 02 // Deterioro y Calibración</h1>", unsafe_allow_html=True)
    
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
            if raiz < 20.0: st.markdown(f'<div style="background: rgba(239, 68, 68, 0.2); border: 1px solid #ef4444; padding:20px; border-radius:8px; border-left:8px solid #ef4444; font-weight:bold; color:#ef4444; margin-bottom:20px;">🔴 ALERTA: Inspección en {raiz:.2f} días.</div>', unsafe_allow_html=True)
            elif raiz < 60.0: st.markdown(f'<div style="background: rgba(245, 158, 11, 0.2); border: 1px solid #f59e0b; padding:20px; border-radius:8px; border-left:8px solid #f59e0b; font-weight:bold; color:#f59e0b; margin-bottom:20px;">🟡 PRECAUCIÓN: Inspección en {raiz:.2f} días.</div>', unsafe_allow_html=True)
            else: st.markdown(f'<div style="background: rgba(16, 185, 129, 0.2); border: 1px solid #10b981; padding:20px; border-radius:8px; border-left:8px solid #10b981; font-weight:bold; color:#10b981; margin-bottom:20px;">🟢 ÓPTIMO: Margen de {raiz:.2f} días.</div>', unsafe_allow_html=True)
                
            c1, c2, c3 = st.columns(3)
            c1.metric("Tiempo al Umbral", f"{raiz:.4f} días"); c2.metric("Iteraciones", it); c3.metric("Método", metodo)
            
            plt.style.use('dark_background')
            fig, ax = plt.subplots(figsize=(10, 4))
            fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
            t_plot = np.linspace(0, max(100, raiz + 20), 200)
            ax.plot(t_plot, f(t_plot), color='#f59e0b', linewidth=3); ax.axhline(y=0, color='#ef4444', linestyle='--'); ax.scatter([raiz], [0], color='#10b981', s=150, zorder=5); ax.set_title('Convergencia de la Raíz', fontweight='bold'); ax.grid(True, linestyle='--', alpha=0.3)
            st.pyplot(fig)

            # TABLA RECUPERADA
            with st.expander("📋 Ver Tabla de Iteraciones"):
                st.write(f"Método: {metodo} | Tolerancia: 1e-5")
                df_res = pd.DataFrame(hist, columns=["Iteración", "t (aprox)", "f(t)", "Error Absoluto"])
                st.dataframe(df_res, use_container_width=True, hide_index=True)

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
        
        st.write(f"**Solución Jacobi:** {np.round(x_jacobi, 4)}")
        st.write(f"**Solución Gauss-Seidel:** {np.round(x_gs, 4)}")
        st.write(f"**Solución LU:** {np.round(x_lu, 4)}")
        st.write(f"**Solución Gradiente Conjugado:** {np.round(x_gc, 4)}")

# ==========================================
# MÓDULO 3: OSCILACIONES
# ==========================================
elif menu == "Módulo 3: Oscilaciones":
    st.markdown("<h1 style='color: #10b981 !important; text-shadow: 0 0 10px rgba(16,185,129,0.5);'>🌬️ Consola 03 // Oscilaciones por Viento</h1>", unsafe_allow_html=True)
    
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
        
    if val_romb > 40.0: st.markdown(f'<div style="background: rgba(239, 68, 68, 0.2); border: 1px solid #ef4444; padding:20px; border-radius:8px; border-left:8px solid #ef4444; font-weight:bold; color:#ef4444; margin-bottom:20px;">🔴 ALERTA: Balanceo crítico ({val_romb:.2f} m).</div>', unsafe_allow_html=True)
    elif val_romb > 20.0: st.markdown(f'<div style="background: rgba(245, 158, 11, 0.2); border: 1px solid #f59e0b; padding:20px; border-radius:8px; border-left:8px solid #f59e0b; font-weight:bold; color:#f59e0b; margin-bottom:20px;">🟡 PRECAUCIÓN: Oscilación moderada ({val_romb:.2f} m).</div>', unsafe_allow_html=True)
    else: st.markdown(f'<div style="background: rgba(16, 185, 129, 0.2); border: 1px solid #10b981; padding:20px; border-radius:8px; border-left:8px solid #10b981; font-weight:bold; color:#10b981; margin-bottom:20px;">🟢 SEGURO: Desplazamiento controlado ({val_romb:.2f} m).</div>', unsafe_allow_html=True)
        
    c1, c2, c3 = st.columns(3)
    c1.metric("Trapecio", f"{val_trap:.5f} m"); c2.metric("Simpson", f"{val_simp:.5f} m"); c3.metric("Romberg", f"{val_romb:.5f} m")
    
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
    t_plot = np.linspace(0, T, 500); y_plot = f_viento(t_plot)
    ax.plot(t_plot, y_plot, color='#10b981', linewidth=3); ax.fill_between(t_plot, y_plot, color='#10b981', alpha=0.3); ax.set_title('Perfil de Viento y Área Integrada', fontweight='bold'); ax.grid(True, linestyle='--', alpha=0.3)
    st.pyplot(fig)

    # TABLA RECUPERADA
    with st.expander("📋 Ver Tabla de Errores (Convergencia)"):
        ref = val_romb if escenario != "MAL CONDICIONADO" else val_trap
        df_err = pd.DataFrame({
            "Método": ["Trapecio", "Simpson 1/3", "Romberg"],
            "Valor Calculado": [val_trap, val_simp, val_romb],
            "Error Absoluto": [abs(val_trap - ref), abs(val_simp - ref), abs(val_romb - ref)]
        })
        st.dataframe(df_err, use_container_width=True, hide_index=True)

# ==========================================
# MÓDULO 4: SENSORES
# ==========================================
elif menu == "Módulo 4: Sensores":
    st.markdown("<h1 style='color: #8b5cf6 !important; text-shadow: 0 0 10px rgba(139,92,246,0.5);'>📡 Consola 04 // Reconstrucción de Sensores</h1>", unsafe_allow_html=True)
    
    with st.expander("📚 Ver Fundamento Numérico y Fórmulas Matemáticas", expanded=False):
        st.markdown("""
        ### 🧮 Herramientas Numéricas en esta Consola
        
        **¿Por qué Interpolación aquí?**
        Reconstruye el dato perdido de un sensor creando un polinomio.
        
        **1. Polinomio de Lagrange:**
        """)
        st.latex(r"P(x) = \sum_{i=0}^{n} y_i \prod_{j \neq i} \frac{x - x_j}{x_i - x_j}")
        st.markdown("""
        **2. Teoría de Errores:**
        """)
        st.latex(r"E_{relativo} = \frac{|y_{real} - y_{estimado}|}{|y_{real}|} \times 100\%")
        st.markdown("""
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
    else: y_est = lagrange(x_p, y_p, x_faltante); error = abs(y_real - y_est) / abs(y_real) * 100 if y_real != 0 else 0
            
    if y_est is None: st.markdown('<div style="background: rgba(239, 68, 68, 0.2); border: 1px solid #ef4444; padding:20px; border-radius:8px; border-left:8px solid #ef4444; font-weight:bold; color:#ef4444; margin-bottom:20px;">🔴 FALLO: Nodos duplicados.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div style="background: rgba(16, 185, 129, 0.2); border: 1px solid #10b981; padding:20px; border-radius:8px; border-left:8px solid #10b981; font-weight:bold; color:#10b981; margin-bottom:20px;">🟢 RECONSTRUCCIÓN EXITOSA en x={x_faltante:.2f}</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Valor Real", f"{y_real:.4f}"); c2.metric("Valor Lagrange", f"{y_est:.4f}"); c3.metric("Error", f"{error:.2f} %")
        
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
        x_plot = np.linspace(0, 5, 200); y_plot = [lagrange(x_p, y_p, xi) for xi in x_plot]
        ax.plot(x_plot, y_plot, color='#8b5cf6', linewidth=3, label='Curva Interpolada'); ax.scatter(x_p, y_p, color='#ef4444', s=100, zorder=5, label='Sensores'); ax.scatter([x_faltante], [y_est], color='#10b981', s=200, marker='*', zorder=6, label='Reconstruido'); ax.set_title('Reconstrucción por Lagrange', fontweight='bold'); ax.legend(); ax.grid(True, linestyle='--', alpha=0.3)
        st.pyplot(fig)

        # TABLA RECUPERADA
        with st.expander("📋 Ver Tabla de Nodos de los Sensores"):
            df_nodos = pd.DataFrame({
                "Sensor": [f"Sensor {i+1}" for i in range(len(x_p))],
                "Tiempo (x)": x_p,
                "Lectura (y)": y_p
            })
            st.dataframe(df_nodos, use_container_width=True, hide_index=True)

# ==========================================
# GESTIÓN DE LÍNEAS (INTEGRADO)
# ==========================================
elif menu == "🚠 Gestión de Líneas":
    st.markdown("<h1 style='color: #0ea5e9 !important; text-shadow: 0 0 10px rgba(14,165,233,0.5);'>🚠 Centro de Gestión de Líneas</h1>", unsafe_allow_html=True)
    
    conn = sqlite3.connect('simtele_risk.db')
    df_lineas = pd.read_sql_query("SELECT * FROM lineas_teleferico", conn)
    conn.close()
    
    st.markdown("### Estado General de la Red de Teleférico")
    st.dataframe(df_lineas, use_container_width=True, hide_index=True)
    
    st.divider()
    st.markdown("### Programar Mantenimiento Preventivo")
    
    col1, col2 = st.columns(2)
    with col1:
        linea_seleccionada = st.selectbox("Seleccione la Línea:", df_lineas['nombre'].tolist())
        datos_linea = df_lineas[df_lineas['nombre'] == linea_seleccionada].iloc[0]
        
        st.info(f"**Longitud:** {datos_linea['longitud_km']} km | **Pendiente Promedio:** {datos_linea['pendiente_promedio']}°")
        st.warning(f"**Estado actual:** {datos_linea['estado_frenos']} | **Último mtto:** {datos_linea['ultimo_mantenimiento']}")
        
    with col2:
        st.markdown("#### Simulación de Desgaste")
        
        tiempo_base = st.session_state.get('ultimo_mantenimiento_dias', 50.0)
        factor_linea = (datos_linea['longitud_km'] / 4.0) * (datos_linea['pendiente_promedio'] / 20.0)
        desgaste_estimado = tiempo_base * factor_linea * 0.1
        
        st.metric("Índice de Desgaste (0-10)", f"{desgaste_estimado:.2f}")
        
        if desgaste_estimado > 4.0: st.error("🔴 **CRÍTICO:** Mantenimiento inmediato requerido.")
        elif desgaste_estimado > 2.5: st.warning("🟡 **PRECAUCIÓN:** Programar mantenimiento este mes.")
        else: st.success("🟢 **ÓPTIMO:** Sin riesgos de desgaste.")
            
        if st.button("▶ REGISTRAR MANTENIMIENTO", type="primary", use_container_width=True):
            st.toast(f"✅ Mantenimiento registrado para {linea_seleccionada}", icon="🔧")
            st.success("Fecha de último mantenimiento actualizada a hoy (Simulación).")

# ==========================================
# PREDICCIÓN IA
# ==========================================
elif menu == "🤖 Predicción IA":
    st.markdown("<h1 style='color: #d946ef !important; text-shadow: 0 0 10px rgba(217,70,239,0.5);'>🤖 Consola 05 // Predicción con Machine Learning</h1>", unsafe_allow_html=True)
    
    with st.expander("📚 Ver Fundamento de Machine Learning", expanded=False):
        st.markdown("""
        ### 🧠 ¿Por qué usar IA en un Centro de Comandos?
        
        Los métodos numéricos (EDOs, Raíces, Integración) son exactos, pero requieren **calcular paso a paso**. En una emergencia real, el operador no tiene tiempo de esperar a que la computadora simule 5,000 pasos de RK4.
        
        **La solución:** Entrenamos un modelo de **Random Forest** con 5,000 simulaciones numéricas previas. Así, el modelo *aprende* la física del frenado y puede predecir la distancia en **milisegundos**.
        
        **1. Algoritmo Utilizado:**
        *   **Random Forest Regressor:** Crea múltiples árboles de decisión y promedia sus resultados para reducir el error.
        
        **2. Teoría de Errores (Métricas):**
        *   *MAE (Error Absoluto Medio):* Promedio de los errores en metros.
        *   *RMSE (Raíz del Error Cuadrático Medio):* Penaliza más los errores grandes.
        
        **3. Interpretabilidad (SHAP):**
        *   Usamos la "Importancia de las Variables" para saber qué factor influye más en el riesgo (ej. la velocidad inicial).
        """)
    
    st.divider()

    try:
        ruta_modelo = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src', 'numerical_engine', 'ml_models', 'modelo_rf.pkl'))
        modelo = joblib.load(ruta_modelo)
        
        escenario = st.sidebar.selectbox("Escenario de Prueba", ["NORMAL", "ESTRÉS", "MAL CONDICIONADO"])
        if escenario == "NORMAL": v0_def, tr_def, a_def, d_def = 7.5, 1.5, 1.2, 50.0
        elif escenario == "ESTRÉS": v0_def, tr_def, a_def, d_def = 15.0, 3.0, 0.5, 120.0
        else: v0_def, tr_def, a_def, d_def = 20.0, 4.0, 0.3, 30.0
            
        v0_ia = st.sidebar.number_input("Velocidad inicial (m/s)", value=v0_def)
        tr_ia = st.sidebar.number_input("Tiempo de reacción (s)", value=tr_def)
        a_ia = st.sidebar.number_input("Desaceleración (m/s²)", value=a_def)
        d_disp_ia = st.sidebar.number_input("Distancia disponible (m)", value=d_def)
        
        entrada = np.array([[v0_ia, tr_ia, a_ia, d_disp_ia]])
        prediccion = modelo.predict(entrada)[0]
        margen_ia = d_disp_ia - prediccion
        
        if margen_ia > 5.0: st.markdown(f'<div style="background: rgba(16, 185, 129, 0.2); border: 1px solid #10b981; padding:20px; border-radius:8px; border-left:8px solid #10b981; font-weight:bold; color:#10b981; margin-bottom:20px;">🟢 RIESGO BAJO // Margen: {margen_ia:.2f} m</div>', unsafe_allow_html=True)
        elif margen_ia > 0: st.markdown(f'<div style="background: rgba(245, 158, 11, 0.2); border: 1px solid #f59e0b; padding:20px; border-radius:8px; border-left:8px solid #f59e0b; font-weight:bold; color:#f59e0b; margin-bottom:20px;">🟡 RIESGO MODERADO // Margen: {margen_ia:.2f} m</div>', unsafe_allow_html=True)
        else: st.markdown(f'<div style="background: rgba(239, 68, 68, 0.2); border: 1px solid #ef4444; padding:20px; border-radius:8px; border-left:8px solid #ef4444; font-weight:bold; color:#ef4444; margin-bottom:20px;">🔴 RIESGO CRÍTICO // Déficit: {abs(margen_ia):.2f} m</div>', unsafe_allow_html=True)
            
        c1, c2 = st.columns(2)
        c1.metric("Distancia Predicha por IA", f"{prediccion:.2f} m")
        c2.metric("Margen de Seguridad", f"{margen_ia:.2f} m", delta_color="inverse")
        
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#1e293b')
        importancias = modelo.feature_importances_
        variables = ['Velocidad Inicial', 'T. Reacción', 'Desaceleración', 'Distancia Disp.']
        colors = ['#d946ef' if imp > 0.4 else '#38bdf8' for imp in importancias]
        ax.barh(variables, importancias, color=colors, height=0.6)
        ax.set_title('Importancia de las Variables en la Predicción', fontweight='bold'); ax.grid(True, axis='x', linestyle='--', alpha=0.3)
        st.pyplot(fig)

        # TABLA RECUPERADA
        with st.expander("📋 Ver Datos de Entrada (Telemetría)"):
            df_input = pd.DataFrame({
                "Parámetro": ["Velocidad Inicial", "Tiempo de Reacción", "Desaceleración", "Distancia Disponible"],
                "Valor": [f"{v0_ia} m/s", f"{tr_ia} s", f"{a_ia} m/s²", f"{d_disp_ia} m"]
            })
            st.dataframe(df_input, use_container_width=True, hide_index=True)
            
    except Exception as e:
        st.error("❌ No se encontró el modelo de IA entrenado.")

# ==========================================
# HISTORIAL
# ==========================================
elif menu == "Historial":
    st.markdown("<h1 style='color: #FFFFFF !important;'>Historial de Operaciones</h1>", unsafe_allow_html=True)
    conn = sqlite3.connect('simtele_risk.db')
    df = pd.read_sql_query("SELECT * FROM simulaciones", conn)
    conn.close()
    if len(df) > 0: st.dataframe(df, use_container_width=True)
    else: st.warning("No hay simulaciones registradas.")
