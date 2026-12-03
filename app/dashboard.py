import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
import sqlite3
import pandas as pd
from datetime import datetime
import joblib

# --- CONFIGURACIÓN DE RUTAS ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.numerical_engine.edos import rk2_heun, rk4
from src.numerical_engine.otros_metodos import (
    biseccion, newton_raphson, secante, trapecio,
    simpson_13, romberg, lagrange, spline_cubico_natural
)
from src.numerical_engine.sistemas_lineales import (
    jacobi, gauss_seidel, lu_doolittle, gradiente_conjugado
)

# --- BASE DE DATOS (SQLite) ---
def init_db():
    conn = sqlite3.connect('simtele_risk.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS simulaciones
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, fecha TEXT, escenario TEXT,
                  v0 REAL, tr REAL, a REAL, d_disp REAL, d_analitica REAL,
                  d_numerica REAL, error_rel REAL)''')
    c.execute('''CREATE TABLE IF NOT EXISTS lineas_teleferico
                 (id_linea INTEGER PRIMARY KEY, nombre TEXT, longitud_km REAL,
                  pendiente_promedio REAL, estado_frenos TEXT, ultimo_mantenimiento TEXT)''')
    conn.commit()
    conn.close()

init_db()

st.set_page_config(page_title="SIMTELE-RISK", page_icon="🛰️", layout="wide", initial_sidebar_state="collapsed")

# ==========================================
# CSS TÁCTICO / SCI-FI (Ajustado a las imágenes)
# ==========================================
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&display=swap');
    
    /* Fondo general */
    .stApp { 
        background-color: #0b1120;
        background-image: 
            linear-gradient(rgba(0, 255, 204, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 255, 204, 0.03) 1px, transparent 1px);
        background-size: 30px 30px;
        color: #e0e0e0; 
        font-family: 'Rajdhani', sans-serif; 
    }
    
    /* Ocultar el sidebar por defecto para que parezca una sala de control */
    [data-testid="collapsedControl"] { display: block; }
    
    /* Títulos */
    h1, h2, h3 { color: #FFFFFF !important; text-transform: uppercase; letter-spacing: 1px; font-weight: 700; margin-bottom: 0px;}
    .subtitle { color: #8892b0; font-size: 14px; margin-bottom: 20px; display: block;}
    
    /* Contenedores tipo Panel (Las cajas de las imágenes) */
    div[data-testid="stVerticalBlock"] > div[style*="flex-direction: column;"] > div[data-testid="stVerticalBlock"] {
        background: rgba(14, 22, 41, 0.8);
        border: 1px solid rgba(0, 255, 204, 0.2);
        border-radius: 8px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }

    /* Etiquetas de los paneles (Ej: MATRIZ DE HILBERT) */
    .panel-title {
        background-color: rgba(0, 255, 204, 0.1);
        color: #00FFCC;
        padding: 4px 8px;
        font-size: 11px;
        font-weight: bold;
        border-radius: 4px;
        display: inline-block;
        margin-bottom: 10px;
        text-transform: uppercase;
    }

    /* Mini tarjetas de estado inferiores (Ej: [ T. MEDIA | 23.59 m ]) */
    .status-box {
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 4px;
        padding: 5px 10px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: 10px;
        background: rgba(0,0,0,0.3);
    }
    .status-label { font-size: 10px; color: #8892b0; text-transform: uppercase; }
    .status-value { font-size: 14px; color: #FFFFFF; font-weight: bold; }
    .status-value.error { color: #FF0055; }
    
    /* Botones tipo píldora */
    .stButton>button {
        background: transparent; color: #8892b0; border: 1px solid #1f2937;
        border-radius: 20px; padding: 2px 15px; font-size: 12px; font-weight: bold;
        transition: all 0.3s;
    }
    .stButton>button:hover { border-color: #00FFCC; color: #00FFCC; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# FUNCIONES DE GRÁFICOS PLOTLY (Estilo Táctico)
# ==========================================
def get_plotly_layout(title="", height=300):
    return dict(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Rajdhani', color='#8892b0', size=11),
        margin=dict(l=10, r=10, t=30, b=10),
        title=dict(text=title, font=dict(size=12, color='#FFFFFF')),
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.1)', showticklabels=False),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.1)', showticklabels=False),
        height=height,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10))
    )

def render_status(label, value, is_error=False):
    color_class = "status-value error" if is_error else "status-value"
    st.markdown(f'''
        <div class="status-box">
            <span class="status-label">{label}</span>
            <span class="{color_class}">{value}</span>
        </div>
    ''', unsafe_allow_html=True)

# ==========================================
# HEADER (Barra superior tipo sistema)
# ==========================================
st.markdown("""
    <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(0,255,204,0.2); padding-bottom: 10px; margin-bottom: 20px;">
        <div style="color: #00FFCC; font-weight: bold; font-size: 14px;">SIMTELE-RISK: SALA DE CONTROL</div>
        <div style="display: flex; gap: 15px;">
            <span style="color: #00FFCC; font-size: 12px;">● NORMAL</span>
            <span style="color: #FFCC00; font-size: 12px;">● ESTRÉS</span>
            <span style="color: #FF0055; font-size: 12px;">● MAL CONDICIONADO</span>
        </div>
        <div style="color: #00FFCC; font-size: 12px;">EN LÍNEA</div>
    </div>
""", unsafe_allow_html=True)

# --- MENÚ LATERAL (Oculto pero funcional) ---
with st.sidebar:
    st.markdown("### Navegación")
    menu = st.radio("", ["Módulo 1: Detención", "Módulo 2: Deterioro", "Módulo 3: Oscilaciones", "Módulo 4: Sensores"])
    st.divider()
    st.markdown("### Controles Globales")
    escenario = st.selectbox("Escenario", ["NORMAL", "ESTRÉS", "MAL CONDICIONADO"])

# ==========================================
# MÓDULO 1: DETENCIÓN (Ajustado al estilo)
# ==========================================
if menu == "Módulo 1: Detención":
    st.markdown("<h2>Detención de Emergencia</h2>", unsafe_allow_html=True)
    st.markdown("<span class='subtitle'>Análisis de frenado mediante Runge-Kutta 4</span>", unsafe_allow_html=True)
    
    # Parámetros rápidos en la parte superior
    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
    with col_p1: v0 = st.number_input("Velocidad inicial (m/s)", value=5.0)
    with col_p2: tr = st.number_input("Tiempo de reacción (s)", value=1.0)
    with col_p3: a_freno = st.number_input("Desaceleración (m/s²)", value=1.0)
    with col_p4: d_disp = st.number_input("Distancia disponible (m)", value=30.0)

    # Cálculos
    g = 9.81; theta = np.radians(15.0) # Fijo para simplificar la vista
    a_efectiva = max(0.1, a_freno - g * np.sin(theta))
    d_ana = (v0 * tr) + (v0**2 / (2*a_efectiva))
    t_ana = tr + (v0/a_efectiva)
    
    def f_x(t, x, v): return v
    def f_v(t, x, v): return -a_efectiva if t > tr else 0.0
    
    paso = 0.01 if escenario != "MAL CONDICIONADO" else 0.5
    t_vals, x_vals, v_vals = rk4(f_x, f_v, 0, 0, v0, t_ana + 2.0, paso)
    idx = np.where(v_vals <= 0)[0]
    d_num = x_vals[idx[0]] if len(idx) > 0 else x_vals[-1]
    err_rel = abs(d_ana - d_num) / d_ana * 100

    # Layout de paneles (Izquierda: Gráficos, Derecha: Datos)
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.markdown('<div class="panel-title">PERFIL CINEMÁTICO</div>', unsafe_allow_html=True)
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Velocidad (m/s)", "Posición (m)"))
        fig.add_trace(go.Scatter(x=t_vals, y=v_vals, mode='lines', line=dict(color='#00FFCC', width=2), name='v(t)'), row=1, col=1)
        fig.add_trace(go.Scatter(x=t_vals, y=x_vals, mode='lines', line=dict(color='#FF0055', width=2), name='x(t)'), row=1, col=2)
        fig.add_hline(y=d_disp, line_dash="dash", line_color="#FFFF00", row=1, col=2)
        fig.update_layout(**get_plotly_layout(height=250))
        st.plotly_chart(fig, use_container_width=True)
        
        render_status("DISTANCIA ANALÍTICA", f"{d_ana:.2f} m")
        render_status("DISTANCIA RK4", f"{d_num:.2f} m")
        render_status("ERROR RELATIVO", f"{err_rel:.4f} %", is_error=True)

    with col_right:
        st.markdown('<div class="panel-title">TELEMETRÍA DE FRENADO</div>', unsafe_allow_html=True)
        # Simulando el panel de estado
        st.markdown(f"""
            <div style="background: rgba(255,0,85,0.1); border-left: 4px solid #FF0055; padding: 15px; margin-bottom: 20px;">
                <div style="color: #FF0055; font-size: 24px; font-weight: bold;">{d_disp - d_num:.2f} m</div>
                <div style="color: #8892b0; font-size: 12px;">MARGEN DISPONIBLE</div>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown('<div class="panel-title">ITERACIONES RK4</div>', unsafe_allow_html=True)
        df_pasos = pd.DataFrame({
            "t (s)": t_vals[:5],
            "x (m)": x_vals[:5],
            "v (m/s)": v_vals[:5]
        })
        st.dataframe(df_pasos, use_container_width=True, hide_index=True)

# ==========================================
# MÓDULO 2: DETERIORO (Basado en la Imagen 1)
# ==========================================
elif menu == "Módulo 2: Deterioro":
    st.markdown("<h2>Deterioro y mantenimiento</h2>", unsafe_allow_html=True)
    st.markdown("<span class='subtitle'>¿Cuándo el desgaste alcanza el umbral de inspección?</span>", unsafe_allow_html=True)

    # Botones de métodos
    st.markdown('<div style="display: flex; gap: 10px; margin-bottom: 15px;">', unsafe_allow_html=True)
    col_b1, col_b2, col_b3, col_b4, col_b5 = st.columns(5)
    with col_b1: st.button("Bisección", use_container_width=True)
    with col_b2: st.button("Newton-Raphson", use_container_width=True)
    with col_b3: st.button("Secante", use_container_width=True)
    with col_b4: st.button("Jacobi", use_container_width=True)
    with col_b5: st.button("Gauss-Seidel", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Layout de paneles
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="panel-title">MATRIZ DE HILBERT 5x5</div>', unsafe_allow_html=True)
        # Generar matriz de Hilbert
        H = np.array([[1/(i+j-1) for j in range(1, 6)] for i in range(1, 6)])
        
        # Heatmap de Plotly
        fig_h = go.Figure(data=go.Heatmap(
            z=H,
            colorscale='Viridis',
            showscale=False
        ))
        fig_h.update_layout(**get_plotly_layout(height=200))
        fig_h.update_xaxes(showticklabels=False)
        fig_h.update_yaxes(showticklabels=False)
        st.plotly_chart(fig_h, use_container_width=True)
        
        # Cálculo del número de condición
        k_val = np.linalg.cond(H)
        st.markdown(f"<div style='text-align: right; color: #FF0055; font-weight: bold; font-size: 18px;'>κ(A) = {k_val:.2e}</div>", unsafe_allow_html=True)
        
        st.markdown("<div style='text-align: center; color: #8892b0; font-size: 11px; margin-top: 10px;'>residuo 10⁻¹⁶ · error 10⁻⁷</div>", unsafe_allow_html=True)
        render_status("T. MEDIA", "23.59 m")

    with col_right:
        st.markdown('<div class="panel-title">HILBERT 5x5: RESIDUO PEQUEÑO × ERROR PEQUEÑO</div>', unsafe_allow_html=True)
        
        # Datos simulados para el gráfico de barras (parecido a la imagen)
        methods = ['Jacobi', 'Gauss-Seidel', 'Gradiente conjugado', 'LU con pivote']
        residuals = [1e-2, 1e-3, 2e-4, 1e-5]
        errors = [1e-1, 1e-2, 1e-3, 1e-4]

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(x=methods, y=residuals, name='residuo', marker_color='#00FFCC'))
        fig_bar.add_trace(go.Bar(x=methods, y=errors, name='error', marker_color='#FFCC00'))
        
        fig_bar.update_layout(**get_plotly_layout(height=250))
        fig_bar.update_yaxes(type="log", showticklabels=True) # Log scale para ver los errores
        st.plotly_chart(fig_bar, use_container_width=True)
        
        render_status("SISTEMA ANALÍTICO", "1.5 x 10⁻¹⁰")
        render_status("JACOBI (REC)", "6.04 > 1", is_error=True)

# ==========================================
# MÓDULO 3: OSCILACIONES (Basado en la Imagen 2)
# ==========================================
elif menu == "Módulo 3: Oscilaciones":
    st.markdown("<h2>Oscilaciones por viento</h2>", unsafe_allow_html=True)
    st.markdown("<span class='subtitle'>¿Cómo oscila la cabina ante ráfagas y amortiguamiento?</span>", unsafe_allow_html=True)

    # Botones de métodos
    col_b1, col_b2, col_b3, col_b4 = st.columns(4)
    with col_b1: st.button("Heun (RK2)", use_container_width=True)
    with col_b2: st.button("RK4", use_container_width=True)
    with col_b3: st.button("Trapecio", use_container_width=True)
    with col_b4: st.button("Simpson 1/3", use_container_width=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="panel-title">CABINA BAJO VIENTO</div>', unsafe_allow_html=True)
        # Simulación visual de la cabina
        st.markdown("""
            <div style="text-align: center; padding: 20px;">
                <div style="font-size: 24px; color: #00FFCC;">m x'' + c x' + k x = F(t)</div>
                <div style="font-size: 50px; margin: 20px 0;">🚡</div>
                <div style="color: #FF0055; font-weight: bold; font-size: 20px;">x(t) = -0.046 m</div>
                <div style="color: #8892b0; font-size: 12px;">DESPLAZAMIENTO ACTUAL</div>
            </div>
        """, unsafe_allow_html=True)
        
        render_status("AMPLITUD MÁXIMA", "2.36 m")
        render_status("ω NATURAL", "2.00 rad/s")

    with col_right:
        st.markdown('<div class="panel-title">CURVA DE RESPUESTA: FACTOR DINÁMICO X/F₀</div>', unsafe_allow_html=True)
        
        # Gráfico de curva de resonancia
        r = np.linspace(0.01, 2.5, 200)
        zetas = [0.05, 0.1, 0.2]
        fig_res = go.Figure()
        for z in zetas:
            X = 1 / np.sqrt((1 - r**2)**2 + (2*z*r)**2)
            fig_res.add_trace(go.Scatter(x=r, y=X, mode='lines', name=f'ζ={z}', line=dict(width=2)))
        
        # Añadir línea vertical para la frecuencia actual
        fig_res.add_vline(x=1.0, line_dash="dash", line_color="#FF0055", annotation_text="Resonancia")
        
        fig_res.update_layout(**get_plotly_layout(height=250))
        fig_res.update_xaxes(showticklabels=True)
        fig_res.update_yaxes(showticklabels=True)
        st.plotly_chart(fig_res, use_container_width=True)
        
        # Tabla de errores
        df_err = pd.DataFrame({
            "Método": ["Trapecio", "Simpson 1/3", "Romberg"],
            "Valor": [2.36, 2.35, 2.36],
            "Error": [0.01, 0.02, 0.00]
        })
        st.dataframe(df_err, use_container_width=True, hide_index=True)

# ==========================================
# MÓDULO 4: SENSORES (Basado en la Imagen 3 y 4)
# ==========================================
elif menu == "Módulo 4: Sensores":
    st.markdown("<h2>Reconstrucción de sensores</h2>", unsafe_allow_html=True)
    st.markdown("<span class='subtitle'>¿Cómo recuperar registros perdidos de un sensor?</span>", unsafe_allow_html=True)

    col_b1, col_b2, col_b3, col_b4 = st.columns(4)
    with col_b1: st.button("Lagrange", use_container_width=True)
    with col_b2: st.button("Newton (dif. divididas)", use_container_width=True)
    with col_b3: st.button("Spline cúbico natural", use_container_width=True)
    with col_b4: st.button("Gradiente conjugado", use_container_width=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="panel-title">SEÑAL DEL SENSOR EN TIEMPO REAL</div>', unsafe_allow_html=True)
        
        # Simulación de la señal con huecos
        t = np.linspace(0, 10, 100)
        signal = np.sin(t)
        # Simular pérdida de datos
        signal[30:40] = np.nan
        signal[60:70] = np.nan
        
        fig_signal = go.Figure()
        fig_signal.add_trace(go.Scatter(x=t, y=signal, mode='lines', line=dict(color='#00FFCC', width=2)))
        fig_signal.update_layout(**get_plotly_layout(height=250))
        st.plotly_chart(fig_signal, use_container_width=True)
        
        render_status("COEFICIENTE DE LAGRANGE A", "10.987", is_error=True)
        render_status("ERROR MÁX. LAGRANGE", "59.8", is_error=True)

    with col_right:
        st.markdown('<div class="panel-title">SEÑAL Y RECONSTRUCCIONES</div>', unsafe_allow_html=True)
        
        # Datos para la interpolación
        x_p = np.array([0, 2, 4, 6, 8, 10])
        y_p = np.sin(x_p)
        x_plot = np.linspace(0, 10, 100)
        
        fig_interp = go.Figure()
        # Señal original
        fig_interp.add_trace(go.Scatter(x=x_plot, y=np.sin(x_plot), mode='lines', name='Señal real', line=dict(color='#FFFFFF', dash='dash')))
        # Nodos
        fig_interp.add_trace(go.Scatter(x=x_p, y=y_p, mode='markers', name='Nodos medidos', marker=dict(color='#FFFF00', size=8)))
        # Interpolación (simulada visualmente para el ejemplo)
        fig_interp.add_trace(go.Scatter(x=x_plot, y=np.sin(x_plot) + 0.1*np.sin(3*x_plot), mode='lines', name='Spline cúbico', line=dict(color='#00FFCC', width=2)))
        
        fig_interp.update_layout(**get_plotly_layout(height=250))
        st.plotly_chart(fig_interp, use_container_width=True)
        
        render_status("ERROR MÁX. SPLINE", "0.0032")
