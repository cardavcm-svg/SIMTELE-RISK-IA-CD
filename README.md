# 🚡 SIMTELE-RISK: Centro de Comandos Predictivo

**Proyecto Integrador Final — Métodos Numéricos**
**Mención:** Inteligencia Artificial y Ciencia de Datos
**Autor:** Carlos David Castañón Mendez

---

## 📖 Descripción General
SIMTELE-RISK es una aplicación web interactiva diseñada como un Centro de Comandos para la operación de un sistema de transporte por cable (inspirado en Mi Teleférico). El sistema resuelve problemas críticos de la operación real mediante la integración de **Métodos Numéricos** e **Inteligencia Artificial**.

La aplicación permite simular tres escenarios obligatorios: **Normal**, **Estrés** y **Mal Condicionado**, evaluando la estabilidad de los algoritmos y la seguridad operativa.

## 🛠️ Tecnologías Utilizadas
*   **Lenguaje:** Python 3.x
*   **Frontend:** Streamlit
*   **Cálculo Numérico:** NumPy, SciPy
*   **Machine Learning:** Scikit-learn (Random Forest)
*   **Base de Datos:** SQLite (vía `sqlite3`)
*   **Visualización:** Matplotlib

## 🧩 Estructura del Proyecto (Módulos)
El sistema se divide en cuatro consolas de diagnóstico principales, más un módulo de IA y gestión:

1.  **Módulo 1: Detención de Emergencia (EDOs)**
    *   *Métodos:* Runge-Kutta 4 (RK4).
    *   *Física:* Análisis de frenado en subida, bajada y recta (efecto de la gravedad).
2.  **Módulo 2: Deterioro y Calibración (Raíces y Sistemas Lineales)**
    *   *Métodos:* Bisección, Newton-Raphson, Secante. Jacobi, Gauss-Seidel, LU, Gradiente Conjugado.
    *   *Aplicación:* Predicción de mantenimiento y calibración de sensores (matriz SPD 4x4).
3.  **Módulo 3: Oscilaciones por Viento (Integración)**
    *   *Métodos:* Trapecio, Simpson 1/3, Romberg.
    *   *Aplicación:* Cálculo del desplazamiento acumulado por ráfagas.
4.  **Módulo 4: Reconstrucción de Sensores (Interpolación)**
    *   *Métodos:* Interpolación de Lagrange.
    *   *Aplicación:* Reconstrucción de datos de telemetría perdidos.
5.  **Predicción IA (Machine Learning)**
    *   *Modelo:* Random Forest entrenado con 5,000 simulaciones sintéticas.
    *   *Aplicación:* Predicción instantánea de distancia de frenado.
6.  **Gestión de Líneas y Persistencia**
    *   Administración de las líneas del teleférico y guardado de simulaciones en SQLite.

## 📂 Estructura del Repositorio
```text
SIMTELE-RISK-IA-CD/
│
├── app/
│   └── dashboard.py              # Interfaz de usuario en Streamlit
│
├── src/
│   └── numerical_engine/
│       ├── edos.py               # Algoritmos Runge-Kutta
│       ├── otros_metodos.py      # Raíces, Integración e Interpolación
│       ├── sistemas_lineales.py  # Jacobi, LU, Gradiente Conjugado
│       └── ml_models/
│           └── modelo_rf.pkl     # Modelo de IA entrenado (Random Forest)
│
├── data/
│   └── dataset_simtele.csv       # Dataset sintético generado
│
├── docs/                         # Informe final en PDF y otros recursos
├── requirements.txt              # Dependencias del proyecto
└── README.md                     # Este archivo
