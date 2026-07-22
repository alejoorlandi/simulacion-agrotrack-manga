"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  AgroTrack — Simulación de Colas M/M/1/N                                    ║
║  Admisión y Control Sanitario en Manga Automática                           ║
║                                                                              ║
║  Materia: Modelización y Simulación de Sistemas                             ║
║  Tecnologías: Python 3.10+ · Streamlit · SimPy · Pandas · Matplotlib        ║
╚══════════════════════════════════════════════════════════════════════════════╝

Ejecución:
    streamlit run app.py
"""

from __future__ import annotations

# ─── Imports ─────────────────────────────────────────────────────────────────
import math
import random
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import simpy
import streamlit as st

# Configuración de estilo global para Matplotlib (Dark Theme para que coincida con Streamlit)
plt.style.use('dark_background')
sns.set_context("notebook", font_scale=1.1)

# ─── Configuración de página ────────────────────────────────────────────────
st.set_page_config(
    page_title="AgroTrack · Simulación M/M/1/N",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Estilos CSS personalizados ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Fuente global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Fondo oscuro premium ── */
    .stApp {
        background: linear-gradient(160deg, #0f1117 0%, #1a1d2e 50%, #0f1117 100%);
    }

    /* ── Tarjetas KPI ── */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(30,34,55,0.85) 0%, rgba(22,25,40,0.95) 100%);
        border: 1px solid rgba(99,179,237,0.18);
        border-radius: 14px;
        padding: 18px 22px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 32px rgba(99,179,237,0.15), inset 0 1px 0 rgba(255,255,255,0.06);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-weight: 600;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #e2e8f0 !important;
        font-weight: 700;
        font-size: 1.9rem;
    }
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        font-weight: 600;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111827 0%, #0d1117 100%);
        border-right: 1px solid rgba(99,179,237,0.12);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #63b3ed !important;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(15,17,23,0.5);
        border-radius: 12px;
        padding: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
        color: white !important;
    }

    /* ── Expander ── */
    .streamlit-expanderHeader {
        background: rgba(30,34,55,0.6);
        border-radius: 10px;
        font-weight: 600;
    }

    /* ── Botón de descarga ── */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #059669 0%, #10b981 100%);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 10px 24px;
        transition: all 0.2s ease;
    }
    .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #047857 0%, #059669 100%);
        transform: translateY(-1px);
        box-shadow: 0 4px 16px rgba(16,185,129,0.3);
    }

    /* ── Divider sutil ── */
    hr { border-color: rgba(99,179,237,0.12) !important; }

    /* ── Header banner ── */
    .hero-banner {
        background: linear-gradient(135deg, rgba(37,99,235,0.12) 0%, rgba(124,58,237,0.10) 50%, rgba(5,150,105,0.10) 100%);
        border: 1px solid rgba(99,179,237,0.15);
        border-radius: 16px;
        padding: 28px 32px;
        margin-bottom: 24px;
    }
    .hero-banner h1 {
        background: linear-gradient(135deg, #63b3ed, #a78bfa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 4px;
    }
    .hero-banner p {
        color: #94a3b8;
        font-size: 1.05rem;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════════
# SECCIÓN 1 — MODELO TEÓRICO M/M/1/N
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ResultadosTeoricos:
    """Almacena los resultados del modelo analítico M/M/1/N."""
    rho: float = 0.0          # Intensidad de tráfico (λ/μ)
    P: List[float] = field(default_factory=list)  # Distribución de probabilidades P_n
    P0: float = 0.0           # Probabilidad de sistema vacío
    PN: float = 0.0           # Probabilidad de sistema lleno (bloqueo)
    lambda_ef: float = 0.0    # Tasa efectiva de llegada
    L: float = 0.0            # Longitud promedio del sistema
    Lq: float = 0.0           # Longitud promedio de la cola
    W: float = 0.0            # Tiempo promedio en el sistema
    Wq: float = 0.0           # Tiempo promedio de espera en cola


def calcular_modelo_teorico(lam: float, mu: float, N: int) -> ResultadosTeoricos:
    """
    Calcula las métricas analíticas exactas del modelo M/M/1/N.

    Parámetros:
        lam : Tasa de llegada (λ) en animales/minuto.
        mu  : Tasa de servicio (μ) en animales/minuto.
        N   : Capacidad máxima del sistema (manga).

    Retorna:
        ResultadosTeoricos con todas las métricas del modelo.
    """
    res = ResultadosTeoricos()
    res.rho = lam / mu  # ρ = λ / μ

    # ── Cálculo de P_0 (probabilidad de sistema vacío) ──
    try:
        if abs(res.rho - 1.0) < 1e-9:
            # Caso especial: ρ = 1 → P_0 = 1 / (N + 1)
            res.P0 = 1.0 / (N + 1)
            res.P = [res.P0] * (N + 1)
        else:
            # Caso general: P_0 = (1 - ρ) / (1 - ρ^(N+1))
            res.P0 = (1.0 - res.rho) / (1.0 - res.rho ** (N + 1))
            res.P = [res.P0 * (res.rho ** n) for n in range(N + 1)]
    except (ZeroDivisionError, OverflowError):
        # Fallback seguro para valores extremos
        res.P0 = 1.0 / (N + 1)
        res.P = [res.P0] * (N + 1)

    # ── Probabilidad de sistema lleno P_N ──
    res.PN = res.P[N] if len(res.P) > N else 0.0

    # ── Tasa efectiva de llegada ──
    res.lambda_ef = lam * (1.0 - res.PN)

    # ── Longitud promedio del sistema (L) ──
    try:
        if abs(res.rho - 1.0) < 1e-9:
            res.L = N / 2.0
        else:
            numerador = res.rho * (1.0 - (N + 1) * res.rho**N + N * res.rho**(N + 1))
            denominador = (1.0 - res.rho) * (1.0 - res.rho**(N + 1))
            res.L = numerador / denominador
    except (ZeroDivisionError, OverflowError):
        res.L = N / 2.0

    # ── Longitud promedio de la cola (Lq = L - (1 - P_0)) ──
    res.Lq = max(0.0, res.L - (1.0 - res.P0))

    # ── Tiempos promedio (Little: W = L / λ_ef, Wq = Lq / λ_ef) ──
    if res.lambda_ef > 1e-9:
        res.W = res.L / res.lambda_ef
        res.Wq = res.Lq / res.lambda_ef
    else:
        res.W = 0.0
        res.Wq = 0.0

    return res


# ═══════════════════════════════════════════════════════════════════════════════
# SECCIÓN 2 — MOTOR DE SIMULACIÓN POR EVENTOS DISCRETOS (SimPy)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class RegistroBovino:
    """Registro completo de un bovino que pasa por la manga."""
    id: int
    tiempo_llegada: float
    tiempo_inicio_atencion: float = -1.0
    tiempo_fin_atencion: float = -1.0
    tiempo_en_cola: float = 0.0
    estado: str = "Rechazado"     # "Atendido" o "Rechazado"
    tipo_registro: str = "Alta Simple"  # "Alta Simple" o "Registro Complejo"


def ejecutar_simulacion(
    lam: float,
    mu: float,
    N: int,
    T: float,
    prob_complejo: float,
    semilla: int = 42,
) -> Tuple[List[RegistroBovino], List[Tuple[float, int]]]:
    """
    Ejecuta la simulación M/M/1/N con SimPy.

    Parámetros:
        lam           : Tasa de llegada (λ).
        mu            : Tasa de servicio base (μ).
        N             : Capacidad máxima de la manga.
        T             : Tiempo total de simulación (minutos).
        prob_complejo : Probabilidad [0,1] de que un bovino requiera registro complejo.
        semilla       : Semilla para reproducibilidad.

    Retorna:
        (registros, historial_cola) — lista de RegistroBovino y serie temporal de la cola.
    """
    rng = random.Random(semilla)
    np_rng = np.random.default_rng(semilla)

    registros: List[RegistroBovino] = []
    historial_cola: List[Tuple[float, int]] = []  # (tiempo, longitud_cola)
    en_sistema: List[int] = []  # IDs actualmente en el sistema (cola + servidor)
    bovino_id_counter = [0]

    def proceso_bovino(env: simpy.Environment, servidor: simpy.Resource, bovino: RegistroBovino):
        """Proceso individual de un bovino dentro de la simulación."""
        # Verificar capacidad del sistema (cola + servidor ≤ N)
        ocupacion_actual = len(servidor.users) + len(servidor.queue)
        if ocupacion_actual >= N:
            # ── RECHAZO: manga llena ──
            bovino.estado = "Rechazado"
            registros.append(bovino)
            historial_cola.append((env.now, len(servidor.queue)))
            return

        # ── ADMISIÓN: el bovino ingresa al sistema ──
        en_sistema.append(bovino.id)
        historial_cola.append((env.now, len(servidor.queue)))

        with servidor.request() as req:
            yield req  # Esperar turno en la cola

            bovino.tiempo_inicio_atencion = env.now
            bovino.tiempo_en_cola = bovino.tiempo_inicio_atencion - bovino.tiempo_llegada
            historial_cola.append((env.now, len(servidor.queue)))

            # ── Determinar tipo de registro y tiempo de servicio ──
            es_complejo = rng.random() < prob_complejo
            if es_complejo:
                bovino.tipo_registro = "Registro Complejo"
                # Registro complejo: en promedio 2.5× más lento
                tiempo_servicio = np_rng.exponential(1.0 / mu * 2.5)
            else:
                bovino.tipo_registro = "Alta Simple"
                tiempo_servicio = np_rng.exponential(1.0 / mu)

            yield env.timeout(max(tiempo_servicio, 0.001))  # Evitar timeout de 0

            bovino.tiempo_fin_atencion = env.now
            bovino.estado = "Atendido"
            registros.append(bovino)

            if bovino.id in en_sistema:
                en_sistema.remove(bovino.id)
            historial_cola.append((env.now, len(servidor.queue)))

    def generador_llegadas(env: simpy.Environment, servidor: simpy.Resource):
        """Genera llegadas de bovinos según un proceso de Poisson."""
        while True:
            # Tiempo entre llegadas ~ Exponencial(1/λ)
            inter_arribo = np_rng.exponential(1.0 / lam)
            yield env.timeout(inter_arribo)

            if env.now > T:
                break

            bovino_id_counter[0] += 1
            bovino = RegistroBovino(
                id=bovino_id_counter[0],
                tiempo_llegada=env.now,
            )
            env.process(proceso_bovino(env, servidor, bovino))

    # ── Configurar y ejecutar entorno SimPy ──
    env = simpy.Environment()
    servidor = simpy.Resource(env, capacity=1)  # 1 operador + AgroTrack
    env.process(generador_llegadas(env, servidor))
    env.run(until=T + 50)  # Margen para que terminen los procesos en curso

    # Agregar punto final al historial para graficar
    if historial_cola:
        historial_cola.append((T, historial_cola[-1][1]))

    return registros, historial_cola


# ═══════════════════════════════════════════════════════════════════════════════
# SECCIÓN 3 — INTERFAZ DE USUARIO (STREAMLIT)
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Punto de entrada principal de la aplicación Streamlit."""

    # ── Banner principal ──
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🐄 AgroTrack — Simulación M/M/1/N</h1>
            <p>
                📊 Admisión y Control Sanitario en Manga Automática &nbsp;·&nbsp;
                Modelización y Simulación de Sistemas
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # PANEL LATERAL — Parámetros de Control
    # ══════════════════════════════════════════════════════════════════════════
    with st.sidebar:
        st.markdown("## ⚙️ Parámetros de Simulación")
        st.markdown("---")

        st.markdown("### 🐄 Llegadas y Servicio")
        lam = st.slider(
            "Tasa de llegada (λ) — animales/min",
            min_value=0.5, max_value=4.0, value=1.5, step=0.1,
            help="Frecuencia promedio con la que los bovinos llegan al embudo de la manga."
        )
        mu = st.slider(
            "Tasa de servicio (μ) — animales/min",
            min_value=0.5, max_value=5.0, value=2.0, step=0.1,
            help="Velocidad promedio del operador + AgroTrack para registrar un bovino (alta simple)."
        )

        st.markdown("### 🚜 Capacidad y Tiempo")
        N = st.number_input(
            "Capacidad máxima de la manga (N)",
            min_value=1, max_value=20, value=10, step=1,
            help="Cantidad máxima de animales simultáneamente en la manga (cola + servidor)."
        )
        T = st.slider(
            "Tiempo total de simulación (min)",
            min_value=10, max_value=180, value=60, step=5,
            help="Duración de la jornada de trabajo simulada."
        )

        st.markdown("### 💉 Registros Complejos")
        prob_complejo = st.slider(
            "Probabilidad de registro complejo (%)",
            min_value=0, max_value=50, value=20, step=1,
            help="Porcentaje de bovinos que requieren diagnóstico clínico, vacuna/fármaco y cálculo de días de carencia."
        )

        st.markdown("---")
        st.markdown("### 🎲 Reproducibilidad")
        semilla = st.number_input(
            "Semilla aleatoria",
            min_value=1, max_value=99999, value=42, step=1,
            help="Cambiar la semilla genera una corrida diferente manteniendo los mismos parámetros."
        )

        st.markdown("---")
        st.markdown(
            """
            <div style="text-align:center; color:#64748b; font-size:0.78rem; padding:8px 0;">
                <b>AgroTrack</b> v1.0<br>
                Modelización y Simulación<br>
                🐄 M/M/1/N · SimPy · Matplotlib
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # EJECUCIÓN — Modelo Teórico + Simulación
    # ══════════════════════════════════════════════════════════════════════════
    prob_complejo_dec = prob_complejo / 100.0

    # Calcular modelo teórico
    teorico = calcular_modelo_teorico(lam, mu, N)

    # Ejecutar simulación SimPy
    registros, historial_cola = ejecutar_simulacion(
        lam=lam, mu=mu, N=N, T=T,
        prob_complejo=prob_complejo_dec,
        semilla=int(semilla),
    )

    # Construir DataFrame de resultados
    df = pd.DataFrame([
        {
            "ID Bovino": f"🐄 #{r.id:04d}",
            "Llegada (min)": round(r.tiempo_llegada, 2),
            "Inicio Atención (min)": round(r.tiempo_inicio_atencion, 2) if r.tiempo_inicio_atencion >= 0 else "—",
            "Fin Atención (min)": round(r.tiempo_fin_atencion, 2) if r.tiempo_fin_atencion >= 0 else "—",
            "Espera en Cola (min)": round(r.tiempo_en_cola, 2),
            "Estado": r.estado,
            "Tipo Registro": r.tipo_registro,
        }
        for r in registros
    ])

    # DataFrame limpio para exportación CSV
    df_export = pd.DataFrame([
        {
            "ID": r.id,
            "Llegada": round(r.tiempo_llegada, 4),
            "Inicio_Atencion": round(r.tiempo_inicio_atencion, 4) if r.tiempo_inicio_atencion >= 0 else None,
            "Fin_Atencion": round(r.tiempo_fin_atencion, 4) if r.tiempo_fin_atencion >= 0 else None,
            "Espera_Cola": round(r.tiempo_en_cola, 4),
            "Estado": r.estado,
            "Tipo_Registro": r.tipo_registro,
        }
        for r in registros
    ])

    # ── Métricas simuladas ──
    atendidos = [r for r in registros if r.estado == "Atendido"]
    rechazados = [r for r in registros if r.estado == "Rechazado"]
    total_atendidos = len(atendidos)
    total_rechazados = len(rechazados)
    total_bovinos = len(registros)

    esperas = [r.tiempo_en_cola for r in atendidos]
    wq_sim = np.mean(esperas) if esperas else 0.0

    # Factor de utilización simulado
    tiempo_ocupado = sum(
        (r.tiempo_fin_atencion - r.tiempo_inicio_atencion)
        for r in atendidos
        if r.tiempo_fin_atencion > 0 and r.tiempo_inicio_atencion >= 0
    )
    rho_sim = min(tiempo_ocupado / T, 1.0) if T > 0 else 0.0

    # ══════════════════════════════════════════════════════════════════════════
    # LAYOUT PRINCIPAL — Dashboard
    # ══════════════════════════════════════════════════════════════════════════

    # ── Pestañas principales ──
    tab_dashboard, tab_teorico, tab_datos = st.tabs([
        "📊 Dashboard de Simulación",
        "📐 Modelo Teórico M/M/1/N",
        "📋 Datos y Exportación",
    ])

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 1: DASHBOARD
    # ─────────────────────────────────────────────────────────────────────────
    with tab_dashboard:

        # ── KPIs en columnas ──
        st.markdown("### ⚡ Métricas Clave de la Simulación")

        c1, c2, c3, c4, c5 = st.columns(5)

        with c1:
            st.metric(
                label="🐄 Total Procesados",
                value=f"{total_atendidos}",
                delta=f"de {total_bovinos} llegados",
            )
        with c2:
            st.metric(
                label="🚫 Rechazados (Manga Llena)",
                value=f"{total_rechazados}",
                delta=f"{(total_rechazados / total_bovinos * 100):.1f}%" if total_bovinos > 0 else "0%",
                delta_color="inverse",
            )
        with c3:
            st.metric(
                label="⏱️ Espera Promedio (Sim.)",
                value=f"{wq_sim:.2f} min",
                delta=f"Teórico: {teorico.Wq:.2f} min",
                delta_color="off",
            )
        with c4:
            st.metric(
                label="📈 Utilización Operador (ρ)",
                value=f"{rho_sim:.1%}",
                delta=f"Teórico: {teorico.rho:.2f}",
                delta_color="off",
            )
        with c5:
            st.metric(
                label="📦 λ Efectiva (Sim.)",
                value=f"{(total_atendidos / T):.2f}/min" if T > 0 else "—",
                delta=f"Teórica: {teorico.lambda_ef:.2f}/min",
                delta_color="off",
            )

        st.markdown("---")

        # ── Gráfico 2: Evolución temporal de la longitud de la cola (Matplotlib) ──
        st.markdown("### 📈 Evolución Temporal de la Longitud de la Cola")

        if historial_cola:
            df_cola = pd.DataFrame(historial_cola, columns=["Tiempo (min)", "Longitud Cola"])
            
            fig2, ax2 = plt.subplots(figsize=(10, 4))
            ax2.plot(df_cola["Tiempo (min)"], df_cola["Longitud Cola"], color="#3498db", drawstyle='steps-post', linewidth=2, label="Cola Actual")
            ax2.axhline(y=N, color="r", linestyle="--", linewidth=2, label="Límite Físico N")
            
            # Formateo del gráfico
            ax2.set_title("Evolución de la Cola a lo largo de la Jornada", fontsize=14, pad=15)
            ax2.set_xlabel("Tiempo (minutos)", fontsize=12)
            ax2.set_ylabel("Animales en Cola", fontsize=12)
            ax2.grid(True, alpha=0.3, linestyle='--')
            ax2.legend(loc="upper right", frameon=True, framealpha=0.7)
            
            # Remover los bordes top y right
            sns.despine(fig=fig2)
            fig2.patch.set_alpha(0.0) # Fondo transparente
            ax2.patch.set_alpha(0.0)
            
            st.pyplot(fig2)
        else:
            st.info("No se generaron datos de cola. Intenta aumentar el tiempo de simulación.")

        st.markdown("---")

        # ── Gráfico 1: Tiempos de espera por animal (Bar Chart) (Matplotlib) ──
        st.markdown("### 🕐 Tiempo de Espera por Animal (Espera)")

        if atendidos:
            # Ordenar por tiempo de llegada
            atendidos_sorted = sorted(atendidos, key=lambda r: r.tiempo_llegada)

            animal_ids = [f"#{r.id}" for r in atendidos_sorted]
            esperas_vals = [r.tiempo_en_cola for r in atendidos_sorted]
            
            # Colores: Verde para Alta Simple, Rojo para Registro Complejo
            colores_barras = [
                "#2ecc71" if r.tipo_registro == "Alta Simple" else "#e74c3c" 
                for r in atendidos_sorted
            ]

            fig1, ax1 = plt.subplots(figsize=(10, 5))
            barras = ax1.bar(animal_ids, esperas_vals, color=colores_barras)
            
            ax1.set_title("Tiempo de Espera en Cola por Bovino Atendido", fontsize=14, pad=15)
            ax1.set_xlabel("Animal", fontsize=12)
            ax1.set_ylabel("Tiempo de Espera (min)", fontsize=12)
            ax1.grid(axis='y', alpha=0.3, linestyle='--')
            
            # Rotar etiquetas si hay muchos animales
            if len(animal_ids) > 20:
                ax1.set_xticks(ax1.get_xticks()[::max(1, len(animal_ids)//20)])
                plt.xticks(rotation=45, ha='right')
            else:
                plt.xticks(rotation=45, ha='right')
                
            # Leyenda manual
            import matplotlib.patches as mpatches
            patch_simple = mpatches.Patch(color='#2ecc71', label='Alta Simple')
            patch_complejo = mpatches.Patch(color='#e74c3c', label='Registro Sanitario Complejo')
            ax1.legend(handles=[patch_simple, patch_complejo], loc="upper right", frameon=True, framealpha=0.7)
            
            # Remover los bordes top y right
            sns.despine(fig=fig1)
            fig1.patch.set_alpha(0.0) # Fondo transparente
            ax1.patch.set_alpha(0.0)

            st.pyplot(fig1)
        else:
            st.warning("No se atendió ningún bovino. Verifica los parámetros.")

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 2: MODELO TEÓRICO
    # ─────────────────────────────────────────────────────────────────────────
    with tab_teorico:
        st.markdown("### 📐 Análisis del Modelo Teórico M/M/1/N")
        st.markdown(
            "Resultados analíticos exactos basados en las fórmulas de la teoría de colas "
            "para un sistema con **llegadas Poisson**, **servicio Exponencial**, "
            "**1 servidor** y **capacidad finita N**."
        )

        st.markdown("---")

        # ── Fórmulas y valores ──
        col_f1, col_f2 = st.columns(2)

        with col_f1:
            st.markdown("#### 🔢 Parámetros de Entrada")
            st.latex(r"\lambda = " + f"{lam}" + r"\;\text{{animales/min}}")
            st.latex(r"\mu = " + f"{mu}" + r"\;\text{{animales/min}}")
            st.latex(r"N = " + f"{N}")
            st.latex(r"\rho = \frac{{\lambda}}{{\mu}} = " + f"{teorico.rho:.4f}")

            st.markdown("---")

            st.markdown("#### 📊 Distribución de Probabilidades $P_n$")

            # Tabla de distribución Pn
            df_pn = pd.DataFrame({
                "n (animales en sistema)": list(range(N + 1)),
                "P_n": [f"{p:.6f}" for p in teorico.P],
                "P_n (%)": [f"{p * 100:.3f}%" for p in teorico.P],
            })
            st.dataframe(df_pn, use_container_width=True, hide_index=True)

        with col_f2:
            st.markdown("#### 📈 Métricas Calculadas")

            # Tarjetas con las métricas teóricas
            met_t1, met_t2 = st.columns(2)
            with met_t1:
                st.metric("P₀ (Sistema vacío)", f"{teorico.P0:.4f}")
                st.metric("L (Long. sistema)", f"{teorico.L:.4f}")
                st.metric("W (Tiempo en sistema)", f"{teorico.W:.4f} min")
            with met_t2:
                st.metric("Pₙ (Sistema lleno)", f"{teorico.PN:.4f}")
                st.metric("Lq (Long. cola)", f"{teorico.Lq:.4f}")
                st.metric("Wq (Espera en cola)", f"{teorico.Wq:.4f} min")

            st.markdown("---")

            st.metric("λ efectiva", f"{teorico.lambda_ef:.4f} animales/min")

            st.markdown("---")

            st.markdown("#### ⚖️ Comparación Simulación vs. Teoría")

            df_comp = pd.DataFrame({
                "Métrica": [
                    "Wq (Espera promedio en cola)",
                    "ρ (Utilización del servidor)",
                    "Tasa de rechazo (P_N)",
                    "λ efectiva",
                ],
                "Valor Teórico": [
                    f"{teorico.Wq:.4f} min",
                    f"{teorico.rho:.4f}",
                    f"{teorico.PN:.4f}",
                    f"{teorico.lambda_ef:.4f}/min",
                ],
                "Valor Simulado": [
                    f"{wq_sim:.4f} min",
                    f"{rho_sim:.4f}",
                    f"{(total_rechazados / total_bovinos):.4f}" if total_bovinos > 0 else "0.0000",
                    f"{(total_atendidos / T):.4f}/min" if T > 0 else "—",
                ],
            })

            st.dataframe(df_comp, use_container_width=True, hide_index=True)

        st.markdown("---")

        # ── Gráfico de distribución de probabilidades (Matplotlib) ──
        st.markdown("#### 📊 Distribución de Probabilidades del Sistema ($P_n$)")

        fig_pn, ax_pn = plt.subplots(figsize=(10, 4))
        n_vals = list(range(N + 1))
        ax_pn.bar(n_vals, teorico.P, color="#63b3ed", edgecolor="#63b3ed80")
        ax_pn.set_title("Probabilidad de 'n' animales en el sistema", fontsize=14, pad=15)
        ax_pn.set_xlabel("n (animales en el sistema)", fontsize=12)
        ax_pn.set_ylabel("Probabilidad P(n)", fontsize=12)
        ax_pn.set_xticks(n_vals)
        ax_pn.grid(axis='y', alpha=0.3, linestyle='--')
        
        sns.despine(fig=fig_pn)
        fig_pn.patch.set_alpha(0.0)
        ax_pn.patch.set_alpha(0.0)
        
        st.pyplot(fig_pn)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 3: DATOS Y EXPORTACIÓN
    # ─────────────────────────────────────────────────────────────────────────
    with tab_datos:
        st.markdown("### 📋 Registro Detallado de la Simulación")

        if not df.empty:
            # ── Filtros rápidos ──
            col_filt1, col_filt2, _ = st.columns([1, 1, 2])
            with col_filt1:
                filtro_estado = st.multiselect(
                    "Filtrar por estado",
                    options=["Atendido", "Rechazado"],
                    default=["Atendido", "Rechazado"],
                )
            with col_filt2:
                filtro_tipo = st.multiselect(
                    "Filtrar por tipo",
                    options=["Alta Simple", "Registro Complejo"],
                    default=["Alta Simple", "Registro Complejo"],
                )

            # Aplicar filtros
            df_filtrado = df[
                (df["Estado"].isin(filtro_estado))
                & (df["Tipo Registro"].isin(filtro_tipo))
            ]

            st.markdown(f"**Mostrando {len(df_filtrado)} de {len(df)} registros**")

            with st.expander("🗂️ Ver tabla completa de eventos", expanded=True):
                st.dataframe(
                    df_filtrado,
                    use_container_width=True,
                    hide_index=True,
                    height=min(len(df_filtrado) * 35 + 50, 600),
                )

            st.markdown("---")

            # ── Botón de descarga CSV ──
            csv = df_export.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️  Descargar CSV de la simulación",
                data=csv,
                file_name=f"agrotrack_simulacion_l{lam}_m{mu}_N{N}_T{T}.csv",
                mime="text/csv",
            )

            # ── Resumen estadístico ──
            with st.expander("📊 Resumen estadístico de tiempos de espera"):
                if esperas:
                    df_desc = pd.Series(esperas).describe()
                    st.dataframe(
                        pd.DataFrame({
                            "Estadístico": df_desc.index,
                            "Valor (min)": [f"{v:.4f}" for v in df_desc.values],
                        }),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No hay datos de espera para mostrar.")
        else:
            st.warning("La simulación no generó registros. Verifica los parámetros.")

    # ── Footer ──
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align:center; padding:16px 0; color:#64748b; font-size:0.82rem;">
            <b>🐄 AgroTrack</b> · Simulación de Colas M/M/1/N ·
            Modelización y Simulación de Sistemas<br>
            Python · Streamlit · SimPy · Pandas · Matplotlib
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─── Ejecución ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
