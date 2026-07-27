import streamlit as st
import requests
import pandas as pd
from datetime import datetime
import io

# Configuración de página
st.set_page_config(
    page_title="Sistema de Prediccion Logistica",
    page_icon="D",
    layout="wide"
)

# Estilo personalizado para modo oscuro y métricas
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    div[data-testid="stMetric"] {
        background-color: #1f2937;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #374151;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    div[data-testid="stMetricLabel"] > div { color: #9ca3af !important; }
    div[data-testid="stMetricValue"] > div { color: #ffffff !important; }
    </style>
    """, unsafe_allow_html=True)

st.title("Sistema de Predicción de Entregas")
st.caption("Panel de control analítico para la estimación de tiempos de transporte con procesamiento ETL.")

# Inicializar session_state para almacenar resultados
if 'resultado_excel' not in st.session_state:
    st.session_state.resultado_excel = None

# =========================
# CONFIGURACIÓN DE NAVEGACIÓN
# =========================
tabs = st.tabs(["Carga Masiva (Excel)", "Consulta Individual"])

# =========================================================
# TAB 1: CARGA MASIVA (PROCESAMIENTO EXCEL + ETL)
# =========================================================
with tabs[0]:
    st.subheader("Análisis de Pedidos por Lote")
    archivo_excel = st.file_uploader("Suba el archivo de despacho (.xlsx)", type=["xlsx"])

    if archivo_excel is not None:
        if st.button("Procesar Archivo Masivo", type="primary"):
            try:
                # Preparar el archivo para enviarlo a FastAPI
                files = {"file": (archivo_excel.name, archivo_excel.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
                
                with st.spinner("Ejecutando ETL y generando predicciones..."):
                    res = requests.post("http://localhost:8000/predecir_excel", files=files, timeout=30)
                
                if res.status_code == 200:
                    resultado = res.json()
                    # Guardar en session_state para evitar re-renders
                    st.session_state.resultado_excel = resultado
                    st.success("Archivo procesado exitosamente")
            except Exception as e:
                st.error(f"No se pudo establecer conexión con la API: {e}")
        
        # Mostrar resultados desde session_state
        if st.session_state.resultado_excel is not None:
            resultado = st.session_state.resultado_excel
            df_final = pd.DataFrame(resultado["data"])

            # Métricas Generales (Sincronizadas con api.py)
            m1, m2, m3 = st.columns(3)
            # Usamos 'total_pedidos_procesados' que es el nombre que pusimos en la API
            m1.metric("Total Pedidos (Post-ETL)", resultado["total_pedidos_procesados"])
            m2.metric("Pedidos con Riesgo de Retraso", resultado["pedidos_con_retraso"], delta=resultado["pedidos_con_retraso"], delta_color="inverse")
            m3.metric("Confianza Promedio de Retraso", f"{resultado.get('confianza_promedio', 0):.1f}%")

            # Separación de Datos: Cali vs Resto
            df_cali = df_final[df_final['Ciudad'].str.contains("CALI", case=False, na=False)]
            df_resto = df_final[~df_final['Ciudad'].str.contains("CALI", case=False, na=False)]

            # Función para mostrar tablas ordenadas de mayor a menor demora
            def mostrar_tabla_ordenada(df, titulo):
                st.write(f"### {titulo}")
                if not df.empty:
                    # 1. Ordenar por Certeza de Retraso (mayor primero)
                    df_sorted = df.sort_values(by="confianza_retraso", ascending=False)
                    
                    # 2. Seleccionar columnas clave para la vista del usuario
                    columnas_mostrar = ["Ciudad", "Transportador", "tiempo_estimado_horas", "limite_horas", "retraso_horas", "confianza_retraso", "estado"]
                    df_display = df_sorted[columnas_mostrar].copy()
                    
                    # Renombrar columnas para mejor visualización
                    df_display.columns = ["Ciudad", "Transportador", "Tiempo Est. (h)", "Límite (h)", "Retraso (h)", "Certeza (%)", "Estado"]
                    
                    # 3. Estilo condicional para resaltar retrasos y confianza
                    def resaltar_retraso(val):
                        color = '#ef4444' if val == "CON RETRASO" else '#10b981'
                        return f'color: {color}; font-weight: bold'

                    def resaltar_confianza(val):
                        try:
                            if val == '-':
                                return ''
                            num_val = float(str(val).rstrip('%'))
                            if num_val >= 75:
                                return 'color: #10b981; font-weight: bold'   # solo texto rojo
                            elif num_val >= 50:
                                return 'color: #f59e0b; font-weight: bold'   # solo texto naranja
                            else:
                                return 'color: #ef4444; font-weight: bold'   # solo texto verde
                        except:
                            return ''

                    # Aplicar formato de porcentaje a la columna de certeza ANTES de aplicar estilos
                    df_display['Certeza (%)'] = df_display.apply(
                        lambda row: f"{float(row['Certeza (%)']):.1f}%" if row['Estado'] == 'CON RETRASO' else '-',
                        axis=1
                    )
                    
                    # Aplicar estilos
                    styled_df = df_display.style.map(resaltar_retraso, subset=['Estado'])
                    styled_df = styled_df.map(resaltar_confianza, subset=['Certeza (%)'])
                    
                    st.dataframe(
                        styled_df,
                        use_container_width=True
                    )
                else:
                    st.info("No se encontraron registros para esta categoría tras el filtrado ETL.")


            # ============================================
            # MOSTRAR TABLAS POR CIUDAD
            # ============================================
            col_a, col_b = st.columns(2)

            with col_a:
                mostrar_tabla_ordenada(df_cali, "Cali (Límite 24h)")

            with col_b:
                mostrar_tabla_ordenada(df_resto, "Otras Ciudades (Límite 48h)")

# =========================================================
# TAB 2: CONSULTA INDIVIDUAL
# =========================================================
with tabs[1]:
    st.subheader("Simulacion de Pedido Unico")
    
    ZONAS = ['580', '584', '586', '594', '600', '601', '603', '951', 'V02']
    CIUDADES = ['ANDALUCIA (VALLE)', 'BOGOTA (CUNDINAMARCA)', 'CALI (VALLE)', 'YUMBO (VALLE)', 'JAMUNDI (VALLE)', 'SANTANDER DE QUILICHAO (CAUCA)']
    TRANSPORTADORES = ['ABD123', 'BDA446', 'CBL490', 'CBZ922', 'CEN356', 'CFG119']
    DIAS_SEMANA = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
    MESES = ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio', 'Julio', 'Agosto', 'Septiembre', 'Octubre', 'Noviembre', 'Diciembre']

    col1, col2 = st.columns([2, 1])
    with col1:
        ciudad_sel = st.selectbox("Ciudad de destino", CIUDADES)
        trans_sel = st.selectbox("Placa / Transportador", TRANSPORTADORES)
        # Mostrar zona solo si es Cali
        zona_sel = st.selectbox("Zona logística", ZONAS) if "CALI" in ciudad_sel.upper() else None
    
    with col2:
        now = datetime.now()
        st.metric("Hora de Análisis", f"{now.hour}:00")
        st.metric("Día Detectado", DIAS_SEMANA[now.weekday()])

    if st.button("Analizar Pedido Individual", use_container_width=True, type="primary"):
        data = {
            "zona": zona_sel, 
            "ciudad": ciudad_sel, 
            "transportador": trans_sel,
            "hora_recibo": now.hour, 
            "dia_semana": now.weekday(), 
            "mes": now.month
        }
        
        try:
            res = requests.post("http://localhost:8000/predecir", json=data, timeout=120)
            if res.status_code == 200:
                r = res.json()
                
                if r["estado"] == "CON RETRASO":
                    st.error(f"Resultado: {r['estado']}")
                else:
                    st.success(f"Resultado: {r['estado']}")
                
                c_res1, c_res2, c_res3, c_res4 = st.columns(4)
                c_res1.metric("Tiempo Est.", f"{r['tiempo_estimado_horas']}h")
                c_res2.metric("Retraso", f"{r['retraso_horas']}h", delta=r['retraso_horas'], delta_color="inverse")
                c_res3.metric("Límite", f"{r['limite_horas']}h")
                
                # Mostrar confianza SOLO si hay retraso
                if r["estado"] == "CON RETRASO":
                    certeza = r.get('confianza_retraso', 0)
                    if certeza >= 75:
                        certeza_color = "🟢"
                        certeza_msg = "Muy alta"
                    elif certeza >= 50:
                        certeza_color = "🟠"
                        certeza_msg = "Alta"
                    else:
                        certeza_color = "🔴"
                        certeza_msg = "Baja"
                    
                    c_res4.metric("Certeza de Retraso", f"{certeza:.1f}%", f"{certeza_color} {certeza_msg}")
                    st.info(f"📊 El modelo predice que este pedido tiene un {certeza:.1f}% de probabilidad de llegar con retraso.")
                else:
                    c_res4.metric("Certeza de Retraso", "-", "✓ A tiempo")
            else:
                st.warning("No se pudo obtener la predicción individual. Verifique que la API esté corriendo.")
        except Exception as e:
            st.error(f"Error de conexión: {e}")
