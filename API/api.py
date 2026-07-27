from fastapi import FastAPI, UploadFile, File, HTTPException
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
import io

app = FastAPI(title="API Predicción Retrasos - Procesamiento Masivo")

# 🔹 Cargar modelos
modelo_xgb_path = Path(__file__).parent.parent / "Modelos/modelo_entrenado/xgb_regression_model.pkl"
modelo_lr_path = Path(__file__).parent.parent / "Modelos/modelo_entrenado/logistic_regression_threshold.pkl"

with open(modelo_xgb_path, "rb") as f:
    model_xgb = pickle.load(f)

# Cargar modelo de regresión logística con threshold
try:
    with open(modelo_lr_path, "rb") as f:
        modelo_lr_data = pickle.load(f)
        model_lr = modelo_lr_data['model']
        scaler_lr = modelo_lr_data['scaler']
        le_estado_lr = modelo_lr_data['le_estado']
        threshold_lr = modelo_lr_data['threshold']
        le_zona_lr = modelo_lr_data['le_zona']
        be_barrio_lr = modelo_lr_data['be_barrio']
        te_ciudad_lr = modelo_lr_data['te_ciudad']
except FileNotFoundError:
    print("⚠️ Advertencia: Modelo de Regresión Logística no encontrado. Usando solo XGBoost.")
    model_lr = None

# 🔹 Columnas esperadas por el modelo XGBoost
COLUMNAS_MODELO = model_xgb.feature_names_in_

# 🔹 Lista de columnas a eliminar según el ETL.ipynb
COLUMNAS_PARA_BORRAR = [
    "Despacho", "Cod. trans", "Código", "Identificación", "Nombres", "Fecha pedido",
    "Fecha facturado", "Hora facturado", "Fecha embalado", "Hora embalado", 
    "Fecha despachado", "Estado", "Dias entregado", "Cajas", "Corte", 
    "Placa vehiculo", "Regional", "Line pick", "Fecha masivo", "Track", "Novedad", "Entregado", "Anotación", "Transportista", 
    "Tipo Docu", "Nro visita"
]

def aplicar_etl(df: pd.DataFrame):
    """Limpia y transforma el DataFrame siguiendo la lógica de ETL.ipynb."""
    # 1. Renombrar si existe la columna duplicada de estado
    if 'Estado.1' in df.columns:
        df.rename(columns={'Estado.1': 'Estado'}, inplace=True)

    # 2. Borrar columnas innecesarias
    df = df.drop(columns=[c for c in COLUMNAS_PARA_BORRAR if c in df.columns])
    
    # 3. Eliminar valores nulos
    df = df.dropna()

    # 4. Normalización de texto (Estado y Ciudad)
    if 'Estado' in df.columns:
        df["Estado"] = df["Estado"].astype(str).str.upper().str.strip()
    if 'Ciudad' in df.columns:
        df["Ciudad"] = df["Ciudad"].astype(str).str.upper().str.strip()

    # 5. Conversión de fechas y cálculo de horas de entrega real (si las columnas existen)
    columnas_fecha = ["Fecha recibo LD", "Fecha reparto", "Fecha entrega"]
    for col in columnas_fecha:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    
    # Si tenemos fechas, filtramos por lógica de negocio (opcional para predicción, pero presente en tu ETL)
    if all(col in df.columns for col in ["Fecha entrega", "Fecha reparto"]):
        df["horas_entrega_real"] = (df["Fecha entrega"] - df["Fecha reparto"]).dt.total_seconds() / 3600
        # Filtrar horas negativas
        df = df[df["horas_entrega_real"] >= 0].copy()

        # 6. Eliminación de Outliers (Método IQR)
        Q1 = df["horas_entrega_real"].quantile(0.25)
        Q3 = df["horas_entrega_real"].quantile(0.75)
        IQR = Q3 - Q1
        limite_superior = Q3 + 1.5 * IQR
        df = df[df["horas_entrega_real"] <= limite_superior].copy()
    
    return df

def transformar_y_predecir(df_original: pd.DataFrame):
    """Prepara los datos para el modelo XGBoost."""
    df_proc = df_original.copy()

    # Asegurar que existan las columnas de tiempo para el modelo si no vienen en el Excel
    # (El modelo usualmente requiere hora_recibo, dia_semana, mes)
    if "Fecha recibo LD" in df_proc.columns:
        df_proc['hora_recibo'] = df_proc['Fecha recibo LD'].dt.hour
        df_proc['dia_semana_recibo'] = df_proc['Fecha recibo LD'].dt.dayofweek
        df_proc['mes'] = df_proc['Fecha recibo LD'].dt.month

    # Manejo de Zona
    if 'Zona' not in df_proc.columns:
        df_proc['Zona_encoded'] = 9  # Valor por defecto 'SIN_ZONA'

    # One-Hot Encoding masivo para Ciudad y Transportador
    df_final = pd.get_dummies(df_proc, columns=['Ciudad', 'Transportador'])
    
    # Alinear con las columnas que el modelo conoce
    df_final = df_final.reindex(columns=COLUMNAS_MODELO, fill_value=0)
    
    return model_xgb.predict(df_final)

def obtener_confianza_retraso(df_original: pd.DataFrame):
    """Obtiene la probabilidad de retraso usando Regresión Logística.
    Si falla, usa una estrategia fallback basada en el tiempo estimado."""
    if model_lr is None:
        return np.array([0.5] * len(df_original))
    
    df_proc = df_original.copy()
    
    # Preparar características similares al entrenamiento
    if "Fecha recibo LD" in df_proc.columns:
        df_proc['Recibo_DayOfWeek'] = df_proc['Fecha recibo LD'].dt.dayofweek
        df_proc['Recibo_Month'] = df_proc['Fecha recibo LD'].dt.month
        df_proc['Recibo_Day'] = df_proc['Fecha recibo LD'].dt.day
    
    try:
        # Verificar que las columnas requeridas existan
        columnas_requeridas = ['Transportador', 'Barrio', 'Ciudad', 'Zona']
        columnas_faltantes = [col for col in columnas_requeridas if col not in df_proc.columns]
        
        if columnas_faltantes:
            print(f"⚠️ Columnas faltantes para LR: {columnas_faltantes}")
            return np.array([50.0] * len(df_original))
        
        # One-Hot Encoding para Transportador
        transportador = pd.get_dummies(df_proc['Transportador'], prefix='Transportador', drop_first=True)
        
        # Target Encoding para Barrio - con manejo de valores desconocidos
        barrio = be_barrio_lr.transform(df_proc[['Barrio']])
        barrio.columns = ['Barrio_TargetEncoded']
        
        # Target Encoding para Ciudad
        ciudad = te_ciudad_lr.transform(df_proc[['Ciudad']])
        ciudad.columns = ['Ciudad_TargetEncoded']
        
        # Label Encoding para Zona
        zona = le_zona_lr.transform(df_proc['Zona']).reshape(-1, 1)
        
        # Construir matriz de features
        X_features = pd.concat([
            pd.DataFrame(zona, columns=['Zona']),
            barrio.reset_index(drop=True),
            ciudad.reset_index(drop=True),
            transportador.reset_index(drop=True),
            df_proc[['Recibo_DayOfWeek', 'Recibo_Month', 'Recibo_Day']].reset_index(drop=True)
        ], axis=1)
        
        # Normalizar (usando el scaler del entrenamiento)
        X_norm = scaler_lr.transform(X_features)
        
        # Obtener probabilidades de retraso (clase 1)
        probabilidades = model_lr.predict_proba(X_norm)[:, 1]
        
        return (probabilidades * 100).round(2)  # Retornar como porcentaje
        
    except Exception as e:
        print(f"❌ Error en obtener_confianza_retraso: {str(e)}")
        print(f"   Columnas disponibles: {df_proc.columns.tolist()}")
        # Fallback: usar estrategia alternativa basada en tiempo estimado
        return generar_confianza_fallback(df_proc)

def generar_confianza_fallback(df: pd.DataFrame):
    """Estrategia fallback: genera confianza basada en tiempo estimado vs límite."""
    confianzas = []
    for _, row in df.iterrows():
        ciudad = str(row.get('Ciudad', '')).upper()
        limite = 24 if "CALI" in ciudad else 48
        tiempo_est = float(row.get('tiempo_estimado_horas', 0))
        
        # Si excede el límite, calcular porcentaje de exceso
        if tiempo_est > limite:
            # Mapear exceso a confianza (0-100%)
            exceso_pct = min(100, ((tiempo_est - limite) / limite) * 100)
            confianza = min(95, 50 + exceso_pct)
        else:
            # Si está dentro del límite, baja probabilidad
            confianza = max(5, 50 - ((limite - tiempo_est) / limite) * 40)
        
        confianzas.append(round(confianza, 2))
    
    return np.array(confianzas)

def obtener_confianza_retraso_para_fila(row):
    """Obtiene la confianza de retraso para una fila individual."""
    try:
        # Crear un pequeño dataframe con una fila para procesarla
        df_temp = pd.DataFrame([row])
        confianza = obtener_confianza_retraso(df_temp)[0]
        return float(confianza)
    except Exception as e:
        print(f"Error al calcular confianza para fila: {str(e)}")
        # Fallback: usar estrategia basada en retraso horas
        if 'retraso_horas' in row and row['retraso_horas'] > 0:
            retraso = float(row['retraso_horas'])
            limite = float(row.get('limite_horas', 24))
            # Mapear retraso a confianza (más retraso = más confianza)
            confianza = min(95, 50 + (retraso / limite) * 45)
            return round(confianza, 2)
        return 0.0

@app.post("/predecir_excel")
async def predecir_excel(file: UploadFile = File(...)):
    if not file.filename.endswith(('.xlsx', '.xls')):
        raise HTTPException(status_code=400, detail="El archivo debe ser un Excel.")

    try:
        contents = await file.read()
        df = pd.read_excel(io.BytesIO(contents))

        # 1. Aplicar ETL completo (incluye limpieza de nulos y outliers)
        df = aplicar_etl(df)

        if df.empty:
            return {"error": "El archivo quedó vacío después del proceso de limpieza y filtrado de outliers."}

        # 2. Obtener predicciones de tiempo estimado (XGBoost)
        df['tiempo_estimado_horas'] = transformar_y_predecir(df)

        # 3. Lógica de filtros Ciudad (Cali 24h vs Resto 48h)
        def calcular_estado(row):
            ciudad = str(row['Ciudad']).upper()
            limite = 24 if "CALI" in ciudad else 48
            retraso = max(0, row['tiempo_estimado_horas'] - limite)
            return pd.Series([
                limite, 
                round(float(retraso), 2), 
                "A TIEMPO" if retraso == 0 else "CON RETRASO"
            ])

        df[['limite_horas', 'retraso_horas', 'estado']] = df.apply(calcular_estado, axis=1)

        # 4. Aplicar confianza SOLO a los que tienen retraso
        df['confianza_retraso'] = df.apply(
            lambda row: obtener_confianza_retraso_para_fila(row) if row['estado'] == "CON RETRASO" else 0.0,
            axis=1
        )

        # 5. Ordenar por confianza de retraso (mayor primero)
        # Primero los con retraso (ordenados por confianza), luego los a tiempo
        df = df.sort_values(by=['estado', 'confianza_retraso'], ascending=[False, False])

        # 6. Respuesta técnica limpia
        resultado = df.to_dict(orient="records")

        return {
            "total_pedidos_procesados": len(df),
            "pedidos_con_retraso": len(df[df['estado'] == "CON RETRASO"]),
            "confianza_promedio": float(df[df['estado'] == "CON RETRASO"]['confianza_retraso'].mean()) if len(df[df['estado'] == "CON RETRASO"]) > 0 else 0,
            "data": resultado
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en el proceso ETL/Predicción: {str(e)}")

@app.post("/predecir")
def predecir(data: dict):
    """Predicción individual con confianza de retraso."""
    try:
        # Crear DataFrame con una fila para el modelo LR
        df_pred = pd.DataFrame([{
            'Zona': data.get('zona', 'DESCONOCIDA'),
            'Barrio': data.get('barrio', 'DESCONOCIDA'),
            'Ciudad': data.get('ciudad', 'DESCONOCIDA').upper(),
            'Transportador': data.get('transportador', 'DESCONOCIDA'),
            'Fecha recibo LD': pd.Timestamp.now(),
        }])
        
        # Obtener confianza del modelo LR
        try:
            confianza = float(obtener_confianza_retraso(df_pred)[0])
        except:
            confianza = 50.0
        
        # Determinar estado según ciudad
        ciudad = str(data.get('ciudad', '')).upper()
        limite = 24 if "CALI" in ciudad else 48
        
        # Usar la confianza del modelo LR para determinar si hay retraso
        estado = "CON RETRASO" if confianza >= threshold_lr * 100 else "A TIEMPO"
        retraso_horas = confianza / 100 * limite if estado == "CON RETRASO" else 0
        
        return {
            "estado": estado,
            "tiempo_estimado_horas": round(confianza / 100 * limite, 2),
            "retraso_horas": round(retraso_horas, 2),
            "limite_horas": limite,
            "confianza_retraso": confianza,  # Confianza en porcentaje
            "ciudad": ciudad,
            "transportador": data.get('transportador')
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en predicción individual: {str(e)}")

@app.get("/")
def home():
    return {"mensaje": "API de carga masiva con ETL activo"}

@app.head("/")
def head_home():
    return {}
