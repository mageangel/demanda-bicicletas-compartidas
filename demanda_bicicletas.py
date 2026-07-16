# -*- coding: utf-8 -*-
"""
====================================================================================
 PROYECTO FINAL - DIPLOMADO INTERNACIONAL EN INTELIGENCIA ARTIFICIAL (UAQ)
------------------------------------------------------------------------------------
 PROYECTO : Prediccion de la Demanda de Bicicletas Compartidas (REGRESION)
 DATASET  : "Bike Sharing Demand" (Kaggle)  ->  archivo train.csv
 MODELOS  : Arbol de Decision  y  Random Forest
====================================================================================
INDICE DE PASOS:
  PASO 0 - Librerias
  PASO 1 - Cargar datos y TRADUCIR columnas al espanol
  PASO 2 - Analisis Exploratorio de Datos (EDA)
  PASO 3 - Preprocesamiento e ingenieria de variables (incluye control de leakage)
  PASO 4 - Separacion entrenamiento / prueba
  PASO 5 - Funciones de metricas (RMSLE, RMSE, MAE, R2)
  PASO 6 - Modelado (Arbol de Decision y Random Forest)
  PASO 7 - Evaluacion y comparacion de modelos
  PASO 8 - Ajuste de hiperparametros (validacion cruzada)
  PASO 9 - Interpretabilidad (importancias, permutacion y SHAP)
  PASO 10 - Conclusiones
====================================================================================
"""

# ====================================================================================
# PASO 0) LIBRERIAS
# ====================================================================================
# Instalacion: pip install -r requirements.txt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

# Ajustes esteticos de las graficas
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 30)

# Semilla fija -> resultados reproducibles
SEMILLA = 42


# ====================================================================================
# PASO 1) CARGA DE DATOS + TRADUCCION DE COLUMNAS AL ESPANOL
# ====================================================================================
print("\n" + "="*70)
print("PASO 1) CARGA DE DATOS")
print("="*70)

# El archivo train.csv debe estar en la misma carpeta que este script.
# Descarga: https://www.kaggle.com/c/bike-sharing-demand/data
df = pd.read_csv("train.csv")

# --- Traduzco las columnas a espanol en UN SOLO lugar ---
# Asi todo el codigo y las graficas de abajo quedan en espanol.
# (La columna de fecha original la conservo para el archivo de Kaggle del final.)
traduccion = {
    "datetime": "fecha_hora",
    "season": "estacion",
    "holiday": "festivo",
    "workingday": "dia_laboral",
    "weather": "clima",
    "temp": "temperatura",
    "atemp": "sensacion_termica",
    "humidity": "humedad",
    "windspeed": "viento",
    "casual": "usuarios_casuales",
    "registered": "usuarios_registrados",
    "count": "total_bicis",          # <- ESTE es el target (lo que predecimos)
}
df = df.rename(columns=traduccion)

print("Filas y columnas:", df.shape)
print("\nColumnas ya en espanol:", list(df.columns))
print("\nPrimeras filas:")
print(df.head())

# Significado de las columnas:
#   fecha_hora           -> fecha y hora (texto, hay que convertirla)
#   estacion             -> 1=primavera, 2=verano, 3=otonio, 4=invierno
#   festivo              -> 1 si es festivo, 0 si no
#   dia_laboral          -> 1 si es dia de trabajo (ni finde ni festivo), 0 si no
#   clima                -> 1=despejado ... 4=lluvia/nieve fuerte
#   temperatura          -> grados C
#   sensacion_termica    -> grados C (lo que "se siente")
#   humedad / viento     -> humedad relativa y velocidad del viento
#   usuarios_casuales    -> alquileres de usuarios NO registrados
#   usuarios_registrados -> alquileres de usuarios registrados
#   total_bicis          -> TOTAL de bicis alquiladas  <-- TARGET


# ====================================================================================
# PASO 2) ANALISIS EXPLORATORIO DE DATOS (EDA)
# ====================================================================================
print("\n" + "="*70)
print("PASO 2) EDA - ANALISIS EXPLORATORIO")
print("="*70)

# --- 2.1 Valores faltantes ---
# Reviso NaN. En este dataset no hay faltantes, pero la verificacion queda
# documentada como parte del flujo estandar.
print("\nValores faltantes por columna:")
print(df.isna().sum())

# --- 2.2 Estadisticas del target ---
print("\nEstadisticas de 'total_bicis' (el target):")
print(df["total_bicis"].describe())
# La media (~192) es mucho menor que el maximo (977) -> distribucion "sesgada a la
# derecha" (cola larga hacia arriba). Esto justifica el logaritmo del PASO 3.

# --- 2.3 Datos sospechosos ---
print("\nRegistros con viento == 0 :", (df["viento"] == 0).sum(),
      "(posibles datos censurados por el sensor)")
print("Registros con humedad == 0:", (df["humedad"] == 0).sum(),
      "(sospechosos, humedad 0 casi no existe)")

# --- 2.4 Grafica: distribucion del target (original vs log) ---
# Sirve para justificar por que mas adelante uso logaritmo.
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df["total_bicis"], bins=50, ax=axes[0], color="steelblue")
axes[0].set_title("Distribucion de total_bicis (original, sesgada)")
sns.histplot(np.log1p(df["total_bicis"]), bins=50, ax=axes[1], color="seagreen")
axes[1].set_title("Distribucion de log(1+total_bicis) (mas simetrica)")
plt.tight_layout()
plt.show()   # en Spyder muestra la figura (NO uso plt.close)

print("\nSesgo (skew) de total_bicis      :", round(df["total_bicis"].skew(), 3),
      "-> muy sesgado")
print("Sesgo (skew) de log(total_bicis) :", round(np.log1p(df["total_bicis"]).skew(), 3),
      "-> casi simetrico (por eso usare log)")

# --- 2.5 Extraigo la HORA (la demanda depende muchisimo de la hora) ---
df["fecha_hora"] = pd.to_datetime(df["fecha_hora"])
df["hora"] = df["fecha_hora"].dt.hour

# --- 2.6 Grafica: demanda por hora, separando dia laboral vs no laboral ---
fig, ax = plt.subplots(figsize=(10, 4))
sns.pointplot(data=df, x="hora", y="total_bicis", hue="dia_laboral", ax=ax)
ax.set_title("Demanda promedio por HORA (0=finde/festivo, 1=dia laboral)")
ax.set_xlabel("Hora del dia")
ax.set_ylabel("Bicis alquiladas (promedio)")
plt.tight_layout()
plt.show()
# Se ve clarisimo: en dia laboral hay DOS picos (7-9 am y 5-6 pm) = gente al
# trabajo y de regreso. En finde es una loma suave a media tarde (paseo).
# Por eso la variable "hora" sera la mas importante del modelo.

# --- 2.7 Grafica: mapa de calor de correlaciones ---
cols_num = ["temperatura", "sensacion_termica", "humedad", "viento",
            "usuarios_casuales", "usuarios_registrados", "total_bicis"]
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(df[cols_num].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
ax.set_title("Correlaciones entre variables numericas")
plt.tight_layout()
plt.show()
# DETALLE CLAVE: usuarios_casuales y usuarios_registrados estan casi perfectamente
# correlacionados con total_bicis. Es logico, porque:
#     usuarios_casuales + usuarios_registrados = total_bicis
# -> Si se dejan como predictores hay fuga de datos (data leakage). Ademas en el test.csv
#    real ni existen. Por eso los ELIMINO en el PASO 4.
print("\nComprobacion de leakage -> casuales + registrados == total_bicis :",
      bool((df["usuarios_casuales"] + df["usuarios_registrados"]
            == df["total_bicis"]).all()))


# ====================================================================================
# PASO 3) PREPROCESAMIENTO E INGENIERIA DE VARIABLES
# ====================================================================================
print("\n" + "="*70)
print("PASO 3) PREPROCESAMIENTO E INGENIERIA DE VARIABLES")
print("="*70)

# --- 3.1 Variables temporales ---
# La fecha "cruda" no le sirve al modelo, pero adentro tiene oro: hora, dia, mes, anio.
# (la "hora" ya se creo en el EDA). Aqui se extraen las demas.
df["anio"] = df["fecha_hora"].dt.year
df["mes"] = df["fecha_hora"].dt.month
df["dia_semana"] = df["fecha_hora"].dt.dayofweek   # 0=lunes ... 6=domingo
print("Variables temporales creadas: hora, anio, mes, dia_semana")

# --- 3.2 Imputacion de faltantes ---
# No hay NaN, asi que no es necesario imputar. La verificacion queda explicita.
faltantes = df.isna().sum().sum()
print("Total de valores faltantes:", faltantes, "-> no hay que imputar")

# --- 3.3 Definir X (predictoras) e y (target) ---
# ELIMINO a proposito:
#   - fecha_hora            : ya se extrajo su informacion en hora/mes/anio/dia_semana
#   - usuarios_casuales y usuarios_registrados : LEAKAGE (suman el target)
#   - total_bicis           : es el target, va en 'y'
columnas_fuera = ["fecha_hora", "usuarios_casuales",
                  "usuarios_registrados", "total_bicis"]
X = df.drop(columns=columnas_fuera)
y = df["total_bicis"]

print("\nVariables predictoras (X) que usare:")
print(list(X.columns))

# --- 3.4 Logaritmo del target ---
# total_bicis esta sesgado -> uso log1p = log(1+total_bicis). Entreno prediciendo
# el log y al final regreso a bicis reales con expm1. Ademas es la metrica de Kaggle.
y_log = np.log1p(y)


# ====================================================================================
# PASO 4) SEPARACION ENTRENAMIENTO / PRUEBA
# ====================================================================================
print("\n" + "="*70)
print("PASO 4) SEPARACION TRAIN / TEST (80% / 20%)")
print("="*70)

# 80% para entrenar, 20% para probar. El target va en log.
# NOTA metodologica: al ser una serie de tiempo, lo mas riguroso seria un split
# temporal (entrenar con fechas pasadas y probar con futuras); se usa split
# aleatorio por simplicidad y se deja documentada la limitacion.
X_train, X_test, y_train_log, y_test_log = train_test_split(
    X, y_log, test_size=0.20, random_state=SEMILLA
)
y_test_real = np.expm1(y_test_log)  # target de prueba en bicis reales, para evaluar

print("Tamano entrenamiento:", X_train.shape)
print("Tamano prueba       :", X_test.shape)


# ====================================================================================
# PASO 5) FUNCIONES DE METRICAS (para no repetir codigo)
# ====================================================================================
def rmsle(y_real, y_pred):
    """Root Mean Squared Log Error: la metrica oficial de Kaggle. Menor = mejor."""
    y_pred = np.maximum(0, y_pred)  # por si predice negativos
    return np.sqrt(mean_squared_error(np.log1p(y_real), np.log1p(y_pred)))

def evaluar(nombre, modelo, X_te, y_te_real):
    """El modelo predice en escala LOG; aqui regreso a bicis reales con expm1
    y calculo las 4 metricas."""
    pred_log = modelo.predict(X_te)
    pred_real = np.maximum(0, np.expm1(pred_log))
    return {
        "Modelo": nombre,
        "RMSLE": rmsle(y_te_real, pred_real),
        "RMSE": np.sqrt(mean_squared_error(y_te_real, pred_real)),
        "MAE": mean_absolute_error(y_te_real, pred_real),
        "R2": r2_score(y_te_real, pred_real),
    }


# ====================================================================================
# PASO 6) MODELADO - ARBOL DE DECISION Y RANDOM FOREST
# ====================================================================================
print("\n" + "="*70)
print("PASO 6) MODELADO")
print("="*70)

# Comparo dos modelos de arboles:
#   - Arbol de Decision : UN solo arbol. Facil de entender pero suele sobreajustar.
#   - Random Forest     : MUCHOS arboles promediados. Reduce el sobreajuste y suele
#                         ganar. Es como preguntarle a 200 arboles y promediar.
modelos = {
    "Arbol de Decision": DecisionTreeRegressor(max_depth=12, random_state=SEMILLA),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, random_state=SEMILLA, n_jobs=-1),
}

resultados = []
for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train_log)          # entreno en escala log
    resultados.append(evaluar(nombre, modelo, X_test, y_test_real))
    print(f"  [ok] {nombre} entrenado")


# ====================================================================================
# PASO 7) EVALUACION Y COMPARACION
# ====================================================================================
print("\n" + "="*70)
print("PASO 7) EVALUACION Y COMPARACION")
print("="*70)

tabla = pd.DataFrame(resultados).sort_values("RMSLE").reset_index(drop=True)
print("\nTabla comparativa (mejor arriba, ordenada por RMSLE):\n")
print(tabla.round(4).to_string(index=False))
# Como leer: RMSLE/RMSE/MAE -> menor es mejor. R2 -> mas cerca de 1 es mejor.

# Grafica de barras comparando R2 (bien visual para la presentacion)
fig, ax = plt.subplots(figsize=(8, 3.5))
sns.barplot(data=tabla, x="R2", y="Modelo", hue="Modelo",
            palette="viridis", legend=False, ax=ax)
ax.set_title("Comparacion de modelos por R2 (mas alto = mejor)")
ax.set_xlabel("R2")
plt.tight_layout()
plt.show()

mejor_nombre = tabla.iloc[0]["Modelo"]
print("\nMejor modelo base:", mejor_nombre)


# ====================================================================================
# PASO 8) AJUSTE DE HIPERPARAMETROS (VALIDACION CRUZADA)
# ====================================================================================
print("\n" + "="*70)
print("PASO 8) AJUSTE DE HIPERPARAMETROS CON GridSearchCV")
print("="*70)

# Afino el Random Forest (el mejor). GridSearchCV prueba combinaciones y usa
# validacion cruzada (cv=3) para elegir la mejor SIN tocar el conjunto de prueba.
#   - n_estimators    : cuantos arboles
#   - max_depth       : profundidad maxima (control PRINCIPAL del sobreajuste)
#   - min_samples_leaf: minimo de muestras por hoja (mas alto = mas "suave")
print("Afinando Random Forest... (puede tardar 1-3 min, es normal)")

grid = {
    "n_estimators": [200, 400],
    "max_depth": [None, 20],
    "min_samples_leaf": [1, 2],
}
busqueda = GridSearchCV(
    RandomForestRegressor(random_state=SEMILLA, n_jobs=-1),
    param_grid=grid,
    cv=3,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
busqueda.fit(X_train, y_train_log)

print("\nMejores hiperparametros:")
print(busqueda.best_params_)

modelo_final = busqueda.best_estimator_
res_final = evaluar("Random Forest (afinado)", modelo_final, X_test, y_test_real)
print("\nDesempeno del modelo final en prueba:")
for k, v in res_final.items():
    print(f"  {k}: {round(v, 4) if isinstance(v, float) else v}")


# ====================================================================================
# PASO 9) INTERPRETABILIDAD - QUE VARIABLES IMPORTAN MAS
# ====================================================================================
print("\n" + "="*70)
print("PASO 9) INTERPRETABILIDAD")
print("="*70)

# --- 9.1 Importancia interna del Random Forest ---
importancias = pd.Series(
    modelo_final.feature_importances_, index=X.columns
).sort_values(ascending=False)
print("\nImportancia de variables (Random Forest):")
print(importancias.round(4).to_string())

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(x=importancias.values, y=importancias.index,
            hue=importancias.index, palette="mako", legend=False, ax=ax)
ax.set_title("Importancia de variables (Random Forest)")
ax.set_xlabel("Importancia")
plt.tight_layout()
plt.show()

# --- 9.2 Importancia por permutacion (mas confiable, y viene en sklearn) ---
# Revuelvo una columna al azar y veo cuanto EMPEORA el modelo. Si empeora mucho,
# esa variable era importante.
print("\nCalculando importancia por permutacion (tarda un poco)...")
perm = permutation_importance(
    modelo_final, X_test, y_test_log,
    n_repeats=5, random_state=SEMILLA, n_jobs=-1
)
imp_perm = pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False)
print("\nImportancia por permutacion:")
print(imp_perm.round(4).to_string())

# ====================================================================================
# PASO 9.3) SHAP
# ====================================================================================
try:
    import shap
    print("\n[OK] SHAP disponible: generando explicacion con 500 muestras...")
    
    # 1. Tomamos una muestra para que no tarde horas en calcular
    muestra = X_test.sample(min(500, len(X_test)), random_state=SEMILLA)
    
    # 2. Inicializamos el explicador especial para arboles (TreeExplainer)
    explainer = shap.TreeExplainer(modelo_final)
    shap_values = explainer.shap_values(muestra)
    
    # 3. Graficamos el resumen (Summary Plot)
    plt.figure(figsize=(10, 6)) # Le da buen tamano en Spyder
    shap.summary_plot(shap_values, muestra, show=True)
    
except ImportError:
    print("\n(SHAP no instalado -> lo salto. Para instalarlo, corre en tu Anaconda Prompt:")
    print('conda install -c conda-forge shap -y')

# ====================================================================================
# PASO 10) CONCLUSIONES
# ====================================================================================
print("\n" + "="*70)    
print("PASO 10) CONCLUSIONES")
print("="*70)
print(f"""
- Compare dos modelos de arboles. Gano: {mejor_nombre} (afinado con GridSearchCV).
- Metrica final en prueba -> R2 = {res_final['R2']:.3f} , RMSLE = {res_final['RMSLE']:.3f}.
- La variable MAS importante fue: '{importancias.index[0]}'.
  Tiene sentido: la gente usa mas la bici en horas pico, entre semana y con buen clima.
- Por que Random Forest le gana al Arbol solo:
  un arbol unico se aprende de memoria el entrenamiento (sobreajuste); el bosque
  promedia muchos arboles y generaliza mejor.
- Decisiones clave:
    * Traducir columnas al espanol para que el analisis sea legible de principio a fin.
    * Quitar usuarios_casuales y usuarios_registrados (fuga de datos / leakage).
    * Transformar el target con logaritmo por su sesgo a la derecha.
    * Crear variables de tiempo (hora, mes, anio, dia_semana) desde la fecha.
""")
print("Fin del script.")
