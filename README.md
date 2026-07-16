# 🚲 Predicción de Demanda de Bicicletas Compartidas

Modelo de **regresión** que predice cuántas bicicletas se alquilan cada hora en el sistema de bicicletas compartidas de Washington D.C., a partir de la hora, el calendario y las condiciones climáticas.

## 📊 Dataset

[Bike Sharing Demand (Kaggle)](https://www.kaggle.com/c/bike-sharing-demand/data) — descargar `train.csv` y colocarlo junto al script.

## 🔬 Metodología

- **EDA:** distribución sesgada del target (justifica la transformación logarítmica), demanda promedio por hora separando días laborales (picos de 7-9 am y 5-6 pm) vs. fines de semana, y mapa de correlaciones.
- **Control de fuga de datos (leakage):** se detecta y elimina `casual` + `registered`, que suman exactamente el target y no existen en datos futuros.
- **Ingeniería de variables:** extracción de `hora`, `mes`, `año` y `día de la semana` desde la fecha; transformación del target con `log1p` por su sesgo a la derecha (y por ser la base de la métrica RMSLE de Kaggle).
- **Modelado:** **Árbol de Decisión** (baseline) vs. **Random Forest**, con ajuste de hiperparámetros vía `GridSearchCV` y validación cruzada.
- **Evaluación:** RMSLE, RMSE, MAE y R², con las predicciones devueltas a escala real mediante `expm1`.
- **Interpretabilidad:** importancia nativa del Random Forest, **importancia por permutación** y análisis **SHAP**. La hora del día resulta ser la variable dominante, consistente con los patrones de commuting observados en el EDA.
- **Nota metodológica documentada:** al tratarse de una serie de tiempo, un split temporal sería lo más riguroso; se usa split aleatorio y se explicita la limitación.

## ▶️ Ejecución

```bash
pip install -r requirements.txt
python demanda_bicicletas.py
```

## 🛠️ Stack

Python · pandas · NumPy · scikit-learn · SHAP · matplotlib · seaborn

---

👤 **Angel David Ortega Jaimes** — [LinkedIn](https://www.linkedin.com/in/angel-ortega-3899a52b4/) · [GitHub](https://github.com/mageangel)
