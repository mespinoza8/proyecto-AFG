# 🚀 Plan de Implementación - Modelo GAT para Predicción de Influenza

## 📊 Estado Actual de los Datos

### ✅ **Datos Completos (Listos para usar)**
- **Influenza (target)**: 2019-2025 ✓
- **Temperatura**: 2019-2025 ✓
- **Vacunación**: 2019-2025 ✓
- **Demografía**: 2017-2024 ✓

### ⚠️ **Datos Incompletos (Requieren procesamiento)**
- **Movilidad**: Falta 2022-2023 (necesita interpolación)
- **Cobertura espacial**: Solo 36/51 comunas tienen datos de movilidad

---

## 🎯 ¿Es Posible Empezar con el GAT?

### **Respuesta: SÍ, pero con preparación previa**

Necesitas completar **4 pasos obligatorios** antes de implementar el modelo:

---

## 📋 Roadmap de Implementación

### **FASE 1: Preprocesamiento de Datos** (⏱️ 2-3 días)

#### 1.1 Interpolación de Movilidad 2022-2023
**Prioridad: CRÍTICA**

Opciones:
- **Opción A (Recomendada)**: Interpolación lineal por ruta
  ```python
  # Para cada ruta (origen → destino)
  # Interpolar valores entre 2021 y 2024
  ```
- **Opción B**: Promedio de años adyacentes
- **Opción C**: Usar patrones históricos (2019-2021) ajustados por tendencia

**Output**: `datos_procesados/movilidad_completa_2019-2025.csv`

---

#### 1.2 Manejo de Comunas sin Movilidad
**Prioridad: CRÍTICA**

**16 comunas faltantes** en datos de movilidad. Estrategias:

**Opción A (Recomendada)**: Crear grafo híbrido
- **Edges de movilidad**: Para las 36 comunas con datos
- **Edges de vecindad geográfica**: Para comunas faltantes (usar shapefile)
- Peso = 1.0 / distancia_euclidiana

**Opción B**: Excluir comunas del modelo
- Entrenar solo con 36 comunas
- Predecir faltantes con modelo separado (ARIMA)

**Opción C**: Imputar movilidad
- Estimar flujos basados en población y distancia

**Output**: `datos_procesados/matriz_adyacencia_hibrida.npz`

---

### **FASE 2: Feature Engineering** (⏱️ 2-3 días)

#### 2.1 Features Temporales (Obligatorios)
```python
# Para cada comuna, semana:
- casos_lag_1, casos_lag_2, casos_lag_3, casos_lag_4  # Lags 1-4 semanas
- casos_rolling_mean_2, casos_rolling_mean_4          # Media móvil
- temp_mean, temp_min, temp_max                        # Temperatura semanal
- vacunacion_acumulada                                 # Dosis acumuladas YTD
- semana_sin, semana_cos                               # Encoding cíclico
- mes, es_invierno                                     # Estacionalidad
```

#### 2.2 Features Demográficas (Obligatorios)
```python
- poblacion_total
- densidad_poblacional  # hab/km²
- pct_menor_5, pct_5_14, pct_15_64, pct_65_mas  # % grupos etarios
- tasa_incidencia_lag_1  # casos/100k habitantes
```

#### 2.3 Features del Grafo (Obligatorios)
```python
- in_degree    # Movilidad entrante normalizada
- out_degree   # Movilidad saliente normalizada
- betweenness  # Centralidad (opcional)
```

**Output**: `datos_procesados/features_nodos_semanal.parquet`

---

### **FASE 3: Construcción del Grafo** (⏱️ 1-2 días)

#### 3.1 Matriz de Adyacencia
```python
# Grafo dirigido dinámico (cambia por semana)
A[t][i,j] = flujo_movilidad(i→j, semana=t) / max_flujo
```

**Consideraciones:**
- Usar top-k edges (ej: top 50% de rutas por volumen)
- Self-loops: ¿incluir viajes intra-comuna?
- Threshold: Eliminar edges con peso < 0.01

#### 3.2 Validación del Grafo
```python
# Verificar:
- Conectividad: ¿Hay componentes desconectadas?
- Distribución de grados: ¿Power law?
- Reciprocidad: ¿Edges bidireccionales?
```

**Output**:
- `datos_procesados/matriz_adyacencia_semanal.npz`
- `datos_procesados/metadata_grafo.json`

---

### **FASE 4: División Train/Val/Test** (⏱️ 0.5 días)

**CRÍTICO: División temporal (NO random shuffle)**

```python
# Propuesta:
Train:      2019-01 a 2023-12  (5 años = 260 semanas)
Validation: 2024-01 a 2024-26  (6 meses = 26 semanas)
Test:       2024-27 a 2025-34  (8 meses = ~34 semanas)
```

**Alternativa (más conservadora):**
```python
Train:      2019-01 a 2022-52
Validation: 2023-01 a 2023-52
Test:       2024-01 a 2025-34
```

---

### **FASE 5: Modelo Baseline - ARIMA** (⏱️ 1-2 días)

**Antes de GAT, implementar baseline para comparación**

```python
# SARIMA por comuna
SARIMA(p, d, q)(P, D, Q, s=52)  # s=52 (estacionalidad anual)

# O auto-ARIMA
from pmdarima import auto_arima
model = auto_arima(serie, seasonal=True, m=52)
```

**Output**:
- Predicciones baseline
- Métricas: RMSE, MAE, MAPE por comuna

---

### **FASE 6: Modelo GAT** (⏱️ 3-5 días)

#### 6.1 Arquitectura Propuesta

```python
class InfluenzaGAT(nn.Module):
    def __init__(self):
        # Input: [N_comunas, F_features]
        self.gat1 = GATConv(F_features, 64, heads=8, dropout=0.2)
        self.gat2 = GATConv(64*8, 32, heads=8, dropout=0.2)
        self.gat3 = GATConv(32*8, 16, heads=1, dropout=0.2)

        # Predicción multi-target (5 grupos etarios + total)
        self.fc_total = nn.Linear(16, 1)
        self.fc_menor1 = nn.Linear(16, 1)
        self.fc_1a4 = nn.Linear(16, 1)
        self.fc_5a14 = nn.Linear(16, 1)
        self.fc_15a64 = nn.Linear(16, 1)
        self.fc_65mas = nn.Linear(16, 1)
```

#### 6.2 Training Strategy

```python
# Loss function
loss = MSELoss() + 0.1 * L1Loss()  # Huber-like

# Optimizer
optimizer = Adam(lr=0.001)
scheduler = ReduceLROnPlateau(patience=10)

# Early stopping
early_stop = EarlyStopping(patience=20)

# Regularización
- Dropout: 0.2
- Weight decay: 1e-5
- Gradient clipping: 1.0
```

#### 6.3 Predicción Multi-Objetivo

**Opción A: Modelo separado por grupo etario**
- 5 modelos GAT (uno por grupo)
- Ventaja: Especialización
- Desventaja: 5× entrenamiento

**Opción B: Multi-task learning (Recomendada)**
- 1 modelo GAT con 6 outputs (5 grupos + total)
- Shared representations
- Loss ponderado

---

## 📦 Información Adicional Recomendada (Opcional)

### **Alta Prioridad (Impacto significativo)**

1. **Calendario Escolar** ⭐⭐⭐⭐⭐
   - **Por qué**: Correlación fuerte con brotes (niños = vectores)
   - **Qué incluir**:
     - `es_periodo_clases` (binario)
     - `es_vacaciones_invierno` (binario)
     - `dias_desde_inicio_clases` (continuo)
   - **Dónde obtener**: MINEDUC
   - **Formato**: CSV con semanas del año

2. **Humedad Relativa** ⭐⭐⭐⭐
   - **Por qué**: Afecta supervivencia del virus
   - **Qué incluir**: Humedad promedio semanal por comuna
   - **Dónde obtener**: Dirección Meteorológica de Chile
   - **Formato**: Similar a temperaturas

3. **Calidad del Aire (mejorado)** ⭐⭐⭐
   - **Problema actual**: Solo 10/51 comunas tienen datos
   - **Solución**: Interpolar/extrapolar a comunas vecinas
   - **Qué usar**: MP2.5 promedio semanal
   - **Por qué**: Correlación con enfermedades respiratorias

### **Prioridad Media (Valor agregado)**

4. **Nivel Socioeconómico por Comuna** ⭐⭐⭐
   - **Qué incluir**: Índice de vulnerabilidad, ingreso promedio
   - **Por qué**: Acceso a salud, condiciones de vivienda
   - **Dónde obtener**: CASEN, INE

5. **Densidad Poblacional** ⭐⭐⭐
   - **Qué incluir**: hab/km²
   - **Por qué**: Proxy de contactos sociales
   - **Cálculo**: Población / área_km2 (shapefile)

6. **Datos de Movilidad Alternativa** ⭐⭐
   - **Qué**: Datos de Google Mobility Reports
   - **Por qué**: Llenar gaps 2022-2023
   - **Limitación**: Formato diferente, requiere normalización

### **Baja Prioridad (Nice to have)**

7. **Tasa de Testeo** ⭐⭐
   - **Qué**: Número de tests por influenza/semana
   - **Por qué**: Controlar por sesgo de detección
   - **Problema**: Difícil de obtener desagregado

8. **Eventos Masivos** ⭐
   - **Qué**: Fechas de eventos grandes (ej: Fiestas Patrias)
   - **Por qué**: Picos anómalos
   - **Formato**: Binario por semana

---

## 🏗️ Estructura de Archivos Recomendada

```
GAT Influenza/
├── datos/                              # Raw data (ya existe)
├── datos_procesados/                   # Processed data
│   ├── influenza_semanal.parquet       # Target variable
│   ├── features_nodos_semanal.parquet  # Node features
│   ├── matriz_adyacencia_semanal.npz   # Adjacency matrices
│   ├── movilidad_completa_2019-2025.csv# Interpolated mobility
│   ├── train_indices.npy
│   ├── val_indices.npy
│   └── test_indices.npy
├── notebooks/
│   ├── 01_EDA_datos.ipynb              # ✅ Completo
│   ├── 02_preprocesamiento.ipynb       # ⏳ Próximo
│   ├── 03_feature_engineering.ipynb    # ⏳ Pendiente
│   ├── 04_construccion_grafo.ipynb     # ⏳ Pendiente
│   ├── 05_baseline_arima.ipynb         # ⏳ Pendiente
│   └── 06_modelo_GAT.ipynb             # ⏳ Pendiente
├── src/
│   ├── data/
│   │   ├── preprocessing.py
│   │   ├── feature_engineering.py
│   │   └── graph_builder.py
│   ├── models/
│   │   ├── baseline_arima.py
│   │   ├── gat_model.py
│   │   └── trainer.py
│   └── utils/
│       ├── metrics.py
│       ├── visualization.py
│       └── interpolation.py
├── experiments/
│   ├── baseline_arima/
│   │   ├── predictions.csv
│   │   └── metrics.json
│   └── gat_v1/
│       ├── checkpoints/
│       ├── predictions.csv
│       └── metrics.json
└── README_ESTRUCTURA.md
```

---

## 📊 Timeline Sugerido

| Fase | Tarea | Duración | Bloqueante |
|------|-------|----------|------------|
| 1 | Interpolación movilidad 2022-2023 | 1 día | ✅ CRÍTICO |
| 1 | Manejo comunas sin movilidad | 1 día | ✅ CRÍTICO |
| 2 | Feature engineering básico | 1 día | ✅ CRÍTICO |
| 2 | Feature engineering avanzado | 1 día | - |
| 3 | Construcción grafo | 1 día | ✅ CRÍTICO |
| 4 | División train/val/test | 0.5 días | ✅ CRÍTICO |
| 5 | Baseline ARIMA | 2 días | - |
| 6 | Implementación GAT | 3 días | - |
| 6 | Entrenamiento y tuning | 2 días | - |
| 6 | Evaluación final | 1 día | - |

**Total: 12-14 días de trabajo**

---

## 🎯 Próximos Pasos Inmediatos

### **Paso 1: Crear notebook de preprocesamiento**
```bash
notebooks/02_preprocesamiento.ipynb
```
**Contenido:**
- Interpolación movilidad 2022-2023
- Manejo de comunas sin movilidad (grafo híbrido)
- Limpieza de datos
- Normalización de nombres de comunas

### **Paso 2: Validar datos procesados**
- Verificar que no haya NaNs críticos
- Confirmar alineamiento temporal de todos los datasets
- Generar estadísticas de completitud

### **Paso 3: Feature engineering**
```bash
notebooks/03_feature_engineering.ipynb
```
**Contenido:**
- Crear lags y rolling means
- Calcular tasas de incidencia
- Encoding de variables temporales
- Features del grafo (in/out degree)

---

## ❓ Preguntas Pendientes

1. **¿Incluir calendario escolar?**
   → Muy recomendado (alta correlación esperada)

2. **¿Qué hacer con las 16 comunas sin movilidad?**
   → Opción A: Grafo híbrido (movilidad + vecindad)
   → Opción B: Excluir del modelo

3. **¿Predecir 6 targets (5 grupos + total) o solo total?**
   → Recomendación: Multi-task (6 targets simultáneos)

4. **¿Grafo estático o dinámico?**
   → Dinámico (cambia por semana/mes)

5. **¿Usar datos de aire con solo 10 comunas?**
   → Sí, pero interpolar a vecinas o marcar como NaN

---

## ✅ Checklist Antes de Empezar GAT

- [ ] Movilidad 2022-2023 interpolada
- [ ] Matriz de adyacencia construida (36 o 51 comunas)
- [ ] Features temporales creados (lags, rolling, etc.)
- [ ] Features normalizados/escalados
- [ ] División train/val/test temporal
- [ ] Baseline ARIMA implementado (para comparación)
- [ ] Validación de shapes:
  - [ ] X: [N_samples, N_comunas, N_features]
  - [ ] y: [N_samples, N_comunas, N_targets]
  - [ ] A: [N_samples, N_comunas, N_comunas]

---

## 📞 Decisión Requerida

**¿Quieres que continúe con:**

**Opción A**: Notebook de preprocesamiento (interpolar movilidad + grafo híbrido)
**Opción B**: Notebook de feature engineering (crear todas las features)
**Opción C**: Ambos en paralelo
**Opción D**: Primero obtener datos adicionales (calendario escolar, humedad)

**Recomendación**: **Opción A** → Resolver datos faltantes primero, luego features.
