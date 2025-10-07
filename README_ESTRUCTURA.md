# Proyecto GAT - Predicción Influenza RM Chile

## 🎯 Objetivo
Predecir atenciones de urgencia por **Influenza** en comunas de la Región Metropolitana con **1 semana de anticipación** usando Graph Attention Networks (GAT).

---

## 📊 Estructura de Datos

### **1. Variable Objetivo (Target)**
- **Archivo**: `atenciones_urgencia.parquet`
- **Filtro**: `Causa == 'Influenza (J09-J11)'`
- **Granularidad**: Comuna x Semana x Año
- **Registros**: 337,278 (todas las causas respiratorias)
- **Años**: 2019-2025
- **Comunas**: 51

**Grupos etarios disponibles**:
- `<1 año`, `1-4`, `5-14`, `15-64`, `65+`

---

### **2. Features de Nodos (Node Features)**

#### **a) Movilidad (grafo)**
- **Archivo**: `datos_procesados.csv`
- **Contenido**: Viajes en transporte público (origen → destino)
- **Años**: 2019, 2020, 2021, 2024, 2025 (**faltantes: 2022-2023** → interpolar)
- **Granularidad**: Comuna origen × Comuna destino × Semana × Año

#### **b) Temperatura**
- **Archivo**: `temperaturas.csv`
- **Variables**: Temperatura media diaria
- **Años**: 2019-2025 (completo ✓)
- **Granularidad**: Comuna × Día
- **Procesamiento**: Agregar a nivel semanal (promedio/min/max)

#### **c) Calidad del Aire**
- **Archivo**: `aire.xlsx`
- **Contaminantes**: MP10, MP2.5, NO2, SO2
- **Granularidad**: Comuna × Hora
- **Procesamiento**: Agregar a nivel semanal

#### **d) Vacunación Influenza**
- **Archivos**: `Vacuna_influenza2024.csv`, `Vacuna_Influenza2025.csv`
- **Contenido**: Dosis aplicadas por fecha y comuna
- **Años disponibles**: 2024-2025
- **Procesamiento**:
  - Crear variable acumulativa de cobertura
  - Agregar a nivel semanal

#### **e) Demografía**
- **Archivo**: `demografia_comunas.xlsx`
- **Variables**: Población por grupos etarios
- **Años**: 2017-2024
- **Uso**: Normalizar casos por población (tasas)

#### **f) Calendario Escolar**
- **Archivo**: `Calendario_escolar.csv`
- **Variables**:
  - `Tipo_semana`: Escolar / Receso invierno
  - `Clases`: 0/1 (binario)
  - `Feriados_semana`: cantidad
- **Años**: 2019-2025 ✓

---

### **3. Estructura del Grafo**

#### **Nodos**: 52 comunas RM

#### **Edges (Grafo dirigido)**:
- **Peso del edge (i → j)**: Flujo de movilidad normalizado
- **Matriz de adyacencia**: `A[i,j] = viajes(i→j) / max(viajes)`

**Opciones de construcción**:
1. **Solo movilidad** (comenzar con esto)
2. **Movilidad + vecindad geográfica** (futuro)

---

## 🛠️ Pipeline de Procesamiento

```
1. LIMPIEZA Y FILTRADO
   ├─ Filtrar solo "Influenza (J09-J11)" de atenciones_urgencia
   ├─ Estandarizar nombres de comunas (mayúsculas/minúsculas)
   └─ Interpolar movilidad 2022-2023

2. AGREGACIÓN TEMPORAL (a nivel semanal)
   ├─ Temperatura: mean, min, max semanal
   ├─ Aire: mean semanal por contaminante
   ├─ Vacunación: dosis acumuladas por semana
   └─ Calendario: features binarias (es_receso, feriados)

3. FEATURE ENGINEERING
   ├─ Casos rezagados (lag 1-4 semanas)
   ├─ Media móvil de casos (ventana 2-4 semanas)
   ├─ Tasas de incidencia (casos/100k habitantes)
   ├─ Estacionalidad: semana del año (encoding cíclico)
   └─ Índice de movilidad entrante/saliente por comuna

4. CONSTRUCCIÓN DEL GRAFO
   ├─ Matriz de adyacencia por semana (basado en movilidad)
   ├─ Normalización de pesos de edges
   └─ Matriz de features de nodos [N_comunas × N_features]

5. DIVISIÓN TRAIN/VAL/TEST
   ├─ Train: 2019-2023
   ├─ Val: 2024 (primeras 30 semanas)
   └─ Test: 2024-2025 (últimas semanas)
```

---

## 🏗️ Arquitectura GAT Propuesta

```python
Input:
  - Node features: [52 comunas × F features]
  - Adjacency matrix: [52 × 52] (movilidad)

Model:
  1. GAT Layer 1: heads=8, hidden_dim=64
  2. GAT Layer 2: heads=8, hidden_dim=32
  3. GAT Layer 3: heads=1, hidden_dim=16
  4. Dense: → 1 (predicción casos próxima semana)

Output:
  - Predicción: casos de influenza por comuna (semana t+1)

Loss: MSE o Huber Loss
Optimizer: Adam
Scheduler: ReduceLROnPlateau
```

---

## 📦 Estructura de Archivos Propuesta

```
GAT Influenza/
├── datos/                          # Datos raw (ya existen)
├── datos_procesados/               # Datos limpios y agregados
│   ├── influenza_semanal.parquet
│   ├── features_nodos.parquet
│   ├── matriz_movilidad.npz
│   └── metadata_comunas.csv
├── notebooks/                      # EDA y experimentación
│   ├── 01_EDA_datos.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_construccion_grafo.ipynb
├── src/                            # Código modular
│   ├── data/
│   │   ├── preprocessing.py
│   │   ├── feature_engineering.py
│   │   └── graph_builder.py
│   ├── models/
│   │   ├── gat_model.py
│   │   └── trainer.py
│   └── utils/
│       ├── metrics.py
│       └── visualization.py
├── experiments/                    # Resultados de entrenamientos
├── requirements.txt
└── README_ESTRUCTURA.md           # Este archivo
```

---

## 🚀 Próximos Pasos

1. ✅ **Análisis exploratorio completo**
2. ⏳ **Script de preprocesamiento y limpieza**
3. ⏳ **Construcción del grafo de movilidad**
4. ⏳ **Feature engineering**
5. ⏳ **Implementación del modelo GAT**
6. ⏳ **Entrenamiento y evaluación**

---

## 📝 Notas Importantes

- **Años faltantes (2022-2023)**: Usar interpolación lineal de movilidad
- **Normalización**: Usar tasas por 100k habitantes para comparabilidad
- **Validación temporal**: NO usar shuffle, respetar orden temporal
- **Métrica principal**: RMSE y MAE por comuna
- **Baseline**: Modelo ARIMA por comuna (para comparación)
