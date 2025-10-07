"""
Sección de Calidad del Aire Actualizada para EDA
Incluye interpolación espacial para comunas sin datos
"""

import pandas as pd
from matplotlib import pyplot as plt
# ============================================================================
# CELDA 1: Carga y análisis inicial
# ============================================================================

print("🌫️  Análisis de calidad del aire:\n")

# Cargar datos de aire (nuevo dataset)
df_aire = pd.read_csv('/Users/mespinoza/Desktop/GAT Influenza/datos/datos_aire.csv')
df_aire['date'] = pd.to_datetime(df_aire['date'])
df_aire['year'] = df_aire['date'].dt.year
df_aire['month'] = df_aire['date'].dt.month
df_aire['week'] = df_aire['date'].dt.isocalendar().week

print(f"✅ Dataset cargado: {df_aire.shape}")
print(f"\n📅 Rango temporal: {df_aire['date'].min()} a {df_aire['date'].max()}")
print(f"📊 Años: {sorted(df_aire['year'].unique())}")
print(f"🏘️  Localidades: {df_aire['locality'].nunique()}")
print(f"📊 Parámetros: {df_aire['parameter'].unique()}")

print("\n--- Primeras filas ---")
print(df_aire.head(10))

print("\n--- Info del dataset ---")
print(df_aire.info())


# ============================================================================
# CELDA 2: Filtrar datos de la RM
# ============================================================================

# Normalizar nombres para matching
def normalizar_comuna(nombre):
    import unicodedata
    if pd.isna(nombre):
        return ''
    nombre = ''.join(c for c in unicodedata.normalize('NFD', str(nombre))
                     if unicodedata.category(c) != 'Mn')
    return nombre.upper().strip()

# Obtener comunas de influenza (target)
comunas_influenza_set = set([normalizar_comuna(c) for c in df_influenza['ComunaGlosa'].unique()])

# Filtrar aire por comunas RM
df_aire['locality_norm'] = df_aire['locality'].apply(normalizar_comuna)
df_aire_rm = df_aire[df_aire['locality_norm'].isin(comunas_influenza_set)].copy()

print(f"📊 Filtrado por RM:")
print(f"   • Total registros originales: {len(df_aire):,}")
print(f"   • Registros RM: {len(df_aire_rm):,}")
print(f"   • Comunas RM con datos: {df_aire_rm['locality_norm'].nunique()}")

# Identificar comunas con y sin datos
comunas_con_aire = set(df_aire_rm['locality_norm'].unique())
comunas_sin_aire = comunas_influenza_set - comunas_con_aire

print(f"\n✅ Comunas CON datos de aire ({len(comunas_con_aire)}):")
for comuna in sorted(comunas_con_aire):
    print(f"   • {comuna}")

print(f"\n⚠️  Comunas SIN datos de aire ({len(comunas_sin_aire)}):")
for comuna in sorted(comunas_sin_aire):
    print(f"   • {comuna}")


# ============================================================================
# CELDA 3: Estadísticas por parámetro
# ============================================================================

print("📊 Registros por parámetro:")
print(df_aire_rm['parameter'].value_counts())

print("\n📊 Estadísticas de valores por parámetro:")
for param in df_aire_rm['parameter'].unique():
    df_param = df_aire_rm[df_aire_rm['parameter'] == param]
    print(f"\n{param.upper()}:")
    print(df_param['value'].describe())


# ============================================================================
# CELDA 4: Agregar a nivel semanal por comuna
# ============================================================================

# Agregar a nivel semanal
aire_semanal = df_aire_rm.groupby(
    ['locality_norm', 'year', 'week', 'parameter']
)['value'].agg(['mean', 'min', 'max', 'count']).reset_index()

print(f"📊 Dataset aire semanal: {aire_semanal.shape}")
print(aire_semanal.head(10))

# Pivot para tener columnas por parámetro
aire_semanal_pivot = aire_semanal.pivot_table(
    index=['locality_norm', 'year', 'week'],
    columns='parameter',
    values='mean',
    aggfunc='first'
).reset_index()

aire_semanal_pivot.columns.name = None
if 'pm10' in aire_semanal_pivot.columns:
    aire_semanal_pivot.rename(columns={'pm10': 'pm10_mean'}, inplace=True)
if 'pm25' in aire_semanal_pivot.columns:
    aire_semanal_pivot.rename(columns={'pm25': 'pm25_mean'}, inplace=True)

print(f"\n📊 Dataset pivotado: {aire_semanal_pivot.shape}")
print(aire_semanal_pivot.head())


# ============================================================================
# CELDA 5: Interpolación espacial para comunas sin datos
# ============================================================================

print("🗺️  Interpolación espacial para comunas sin datos de aire...\n")

# Cargar shapefile de comunas
import geopandas as gpd
from shapely import wkt

df_comunas_geo = pd.read_csv('/Users/mespinoza/Desktop/GAT Influenza/datos/comunas.csv')
df_comunas_geo['geometry'] = df_comunas_geo['geometry'].apply(wkt.loads)
gdf_comunas = gpd.GeoDataFrame(df_comunas_geo, geometry='geometry')
gdf_comunas['Comuna_norm'] = gdf_comunas['Comuna'].apply(normalizar_comuna)

# Calcular centroides
gdf_comunas['centroid'] = gdf_comunas.geometry.centroid

print(f"✅ Shapefile cargado: {len(gdf_comunas)} comunas")

# Función de interpolación por k-vecinos más cercanos
def interpolar_aire_por_vecindad(comuna_sin_datos, gdf_comunas, aire_semanal_pivot, k=3):
    """
    Interpola valores de aire para una comuna basándose en sus k vecinos más cercanos
    """
    # Obtener centroide de la comuna sin datos
    centroid_comuna = gdf_comunas[gdf_comunas['Comuna_norm'] == comuna_sin_datos]['centroid'].iloc[0]

    # Calcular distancias a todas las comunas con datos
    comunas_con_datos_lista = list(comunas_con_aire)
    distancias = []

    for comuna_con_datos in comunas_con_datos_lista:
        if comuna_con_datos in gdf_comunas['Comuna_norm'].values:
            centroid_vecino = gdf_comunas[gdf_comunas['Comuna_norm'] == comuna_con_datos]['centroid'].iloc[0]
            dist = centroid_comuna.distance(centroid_vecino)
            distancias.append((comuna_con_datos, dist))

    # Ordenar por distancia y tomar k más cercanos
    distancias.sort(key=lambda x: x[1])
    vecinos = distancias[:k]

    # Obtener datos de vecinos
    vecinos_comunas = [v[0] for v in vecinos]
    vecinos_dists = [v[1] for v in vecinos]

    # Calcular pesos (inverso de la distancia)
    pesos = [1.0 / (d + 0.001) for d in vecinos_dists]  # +0.001 para evitar división por 0
    suma_pesos = sum(pesos)
    pesos_norm = [p / suma_pesos for p in pesos]

    return vecinos_comunas, pesos_norm

# Crear dataset interpolado
aire_interpolado_lista = []

for comuna_sin_datos in sorted(comunas_sin_aire):
    if comuna_sin_datos not in gdf_comunas['Comuna_norm'].values:
        print(f"⚠️  {comuna_sin_datos} no encontrada en shapefile, saltando...")
        continue

    # Obtener vecinos y pesos
    vecinos, pesos = interpolar_aire_por_vecindad(comuna_sin_datos, gdf_comunas, aire_semanal_pivot, k=3)

    print(f"📍 {comuna_sin_datos}:")
    print(f"   Vecinos: {', '.join(vecinos)}")
    print(f"   Pesos: {[f'{p:.2f}' for p in pesos]}")

    # Interpolar valores por año y semana
    for year in aire_semanal_pivot['year'].unique():
        for week in range(1, 54):
            # Obtener valores de vecinos
            valores_vecinos = aire_semanal_pivot[
                (aire_semanal_pivot['locality_norm'].isin(vecinos)) &
                (aire_semanal_pivot['year'] == year) &
                (aire_semanal_pivot['week'] == week)
            ]

            if len(valores_vecinos) > 0:
                # Calcular promedio ponderado
                pm10_interpolado = 0
                pm25_interpolado = 0

                for i, vecino in enumerate(vecinos):
                    vals = valores_vecinos[valores_vecinos['locality_norm'] == vecino]
                    if len(vals) > 0:
                        if 'pm10_mean' in vals.columns and pd.notna(vals['pm10_mean'].iloc[0]):
                            pm10_interpolado += vals['pm10_mean'].iloc[0] * pesos[i]
                        if 'pm25_mean' in vals.columns and pd.notna(vals['pm25_mean'].iloc[0]):
                            pm25_interpolado += vals['pm25_mean'].iloc[0] * pesos[i]

                aire_interpolado_lista.append({
                    'locality_norm': comuna_sin_datos,
                    'year': year,
                    'week': week,
                    'pm10_mean': pm10_interpolado if pm10_interpolado > 0 else np.nan,
                    'pm25_mean': pm25_interpolado if pm25_interpolado > 0 else np.nan,
                    'interpolado': True
                })

# Crear dataframe interpolado
df_aire_interpolado = pd.DataFrame(aire_interpolado_lista)

print(f"\n✅ Interpolación completada: {len(df_aire_interpolado):,} registros generados")

# Combinar datos originales con interpolados
aire_semanal_pivot['interpolado'] = False
aire_completo = pd.concat([aire_semanal_pivot, df_aire_interpolado], ignore_index=True)

print(f"\n📊 Dataset completo de aire:")
print(f"   • Total registros: {len(aire_completo):,}")
print(f"   • Registros originales: {len(aire_semanal_pivot):,}")
print(f"   • Registros interpolados: {len(df_aire_interpolado):,}")
print(f"   • Comunas cubiertas: {aire_completo['locality_norm'].nunique()}")


# ============================================================================
# CELDA 6: Visualización - Serie temporal PM2.5
# ============================================================================

# Serie temporal de PM2.5 (promedio RM)
aire_temporal = aire_completo[aire_completo['interpolado'] == False].copy()
aire_temporal['fecha'] = pd.to_datetime(
    aire_temporal['year'].astype(str) + '-W' + aire_temporal['week'].astype(str).str.zfill(2) + '-1',
    format='%Y-W%W-%w',
    errors='coerce'
)

pm25_temporal = aire_temporal.groupby('fecha')['pm25_mean'].mean().reset_index()

fig, ax = plt.subplots(figsize=(16, 6))
ax.plot(pm25_temporal['fecha'], pm25_temporal['pm25_mean'], linewidth=2, color='#8B4513', alpha=0.8)
ax.fill_between(pm25_temporal['fecha'], pm25_temporal['pm25_mean'], alpha=0.3, color='#8B4513')
ax.set_title('🌫️  Serie Temporal - PM2.5 Promedio RM', fontsize=16, fontweight='bold')
ax.set_xlabel('Fecha', fontsize=12)
ax.set_ylabel('PM2.5 (µg/m³)', fontsize=12)
ax.grid(True, alpha=0.3)
ax.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='Nivel WHO (50 µg/m³)')
ax.legend()
plt.tight_layout()
plt.show()

print(f"\n📊 Estadísticas PM2.5:")
print(f"   • Promedio: {pm25_temporal['pm25_mean'].mean():.1f} µg/m³")
print(f"   • Máximo: {pm25_temporal['pm25_mean'].max():.1f} µg/m³")
print(f"   • % días sobre norma WHO: {(pm25_temporal['pm25_mean'] > 50).sum() / len(pm25_temporal) * 100:.1f}%")


# ============================================================================
# CELDA 7: Visualización - Comparación original vs interpolado
# ============================================================================

# Seleccionar una comuna interpolada para visualizar
comuna_ejemplo = list(comunas_sin_aire)[0] if len(comunas_sin_aire) > 0 else None

if comuna_ejemplo:
    # Obtener vecinos usados
    vecinos, pesos = interpolar_aire_por_vecindad(comuna_ejemplo, gdf_comunas, aire_semanal_pivot, k=3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # PM2.5 de vecinos
    for vecino in vecinos:
        datos_vecino = aire_completo[
            (aire_completo['locality_norm'] == vecino) &
            (aire_completo['interpolado'] == False) &
            (aire_completo['year'] == 2024)
        ].sort_values('week')

        if len(datos_vecino) > 0 and 'pm25_mean' in datos_vecino.columns:
            ax1.plot(datos_vecino['week'], datos_vecino['pm25_mean'],
                    marker='o', label=vecino, alpha=0.7, linewidth=1.5)

    # Datos interpolados
    datos_interpolados = aire_completo[
        (aire_completo['locality_norm'] == comuna_ejemplo) &
        (aire_completo['interpolado'] == True) &
        (aire_completo['year'] == 2024)
    ].sort_values('week')

    if len(datos_interpolados) > 0 and 'pm25_mean' in datos_interpolados.columns:
        ax1.plot(datos_interpolados['week'], datos_interpolados['pm25_mean'],
                marker='s', label=f'{comuna_ejemplo} (interpolado)',
                color='red', linewidth=2, markersize=4)

    ax1.set_title(f'🔍 Interpolación para {comuna_ejemplo} (2024)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Semana', fontsize=12)
    ax1.set_ylabel('PM2.5 (µg/m³)', fontsize=12)
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)

    # PM10 (similar)
    for vecino in vecinos:
        datos_vecino = aire_completo[
            (aire_completo['locality_norm'] == vecino) &
            (aire_completo['interpolado'] == False) &
            (aire_completo['year'] == 2024)
        ].sort_values('week')

        if len(datos_vecino) > 0 and 'pm10_mean' in datos_vecino.columns:
            ax2.plot(datos_vecino['week'], datos_vecino['pm10_mean'],
                    marker='o', label=vecino, alpha=0.7, linewidth=1.5)

    if len(datos_interpolados) > 0 and 'pm10_mean' in datos_interpolados.columns:
        ax2.plot(datos_interpolados['week'], datos_interpolados['pm10_mean'],
                marker='s', label=f'{comuna_ejemplo} (interpolado)',
                color='red', linewidth=2, markersize=4)

    ax2.set_title(f'🔍 Interpolación PM10 para {comuna_ejemplo} (2024)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Semana', fontsize=12)
    ax2.set_ylabel('PM10 (µg/m³)', fontsize=12)
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ============================================================================
# CELDA 8: Guardar dataset procesado
# ============================================================================

# Guardar para uso posterior
aire_completo.to_parquet('../datos_procesados/aire_semanal_completo.parquet', index=False)
print(f"\n💾 Dataset guardado: datos_procesados/aire_semanal_completo.parquet")

print(f"\n✅ Resumen final:")
print(f"   • Comunas con datos originales: {len(comunas_con_aire)}")
print(f"   • Comunas interpoladas: {len(comunas_sin_aire)}")
print(f"   • Cobertura total: {aire_completo['locality_norm'].nunique()}/{len(comunas_influenza_set)}")
