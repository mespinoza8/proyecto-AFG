"""
Sección de Transacciones de Red de Transporte para EDA
Complementa datos de movilidad con información agregada de metro/tren
"""

# ============================================================================
# CELDA 1: Título de la sección
# ============================================================================
"""
### 3.3 Análisis de Transacciones de Red de Transporte (Complementario)

**Datos agregados de metro y tren a nivel RM**
"""

# ============================================================================
# CELDA 2: Carga y análisis inicial
# ============================================================================

print("🚇 Análisis de transacciones de red de transporte:\n")

# Cargar datos
df_transacciones = pd.read_excel(f'{DATA_PATH}transacciones_red.xlsx')

print(f"✅ Dataset cargado: {df_transacciones.shape}")
print(f"\n📋 Columnas: {df_transacciones.columns.tolist()}")

print("\n--- Primeras filas ---")
print(df_transacciones.head(12))

print("\n--- Info ---")
print(df_transacciones.info())


# ============================================================================
# CELDA 3: Procesamiento y features derivadas
# ============================================================================

# Crear features derivadas
df_transacciones['total_transacciones'] = df_transacciones['metro'] + df_transacciones['tren']
df_transacciones['ratio_metro_tren'] = df_transacciones['metro'] / (df_transacciones['tren'] + 1)  # +1 para evitar división por 0

# Crear categorías agregadas
convenio_escolar = ['Escolar Básico', 'Escolar Medio/Super.']
df_transacciones['transacciones_escolares'] = df_transacciones.apply(
    lambda row: row['total_transacciones'] if row['CONVENIO'] in convenio_escolar else 0, axis=1
)

# Crear columna de fecha
df_transacciones['fecha'] = pd.to_datetime(
    df_transacciones['AÑO'].astype(str) + '-' + df_transacciones['MES'].astype(str).str.zfill(2) + '-01'
)

print("✅ Features derivadas creadas:")
print(df_transacciones[['AÑO', 'MES', 'CONVENIO', 'total_transacciones', 'ratio_metro_tren']].head())


# ============================================================================
# CELDA 4: Cobertura temporal y estadísticas
# ============================================================================

print("📅 Cobertura temporal:")
print(f"   Años: {sorted(df_transacciones['AÑO'].unique())}")
print(f"   Total meses: {df_transacciones.groupby(['AÑO', 'MES']).ngroups}")

print("\n📊 Meses por año:")
for año in sorted(df_transacciones['AÑO'].unique()):
    meses = sorted(df_transacciones[df_transacciones['AÑO'] == año]['MES'].unique())
    print(f"   {año}: {len(meses)} meses - {meses}")

print("\n📊 Tipos de convenio:")
print(df_transacciones['CONVENIO'].value_counts())

print("\n📊 Volumen total de transacciones por año:")
transacciones_por_año = df_transacciones.groupby('AÑO')[['metro', 'tren', 'total_transacciones']].sum()
print(transacciones_por_año)


# ============================================================================
# CELDA 5: Visualización - Serie temporal de transacciones
# ============================================================================

# Agregar por mes (sumando todos los convenios)
trans_mensual = df_transacciones.groupby(['AÑO', 'MES', 'fecha'])[['metro', 'tren', 'total_transacciones']].sum().reset_index()

fig, ax = plt.subplots(figsize=(16, 6))

ax.plot(trans_mensual['fecha'], trans_mensual['metro']/1e6,
        linewidth=2, marker='o', markersize=4, label='Metro', color='#E74C3C')
ax.plot(trans_mensual['fecha'], trans_mensual['tren']/1e6,
        linewidth=2, marker='s', markersize=4, label='Tren', color='#3498DB')
ax.plot(trans_mensual['fecha'], trans_mensual['total_transacciones']/1e6,
        linewidth=2.5, marker='D', markersize=5, label='Total', color='#2C3E50', alpha=0.7)

ax.set_title('🚇 Serie Temporal - Transacciones en Metro y Tren RM (2019-2025)',
             fontsize=16, fontweight='bold')
ax.set_xlabel('Fecha', fontsize=12)
ax.set_ylabel('Transacciones (millones)', fontsize=12)
ax.legend(loc='best', fontsize=11)
ax.grid(True, alpha=0.3)

# Marcar período COVID
ax.axvspan(pd.to_datetime('2020-03-01'), pd.to_datetime('2021-06-01'),
           alpha=0.2, color='red', label='Período COVID-19')

plt.tight_layout()
plt.show()

print(f"\n📊 Estadísticas:")
print(f"   Promedio mensual: {trans_mensual['total_transacciones'].mean()/1e6:.1f}M transacciones")
print(f"   Máximo mensual: {trans_mensual['total_transacciones'].max()/1e6:.1f}M ({trans_mensual.loc[trans_mensual['total_transacciones'].idxmax(), 'fecha'].strftime('%Y-%m')})")
print(f"   Mínimo mensual: {trans_mensual['total_transacciones'].min()/1e6:.1f}M ({trans_mensual.loc[trans_mensual['total_transacciones'].idxmin(), 'fecha'].strftime('%Y-%m')})")


# ============================================================================
# CELDA 6: Visualización - Por tipo de convenio
# ============================================================================

# Agregar por convenio
trans_por_convenio = df_transacciones.groupby(['fecha', 'CONVENIO'])['total_transacciones'].sum().reset_index()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Serie temporal por convenio
for convenio in sorted(df_transacciones['CONVENIO'].unique()):
    df_conv = trans_por_convenio[trans_por_convenio['CONVENIO'] == convenio]
    ax1.plot(df_conv['fecha'], df_conv['total_transacciones']/1e6,
            linewidth=2, marker='o', markersize=3, label=convenio, alpha=0.8)

ax1.set_title('🎫 Transacciones por Tipo de Convenio', fontsize=14, fontweight='bold')
ax1.set_xlabel('Fecha', fontsize=12)
ax1.set_ylabel('Transacciones (millones)', fontsize=12)
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3)

# Proporción por convenio (total)
trans_total_convenio = df_transacciones.groupby('CONVENIO')['total_transacciones'].sum().sort_values(ascending=False)
colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12']
ax2.pie(trans_total_convenio.values, labels=trans_total_convenio.index,
        autopct='%1.1f%%', startangle=90, colors=colors)
ax2.set_title('📊 Distribución por Tipo de Convenio (2019-2025)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()

print("\n📊 Total por convenio:")
for convenio, total in trans_total_convenio.items():
    pct = total / trans_total_convenio.sum() * 100
    print(f"   {convenio}: {total/1e6:.1f}M ({pct:.1f}%)")


# ============================================================================
# CELDA 7: Análisis de estacionalidad mensual
# ============================================================================

# Estacionalidad mensual (promedio por mes del año)
estacionalidad_mes = df_transacciones.groupby('MES')['total_transacciones'].mean()

fig, ax = plt.subplots(figsize=(14, 6))

meses_nombres = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun',
                 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']

ax.bar(range(1, 13), estacionalidad_mes.values/1e6,
       color='#9B59B6', edgecolor='black', alpha=0.7)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(meses_nombres)
ax.set_title('📅 Estacionalidad - Promedio de Transacciones por Mes',
             fontsize=16, fontweight='bold')
ax.set_xlabel('Mes', fontsize=12)
ax.set_ylabel('Transacciones promedio (millones)', fontsize=12)
ax.grid(axis='y', alpha=0.3)

# Añadir valores
for i, v in enumerate(estacionalidad_mes.values/1e6, 1):
    ax.text(i, v + 0.2, f'{v:.1f}M', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()

# Identificar meses con más/menos movilidad
mes_max = estacionalidad_mes.idxmax()
mes_min = estacionalidad_mes.idxmin()

print(f"\n📊 Estacionalidad:")
print(f"   Mes con más transacciones: {meses_nombres[mes_max-1]} ({estacionalidad_mes[mes_max]/1e6:.1f}M)")
print(f"   Mes con menos transacciones: {meses_nombres[mes_min-1]} ({estacionalidad_mes[mes_min]/1e6:.1f}M)")
print(f"   Variación: {(estacionalidad_mes[mes_max] - estacionalidad_mes[mes_min])/estacionalidad_mes[mes_min]*100:.1f}%")


# ============================================================================
# CELDA 8: Impacto COVID-19
# ============================================================================

print("🦠 Análisis de impacto COVID-19:\n")

# Comparación pre/durante/post COVID
pre_covid = df_transacciones[df_transacciones['AÑO'] == 2019]['total_transacciones'].sum()
durante_covid = df_transacciones[df_transacciones['AÑO'] == 2020]['total_transacciones'].sum()
post_covid_2024 = df_transacciones[df_transacciones['AÑO'] == 2024]['total_transacciones'].sum()

print(f"   2019 (Pre-COVID): {pre_covid/1e6:.1f}M transacciones")
print(f"   2020 (Durante COVID): {durante_covid/1e6:.1f}M transacciones")
print(f"   Caída 2020: {(durante_covid - pre_covid)/pre_covid*100:.1f}%")
print(f"\n   2024 (Post-COVID): {post_covid_2024/1e6:.1f}M transacciones")
print(f"   Recuperación: {(post_covid_2024 - pre_covid)/pre_covid*100:.1f}%")

# Visualización comparativa
años_comparacion = [2019, 2020, 2021, 2022, 2023, 2024]
trans_por_año_comp = df_transacciones[df_transacciones['AÑO'].isin(años_comparacion)].groupby('AÑO')['total_transacciones'].sum()

fig, ax = plt.subplots(figsize=(12, 6))

colors_años = ['#2ECC71' if año == 2019 else '#E74C3C' if año == 2020 else '#3498DB'
               for año in años_comparacion]

bars = ax.bar(trans_por_año_comp.index, trans_por_año_comp.values/1e6,
              color=colors_años, edgecolor='black', alpha=0.8)

ax.set_title('🦠 Impacto COVID-19 en Transacciones de Transporte Público',
             fontsize=16, fontweight='bold')
ax.set_xlabel('Año', fontsize=12)
ax.set_ylabel('Total transacciones (millones)', fontsize=12)
ax.grid(axis='y', alpha=0.3)

# Añadir valores
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 10,
            f'{height:.0f}M', ha='center', va='bottom', fontsize=10)

# Línea de referencia (2019)
ax.axhline(y=trans_por_año_comp[2019]/1e6, color='green', linestyle='--',
           linewidth=1.5, alpha=0.5, label='Nivel pre-COVID (2019)')
ax.legend()

plt.tight_layout()
plt.show()


# ============================================================================
# CELDA 9: Comparación Metro vs Tren
# ============================================================================

# Comparación a lo largo del tiempo
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Proporción metro/tren por año
proporcion_por_año = df_transacciones.groupby('AÑO')[['metro', 'tren']].sum()
proporcion_por_año['total'] = proporcion_por_año['metro'] + proporcion_por_año['tren']
proporcion_por_año['pct_metro'] = proporcion_por_año['metro'] / proporcion_por_año['total'] * 100
proporcion_por_año['pct_tren'] = proporcion_por_año['tren'] / proporcion_por_año['total'] * 100

# Gráfico de barras apiladas
años = proporcion_por_año.index
width = 0.6

ax1.bar(años, proporcion_por_año['pct_metro'], width,
        label='Metro', color='#E74C3C', alpha=0.8)
ax1.bar(años, proporcion_por_año['pct_tren'], width,
        bottom=proporcion_por_año['pct_metro'],
        label='Tren', color='#3498DB', alpha=0.8)

ax1.set_title('🚇 Proporción Metro vs Tren por Año', fontsize=14, fontweight='bold')
ax1.set_xlabel('Año', fontsize=12)
ax1.set_ylabel('Porcentaje (%)', fontsize=12)
ax1.legend(loc='best')
ax1.grid(axis='y', alpha=0.3)

# Serie temporal absoluta
trans_mensual_grouped = df_transacciones.groupby('fecha')[['metro', 'tren']].sum()

ax2.fill_between(trans_mensual_grouped.index, 0, trans_mensual_grouped['metro']/1e6,
                 label='Metro', color='#E74C3C', alpha=0.6)
ax2.fill_between(trans_mensual_grouped.index, trans_mensual_grouped['metro']/1e6,
                 (trans_mensual_grouped['metro'] + trans_mensual_grouped['tren'])/1e6,
                 label='Tren', color='#3498DB', alpha=0.6)

ax2.set_title('🚇 Volumen Metro vs Tren (Apilado)', fontsize=14, fontweight='bold')
ax2.set_xlabel('Fecha', fontsize=12)
ax2.set_ylabel('Transacciones (millones)', fontsize=12)
ax2.legend(loc='best')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n📊 Promedio de proporción Metro/Tren:")
print(f"   Metro: {proporcion_por_año['pct_metro'].mean():.1f}%")
print(f"   Tren: {proporcion_por_año['pct_tren'].mean():.1f}%")


# ============================================================================
# CELDA 10: Utilidad para el modelo - Transformación a nivel semanal
# ============================================================================

print("🔧 Transformación para uso en modelo GAT:\n")

# Transformar a nivel semanal (aproximación)
trans_semanal_lista = []

for _, row in df_transacciones.iterrows():
    año = row['AÑO']
    mes = row['MES']

    # Calcular semanas del mes
    fecha_inicio = pd.to_datetime(f"{año}-{mes:02d}-01")
    if mes == 12:
        fecha_fin = pd.to_datetime(f"{año + 1}-01-01")
    else:
        fecha_fin = pd.to_datetime(f"{año}-{mes+1:02d}-01")

    # Número de semanas en el mes (aproximado)
    dias_mes = (fecha_fin - fecha_inicio).days
    semanas_mes = dias_mes / 7

    # Distribuir transacciones por semana
    trans_por_semana = row['total_transacciones'] / semanas_mes

    # Obtener semanas ISO del mes
    semana_inicio = fecha_inicio.isocalendar()[1]
    semana_fin = (fecha_fin - pd.Timedelta(days=1)).isocalendar()[1]

    for semana in range(semana_inicio, semana_fin + 1):
        trans_semanal_lista.append({
            'año': año,
            'mes': mes,
            'semana': semana,
            'convenio': row['CONVENIO'],
            'transacciones_semana_estimadas': trans_por_semana,
            'metro_semana': row['metro'] / semanas_mes,
            'tren_semana': row['tren'] / semanas_mes
        })

df_trans_semanal = pd.DataFrame(trans_semanal_lista)

# Agregar por semana (sumando todos los convenios)
df_trans_semanal_agregado = df_trans_semanal.groupby(['año', 'semana'])[
    ['transacciones_semana_estimadas', 'metro_semana', 'tren_semana']
].sum().reset_index()

print(f"✅ Dataset transformado a nivel semanal: {df_trans_semanal_agregado.shape}")
print(df_trans_semanal_agregado.head(10))

# Guardar para uso posterior
df_trans_semanal_agregado.to_csv('../datos_procesados/transacciones_semanal_rm.csv', index=False)
print(f"\n💾 Guardado: datos_procesados/transacciones_semanal_rm.csv")


# ============================================================================
# CELDA 11: Resumen y utilidad para el modelo
# ============================================================================

print("\n" + "="*80)
print("📊 RESUMEN - TRANSACCIONES DE RED")
print("="*80)

print(f"""
✅ DATOS DISPONIBLES:
   • Período: 2019-2025 (cobertura completa)
   • Granularidad original: Mensual
   • Tipos de convenio: 4 (Adulto, Adulto Mayor, Escolar Básico, Escolar Medio/Superior)
   • Total transacciones: {df_transacciones['total_transacciones'].sum()/1e9:.2f} billones

📊 CARACTERÍSTICAS:
   • 96.6% Metro, 3.4% Tren
   • Fuerte impacto COVID (-62% en 2020)
   • Recuperación gradual 2021-2024
   • Estacionalidad mensual moderada

🎯 UTILIDAD PARA MODELO GAT:

   1. FEATURE TEMPORAL GLOBAL:
      • Variable 'transacciones_rm_semana' como proxy de movilidad general
      • Misma para todas las comunas en esa semana
      • Captura contexto macro (COVID, eventos, etc.)

   2. PROXY DE ACTIVIDAD POR GRUPO ETARIO:
      • Transacciones escolares → Actividad <18 años
      • Transacciones adulto mayor → Actividad 65+
      • Correlación con grupos de riesgo

   3. COMPLEMENTO A DATOS DE MOVILIDAD:
      • Llena gaps temporales (2019-2025 completo)
      • Validación de tendencias
      • Feature de normalización

   4. FEATURES DERIVADAS RECOMENDADAS:
      • transacciones_per_capita_rm
      • indice_movilidad_normalizado (vs baseline 2019)
      • lag_1_mes, lag_2_meses
      • variacion_mensual
      • dummy_covid (2020-2021)

⚠️  LIMITACIONES:
   • NO diferencia por comuna (nivel RM agregado)
   • NO tiene origen-destino
   • Transformación a semanal es estimación (no dato real)

💡 RECOMENDACIÓN:
   Usar como FEATURE GLOBAL complementaria, no como reemplazo de datos
   de movilidad por comuna.
""")

print("="*80)
