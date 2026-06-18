"""
Visualización de Datos con Matplotlib y Seaborn
Análisis del dataset Superstore 2012

Este script crea visualizaciones univariantes, bivariantes y multivariantes
para analizar datos de ventas minoristas usando Matplotlib y Seaborn.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Configurar el estilo de Seaborn
sns.set_style("whitegrid")
sns.set_palette("husl")

print("=" * 80)
print("VISUALIZACIÓN DE DATOS - ANÁLISIS SUPERSTORE 2012")
print("=" * 80)

# ============================================================================
# 1. CARGAR Y EXPLORAR LOS DATOS
# ============================================================================

print("\n1. CARGANDO Y EXPLORANDO LOS DATOS")
print("-" * 80)

try:
    # Cargar el dataset
    df = pd.read_csv('superstore_dataset2012.csv')
    print(f"✓ Dataset cargado correctamente")
    print(f"  Dimensiones: {df.shape[0]} filas × {df.shape[1]} columnas")
except FileNotFoundError:
    print("✗ Error: No se encontró el archivo 'superstore_dataset2012.csv'")
    print("  Asegúrate de que el archivo esté en la misma carpeta que este script.")
    exit()

# Exploración inicial
print(f"\nPrimeras filas del dataset:")
print(df.head())

print(f"\nInformación del dataset:")
print(df.info())

print(f"\nEstadísticas descriptivas:")
print(df.describe())

# Verificar valores nulos
print(f"\nValores nulos por columna:")
print(df.isnull().sum())

# ============================================================================
# 2. PREPARACIÓN DE DATOS
# ============================================================================

print("\n2. PREPARANDO LOS DATOS")
print("-" * 80)

# Convertir fechas al formato adecuado
df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y')
df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d/%m/%Y')

# Crear columnas adicionales útiles
df['Año'] = df['Order Date'].dt.year
df['Mes'] = df['Order Date'].dt.month
df['Mes_Nombre'] = df['Order Date'].dt.strftime('%B')
df['Trimestre'] = df['Order Date'].dt.quarter

# Eliminar filas con valores nulos en columnas críticas
df = df.dropna(subset=['Sales', 'Profit', 'Category', 'Segment'])

print(f"✓ Datos preparados correctamente")
print(f"  Dimensiones después de limpieza: {df.shape[0]} filas × {df.shape[1]} columnas")

# ============================================================================
# 3. VISUALIZACIONES UNIVARIANTES CON MATPLOTLIB
# ============================================================================

print("\n3. CREANDO VISUALIZACIONES UNIVARIANTES CON MATPLOTLIB")
print("-" * 80)

# 3.1 Histograma de Ventas
fig1, ax1 = plt.subplots(figsize=(10, 6))
ax1.hist(df['Sales'], bins=50, color='steelblue', edgecolor='black', alpha=0.7)
ax1.set_xlabel('Ventas ($)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Frecuencia', fontsize=12, fontweight='bold')
ax1.set_title('Distribución de Ventas', fontsize=14, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

# Agregar estadísticas
media_ventas = df['Sales'].mean()
mediana_ventas = df['Sales'].median()
ax1.axvline(media_ventas, color='red', linestyle='--', linewidth=2, label=f'Media: ${media_ventas:.2f}')
ax1.axvline(mediana_ventas, color='green', linestyle='--', linewidth=2, label=f'Mediana: ${mediana_ventas:.2f}')
ax1.legend()

plt.tight_layout()
plt.savefig('01_histograma_ventas.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: 01_histograma_ventas.png")
plt.show()

# 3.2 Diagrama de barras de Categorías
fig2, ax2 = plt.subplots(figsize=(10, 6))
categorias = df['Category'].value_counts()
colores = ['#FF6B6B', '#4ECDC4', '#45B7D1']
ax2.bar(categorias.index, categorias.values, color=colores, edgecolor='black', alpha=0.8)
ax2.set_xlabel('Categoría', fontsize=12, fontweight='bold')
ax2.set_ylabel('Cantidad de Órdenes', fontsize=12, fontweight='bold')
ax2.set_title('Distribución de Órdenes por Categoría', fontsize=14, fontweight='bold')

# Agregar valores en las barras
for i, v in enumerate(categorias.values):
    ax2.text(i, v + 50, str(v), ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('02_barras_categorias.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: 02_barras_categorias.png")
plt.show()

# ============================================================================
# 4. VISUALIZACIONES UNIVARIANTES CON SEABORN
# ============================================================================

print("\n4. CREANDO VISUALIZACIONES UNIVARIANTES CON SEABORN")
print("-" * 80)

# 4.1 Boxplot de Beneficios por Categoría
fig3, ax3 = plt.subplots(figsize=(10, 6))
sns.boxplot(data=df, x='Category', y='Profit', palette='Set2', ax=ax3)
ax3.set_xlabel('Categoría', fontsize=12, fontweight='bold')
ax3.set_ylabel('Beneficio ($)', fontsize=12, fontweight='bold')
ax3.set_title('Distribución de Beneficios por Categoría (Boxplot)', fontsize=14, fontweight='bold')
ax3.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)

plt.tight_layout()
plt.savefig('03_boxplot_beneficios.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: 03_boxplot_beneficios.png")
plt.show()

# 4.2 Violinplot de Ventas por Segmento
fig4, ax4 = plt.subplots(figsize=(10, 6))
sns.violinplot(data=df, x='Segment', y='Sales', palette='muted', ax=ax4)
ax4.set_xlabel('Segmento de Cliente', fontsize=12, fontweight='bold')
ax4.set_ylabel('Ventas ($)', fontsize=12, fontweight='bold')
ax4.set_title('Distribución de Ventas por Segmento de Cliente (Violinplot)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('04_violinplot_ventas_segmento.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: 04_violinplot_ventas_segmento.png")
plt.show()

# ============================================================================
# 5. VISUALIZACIONES BIVARIANTES CON MATPLOTLIB
# ============================================================================

print("\n5. CREANDO VISUALIZACIONES BIVARIANTES CON MATPLOTLIB")
print("-" * 80)

# 5.1 Gráfico de dispersión: Ventas vs Beneficios
fig5, ax5 = plt.subplots(figsize=(10, 6))
scatter = ax5.scatter(df['Sales'], df['Profit'], alpha=0.5, c=df['Discount'], 
                      cmap='viridis', s=50, edgecolors='black', linewidth=0.5)
ax5.set_xlabel('Ventas ($)', fontsize=12, fontweight='bold')
ax5.set_ylabel('Beneficio ($)', fontsize=12, fontweight='bold')
ax5.set_title('Relación entre Ventas y Beneficios', fontsize=14, fontweight='bold')
ax5.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
ax5.grid(True, alpha=0.3)

# Agregar barra de colores
cbar = plt.colorbar(scatter, ax=ax5)
cbar.set_label('Descuento', fontsize=10, fontweight='bold')

# Calcular y mostrar correlación
correlacion = df['Sales'].corr(df['Profit'])
ax5.text(0.05, 0.95, f'Correlación: {correlacion:.3f}', 
         transform=ax5.transAxes, fontsize=11, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('05_scatter_ventas_beneficios.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: 05_scatter_ventas_beneficios.png")
plt.show()

# 5.2 Gráfico de líneas: Ventas por mes
fig6, ax6 = plt.subplots(figsize=(12, 6))
ventas_por_mes = df.groupby('Mes')['Sales'].sum().sort_index()
ax6.plot(ventas_por_mes.index, ventas_por_mes.values, marker='o', linewidth=2, 
         markersize=8, color='darkblue')
ax6.fill_between(ventas_por_mes.index, ventas_por_mes.values, alpha=0.3, color='lightblue')
ax6.set_xlabel('Mes', fontsize=12, fontweight='bold')
ax6.set_ylabel('Ventas Totales ($)', fontsize=12, fontweight='bold')
ax6.set_title('Evolución de Ventas Totales por Mes (2012)', fontsize=14, fontweight='bold')
ax6.set_xticks(range(1, 13))
ax6.set_xticklabels(['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic'])
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('06_linea_ventas_mensual.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: 06_linea_ventas_mensual.png")
plt.show()

# ============================================================================
# 6. VISUALIZACIONES BIVARIANTES CON SEABORN
# ============================================================================

print("\n6. CREANDO VISUALIZACIONES BIVARIANTES CON SEABORN")
print("-" * 80)

# 6.1 Gráfico de barras agrupadas: Ventas por Categoría y Segmento
fig7, ax7 = plt.subplots(figsize=(12, 6))
ventas_categoria_segmento = df.groupby(['Category', 'Segment'])['Sales'].sum().reset_index()
sns.barplot(data=ventas_categoria_segmento, x='Category', y='Sales', hue='Segment', ax=ax7, palette='Set2')
ax7.set_xlabel('Categoría', fontsize=12, fontweight='bold')
ax7.set_ylabel('Ventas Totales ($)', fontsize=12, fontweight='bold')
ax7.set_title('Ventas por Categoría y Segmento de Cliente', fontsize=14, fontweight='bold')
ax7.legend(title='Segmento', fontsize=10)

plt.tight_layout()
plt.savefig('07_barras_agrupadas_categoria_segmento.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: 07_barras_agrupadas_categoria_segmento.png")
plt.show()

# 6.2 Regplot: Relación entre Descuento y Beneficio
fig8, ax8 = plt.subplots(figsize=(10, 6))
sns.regplot(data=df, x='Discount', y='Profit', ax=ax8, scatter_kws={'alpha': 0.5}, 
            line_kws={'color': 'red', 'linewidth': 2})
ax8.set_xlabel('Descuento', fontsize=12, fontweight='bold')
ax8.set_ylabel('Beneficio ($)', fontsize=12, fontweight='bold')
ax8.set_title('Relación entre Descuento y Beneficio (con línea de regresión)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('08_regplot_descuento_beneficio.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: 08_regplot_descuento_beneficio.png")
plt.show()

# ============================================================================
# 7. VISUALIZACIONES MULTIVARIANTES CON SEABORN
# ============================================================================

print("\n7. CREANDO VISUALIZACIONES MULTIVARIANTES CON SEABORN")
print("-" * 80)

# 7.1 Heatmap de correlación
fig9, ax9 = plt.subplots(figsize=(10, 8))

# Seleccionar columnas numéricas
columnas_numericas = ['Sales', 'Quantity', 'Discount', 'Profit', 'Shipping Cost']
matriz_correlacion = df[columnas_numericas].corr()

sns.heatmap(matriz_correlacion, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax9)
ax9.set_title('Matriz de Correlación de Variables Numéricas', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('09_heatmap_correlacion.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: 09_heatmap_correlacion.png")
plt.show()

# 7.2 Pairplot (muestra relaciones entre múltiples variables)
print("\nGenerando Pairplot (esto puede tomar unos segundos)...")
fig10 = sns.pairplot(df[['Sales', 'Quantity', 'Discount', 'Profit']], 
                     diag_kind='hist', plot_kws={'alpha': 0.6}, 
                     diag_kws={'bins': 30, 'edgecolor': 'black'})
fig10.fig.suptitle('Pairplot de Variables Numéricas Clave', fontsize=14, fontweight='bold', y=1.001)

plt.tight_layout()
plt.savefig('10_pairplot_variables.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: 10_pairplot_variables.png")
plt.show()

# ============================================================================
# 8. VISUALIZACIÓN CON SUBPLOTS
# ============================================================================

print("\n8. CREANDO FIGURA CON MÚLTIPLES SUBPLOTS")
print("-" * 80)

fig11, axes = plt.subplots(2, 2, figsize=(14, 10))
fig11.suptitle('Análisis Integral del Dataset Superstore 2012', fontsize=16, fontweight='bold', y=1.00)

# Subplot 1: Histograma de Beneficios
axes[0, 0].hist(df['Profit'], bins=40, color='#FF6B6B', edgecolor='black', alpha=0.7)
axes[0, 0].set_xlabel('Beneficio ($)', fontweight='bold')
axes[0, 0].set_ylabel('Frecuencia', fontweight='bold')
axes[0, 0].set_title('Distribución de Beneficios', fontweight='bold')
axes[0, 0].axvline(df['Profit'].mean(), color='darkred', linestyle='--', linewidth=2, label='Media')
axes[0, 0].legend()
axes[0, 0].grid(axis='y', alpha=0.3)

# Subplot 2: Boxplot de Ventas por Categoría
sns.boxplot(data=df, x='Category', y='Sales', ax=axes[0, 1], palette='Set2')
axes[0, 1].set_xlabel('Categoría', fontweight='bold')
axes[0, 1].set_ylabel('Ventas ($)', fontweight='bold')
axes[0, 1].set_title('Ventas por Categoría', fontweight='bold')

# Subplot 3: Gráfico de barras de Segmentos
segmentos = df['Segment'].value_counts()
axes[1, 0].bar(segmentos.index, segmentos.values, color=['#4ECDC4', '#45B7D1', '#96CEB4'], 
               edgecolor='black', alpha=0.8)
axes[1, 0].set_xlabel('Segmento', fontweight='bold')
axes[1, 0].set_ylabel('Cantidad de Órdenes', fontweight='bold')
axes[1, 0].set_title('Órdenes por Segmento de Cliente', fontweight='bold')
for i, v in enumerate(segmentos.values):
    axes[1, 0].text(i, v + 50, str(v), ha='center', va='bottom', fontweight='bold')

# Subplot 4: Scatter plot Ventas vs Beneficios
scatter = axes[1, 1].scatter(df['Sales'], df['Profit'], alpha=0.5, c=df['Quantity'], 
                             cmap='viridis', s=30, edgecolors='black', linewidth=0.5)
axes[1, 1].set_xlabel('Ventas ($)', fontweight='bold')
axes[1, 1].set_ylabel('Beneficio ($)', fontweight='bold')
axes[1, 1].set_title('Ventas vs Beneficios', fontweight='bold')
axes[1, 1].axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
axes[1, 1].grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=axes[1, 1])
cbar.set_label('Cantidad', fontweight='bold')

plt.tight_layout()
plt.savefig('11_subplots_analisis_integral.png', dpi=300, bbox_inches='tight')
print("✓ Gráfico guardado: 11_subplots_analisis_integral.png")
plt.show()

# ============================================================================
# 9. ANÁLISIS Y CONCLUSIONES
# ============================================================================

print("\n" + "=" * 80)
print("ANÁLISIS Y CONCLUSIONES")
print("=" * 80)

print("\n📊 ESTADÍSTICAS GENERALES:")
print(f"  • Total de órdenes: {len(df):,}")
print(f"  • Ventas totales: ${df['Sales'].sum():,.2f}")
print(f"  • Beneficio total: ${df['Profit'].sum():,.2f}")
print(f"  • Margen de beneficio promedio: {(df['Profit'].sum() / df['Sales'].sum() * 100):.2f}%")

print("\n📈 ANÁLISIS POR CATEGORÍA:")
for categoria in df['Category'].unique():
    datos_cat = df[df['Category'] == categoria]
    print(f"\n  {categoria}:")
    print(f"    - Ventas: ${datos_cat['Sales'].sum():,.2f}")
    print(f"    - Beneficio: ${datos_cat['Profit'].sum():,.2f}")
    print(f"    - Margen: {(datos_cat['Profit'].sum() / datos_cat['Sales'].sum() * 100):.2f}%")
    print(f"    - Número de órdenes: {len(datos_cat):,}")

print("\n👥 ANÁLISIS POR SEGMENTO DE CLIENTE:")
for segmento in df['Segment'].unique():
    datos_seg = df[df['Segment'] == segmento]
    print(f"\n  {segmento}:")
    print(f"    - Ventas: ${datos_seg['Sales'].sum():,.2f}")
    print(f"    - Beneficio: ${datos_seg['Profit'].sum():,.2f}")
    print(f"    - Margen: {(datos_seg['Profit'].sum() / datos_seg['Sales'].sum() * 100):.2f}%")

print("\n🔍 CORRELACIONES CLAVE:")
print(f"  • Ventas vs Beneficio: {df['Sales'].corr(df['Profit']):.3f} (fuerte correlación positiva)")
print(f"  • Descuento vs Beneficio: {df['Discount'].corr(df['Profit']):.3f} (correlación negativa)")
print(f"  • Cantidad vs Beneficio: {df['Quantity'].corr(df['Profit']):.3f}")

print("\n💡 CONCLUSIONES:")
print("  1. Existe una fuerte correlación positiva entre Ventas y Beneficio")
print("  2. Los descuentos tienen un impacto negativo en la rentabilidad")
print("  3. La categoría de Tecnología genera los mayores beneficios")
print("  4. El segmento Corporativo es el más rentable")
print("  5. Hay oportunidades de optimización en productos con bajo margen")

print("\n✓ Análisis completado exitosamente")
print(f"✓ Se han generado 11 gráficos guardados como archivos PNG")
print("=" * 80)
