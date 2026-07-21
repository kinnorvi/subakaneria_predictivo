import pandas as pd
import numpy as np
import matplotlib.pyplot as plt  # <-- NUEVA LIBRERÍA IMPORTADA

# ==========================================
# 1. LOS DATOS CRUDOS (Logs de Subakaneria 2026)
# ==========================================
datos_servidor = {
    'mes_x': [1, 2, 3, 4, 5, 6, 7],
    'trafico_y_mb': [
        2816.00,  # Ene
        2723.84,  # Feb
        1177.60,  # Mar
        1044.48,  # Abr
        1249.28,  # May
        1484.80,  # Jun
        744.13    # Jul
    ]
}

df = pd.DataFrame(datos_servidor)
print("--- 1. HISTÓRICO DE TRÁFICO (Ene-Jul) ---")
print(df.to_string(index=False))

# ==========================================
# 2. REGRESIÓN MATEMÁTICA Y DERIVADA
# ==========================================
# Descubrimos la fórmula f(x)
coeficientes = np.polyfit(df['mes_x'], df['trafico_y_mb'], 3)
f_x = np.poly1d(coeficientes)

# Calculamos la derivada f'(x)
f_prima = np.polyder(f_x)

# ==========================================
# 3. PREDICCIÓN PARA AGOSTO (Mes 8)
# ==========================================
mes_futuro = 8
prediccion_mb = f_x(mes_futuro)
tendencia = f_prima(mes_futuro)

print(f"\n--- 2. ANÁLISIS PREDICTIVO PARA AGOSTO ---")
print(f"Tráfico estimado: {prediccion_mb:.2f} MB")
if tendencia < 0:
    print(f"Tendencia: A la baja (Desaceleración de {abs(tendencia):.2f} MB/mes)")
else:
    print(f"Tendencia: Al alza (Aceleración de {tendencia:.2f} MB/mes)")

# ==========================================
# 4. MÓDULO VISUAL (MATPLOTLIB)
# ==========================================
print("\nGenerando gráfica predictiva...")

# Creamos 100 puntos invisibles entre el mes 1 y el 8 para que la curva se dibuje suave
x_curva = np.linspace(1, 8, 100)
y_curva = f_x(x_curva)

# Configuramos el lienzo del gráfico
plt.figure(figsize=(10, 6))

# Dibujamos los puntos reales de tu servidor (en rojo)
plt.scatter(df['mes_x'], df['trafico_y_mb'], color='red', label='Datos Históricos (Logs)', zorder=5)

# Dibujamos la curva polinomial que descubrió la matemática (en azul punteado)
plt.plot(x_curva, y_curva, color='blue', linestyle='--', label='Tendencia Matemática f(x)')

# Marcamos el futuro: La predicción de Agosto (punto verde gigante)
plt.scatter(mes_futuro, prediccion_mb, color='green', s=150, label=f'Predicción Agosto: {prediccion_mb:.0f} MB', zorder=5)

# Decoramos el gráfico (Textos, cuadrícula y líneas guía)
plt.title('Monitoreo Predictivo de Tráfico - Servidor Subakaneria', fontsize=14, fontweight='bold')
plt.xlabel('Meses del Año (1 = Ene, 8 = Ago)', fontsize=11)
plt.ylabel('Tráfico Consumido (Megabytes)', fontsize=11)
plt.axhline(y=prediccion_mb, color='green', linestyle=':', alpha=0.5) # Línea horizontal guía
plt.axvline(x=mes_futuro, color='green', linestyle=':', alpha=0.5) # Línea vertical guía
plt.legend()
plt.grid(True, alpha=0.3)

# ¡Mostramos la ventana gráfica!
plt.show()