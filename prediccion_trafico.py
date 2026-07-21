import pandas as pd
import numpy as np

# ==========================================
# 1. LOS DATOS CRUDOS (Logs de Subakaneria 2026)
# ==========================================
# 'x' representa los meses del año (1=Ene, 2=Feb... 7=Jul).
# 'y' representa el tráfico mensual consumido en Megabytes (MB).
datos_servidor = {
    'mes_x': [1, 2, 3, 4, 5, 6, 7],
    'trafico_y_mb': [
        2816.00,  # Ene (2.75 GB)
        2723.84,  # Feb (2.66 GB)
        1177.60,  # Mar (1.15 GB)
        1044.48,  # Abr (1.02 GB)
        1249.28,  # May (1.22 GB)
        1484.80,  # Jun (1.45 GB)
        744.13    # Jul (744.13 MB)
    ]
}

df = pd.DataFrame(datos_servidor)
print("--- 1. HISTÓRICO DE TRÁFICO (Ene-Jul 2026) ---")
print(df.to_string(index=False))


# ==========================================
# 2. REGRESIÓN MATEMÁTICA (El modelo)
# ==========================================
# Encontramos la ecuación polinómica (grado 3) que describe la curva de tu tráfico.
coeficientes = np.polyfit(df['mes_x'], df['trafico_y_mb'], 3)
f_x = np.poly1d(coeficientes)

print("\n--- 2. LA FÓRMULA DE COMPORTAMIENTO f(x) ---")
print(f_x)


# ==========================================
# 3. CÁLCULO DIFERENCIAL (La tendencia)
# ==========================================
# La derivada f'(x) nos indica la "aceleración" del tráfico. 
# Si es negativa, el tráfico está cayendo. Si es positiva, está subiendo de golpe.
f_prima = np.polyder(f_x)

print("\n--- 3. LA DERIVADA (Tasa de cambio) f'(x) ---")
print(f_prima)


# ==========================================
# 4. PREDICCIÓN PARA AGOSTO (Mes 8)
# ==========================================
mes_futuro = 8

# Evaluamos la función original para estimar los MB de Agosto
prediccion_mb = f_x(mes_futuro)
# Evaluamos la derivada para saber a qué velocidad está cambiando la tendencia
tendencia = f_prima(mes_futuro)

print(f"\n--- 4. ANÁLISIS PREDICTIVO PARA AGOSTO ---")
print(f"Tráfico estimado: {prediccion_mb:.2f} MB")

if tendencia < 0:
    print(f"Tendencia: A la baja (Desaceleración de {abs(tendencia):.2f} MB/mes)")
    print("✅ Estado: La infraestructura actual es suficiente.")
else:
    print(f"Tendencia: Al alza (Aceleración de {tendencia:.2f} MB/mes)")
    print("⚠️ Nota: Monitorear recursos si la aceleración continúa.")