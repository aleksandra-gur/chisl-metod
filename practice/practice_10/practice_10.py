import numpy as np
import matplotlib.pyplot as plt
# ── 1. Синтетические шумные данные ─────────────────────────
# Истинная зависимость: y = 2.5x + 1.0, шум σ = 2.0
rng = np.random.default_rng(0)
n = 30
x = rng.uniform(0, 10, n)
y_true = 3 * x + 2.0
y = y_true + rng.normal(0, 1.5, n)
y[15] = y[15] + 20
# ── 2. МНК для линейной модели (вручную) ───────────────────
def least_squares_linear(x, y):
    """
    Возвращает (a, b) для модели y = a*x + b по формулам нормальных уравнений.
    """
    n = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xx = np.sum(x * x)
    sum_xy = np.sum(x * y)
    a = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x ** 2)
    b = (sum_y - a * sum_x) / n
    return a, b
a, b = least_squares_linear(x, y)
print(f"МНК (вручную): y = {a:.4f} x + {b:.4f}")
# ── 3. Проверка через numpy.polyfit ────────────────────────
coef = np.polyfit(x, y, deg=1) # [наклон, сдвиг]
print(f"numpy.polyfit: y = {coef[0]:.4f} x + {coef[1]:.4f}")
print(f"Совпадает: {np.allclose([a, b], coef)}")
# ── 4. Прогноз, остатки, метрики ───────────────────────────
y_pred = a * x + b
residuals = y - y_pred
ss_res = np.sum(residuals ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
r2 = 1 - ss_res / ss_tot
rmse = np.sqrt(ss_res / n)
print(f"\nR² = {r2:.4f}")
print(f"RMSE = {rmse:.4f} (истинный шум σ = 2.0)")
print(f"max |остаток| = {np.max(np.abs(residuals)):.4f}")
# ── 5. Графики: данные + прямая, и остатки ─────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# левый: точки и прямая
axes[0].scatter(x, y, alpha=0.6, color='steelblue', label='наблюдения')
axes[0].plot(x, y_pred, 'r-', lw=2, label=f'МНК: y = {a:.3f}x + {b:.3f}')
axes[0].plot(x, y_true, 'g--', lw=1, alpha=0.7, label='истина:y = 2.5x + 1')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
axes[0].set_title(f'Линейная аппроксимация, R² = {r2:.4f}')
axes[0].grid(True, alpha=0.3)
axes[0].legend()
# правый: остатки от прогноза
axes[1].scatter(y_pred, residuals, alpha=0.6, color='crimson')
axes[1].axhline(0, color='black', lw=1, linestyle='--')
axes[1].set_xlabel('прогноз ŷ')
axes[1].set_ylabel('остаток y − ŷ')
axes[1].set_title('График остатков')
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


import numpy as np
import matplotlib.pyplot as plt
# ── 1. Синтетические шумные данные ─────────────────────────
# Истинная зависимость: y = 2.5x + 1.0, шум σ = 2.0
rng = np.random.default_rng(1)
n = 40
x = rng.uniform(-5.0, 5.0, n)
y_true = 0.5 * x**2 + x + 3.0
y = y_true + rng.normal(0.0, 1.0, n)
# ── 2. МНК для линейной модели (вручную) ───────────────────
def least_squares_linear(x, y):
    """
    Возвращает (a, b) для модели y = a*x + b по формулам нормальных уравнений.
    """
    n = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xx = np.sum(x * x)
    sum_xy = np.sum(x * y)
    a = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x ** 2)
    b = (sum_y - a * sum_x) / n
    return a, b

a, b = least_squares_linear(x, y)
print(f"МНК (вручную): y = {a:.4f} x + {b:.4f}")
# ── 3. Проверка через numpy.polyfit ────────────────────────
coef1 = np.polyfit(x, y, deg=1) # [наклон, сдвиг]
print(f"numpy.polyfit: y = {coef1[0]:.4f} x + {coef1[1]:.4f}")
print(f"Совпадает: {np.allclose([a, b], coef1)}")

y_pred = np.polyval(coef1, x)
residuals1 = y - y_pred
ss_res1 = np.sum(residuals1 ** 2)
ss_tot1 = np.sum((y - y.mean()) ** 2)
r2_1 = 1 - ss_res1 / ss_tot1
rmse1 = np.sqrt(ss_res1 / n)
print(f"deg=1 -> R² = {r2_1:.4f} | RMSE = {rmse1:.4f}")

# ── 4. Прогноз, остатки, метрики ───────────────────────────
coef2 = np.polyfit(x, y, deg=2)


y_pred = np.polyval(coef2, x)
residuals2 = y - y_pred
ss_res2 = np.sum(residuals2 ** 2)
ss_tot2 = np.sum((y - y.mean()) ** 2)
r2_2 = 1 - ss_res2 / ss_tot2
rmse2 = np.sqrt(ss_res2 / n)

print(f"\nnumpy.polyfit (deg=2): {np.round(coef2, 4)}")
print(f"deg=2 -> R² = {r2_2:.4f} | RMSE = {rmse2:.4f}")


coef3 = np.polyfit(x, y, deg=3)
y_pred = np.polyval(coef3, x)
residuals3 = y - y_pred
ss_res3 = np.sum(residuals3 ** 2)
ss_tot3 = np.sum((y - y.mean()) ** 2)
r2_3 = 1 - ss_res3 / ss_tot3
rmse3 = np.sqrt(ss_res3 / n)
print(f"\nnumpy.polyfit (deg=3): {np.round(coef3, 4)}")
print(f"deg=3 -> R² = {r2_3:.4f} | RMSE = {rmse3:.4f}")


# ── 5. Графики: данные + прямая, и остатки ─────────────────
# левый: точки и прямая
# ── 5. Графики: данные + модели, и остатки ─────────────────
x_grid = np.linspace(-5.0, 5.0, 200)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# левый: точки и три модели
axes[0].scatter(x, y, alpha=0.6, color='steelblue', label='наблюдения')
axes[0].plot(x_grid, np.polyval(coef1, x_grid), 'r-', lw=2, label=f'deg=1 (R²={r2_1:.3f})')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
axes[0].set_title('Сравнение моделей (deg = 1, 2, 3)')
axes[0].grid(True, alpha=0.3)
axes[0].legend()
axes[1].scatter(x, residuals1, alpha=0.7, color='crimson', label='остатки deg=1')
axes[1].axhline(0, color='black', lw=1, linestyle='--')
axes[1].set_xlabel('x')
axes[1].set_ylabel('остаток y − ŷ')
axes[1].set_title('График остатков')
axes[1].grid(True, alpha=0.3)
axes[1].legend()
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# левый: точки и три модели
axes[0].scatter(x, y, alpha=0.6, color='steelblue', label='наблюдения')
axes[0].plot(x_grid, np.polyval(coef2, x_grid), 'r-', lw=2, label=f'deg=2 (R²={r2_1:.3f})')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
axes[0].set_title('Сравнение моделей (deg = 1, 2, 3)')
axes[0].grid(True, alpha=0.3)
axes[0].legend()
axes[1].scatter(x, residuals2, alpha=0.7, color='crimson', label='остатки deg=2')
axes[1].axhline(0, color='black', lw=1, linestyle='--')
axes[1].set_xlabel('x')
axes[1].set_ylabel('остаток y − ŷ')
axes[1].set_title('График остатков')
axes[1].grid(True, alpha=0.3)
axes[1].legend()
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# левый: точки и три модели
axes[0].scatter(x, y, alpha=0.6, color='steelblue', label='наблюдения')
axes[0].plot(x_grid, np.polyval(coef3, x_grid), 'r-', lw=2, label=f'deg=3 (R²={r2_1:.3f})')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
axes[0].set_title('Сравнение моделей (deg = 1, 2, 3)')
axes[0].grid(True, alpha=0.3)
axes[0].legend()
axes[1].scatter(x, residuals3, alpha=0.7, color='crimson', label='остатки deg=1')
axes[1].axhline(0, color='black', lw=1, linestyle='--')
axes[1].set_xlabel('x')
axes[1].set_ylabel('остаток y − ŷ')
axes[1].set_title('График остатков')
axes[1].grid(True, alpha=0.3)
axes[1].legend()
plt.tight_layout()
plt.show()