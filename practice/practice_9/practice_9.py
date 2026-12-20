import numpy as np
import matplotlib.pyplot as plt
# ── Данные: таблица значений sin(x) ────────────────────────
x_table = np.array([0,1,2,3,4])
y_table = np.exp(x_table)
print("Таблица:")
print("x:", x_table)
print("y:", np.round(y_table, 4))
# ── Линейная интерполяция ──────────────────────────────────
def linear_interp(x_nodes, y_nodes, x):
    """
    Кусочно-линейная интерполяция.
    Ищет отрезок [x_i, x_{i+1}], содержащий x, и вычисляет y на прямой.
    """
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            t = (x - x_nodes[i]) / (x_nodes[i + 1] - x_nodes[i])
            return y_nodes[i] + t * (y_nodes[i + 1] - y_nodes[i])
    raise ValueError(f"x={x} вне диапазона [{x_nodes[0]}, {x_nodes[-1]}]")
# ── Полином Лагранжа ───────────────────────────────────────
def lagrange(x_nodes, y_nodes, x):
    """
    Интерполяционный полином Лагранжа.
    Суммирует y_i * L_i(x), где L_i(x) = prod_{j != i} (x - x_j)/(x_i - x_j).
    """
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * L_i
    return result
# ── Восстановление промежуточных значений ──────────────────
x_test = np.array([0.5, 1.5, 2.5, 3.5])
print("\nВосстановленные значения:")
print(f"{'x':>6} | {'sin(x)':>10} | {'линейно':>10} | {'Лагранж':>10} | "
      f"{'ошибка лин':>12} | {'ошибка Лагр':>12}")
print("-" * 75)
for x in x_test:
    true_val = np.exp(x) # «эталон»
    lin = linear_interp(x_table, y_table, x)
    lag = lagrange(x_table, y_table, x)
    err_lin = abs(lin - true_val)
    err_lag = abs(lag - true_val)
    print(f"{x:>6.2f} | {true_val:>10.6f} | {lin:>10.6f} | {lag:>10.6f} | "
          f"{err_lin:>12.2e} | {err_lag:>12.2e}")
# ── Визуализация ───────────────────────────────────────────
x_dense = np.linspace(x_table[0], x_table[-1], 300)
y_linear = np.array([linear_interp(x_table, y_table, x) for x in x_dense])
y_lagrange = np.array([lagrange(x_table, y_table, x) for x in x_dense])
plt.figure(figsize=(10, 6))
plt.plot(x_dense, np.exp(x_dense), 'k--', lw=1, label='exp(x) — истина')
plt.plot(x_dense, y_linear, 'b-', lw=2, label='линейная интерполяция')
plt.plot(x_dense, y_lagrange, 'r-', lw=1.5, label='полином Лагранжа')
plt.plot(x_table, y_table, 'ko', markersize=8, label='узлы таблицы')
plt.axhline(0, color='gray', lw=0.5)
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Интерполяция табличных данных')
plt.xlabel('x')
plt.ylabel('y')
plt.tight_layout()
plt.show()

def f(x):
    return 1/ (1+25*x**2)
def lagrange(x_nodes, y_nodes, x):
    """
    Интерполяционный полином Лагранжа.
    Суммирует y_i * L_i(x), где L_i(x) = prod_{j != i} (x - x_j)/(x_i - x_j).
    """
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * L_i
    return result

x_dense = np.linspace(-1.0, 1.0, 500)
y_true = f(x_dense)
print(f"{'n':>4} | {'Узлов':>6} | {'Максимальная ошибка':>20}")
print("-" * 38)
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()
for idx, n in enumerate([4,8,12,16]):
    x_nodes = np.linspace(-1.0, 1.0, n+1)
    y_nodes = f(x_nodes)

    y_lagrange = np.array([lagrange(x_nodes, y_nodes, x) for x in x_dense])
    max_err = np.max(np.abs(y_lagrange - y_true))
    print(f"n = {n:2d} | Узлов: {n + 1:2d} | Максимальная ошибка: {max_err:.4f}")
    axes[idx].plot(x_dense, y_true, 'k--', lw=1.5, label='f(x) — истина')
    axes[idx].plot(x_dense, y_lagrange, 'r-', lw=1.5, label='Полином Лагранжа')
    axes[idx].plot(x_nodes, y_nodes, 'ko', markersize=5, label='Узлы')
    axes[idx].set_title(f"n = {n} (узлов: {n + 1}), макс. ошибка = {max_err:.3f}")
    axes[idx].grid(True, alpha=0.3)
    axes[idx].legend()
plt.tight_layout()
plt.show()