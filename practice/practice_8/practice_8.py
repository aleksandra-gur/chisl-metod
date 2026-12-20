import numpy as np
import matplotlib.pyplot as plt


def jacobi(A, b, x0=None, eps=1e-10, max_iter=1000, verbose=False):
    """
    Метод Якоби для решения Ax = b.
    Возвращает: (x, journal, status)
    x — найденное приближение
    journal — список записей {iter, residual, step}
    status — 'ok' | 'max_iter' | 'diverged'
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)

    if x0 is None:
        x = np.zeros(n)
    else:
        x = np.array(x0, dtype=float)
    diag = np.diag(A)
    if np.any(np.abs(diag) < 1e-15):
        raise ValueError("На диагонали есть нули — метод Якоби неприменим")
    journal = []
    prev_residual = None
    for k in range(1, max_iter + 1):
        # ── Итерация Якоби ──────────────────────────────────
        x_new = (b - A @ x + diag * x) / diag
        # ── Контрольные величины ────────────────────────────
        residual = np.linalg.norm(A @ x_new - b)
        step = np.linalg.norm(x_new - x)
        journal.append({
            "iter": k,
            "residual": residual,
            "step": step,
        })
        if verbose:
            print(f"iter {k:3d}: residual = {residual:.3e}, "
                  f"step = {step:.3e}")
        # ── Проверка расходимости ───────────────────────────
        if prev_residual is not None and residual > 1e6 * prev_residual:
            return x_new, journal, "diverged"
        prev_residual = residual
        # ── Условия остановки ───────────────────────────────
        if step < eps or residual < eps:
            return x_new, journal, "ok"
        x = x_new
    return x, journal, "max_iter"


# ── Задание №1 ─────────────────────────────────────────────
b = np.array([6, 25, -11], dtype=float)
eps = 1e-10
A1 = np.array([[10, -1,  2], [-1, 11, -1], [2, -1, 10]], dtype=float)
A2 = np.array([[ 5, -1,  2], [-1,  6, -1], [2, -1,  5]], dtype=float)
A3 = np.array([[ 3, -1,  2], [-1,  4, -1], [2, -1,  3]], dtype=float)

names = ["A1", "A2", "A3"]
matrices = [A1, A2, A3]
colors = ["green", "blue", "red"]

plt.figure(figsize=(8, 5))
for i in range(3):
    name = names[i]
    A = matrices[i]
    color = colors[i]
    print("Матрица:", name)
    is_dom = True
    for row in range(3):
        diag_elem = abs(A[row, row])
        other_sum = abs(A[row, 0]) + abs(A[row, 1]) + abs(A[row, 2]) - diag_elem
        print("Строка", row + 1, ": |diag| =", diag_elem, ", сумма остальных =", other_sum)
        if diag_elem <= other_sum:
            is_dom = False

    print("Строгое преобладание:", is_dom)
    x, journal, status = jacobi(A, b, eps=eps)
    iters_count = len(journal)
    print("Статус:", status)
    print("Количество итераций:", iters_count)

    D = np.diag(np.diag(A))
    D_inv = np.linalg.inv(D)
    I = np.eye(3)
    B_J = I - D_inv @ A

    eig_vals = np.linalg.eigvals(B_J)
    rho = np.max(np.abs(eig_vals))
    print("Спектральный радиус rho:", round(rho, 4))
    k_theor = np.log(eps) / np.log(rho)
    print("Теоретическая оценка итераций:", round(k_theor, 1))

    x_points = []
    y_points = []
    for record in journal:
        x_points.append(record["iter"])
        y_points.append(record["residual"])

    plt.semilogy(x_points, y_points, color=color, marker="o", markersize=3, label=name)

plt.xlabel("Номер итерации")
plt.ylabel("Невязка")
plt.title("Сравнение скорости сходимости для A1, A2 и A3")
plt.grid(True)
plt.legend()
plt.show()

# ── Задание №2 ─────────────────────────────────────────────
print("=" * 80)
print("Задание №2")
print("=" * 80)

alphas = [0.5, 0.8, 0.9, 0.99, 1.01, 1.1, 1.5]
b = np.array([1.0, 1.0], dtype=float)
journal_099 = []
journal_101 = []

print("alpha | статус | итераций | финальная невязка")
print("----------------------------------------------")

for alpha in alphas:
    A = np.array([
        [1.0, alpha],
        [alpha, 1.0]
    ], dtype=float)
    x, journal, status = jacobi(A, b, eps=1e-10, max_iter=200)
    last_record = journal[-1]
    final_res = last_record["residual"]

    print(alpha, "|", status, "|", len(journal), "|", f"{final_res:.3e}")
    if alpha == 0.99:
        journal_099 = journal
    if alpha == 1.01:
        journal_101 = journal

alpha_list = np.linspace(0, 2, 200)
rho_list = []
for a in alpha_list:
    A_temp = np.array([[1.0, a], [a, 1.0]], dtype=float)
    D = np.diag(np.diag(A_temp))
    D_inv = np.linalg.inv(D)
    I = np.eye(2)
    B_J = I - D_inv @ A_temp
    eig_vals = np.linalg.eigvals(B_J)
    rho = np.max(np.abs(eig_vals))
    rho_list.append(rho)

plt.figure(figsize=(8, 5))
plt.plot(alpha_list, rho_list, color="blue", label="rho(B_J)")
plt.plot(1.0, 1.0, color="red", marker="o", markersize=8, label="Точка rho = 1 (alpha = 1)")
plt.axhline(1.0, color="gray", linestyle="--")
plt.axvline(1.0, color="gray", linestyle="--")
plt.xlabel("Параметр alpha")
plt.ylabel("Спектральный радиус rho")
plt.title("Зависимость rho(B_J) от alpha")
plt.grid(True)
plt.legend()
plt.show()

x_099 = []
y_099 = []
for record in journal_099:
    x_099.append(record['iter'])
    y_099.append(record['residual'])

x_101 = []
y_101 = []
for record in journal_101:
    x_101.append(record['iter'])
    y_101.append(record['residual'])

plt.figure(figsize=(8, 5))
plt.semilogy(x_099, y_099, color='green', label="a = 0.99 (убывает)")
plt.semilogy(x_101, y_101, color="red", label="a = 1.01 (растет)")
plt.xlabel("Номер итерации")
plt.ylabel("Невязка")
plt.title("Сравнение невязки вблизи границы сходимости")
plt.grid(True)
plt.legend()
plt.show()