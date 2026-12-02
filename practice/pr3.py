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

def plot_convergence(journal, x_exact=None, A=None, b=None):
    """Строит графики невязки и шага по итерациям."""
    iters = [r["iter"] for r in journal]
    residuals = [r["residual"] for r in journal]
    steps = [r["step"] for r in journal]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].semilogy(iters, residuals, 'o-', color='steelblue', lw=2)
    axes[0].set_xlabel("Итерация")
    axes[0].set_ylabel(r"$\|Ax^{(k)} - b\|$")
    axes[0].set_title("Невязка")
    axes[0].grid(True, alpha=0.3)
    axes[1].semilogy(iters, steps, 's-', color='crimson', lw=2)
    axes[1].set_xlabel("Итерация")
    axes[1].set_ylabel(r"$\|x^{(k+1)} - x^{(k)}\|$")
    axes[1].set_title("Шаг")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# ── Пример: диагонально доминирующая система 4×4 ───────────
b = np.array([6, 25, -11], dtype=float)
eps = 1e-10
A1 =np.array([[10, -1,  2], [-1, 11, -1], [ 2, -1, 10],], dtype=float)
A2 = np.array([[5, -1,  2],[-1, 6, -1],[ 2, -1,  5],], dtype=float)
A3 = np.array([[3, -1,  2],[-1, 4, -1],[ 2, -1,  3],], dtype=float)
names = ["A1", "A2", "A3"]
matrices = [A1,A2,A3]
colors = ["green", "blue", "red"]
plt.figure(figsize=(8, 5))
for i in range (3):
    name = names[i]
    A = matrices[i]
    color = colors[i]
    print("Матрица:", name)
    is_dom = True
    for i in range(3):
        diag_elem = abs(A[i, i])
        other_sum = abs(A[i, 0]) + abs(A[i, 1]) + abs(A[i, 2]) - diag_elem
        print("Строка", i + 1, ": |diag| =", diag_elem, ", сумма остальных =", other_sum)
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

