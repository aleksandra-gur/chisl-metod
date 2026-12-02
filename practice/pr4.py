import numpy as np
import matplotlib.pyplot as plt


def jacobi(A, b, x0=None, eps=1e-10, max_iter=1000, verbose=False):
    """
    Метод Якоби для решения Ax = b.

    Возвращает: (x, journal, status)
      x       — найденное приближение
      journal — список записей {iter, residual, step}
      status  — 'ok' | 'max_iter' | 'diverged'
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


b = np.array([1.0, 1.0], dtype=float)
eps = 1e-10
max_iter = 200

def make_A(alpha):
    return np.array([[1.0, alpha],
                     [alpha, 1.0]], dtype=float)

alphas = [0.5, 0.8, 0.9, 0.99, 1.01, 1.1, 1.5]

print("=" * 70)
print(f"{'alpha':<8}{'статус':<12}{'итераций':<10}{'невязка':<15}")
print("=" * 70)

for a in alphas:
    A = make_A(a)
    x, journal, status = jacobi(A, b, eps=eps, max_iter=max_iter)
    iters_count = len(journal)
    final_res = journal[-1]["residual"] if journal else float("nan")
    print(f"{a:<8}{status:<12}{iters_count:<10}{final_res:<15.3e}")

print("*" * 30)

# Спектральный радиус
def rho_BJ(alpha):
    A = make_A(alpha)
    D = np.diag(np.diag(A))
    D_inv = np.linalg.inv(D)
    B_J = np.eye(2) - D_inv @ A
    eig_vals = np.linalg.eigvals(B_J)
    return np.max(np.abs(eig_vals))

print("\nB_J = [[0, -alpha], [-alpha, 0]]  →  λ = ±alpha  →  ρ = |alpha|")
print("Сходимость при |alpha| < 1; граница — |alpha| = 1.")

# График на [0, 2]
alphas_plot = np.linspace(0.0, 2.0, 401)
rhos = np.array([rho_BJ(a) for a in alphas_plot])

plt.figure(figsize=(8, 5))
plt.plot(alphas_plot, rhos, color="steelblue", lw=2, label=r"$\rho(B_J) = |\alpha|$")
plt.axhline(1.0, color="crimson", ls="--", lw=1.5, label=r"$\rho = 1$ — граница")
plt.axvline(1.0, color="gray", ls=":", lw=1.2)
plt.axvline(-1.0, color="gray", ls=":", lw=1.2)
plt.fill_between(alphas_plot, 0, 1, where=(alphas_plot < 1),
                 color="seagreen", alpha=0.15)
plt.fill_between(alphas_plot, 0, 1, where=(alphas_plot > 1),
                 color="crimson", alpha=0.15)
plt.xlabel(r"$\alpha$")
plt.ylabel(r"$\rho(B_J)$")
plt.title(r"Спектральный радиус $\rho(B_J)$ от $\alpha$")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# Невязки на одном графике
plt.figure(figsize=(9, 5))

for a, color in [(0.99, "seagreen"), (1.01, "crimson")]:
    A = make_A(a)
    x, journal, status = jacobi(A, b, eps=eps, max_iter=max_iter)
    x_points = []
    y_points = []
    for record in journal:
        x_points.append(record["iter"])
        y_points.append(record["residual"])
    plt.semilogy(x_points, y_points, color=color, marker="o",
                 markersize=3, lw=1.8, label=f"alpha = {a} ({status})")

plt.xlabel("Номер итерации")
plt.ylabel("Невязка")
plt.title("Невязка метода Якоби: alpha = 0.99 и alpha = 1.01")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
