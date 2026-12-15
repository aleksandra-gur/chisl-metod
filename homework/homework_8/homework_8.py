import numpy as np
import matplotlib.pyplot as plt

#block1 #task1
print("--- Задача 1 ---")

def jacobi(A, b, eps=1e-8, max_iter=1000, x0=None):
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.copy()
    log = []
    with np.errstate(over='ignore', invalid='ignore'):
        for k in range(1, max_iter + 1):
            x_new = np.zeros(n)
            for i in range(n):
                s = sum(A[i, j] * x[j] for j in range(n) if j != i)
                x_new[i] = (b[i] - s) / A[i, i]
            res = np.max(np.abs(A @ x_new - b))
            step = np.max(np.abs(x_new - x))
            log.append((k, res, step))
            if not np.isfinite(res):
                return x_new, k, log, "расходится"
            if res < eps and step < eps:
                return x_new, k, log, "сошелся"
            x = x_new
    return x, max_iter, log, "не сошелся"

def diag_check(A):
    strict, weak = [], []
    for i in range(len(A)):
        s = sum(abs(A[i, j]) for j in range(len(A)) if j != i)
        strict.append(bool(abs(A[i, i]) > s))
        weak.append(bool(abs(A[i, i]) >= s))
    return strict, weak

def build_poisson(n):
    h = 1 / (n + 1)
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = 2 / h**2
        if i > 0: A[i, i-1] = -1 / h**2
        if i < n - 1: A[i, i+1] = -1 / h**2
    return A, np.ones(n), h

def plot_res(log, fname):
    res = np.array([r[1] for r in log])
    res = res[np.isfinite(res) & (res > 0) & (res < 1e100)]
    plt.plot(res)
    plt.yscale('log')
    plt.xlabel("итерация"); plt.ylabel("невязка"); plt.grid()
    plt.savefig(fname); plt.close()

for n in [20, 50]:
    A, b, h = build_poisson(n)
    strict, weak = diag_check(A)
    print(f"n={n}: строгое={all(strict)}, нестрогое={all(weak)}")
    u, it, log, status = jacobi(A, b, eps=1e-8, max_iter=20000)
    x_nodes = np.linspace(h, 1 - h, n)
    u_exact = x_nodes * (1 - x_nodes) / 2
    err = np.max(np.abs(u - u_exact))
    print(f"n={n}: итераций={it}, статус={status}, max|u-u_exact|={err:.2e}")

A, b, h = build_poisson(20)
u, it, log, status = jacobi(A, b, eps=1e-8, max_iter=20000)
x_nodes = np.linspace(h, 1 - h, 20)
u_exact = x_nodes * (1 - x_nodes) / 2

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(x_nodes, u_exact, label="точное")
ax[0].plot(x_nodes, u, "o", label="Якоби")
ax[0].legend(); ax[0].grid()
res = np.array([r[1] for r in log])
res = res[np.isfinite(res) & (res > 0) & (res < 1e100)]
ax[1].plot(res)
ax[1].set_yscale('log')
ax[1].set_xlabel("итерация"); ax[1].set_ylabel("невязка"); ax[1].grid()
plt.tight_layout(); plt.savefig("task1.png"); plt.close()

print("С ростом n итераций растёт, потому что спектральный радиус матрицы перехода растёт с n.")

#block1 #task2
print("\n--- Задача 2 ---")

A = np.array([
    [1.0,  2.0, -3.0,  1.0],
    [4.0, -1.0,  1.0,  2.0],
    [2.0,  3.0,  1.0, -1.0],
    [1.0, -2.0,  3.0,  5.0]
])
b = np.array([5.0, 0.0, 10.0, 3.0])

strict, weak = diag_check(A)
print("Строгое доминирование до перестановки:", strict)
print("Нестрогое доминирование до перестановки:", weak)
print("Ни одна строка не доминирует, сходимость не гарантирована.")

x, it, log, status = jacobi(A, b, eps=1e-10, max_iter=500)
print(f"Эксперимент 1: итераций={it}, статус={status}")
plot_res(log, "task2_exp1.png")

A2 = A[[1, 0, 3, 2]].copy()
b2 = b[[1, 0, 3, 2]].copy()
strict2, weak2 = diag_check(A2)
print("\nСтрогое доминирование после перестановки:", strict2)
print("Нестрогое доминирование после перестановки:", weak2)
print("Перестановка строк 1<->2 и 3<->4 не даёт строгого доминирования.")

x, it, log, status = jacobi(A2, b2, eps=1e-10, max_iter=500)
print(f"Эксперимент 2: итераций={it}, статус={status}")
plot_res(log, "task2_exp2.png")

print("\nЭксперимент 3: разные x0 на системе с доминированием (n=4 из задачи 1)")
A3, b3, _ = build_poisson(4)

starts = {
    "нули": np.zeros(4),
    "единицы": np.ones(4),
    "случайный": np.random.default_rng(0).normal(size=4)
}
for name, x0 in starts.items():
    x, it, log, status = jacobi(A3, b3, eps=1e-10, max_iter=2000, x0=x0)
    print(f"x0={name}: итераций={it}, статус={status}")
print("При доминировании число итераций почти не зависит от x0.")