import math
import numpy as np
import matplotlib.pyplot as plt

#block1 #task1
print("--- Задача 1 ---")

def f(x): return x**3 - 2*x - 5

def bisection(f, a, b, eps, max_iter=200):
    log = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        log.append((k, a, b, c, f(c), b - a))
        if abs(f(c)) < eps or (b - a) < eps:
            return c, log
        if f(a) * f(c) < 0: b = c
        else: a = c
    return c, log

print("f(2) =", f(2), " f(3) =", f(3), "— смена знака есть")

root, log = bisection(f, 2, 3, 1e-6)
print("\nk | a | b | c | f(c) | b-a")
print("-" * 60)
for k, a, b, c, fc, d in log:
    print(f"{k:2d} | {a:.6f} | {b:.6f} | {c:.6f} | {fc:.2e} | {d:.2e}")

print(f"\nКорень: {root:.8f}, |f(root)| = {abs(f(root)):.2e}")
print(f"Длина интервала < 1e-6 впервые на итерации: {len(log)}")
print(f"Теоретическая оценка log2(1/1e-6) = {math.log2(1/1e-6):.2f}")

#block1 #task2
print("\n--- Задача 2 ---")

def g(x): return x**3 - 4*x

def bisection2(f, a, b, eps=1e-8):
    n = 0
    while b - a > eps:
        c = (a + b) / 2
        if abs(f(c)) < 1e-14:
            return c, n
        if f(a) * f(c) < 0: b = c
        else: a = c
        n += 1
    return (a + b) / 2, n

x = np.linspace(-3, 3, 300)
plt.plot(x, g(x)); plt.axhline(0, c='k', lw=.5); plt.grid(); plt.savefig('task2.png'); plt.close()

print("Значения g(x) на целых:")
for v in range(-3, 4):
    print(f"g({v}) = {g(v)}")

intervals = [(-3, -1.5), (-0.5, 0.5), (1.5, 3)]
analyt = [-2, 0, 2]

print("\nИнтервал | Корень | Аналит. | |Δ| | Итераций")
print("-" * 60)
for (a, b), exact in zip(intervals, analyt):
    r, n = bisection2(g, a, b)
    print(f"[{a},{b}] | {r:.10f} | {exact} | {abs(r - exact):.2e} | {n}")

r_full, n_full = bisection2(g, -3, 3)
print(f"\nБисекция на [-3,3] целиком: корень {r_full:.6f}, итераций {n_full}")
print("На [-3,3] бисекция сразу попадает в c=0, т.к. f(0)=0 — находит корень 0.")

#block1 #task3
print("\n--- Задача 3 ---")

def h(x): return math.exp(x) - 3*x

def bisection3(f, a, b, eps):
    n = 0
    while b - a > eps:
        c = (a + b) / 2
        if f(a) * f(c) < 0: b = c
        else: a = c
        n += 1
    return (a + b) / 2, n, b - a

print("h(0) =", h(0), " h(1) =", round(h(1), 4), "— смена знака")

eps_list = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
iters = []
print("\neps | Итераций | Длина интервала | |f(корень)|")
print("-" * 55)
for eps in eps_list:
    r, n, length = bisection3(h, 0, 1, eps)
    iters.append(n)
    print(f"{eps:.0e} | {n} | {length:.2e} | {abs(h(r)):.2e}")

plt.plot([math.log10(e) for e in eps_list], iters, marker='o')
plt.xlabel('log10(eps)'); plt.ylabel('Итераций'); plt.grid(); plt.savefig('task3.png'); plt.close()
print("\nГрафик сохранён: task3.png")

for eps, n in zip(eps_list, iters):
    theory = math.log2(1 / eps)
    print(f"eps={eps:.0e}: факт {n}, теория {theory:.1f}")