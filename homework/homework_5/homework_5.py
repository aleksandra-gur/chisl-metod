import math
import numpy as np
import matplotlib.pyplot as plt

#block1 #task1
print("--- Задача 1 ---")

def f(x): return x**3 - 2*x - 5
def df(x): return 3*x**2 - 2

def bisect_1(a, b):
    eps = 1e-10
    n = 0
    while b - a > eps:
        c = (a + b) / 2
        if f(a) * f(c) < 0: b = c
        else: a = c
        n += 1
    return (a + b) / 2, n

def newton_1(x0):
    eps = 1e-10
    log = []
    x = x0
    for i in range(1, 100):
        xn = x - f(x) / df(x)
        log.append((i, x, f(x), df(x), xn))
        if abs(xn - x) < eps: break
        x = xn
    return xn, i, log

def secant_1(x0, x1):
    eps = 1e-10
    log = []
    while True:
        x2 = x1 - f(x1) * (x1 - x0) / (f(x1) - f(x0))
        log.append((len(log)+1, x0, x1, x2))
        if abs(x2 - x1) < eps: break
        x0, x1 = x1, x2
    return x2, len(log), log

print("f(2) =", f(2), " f(3) =", f(3))
x = np.linspace(-1, 3, 300)
plt.plot(x, f(x)); plt.axhline(0, c='k', lw=.5); plt.grid(); plt.savefig('t1.png'); plt.close()

rb, ib = bisect_1(2, 3)
rn, in_, ln = newton_1(2)
rs, is_, ls = secant_1(2, 3)

print("\nНьютон:")
for k, xk, fk, dfk, xn in ln:
    print(k, round(xk, 10), f"{fk:.2e}", round(dfk, 4), "->", round(xn, 10))

print("\nСекущие:")
for k, x0, x1, x2 in ls:
    print(k, round(x0, 10), round(x1, 10), "->", round(x2, 10))

print("\nМетод | Корень | Итераций")
print("-" * 40)
print("Бисекция |", round(rb, 12), "|", ib)
print("Секущие  |", round(rs, 12), "|", is_)
print("Ньютон   |", round(rn, 12), "|", in_)
print(f"Ньютон быстрее в {ib/in_:.1f} раз. Корни совпадают: {abs(rb-rn) < 1e-10}")

#block1 #task2
print("\n--- Задача 2 ---")

def g(x): return x**3 - 2*x + 2
def dg(x): return 3*x**2 - 2

def newton_2(x0, maxit=30):
    eps = 1e-10
    log = []
    x = x0
    for i in range(1, maxit + 1):
        xn = x - g(x) / dg(x)
        log.append((i, x, g(x), dg(x), xn))
        if abs(xn - x) < eps: break
        x = xn
    return xn, i, log

def secant_2(x0, x1):
    eps = 1e-10
    n = 0
    while True:
        x2 = x1 - g(x1) * (x1 - x0) / (g(x1) - g(x0))
        n += 1
        if abs(x2 - x1) < eps: break
        x0, x1 = x1, x2
    return x2, n

def bisect_2(a, b):
    eps = 1e-10
    n = 0
    while b - a > eps:
        c = (a + b) / 2
        if g(a) * g(c) < 0: b = c
        else: a = c
        n += 1
    return (a + b) / 2, n

x = np.linspace(-3, 3, 400)
plt.plot(x, g(x)); plt.axhline(0, c='k', lw=.5); plt.grid(); plt.savefig('t2.png'); plt.close()

r0, i0, l0 = newton_2(0)
print("Ньютон x0=0:")
for k, xk, gk, dgk, xn in l0:
    print(k, round(xk, 6), f"{gk:.2e}", round(dgk, 4), "->", round(xn, 6))


vals = [round(r[1], 6) for r in l0]
cycle = len(set(vals)) < len(vals)

r2, i2, _ = newton_2(-2)
rs, is_ = secant_2(-2, -1)
rb, ib = bisect_2(-2, -1)

print("\nМетод | Старт | Корень | Итераций")
print("-" * 50)
print("Ньютон | 0 |", "цикл 0<->1" if cycle else round(r0, 12), "|", "нет сходимости" if cycle else i0)
print("Ньютон | -2 |", round(r2, 12), "|", i2)
print("Секущие | -2,-1 |", round(rs, 12), "|", is_)
print("Бисекция | [-2,-1] |", round(rb, 12), "|", ib)
print("Ньютон с x0=0 зацикливается: f'(0)=-2, f'(1)=1, шаг перебрасывает 0<->1, корень не находится.")

#block1 #task3
print("\n--- Задача 3 ---")

def phi(x, k): return math.cos(x) - k*x
def dphi(x, k): return -math.sin(x) - k

def newton_3(k, x0, eps):
    x = x0
    for i in range(1, 100):
        xn = x - phi(x, k) / dphi(x, k)
        if abs(xn - x) < eps: return xn, i
        x = xn
    return x, i

def bisect_3(k, a, b):
    eps = 1e-10
    n = 0
    while b - a > eps:
        c = (a + b) / 2
        if phi(a, k) * phi(c, k) < 0: b = c
        else: a = c
        n += 1
    return (a + b) / 2, n

def secant_3(k, x0, x1):
    eps = 1e-10
    n = 0
    while True:
        x2 = x1 - phi(x1, k) * (x1 - x0) / (phi(x1, k) - phi(x0, k))
        n += 1
        if abs(x2 - x1) < eps: break
        x0, x1 = x1, x2
    return x2, n

print("f(0) =", phi(0, 0.5), " f(2) =", round(phi(2, 0.5), 4))
rb, ib = bisect_3(0.5, 0, 2)
rn, in_ = newton_3(0.5, 0, 1e-10)
rs, is_ = secant_3(0.5, 0, 2)

print("\nМетод | Корень | Итераций")
print("-" * 40)
print("Бисекция |", round(rb, 12), "|", ib)
print("Секущие  |", round(rs, 12), "|", is_)
print("Ньютон   |", round(rn, 12), "|", in_)

print("\nk | Корень | Итераций")
for k in [0.5, 1, 2, 5]:
    r, it = newton_3(k, 0, 1e-10)
    print(k, "|", round(r, 12), "|", it)

print("\neps | Итераций | Ошибка")
for eps in [1e-4, 1e-8, 1e-12]:
    r, it = newton_3(0.5, 0, eps)
    print(eps, "|", it, "|", f"{abs(r - rb):.3e}")
print("eps уменьшается в 10000 раз -> итераций +1, квадратичная сходимость.")