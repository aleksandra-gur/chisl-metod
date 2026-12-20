import math
import numpy as np
import matplotlib.pyplot as plt


def bisection(f, a, b, eps=1e-9, max_iter=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"Нет смены знака на [{a}, {b}]: f(a)={fa}, f(b)={fb}")

    journal = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        length = b - a

        journal.append({
            "iter": k,
            "a": a,
            "b": b,
            "c": c,
            "f(c)": fc,
            "length": length,
        })

        if fc == 0:
            return c, journal, "f_zero"
        if length < eps:
            return c, journal, "ok"

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    return c, journal, "max_iter"


def print_journal(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'a':>12} | {'b':>12} | {'c':>12} | {'f(c)':>14} | {'b-a':>10}")
    print("-" * 80)
    for row in journal:
        print(f"{row['iter']:>3} | {row['a']:>12.6f} | {row['b']:>12.6f} | "
              f"{row['c']:>12.6f} | {row['f(c)']:>14.3e} | {row['length']:>10.2e}")


# --- Задача 1 ---
def f_poly(x):
    return x ** 3 - 6 * x ** 2 + 11 * x - 6


x_vals = np.linspace(0, 4, 400)
y_vals = f_poly(x_vals)

plt.figure(figsize=(8, 5))
plt.plot(x_vals, y_vals, label=r'$f(x) = x^3 - 6x^2 + 11x - 6$', color='steelblue', lw=2)
plt.axhline(0, color='black', lw=0.8)
plt.axvline(0, color='black', lw=0.8)
plt.scatter([1, 2, 3], [0, 0, 0], color='crimson', zorder=5, label='Корни (1, 2, 3)')
plt.grid(True, alpha=0.3)
plt.title('Локализация корней полинома на отрезке [0, 4]')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.tight_layout()
plt.show()

intervals = [
    (0.4, 1.5, 1.0),
    (1.6, 2.3, 2.0),
    (2.5, 3.8, 3.0)
]

eps = 1e-9
summary = []

for a, b, exact_root in intervals:
    root, journal, status = bisection(f_poly, a, b, eps=eps)
    print_journal(journal, f"Корень около x* = {exact_root} на [{a}, {b}] (статус: {status})")

    abs_err = abs(root - exact_root)
    rel_err = abs_err / abs(exact_root)
    teor_iters = math.ceil(math.log2((b - a) / eps)) + 1
    summary.append((exact_root, a, b, b - a, len(journal), teor_iters, root, abs_err, rel_err))

print("\n=== Сводная таблица результатов ===")
print(
    f"{'x*':>4} | {'Интервал':>11} | {'Δ0':>5} | {'Итер.':>5} | {'Теор.':>5} | {'Численный x':>14} | {'Абс. ош. Δ':>11} | {'Отн. ош. δ':>11}")
print("-" * 88)
for exact, a, b, d0, iters, teor, num_x, abs_e, rel_e in summary:
    print(
        f"{exact:>4.1f} | [{a:>3.1f}, {b:>3.1f}] | {d0:>5.1f} | {iters:>5} | {teor:>5} | {num_x:>14.11f} | {abs_e:>11.3e} | {rel_e:>11.3e}")

# --- Задача 2 ---
k_05 = 0.5
f_05 = lambda x: math.cos(x) - k_05 * x
print(f"Проверка знаков на [0, 2] для k=0.5: f(0) = {f_05(0):.4f}, f(2) = {f_05(2):.4f}")

root_05, journal_05, _ = bisection(f_05, 0.0, 2.0, eps=1e-9)
print_journal(journal_05, "Журнал для f(x) = cos(x) - 0.5x на [0, 2]")

print("\n=== Зависимость корня и итераций от параметра k ===")
print(f"{'k':>4} | {'Корень x':>14} | {'Итераций':>9} | {'|f(корень)|':>12}")
print("-" * 48)
for k_val in (1, 2, 5):
    fk = lambda x, k=k_val: math.cos(x) - k * x
    r, j, _ = bisection(fk, 0.0, 2.0, eps=1e-9)
    print(f"{k_val:>4} | {r:>14.10f} | {len(j):>9} | {abs(fk(r)):>12.3e}")

k_grid = np.arange(0.1, 10.1, 0.1)
roots_k = []
for k_val in k_grid:
    fk = lambda x, k=k_val: math.cos(x) - k * x
    r, _, _ = bisection(fk, 0.0, 2.0, eps=1e-9)
    roots_k.append(r)

exact_05, _, _ = bisection(f_05, 0.0, 2.0, eps=1e-15)
eps_list = (1e-3, 1e-6, 1e-9, 1e-12)
iters_eps = []

print("\n=== Зависимость числа итераций и ошибки от точности eps (k = 0.5) ===")
print(f"{'eps':>10} | {'Итераций':>9} | {'Теор. log2(Δ0/ε)':>17} | {'Факт. ошибка |x-x*|':>20}")
print("-" * 66)
for ep in eps_list:
    r, j, _ = bisection(f_05, 0.0, 2.0, eps=ep)
    iters_eps.append(len(j))
    teor = math.log2(2.0 / ep)
    err = abs(r - exact_05)
    print(f"{ep:>10.0e} | {len(j):>9} | {teor:>17.2f} | {err:>20.3e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(k_grid, roots_k, color='steelblue', lw=2)
ax1.axhline(math.pi / 2, color='gray', linestyle='--', label=r'$\pi/2 \approx 1.5708$ ($k \to 0$)')
ax1.set_title('Зависимость корня от параметра k')
ax1.set_xlabel('Параметр k')
ax1.set_ylabel('Корень x*')
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(eps_list, iters_eps, 'o-', color='crimson', lw=2)
ax2.set_xscale('log')
ax2.invert_xaxis()
ax2.set_title('Число итераций в зависимости от точности ε')
ax2.set_xlabel('Точность ε (лог. шкала)')
ax2.set_ylabel('Число итераций')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()