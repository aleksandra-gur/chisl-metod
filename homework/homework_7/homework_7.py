import numpy as np

#block1 #task1
print("--- Задача 1 ---")

A = np.array([
    [2.0, 4.0, -2.0],
    [1.0, 3.0,  1.0],
    [3.0, 5.0, -3.0]
])
b = np.array([2.0, 7.0, 1.0])

print("Расширенная матрица [A|b]:")
print(np.column_stack((A, b)))
print(f"det A = {np.linalg.det(A):.4f}")

def gauss_solve(A, b, pivot=False, verbose=True):
    n = len(b)
    M = np.column_stack((A.astype(float), b.astype(float)))
    swaps = 0
    for k in range(n - 1):
        if pivot:
            p = np.argmax(np.abs(M[k:, k])) + k
            if p != k:
                M[[k, p]] = M[[p, k]]
                swaps += 1
                if verbose:
                    print(f"Шаг {k+1}: перестановка строк {k+1} и {p+1}")
        if abs(M[k, k]) < 1e-14:
            raise ValueError("Нулевой ведущий элемент")
        for i in range(k + 1, n):
            factor = M[i, k] / M[k, k]
            M[i, k:] -= factor * M[k, k:]
            if verbose:
                print(f"Шаг {k+1}, строка {i+1}: factor={factor:.4f}")
        if verbose:
            print("Матрица после шага:")
            print(np.round(M, 4))
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, -1] - M[i, i+1:n] @ x[i+1:n]) / M[i, i]
    return x, swaps

print("\n--- Без pivoting ---")
x_nop, sw_nop = gauss_solve(A, b, pivot=False)
print("Решение:", np.round(x_nop, 6))

print("\n--- С pivoting ---")
x_piv, sw_piv = gauss_solve(A, b, pivot=True)
print("Решение:", np.round(x_piv, 6))
print(f"Перестановок строк: {sw_piv}")

x_np = np.linalg.solve(A, b)
print("\nNumPy solve:", np.round(x_np, 6))

print("\nВариант | Решение | Совпадает с NumPy | Перестановок строк")
print("-" * 70)
print(f"Без pivoting | {np.round(x_nop, 4)} | {np.allclose(x_nop, x_np)} | {sw_nop}")
print(f"С pivoting   | {np.round(x_piv, 4)} | {np.allclose(x_piv, x_np)} | {sw_piv}")

print("\nПроверка подстановкой (A @ x - b):")
print("Без pivoting:", np.round(A @ x_nop - b, 6))
print("С pivoting:  ", np.round(A @ x_piv - b, 6))

#block1 #task2
print("\n--- Задача 2 ---")

A1 = np.array([
    [10.0, 2.0,  1.0],
    [ 1.0, 8.0,  2.0],
    [ 2.0, 1.0, 12.0]
])
A2 = np.array([
    [ 1.0, 2.0, 10.0],
    [ 2.0, 8.0,  1.0],
    [12.0, 1.0,  2.0]
])
b2 = np.array([13.0, 11.0, 15.0])
true_x = np.array([1.0, 1.0, 1.0])

def diag_dominant(A):
    res = []
    for i in range(len(A)):
        s = sum(abs(A[i, j]) for j in range(len(A)) if j != i)
        res.append(bool(abs(A[i, i]) > s))
    return res

print("Диагональное преобладание A:", diag_dominant(A1))
print("Диагональное преобладание B:", diag_dominant(A2))

print(f"det A = {np.linalg.det(A1):.4f}, cond(A) = {np.linalg.cond(A1):.4f}")
print(f"det B = {np.linalg.det(A2):.4f}, cond(B) = {np.linalg.cond(A2):.4f}")
print("cond одинаковый, потому что B — перестановка строк/столбцов A.")

print("\n--- Система А ---")
xa_nop, _ = gauss_solve(A1, b2, pivot=False, verbose=False)
xa_piv, swa = gauss_solve(A1, b2, pivot=True, verbose=False)
xa_np = np.linalg.solve(A1, b2)
print("Без pivoting:", np.round(xa_nop, 6), "ошибка:", np.max(np.abs(xa_nop - true_x)))
print("С pivoting:  ", np.round(xa_piv, 6), "ошибка:", np.max(np.abs(xa_piv - true_x)))

print("\n--- Система В ---")
print("Без pivoting (журнал):")
xb_nop, _ = gauss_solve(A2, b2, pivot=False, verbose=True)
xb_piv, swb = gauss_solve(A2, b2, pivot=True, verbose=False)
xb_np = np.linalg.solve(A2, b2)
print("Без pivoting:", np.round(xb_nop, 6), "ошибка:", np.max(np.abs(xb_nop - true_x)))
print("С pivoting:  ", np.round(xb_piv, 6), "ошибка:", np.max(np.abs(xb_piv - true_x)))
print(f"Перестановок в В: {swb}")

print("\nСистема | Диаг. преобл. | det A | cond(A) | Ошибка без piv | Ошибка с piv")
print("-" * 85)
print(f"A | {diag_dominant(A1)} | {np.linalg.det(A1):.2f} | {np.linalg.cond(A1):.2f} | "
      f"{np.max(np.abs(xa_nop - true_x)):.2e} | {np.max(np.abs(xa_piv - true_x)):.2e}")
print(f"B | {diag_dominant(A2)} | {np.linalg.det(A2):.2f} | {np.linalg.cond(A2):.2f} | "
      f"{np.max(np.abs(xb_nop - true_x)):.2e} | {np.max(np.abs(xb_piv - true_x)):.2e}")