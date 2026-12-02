import numpy as np

def print_augmented(A, b, title=""):
    """Печатает расширенную матрицу [A | b]."""
    if title:
        print(f"\n{title}")
    n = len(A)
    for i in range(n):
        row = "  ".join(f"{A[i][j]:9.4f}" for j in range(n))
        print(f"[ {row} | {b[i]:9.4f} ]")

def gauss_solve(A, b, verbose=True, eps=1e-12, use_pivoting=True):
    A = [row[:] for row in A]   # копия, чтобы не портить исходную матрицу
    b = b[:]
    n = len(A)
    swap_count = 0

    if verbose:
        print_augmented(A, b, "Исходная расширенная матрица [A | b]")

        for k in range(n):
            if use_pivoting:
                pivot = max(range(k, n), key=lambda i: abs(A[i][k]))
            else:
                pivot = k

            if abs(A[pivot][k]) < eps:
                raise ValueError("Матрица вырождена или близка к вырожденной")

            if pivot != k:
                A[k], A[pivot] = A[pivot], A[k]
                b[k], b[pivot] = b[pivot], b[k]
                swap_count += 1
                if verbose:
                    print(f"\nШаг {k + 1}: меняем строки {k + 1} и {pivot + 1}")
                    print_augmented(A, b)

            for i in range(k + 1, n):
                factor = A[i][k] / A[k][k]
                if abs(factor) < eps:
                    continue
                for j in range(k, n):
                    A[i][j] -= factor * A[k][j]
                b[i] -= factor * b[k]
                if verbose:
                    print(f"\nШаг {k + 1}: R{i + 1} = R{i + 1} − ({factor:.4f}) · R{k + 1}")
                    print_augmented(A, b)

    x = [0.0] * n
    if verbose:
        print("\nОбратная подстановка:")
    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
        if verbose:
            print(f"x{i + 1} = ({b[i]:.4f} - {s:.4f}) / {A[i][i]:.4f} = {x[i]:.4f}")

    return x, swap_count


A = [
    [1.0, 2.0, 3.0, 4.0],
    [2.0, 3.0, 4.0, 1.0],
    [3.0, 4.0, 1.0, 2.0],
    [4.0, 1.0, 2.0, 3.0]
]
b = [30.0, 25.0, 24.0, 27.0]

print("=" * 60)
print("МЕТОД ГАУССА БЕЗ ВЫБОРА ВЕДУЩЕГО ЭЛЕМЕНТА")
print("=" * 60)
x_no_pivot, _ = gauss_solve(A, b, verbose=True, use_pivoting=False)
print("\nИтоговое решение:", [round(v, 4) for v in x_no_pivot])

print("\n" + "=" * 60)
print("МЕТОД ГАУССА С ВЫБОРОМ ВЕДУЩЕГО ЭЛЕМЕНТА")
print("=" * 60)
x_pivot, swaps = gauss_solve(A, b, verbose=True, use_pivoting=True)
print("\nИтоговое решение:", [round(v, 4) for v in x_pivot])
print(f"Количество перестановок строк: {swaps}")

print("\n" + "=" * 60)
print("ПРОВЕРКА ЧЕРЕЗ NUMPY И ПОДСТАНОВКОЙ")
print("=" * 60)
x_np = np.linalg.solve(np.array(A), np.array(b))
print("Решение NumPy:  ", x_np)
print("Совпадает (без pivoting):", np.allclose(x_no_pivot, x_np))
print("Совпадает (с pivoting):  ", np.allclose(x_pivot, x_np))

print("\nНевязка (A*x - b) для метода без pivoting:", np.dot(A, x_no_pivot) - np.array(b))
print("Невязка (A*x - b) для метода с pivoting:  ", np.dot(A, x_pivot) - np.array(b))