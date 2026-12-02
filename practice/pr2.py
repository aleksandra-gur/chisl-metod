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

    if verbose:
        print_augmented(A, b, "Исходная расширенная матрица [A | b]")

    for k in range(n):
        if use_pivoting:
            pivot = max(range(k, n), key=lambda i: abs(A[i][k]))
        else:
            pivot = k

        if abs(A[pivot][k]) < eps:
            raise ValueError(f"Матрица вырождена: ведущий элемент {abs(A[pivot][k]):.2e} < eps={eps}")

        if pivot != k:
            A[k], A[pivot] = A[pivot], A[k]
            b[k], b[pivot] = b[pivot], b[k]
            if verbose:
                print(f"\nШаг {k+1}: меняем строки {k+1} и {pivot+1}")
                print_augmented(A, b)

        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]
            if abs(factor) < eps:
                continue
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]
            if verbose:
                print(f"\nШаг {k+1}: R{i+1} = R{i+1} − ({factor:.4f}) · R{k+1}")
                print_augmented(A, b)

        # ── Обратный ход ────────────────────────────────────────
        x = [0.0] * n
        if verbose:
            print("\nОбратная подстановка:")
        for i in range(n - 1, -1, -1):
            s = sum(A[i][j] * x[j] for j in range(i + 1, n))
            if abs(A[i][i]) < eps:
                raise ValueError("Деление на ноль при обратном ходе(матрица повреждена)")
            x[i] = (b[i] - s) / A[i][i]
            if verbose:
                print(f"x{i + 1} = ({b[i]:.4f} − {s:.4f}) / {A[i][i]:.4f} = {x[i]:.4f}")
            return x


# Случай А
A_a = [[1.0, 2.0], [2.0, 4.0]]
b_a = [3.0, 6.0]
print("Случай A (вырожденная матрица)")

A_np = np.array(A_a)
b_np = np.array(b_a)
Ab = np.column_stack((A_np, b_np))
print(f"det(A) = {np.linalg.det(A_np):.6e}")
print(f"rank(A) = {np.linalg.matrix_rank(A_np)}")
print(f"rank([A|b]) = {np.linalg.matrix_rank(Ab)}")
print(f"cond(A) = {np.linalg.cond(A_np):.6e}")
print("Вывод: det=0, rank(A)=rank([A|b]) -> Бесконечно много решений (система совместна).")
try:
    x = gauss_solve(A_a, b_a)
    print("Решение:", x)
except ValueError as e:
    print("Ошибка:", e)


#Случай В
A_b = [[1.0, 2.0], [2.0, 4.0]]
b_b = [3.0, 7.0]


#Случай С
A_c = [[1.0, 1.0], [1.0, 1.000001]]
b_c = [2.0, 2.000001]
