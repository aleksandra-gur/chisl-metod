import numpy as np


def jacobi(A, b, x0=None, eps=1e-10, max_iter=1000):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)

    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    diag = np.diag(A)

    journal = []
    prev_residual = None

    for k in range(1, max_iter + 1):
        x_new = (b - A @ x + diag * x) / diag
        residual = np.linalg.norm(A @ x_new - b)
        step = np.linalg.norm(x_new - x)
        journal.append({"iter": k, "residual": residual, "step": step})

        if prev_residual is not None and residual > 1e6 * prev_residual:
            return x_new, journal, "diverged"
        prev_residual = residual


        if step < eps or residual < eps:
            return x_new, journal, "ok"
        x = x_new

    return x, journal, "max_iter"


def bilet_7():
    print("Метод Якоби. NumPy")

    A = np.array([[ 4., -1., 1.],
                    [ -1., 4., -1.],
                    [ 1., -1., 4.]])
    b = np.array([7., 1., 3.])
    x0 = np.zeros(3)

    print("1. Массивы: ")
    print(f" A: shape={A.shape}, dtype={A.dtype}")
    print(f" b: shape={b.shape}, dtype={b.dtype}")
    print(f" x0: shape={x0.shape}, dtype={x0.dtype}\n")

    print("3. Операции: ")
    print(f" A.sum(axis=0) = {A.sum(axis=0)}) (сумма по столбацам)")
    print(f" A.sum(axis=1) = {A.sum(axis=1)}) (сумма по строкам)\n")

    print("4. Диагональное преобладание:")
    diag = np.diag(A)
    for i in range(3):
        off = A[i].sum() - diag[i]
        off_abs = np.abs(A[i]).sum() - abs(diag[i])
        print(f" Строка {i + 1}: |{diag[i]:.1f} | vs {off_abs:.1f} -> {'OK' if abs(diag[i]) > off_abs else 'ПЛОХО'}")
    print()

    print("2. Три итерации метода Якоби: ")
    x_final, journal, status = jacobi(A, b, x0=x0, max_iter=3)

    for row in journal:
        print(f" Итерация {row['iter']}: невязка = {row['residual']:.6}, шаг = {row['step']:.6f}")

    print(f"\n   Решение после 3 итераций: {np.round(x_final, 4)}")

    x_exact = np.linalg.solve(A, b)
    print(f"   Точное решение (NumPy):   {np.round(x_exact, 4)}")
    print(f"   Ошибка ||x - x_exact||:   {np.linalg.norm(x_final - x_exact):.6f}")

    print("Вывод:")
    print("Векторизованная реализация метода Якоби использует broadcasting")
    print("в выражении (b - A @ x + diag * x) / diag — все координаты")
    print("обновляются одновременно за одну операцию.")
    print("Матрица строго диагонально доминирует, поэтому метод устойчив,")
    print("невязка убывает с каждой итерацией.")


if __name__ == "__main__":
    bilet_7()