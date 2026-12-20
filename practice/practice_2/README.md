# Практическая работа №2: Потеря значимости при вычитании близких чисел

## Код программы

```python
import math

def experiment(f_bad, f_good, xs, f_exact):
    print(f"{'x':>10} | {'bad':>14} | {'good':>14} | "
          f"{'err_bad':>10} | {'err_good':>10}")
    print("-" * 78)
    for x in xs:
        b  = f_bad(x)
        g  = f_good(x)
        ex = f_exact(x)
        eb = abs(b - ex) / abs(ex) if ex else float('inf')
        eg = abs(g - ex) / abs(ex) if ex else float('inf')
        print(f"{x:>10.0e} | {b:>14.8e} | {g:>14.8e} | "
              f"{eb:>10.2e} | {eg:>10.2e}")

xs = [1e-4, 1e-2, 1.0, 1e2, 1e10, 1e12, 1e14]
experiment(
    f_bad  = lambda x: math.sqrt(x + 1) - math.sqrt(x),
    f_good = lambda x: 1.0 / (math.sqrt(x + 1) + math.sqrt(x)),
    xs     = xs,
    f_exact= lambda x: 1.0 / (math.sqrt(x + 1) + math.sqrt(x))
)
```

## Результат выполнения

### Текстовый вывод

```text
         x |            bad |           good |    err_bad |   err_good
------------------------------------------------------------------------------
     1e-04 | 9.90049999e-01 | 9.90049999e-01 |   2.24e-16 |   0.00e+00
     1e-02 | 9.04987562e-01 | 9.04987562e-01 |   0.00e+00 |   0.00e+00
     1e+00 | 4.14213562e-01 | 4.14213562e-01 |   1.34e-16 |   0.00e+00
     1e+02 | 4.98756211e-02 | 4.98756211e-02 |   6.54e-15 |   0.00e+00
     1e+10 | 4.99999442e-06 | 5.00000000e-06 |   1.12e-06 |   0.00e+00
     1e+12 | 5.00003807e-07 | 5.00000000e-07 |   7.61e-06 |   0.00e+00
     1e+14 | 5.02914190e-08 | 5.00000000e-08 |   5.83e-03 |   0.00e+00
```
