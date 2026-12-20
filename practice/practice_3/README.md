# Практическая работа №3: Основы работы с массивами NumPy

## Код программы

```python
import numpy as np

mas = np.arange(24).reshape(6, 4)
print(mas.shape)
print(mas.ndim)
print(mas.size)
print(mas.dtype)

b = mas.reshape(4, 6)
c = mas.reshape(2, 3, 4)
d = c.reshape(24)

print(b.shape)
print(c.shape)
print(d.shape)
print(np.array_equal(mas, b))
print("a == c :", np.array_equal(mas, c))
print("a.ravel() == d:", np.array_equal(mas.ravel(), d))

# 3
kol = mas[:, 2]
kol = 999
print(mas)

# 4
mas = np.arange(24).reshape(6, 4)
mask = mas > 10
select = mas[mask]
print(select.sum() / len(select))

# 5
mas = np.arange(24).reshape(6, 4)
row = mas.sum(axis=1, keepdims=True) / mas.shape[1]   
center = mas - row
print(center.shape)
print(center.sum(axis=1))
```

## Результат выполнения

### Текстовый вывод

```
(6, 4)
2
24
int64
(4, 6)
(2, 3, 4)
(24,)
False
a == c : False
a.ravel() == d: True
[[ 0  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]
 [12 13 14 15]
 [16 17 18 19]
 [20 21 22 23]]
17.0
(6, 4)
[0. 0. 0. 0. 0. 0.]
```
