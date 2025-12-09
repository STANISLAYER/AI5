# Лабораторная работа 5

Дисциплина: Искусственный интеллект  
Тема: Нечеткая логика. Прогнозирование погодных условий (модель Мамдани)  

## Вариант 5.1 – Прогнозирование осадков

## Цель работы

Освоить принципы построения нечетких систем на основе модели Мамдани и применить их для решения практической задачи прогнозирования вероятности осадков по метеопараметрам.

## Постановка задачи

Нужно разработать нечеткую систему прогнозирования вероятности осадков в зависимости от трех параметров:

- температура воздуха;  
- относительная влажность;  
- атмосферное давление.  

Выходная переменная: вероятность осадков в процентах.

## Используемые средства

- Язык программирования: Python  
- Библиотеки: `numpy`, `matplotlib`, `scikit-fuzzy`  

Установка необходимых библиотек:

```bash
pip install numpy matplotlib scikit-fuzzy
```

## Основные этапы

1. Определение входных и выходной лингвистических переменных.  
2. Задание функций принадлежности для терминов: низкая, средняя, высокая.  
3. Формулировка правил нечеткого вывода по Мамдани.  
4. Проведение дефаззификации и получение числового значения вероятности осадков.  
5. Визуализация функций принадлежности и результата.

## Код программы (rain_fuzzy.py)

```csharp
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# Устанавливаем стиль графиков
plt.style.use("seaborn-v0_8")

# ========================================
# Входные и выходная переменные
# ========================================

temperature = ctrl.Antecedent(np.arange(-10, 41, 1), "Температура")
humidity = ctrl.Antecedent(np.arange(0, 101, 1), "Влажность")
pressure = ctrl.Antecedent(np.arange(950, 1051, 1), "Давление")
rain_prob = ctrl.Consequent(np.arange(0, 101, 1), "Осадки")

# ========================================
# Функции принадлежности
# ========================================

temperature["низкая"] = fuzz.trapmf(temperature.universe, [-10, -10, 0, 12])
temperature["умеренная"] = fuzz.gaussmf(temperature.universe, 20, 6)
temperature["высокая"] = fuzz.trapmf(temperature.universe, [25, 32, 40, 40])

humidity["низкая"] = fuzz.trapmf(humidity.universe, [0, 0, 20, 40])
humidity["средняя"] = fuzz.gaussmf(humidity.universe, 50, 10)
humidity["высокая"] = fuzz.trapmf(humidity.universe, [60, 80, 100, 100])

pressure["низкое"] = fuzz.trapmf(pressure.universe, [950, 950, 965, 985])
pressure["среднее"] = fuzz.gaussmf(pressure.universe, 1000, 10)
pressure["высокое"] = fuzz.trapmf(pressure.universe, [1010, 1030, 1050, 1050])

rain_prob["низкая"] = fuzz.trapmf(rain_prob.universe, [0, 0, 25, 45])
rain_prob["средняя"] = fuzz.gaussmf(rain_prob.universe, 50, 10)
rain_prob["высокая"] = fuzz.trapmf(rain_prob.universe, [60, 80, 100, 100])

# ========================================
# Правила Мамдани
# ========================================

rule1 = ctrl.Rule(temperature["низкая"] & humidity["высокая"], rain_prob["высокая"])
rule2 = ctrl.Rule(
    temperature["умеренная"] & humidity["средняя"] & pressure["среднее"],
    rain_prob["средняя"],
)
rule3 = ctrl.Rule(temperature["высокая"] & humidity["низкая"], rain_prob["низкая"])
rule4 = ctrl.Rule(pressure["высокое"] & temperature["высокая"], rain_prob["низкая"])
rule5 = ctrl.Rule(pressure["низкое"] & humidity["высокая"], rain_prob["высокая"])
rule6 = ctrl.Rule(temperature["умеренная"] & pressure["низкое"], rain_prob["высокая"])

# запасное правило на случай "средних" значений
rule_default = ctrl.Rule(
    temperature["умеренная"] & humidity["средняя"] & pressure["среднее"],
    rain_prob["средняя"],
)

# ========================================
# Контроллер и симуляция
# ========================================

weather_ctrl = ctrl.ControlSystem(
    [rule1, rule2, rule3, rule4, rule5, rule6, rule_default]
)
weather = ctrl.ControlSystemSimulation(weather_ctrl)

# Пример входных данных
weather.input["Температура"] = 15
weather.input["Влажность"] = 75
weather.input["Давление"] = 995

# Запуск нечеткого вывода
weather.compute()

print(f"Вероятность осадков: {weather.output['Осадки']:.2f}%")

# ========================================
# Визуализация функций принадлежности
# ========================================

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
fig.suptitle(
    "Функции принадлежности. Прогноз вероятности осадков",
    fontsize=14,
    weight="bold",
)

# Температура
axes[0, 0].plot(temperature.universe, temperature["низкая"].mf, "b", label="Низкая")
axes[0, 0].plot(
    temperature.universe, temperature["умеренная"].mf, "orange", label="Умеренная"
)
axes[0, 0].plot(temperature.universe, temperature["высокая"].mf, "r", label="Высокая")
axes[0, 0].set_title("Температура (°C)")
axes[0, 0].set_xlabel("°C")
axes[0, 0].set_ylabel("Принадлежность")
axes[0, 0].legend()
axes[0, 0].grid(True)

# Влажность
axes[0, 1].plot(humidity.universe, humidity["низкая"].mf, "b", label="Низкая")
axes[0, 1].plot(humidity.universe, humidity["средняя"].mf, "orange", label="Средняя")
axes[0, 1].plot(humidity.universe, humidity["высокая"].mf, "r", label="Высокая")
axes[0, 1].set_title("Влажность (%)")
axes[0, 1].set_xlabel("%")
axes[0, 1].legend()
axes[0, 1].grid(True)

# Давление
axes[1, 0].plot(pressure.universe, pressure["низкое"].mf, "b", label="Низкое")
axes[1, 0].plot(pressure.universe, pressure["среднее"].mf, "orange", label="Среднее")
axes[1, 0].plot(pressure.universe, pressure["высокое"].mf, "r", label="Высокое")
axes[1, 0].set_title("Давление (гПа)")
axes[1, 0].set_xlabel("гПа")
axes[1, 0].legend()
axes[1, 0].grid(True)

# Осадки
axes[1, 1].plot(rain_prob.universe, rain_prob["низкая"].mf, "b", label="Низкая")
axes[1, 1].plot(rain_prob.universe, rain_prob["средняя"].mf, "orange", label="Средняя")
axes[1, 1].plot(rain_prob.universe, rain_prob["высокая"].mf, "r", label="Высокая")
axes[1, 1].axvline(
    weather.output["Осадки"],
    color="green",
    linestyle="--",
    label="Результат",
)
axes[1, 1].set_title("Вероятность осадков (%)")
axes[1, 1].set_xlabel("%")
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.tight_layout()
plt.show()
```

## Результаты работы программы

При примерных входных данных:

- Температура: 15 °C  
- Влажность: 75 %  
- Давление: 995 гПа  

система выдала числовое значение вероятности осадков примерно около 50 процентов.  
На последнем графике зеленая пунктирная вертикальная линия показывает результат дефаззификации.

## Выводы

В ходе выполнения лабораторной работы была разработана нечеткая система прогнозирования вероятности осадков по модели Мамдани.  
Система рассчитывает вероятность осадков на основе трех входных параметров и использует набор лингвистических правил.  
Результаты показывают, что нечеткая логика позволяет работать с неточными и частично заданными данными и может применяться для задач метеопрогноза.

![alt text](image.png)

![alt text](image-1.png)