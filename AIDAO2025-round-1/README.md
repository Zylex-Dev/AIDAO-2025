# AIDAO 2025 Round 1 - Solution Documentation

## Информация о команде и решении

**Название команды** няшки ml  

**Дата:** 15.10.2025

**Язык программирования:** Python 3.10+

---

## 1. КРАТКОЕ ОПИСАНИЕ РЕШЕНИЯ

Данное решение представляет собой гибридный подход для задачи выбора оптимальных параметров LDPC кодов в системе квантовой криптографии. Решение комбинирует:

### Основные компоненты:

1. **Машинное обучение (ML Ensemble)**:
   - XGBoost регрессор
   - LightGBM регрессор
   - Random Forest регрессор
   - Усреднение предсказаний трех моделей

2. **EWM сглаживание**:
   - Quad EWM (70%) - четырехуровневое экспоненциальное сглаживание
   - Level 6 EWM (30%) - шестиуровневое экспоненциальное сглаживание

3. **Feature Engineering**:
   - Lag features (1, 2, 3, 5, 10 шагов назад)
   - Rolling statistics (окна 5, 10, 20)
   - Derivatives (первая и вторая производные)
   - Cross-features (взаимодействия признаков)
   - Block-level features
   - Equipment state features
   - Error correction features

### Ключевые параметры:
- **ema_alpha**: 0.32 - коэффициент экспоненциального сглаживания
- **f_EC**: 1.135 - коэффициент для расчета Shannon entropy

---

## 2. ТРЕБОВАНИЯ К СИСТЕМЕ

### Операционная система:
- **Рекомендуется:** Ubuntu 20.04+ / Linux
- **Альтернатива:** Windows 10+, macOS 10.15+
- **Решение разработано на:** Linux (WSL2)

### Аппаратные требования:
- **CPU:** 4+ ядра (рекомендуется Intel i5/i7 или AMD Ryzen 5/7)
- **RAM:** Минимум 8 GB, рекомендуется 16 GB
- **GPU:** Не требуется (но ускорит обучение XGBoost/LightGBM при наличии)
- **Диск:** 2 GB свободного места

### Программное обеспечение:
- **Python:** 3.10 или выше (реализовано на Python 3.10.12)
- **pip:** последняя версия

---

## 3. СТРУКТУРА ФАЙЛОВ

```
AIDAO2025-round-1/
├── data/
│   ├── frames_errors.csv                   # Входной датасет
│   └── submission.csv                      # Выходной файл решения
├── models/                                 # Директория с сохраненными моделями (создается автоматически)
│   ├── xgboost_model.json                  # XGBoost модель
│   ├── lightgbm_model.txt                  # LightGBM модель
│   ├── random_forest_model.pkl             # Random Forest модель
│   ├── solution_config.json                # Конфигурация решения
│   ├── feature_columns.json                # Список признаков
│   └── solution_metadata.json              # Метаданные решения
│
├── final_solution.ipynb                    # jupyter notebook с обучением с нуля
├── inference_with_pretrained_models.ipynb  # решение с подргрузкой весов моделей
├── requirements.txt                        # Зависимости
└── README.md                               # Описание решения
```

---


## 4. ОПИСАНИЕ АЛГОРИТМА

### Этап 1: Предобработка данных

```python
# Интерполяция пропусков по block_id 
df['E_mu_Z'] = df.groupby('block_id')['E_mu_Z'].transform(
    lambda x: x.interpolate(method='linear', limit_direction='both')
)
```

### Этап 2: Feature Engineering

Создание 20+ признаков:
- **Lag features:** E_mu_Z_{lag_1..10}, E_mu_Z_est_{lag_1..10}
- **Rolling stats:** mean и std для окон 5, 10, 20
- **Derivatives:** diff_1, diff_2
- **Cross-features:** произведения, деления, разности
- **Block features:** позиция в блоке, прогресс
- **Equipment:** температуры, напряжения, поляризаторы

### Этап 3: Обучение ML Ensemble

3 модели с одинаковыми гиперпараметрами:

**XGBoost:**
```python
xgb.XGBRegressor(
    n_estimators=1000,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
```

**LightGBM:**
```python
lgb.LGBMRegressor(
    n_estimators=1000,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
```

**Random Forest:**
```python
RandomForestRegressor(
    n_estimators=500,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)
```

### Этап 4: EWM Сглаживание

**Quad EWM** (4 уровня):
```python
E_mu_Z → EWM(10) → EWM(10) → EWM(10) → EWM(10)
```

**Level 6 EWM** (6 уровней):
```python
E_mu_Z → EWM(10) → ... → EWM(10) [6 раз]
```

### Этап 5: Гибридный Ensemble

```python
e_mu_z_final = 0.85 * (0.70 * quad_ewm + 0.30 * l6_ewm) + 
               0.15 * (xgb_pred + lgb_pred + rf_pred) / 3
```

### Этап 6: Выбор кода (R, s, p)

```python
# EMA сглаживание
ema = alpha * e_mu_z + (1 - alpha) * prev_ema

# Shannon entropy
r_candidate = 1 - h(ema) * f_ec

# Выбор R из {0.50, 0.55, ..., 0.90}
# Расчет s и p исходя из ограничений
```

---

## 10. ВАЛИДАЦИЯ РЕШЕНИЯ

### Проверка формата submission:

```python
import pandas as pd

df = pd.read_csv('data/submission_v18.1_hybrid_v8_v17.csv', header=None)

# Должно быть ровно 2000 строк
assert len(df) == 2000, f"Ошибка: {len(df)} строк вместо 2000"

# Должно быть 4 колонки: E_mu_Z, R, s, p
assert df.shape[1] == 4, f"Ошибка: {df.shape[1]} колонок вместо 4"

# R должны быть из {0.50, 0.55, ..., 0.90}
valid_R = {round(0.50 + 0.05 * x, 2) for x in range(9)}
assert df[1].isin(valid_R).all(), "Ошибка: некорректные значения R"

# s + p должно быть = 4800
assert ((df[2] + df[3]) == 4800).all(), "Ошибка: s + p != 4800"

print("✓ Submission валиден!")
```

---

## 11. ИСПОЛЬЗОВАНИЕ ВНЕШНИХ ДАННЫХ

**Данное решение использует ТОЛЬКО данные олимпиады:**
- Файл: `frames_errors.csv`
- Источник: https://github.com/AIDAO2025/AIDAO2025-round-1/releases/tag/dataset
- Лицензия: Предоставлено организаторами AIDAO 2025

**Внешние данные НЕ используются.**

---

## 12. ИСПОЛЬЗОВАНИЕ ГЕНЕРАТИВНОГО AI

**Декларация об использовании генеративного AI:**

При разработке данного решения генеративный AI (claude-4.5-sonnet) мог использоваться для:
- Помощи в написании документации
- Отладки синтаксических ошибок
- Генерации шаблонного кода

**Основная логика алгоритма, архитектура решения и подбор гиперпараметров разработаны автором самостоятельно.**

---