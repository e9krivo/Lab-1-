import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Загрузка датасета из файла
try:
    df = pd.read_csv("working_df_IA.csv")
    print("Датасет успешно загружен из файла 'working_df_IA.csv'")
except FileNotFoundError:
    print("ОШИБКА: Файл 'working_df_IA.csv' не найден!")
    print("Убедитесь, что файл находится в той же директории, что и скрипт.")
    exit()
except Exception as e:
    print(f"ОШИБКА при загрузке файла: {e}")
    exit()

print("=" * 80)
print("Задание 1.1: Анализ глазодвигательной активности")
print("=" * 80)
print(f"Размер датасета: {df.shape}")

# Анализ частей речи для поиска аномалий
print("\n1. Анализ частей речи (поиск аномалий)")
print("=" * 80)
print(df["part_of_speech"].value_counts())
print(f"\nУникальные значения: {df['part_of_speech'].unique()}")

# Удаление аномалий в частях речи -- стандартные части речи:
#  - S (существительное),
#  - ADV (наречие),
#  - V (глагол),
#  - A (прилагательное),
#  - PART (частица),
#  - PR (предлог),
#  - CONJ (союз)
# Проверяем на странные значения (например, пустые строки, цифры, спецсимволы)
valid_pos = ["S", "ADV", "V", "A", "PART", "PR", "CONJ", "NUM", "SPRO", "APRO"]
df_clean = df[df["part_of_speech"].isin(valid_pos)].copy()

print(f"\n2. Удаление аномалий")
print("=" * 80)
print(f"Строк до очистки: {len(df)}")
print(f"Строк после очистки: {len(df_clean)}")
print(f"Удалено строк: {len(df) - len(df_clean)}")

# Подготовка данных
print("\n3. Предобработка данных")
print("=" * 80)

# Независимые переменные
X = df_clean[["part_of_speech", "letters_in_slovoforma", 
              "slogi_slovoforma", "rang_frequency_NKRIA"]].copy()

# Зависимая переменная
y = df_clean["IA_DWELL_TIME_%"].values

# Кодирование категориальной переменной (part_of_speech)
# Используем OneHotEncoder для категориальных признаков
encoder = OneHotEncoder(sparse_output=True, handle_unknown="ignore")
pos_encoded = encoder.fit_transform(X[["part_of_speech"]])

print(f"Части речи после кодирования: {pos_encoded.shape}")
print(f"Категории: {encoder.categories_}")

# Числовые признаки
numeric_features = X.loc[:, X.columns != "part_of_speech"].values

# Стандартизация числовых признаков
scaler = StandardScaler()
numeric_scaled = scaler.fit_transform(numeric_features)

print(f"\nЧисловые признаки после масштабирования: {numeric_scaled.shape}")

# Объединение закодированных и масштабированных признаков
X_processed = np.concatenate([pos_encoded.toarray(), numeric_scaled], axis=1)

print(f"Итоговая матрица признаков: {X_processed.shape}")

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42
)

print(f"\n4. Разделение данных")
print("=" * 80)
print(f"Обучающая выборка: {X_train.shape}")
print(f"Тестовая выборка: {X_test.shape}")

# Построение моделей
print("\n5. Построение и оценка моделей")
print("=" * 80)

# Модель 1: Линейная регрессия (не-ансамблевая)
print("\nМодель 1: Линейная регрессия")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

lr_mse = mean_squared_error(y_test, y_pred_lr)
lr_rmse = np.sqrt(lr_mse)
lr_mae = mean_absolute_error(y_test, y_pred_lr)
lr_r2 = r2_score(y_test, y_pred_lr)

print(f"MSE: {lr_mse:.6f}")
print(f"RMSE: {lr_rmse:.6f}")
print(f"MAE: {lr_mae:.6f}")
print(f"R²: {lr_r2:.4f}")

# Модель 2: Random Forest (ансамблевая)
print("\nМодель 2: Random Forest Regression")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, 
                                  max_depth=10, min_samples_split=5)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

rf_mse = mean_squared_error(y_test, y_pred_rf)
rf_rmse = np.sqrt(rf_mse)
rf_mae = mean_absolute_error(y_test, y_pred_rf)
rf_r2 = r2_score(y_test, y_pred_rf)

print(f"MSE: {rf_mse:.6f}")
print(f"RMSE: {rf_rmse:.6f}")
print(f"MAE: {rf_mae:.6f}")
print(f"R²: {rf_r2:.4f}")

# Сравнение моделей
print("\n7. Сводная таблица сравнения моделей")
print("=" * 80)

comparison_df = pd.DataFrame({
    "Модель": ["Linear Regression", "Random Forest"],
    "RMSE": [lr_rmse, rf_rmse],
    "MAE": [lr_mae, rf_mae],
    "R²": [lr_r2, rf_r2]
})

print(comparison_df.to_string(index=False))

print("\n6. Примеры предсказаний на тестовых данных")
print("=" * 80)

# Показываем первые 10 предсказаний
predictions_comparison = pd.DataFrame({
    "Реальное значение": y_test[:10],
    "Предсказание (Linear Regression)": y_pred_lr[:10],
    "Предсказание (Random Forest)": y_pred_rf[:10],
    "Ошибка LR": np.abs(y_test[:10] - y_pred_lr[:10]),
    "Ошибка RF": np.abs(y_test[:10] - y_pred_rf[:10])
})

print("\nПервые 10 предсказаний:")
print(predictions_comparison.to_string(index=False))

print("\n" + "=" * 80)
print("Обработка завершена")
