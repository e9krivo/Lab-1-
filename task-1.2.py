import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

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
print("Задание 1.2: Предсказание пола испытуемого по глазодвигательной активности")
print("=" * 80)

# Выбор признаков с приставкой IA и TRIAL_FIXATION_COUNT
ia_columns = [col for col in df.columns if col.startswith("IA_")]
ia_columns.append("TRIAL_FIXATION_COUNT")

print(f"\n1. Найденные независимые переменные ({len(ia_columns)}):")
print("=" * 80)
for col in ia_columns:
    print(f"  - {col}")

# Проверка наличия целевой переменной
if "sex" not in df.columns:
    print("\nОШИБКА: Колонка 'sex' не найдена в датасете!")
    exit()

print(f"\n2. Распределение целевой переменной (sex):")
print("=" * 80)
print(df["sex"].value_counts())

# Подготовка данных
print("\n3. Подготовка данных")
print("=" * 80)

# Независимые переменные
X = df[ia_columns].copy()

# Зависимая переменная
y = df["sex"].copy()

# Проверка на пропущенные значения
print(f"\nПропущенные значения в независимых переменных: {X.isnull().sum().sum()}")
print(f"Пропущенные значения в целевой переменной: {y.isnull().sum()}")

# Удаление строк с пропущенными значениями
mask = ~(X.isnull().any(axis=1) | y.isnull())
X = X[mask]
y = y[mask]

print(f"\nСтрок после удаления пропусков: {len(X)}")

# Стандартизация всех независимых переменных
print("\n4. Предобработка данных")
print("=" * 80)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Масштабированная матрица признаков: {X_scaled.shape}")

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n5. Разделение данных (с сохранением пропорций классов)")
print("=" * 80)
print(f"Обучающая выборка: {X_train.shape}")
print(f"Тестовая выборка: {X_test.shape}")
print(f"Распределение в обучающей выборке:")
print(pd.Series(y_train).value_counts())
print(f"Распределение в тестовой выборке:")
print(pd.Series(y_test).value_counts())

# Построение моделей
print("\n6. Построение и оценка моделей")
print("=" * 80)

# Модель 1: Логистическая регрессия (не-ансамблевая)
print("\nМодель 1: Логистическая регрессия")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

lr_accuracy = accuracy_score(y_test, y_pred_lr)
lr_precision = precision_score(y_test, y_pred_lr, average="weighted")
lr_recall = recall_score(y_test, y_pred_lr, average="weighted")
lr_f1 = f1_score(y_test, y_pred_lr, average="weighted")

print(f"Accuracy: {lr_accuracy:.4f}")
print(f"Precision: {lr_precision:.4f}")
print(f"Recall: {lr_recall:.4f}")
print(f"F1-Score: {lr_f1:.4f}")

print("\nМатрица ошибок:")
print(confusion_matrix(y_test, y_pred_lr))

print("\nПодробный отчёт:")
print(classification_report(y_test, y_pred_lr))

# Модель 2: Random Forest (ансамблевая)
print("\nМодель 2: Random Forest Classifier")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, 
                                   max_depth=10, min_samples_split=5)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, y_pred_rf)
rf_precision = precision_score(y_test, y_pred_rf, average="weighted")
rf_recall = recall_score(y_test, y_pred_rf, average="weighted")
rf_f1 = f1_score(y_test, y_pred_rf, average="weighted")

print(f"Accuracy: {rf_accuracy:.4f}")
print(f"Precision: {rf_precision:.4f}")
print(f"Recall: {rf_recall:.4f}")
print(f"F1-Score: {rf_f1:.4f}")

print("\nМатрица ошибок:")
print(confusion_matrix(y_test, y_pred_rf))

print("\nПодробный отчёт:")
print(classification_report(y_test, y_pred_rf))

# Сравнение моделей
print("\n7. Сводная таблица сравнения моделей")
print("=" * 80)

comparison_df = pd.DataFrame({
    "Модель": ["Logistic Regression", "Random Forest"],
    "Accuracy": [lr_accuracy, rf_accuracy],
    "Precision": [lr_precision, rf_precision],
    "Recall": [lr_recall, rf_recall],
    "F1-Score": [lr_f1, rf_f1]
})

print(comparison_df.to_string(index=False))

# Важность признаков для Random Forest
print("\n8. Важность признаков (Random Forest)")
print("=" * 80)
feature_importance = pd.DataFrame({
    "Признак": ia_columns,
    "Важность": rf_model.feature_importances_
}).sort_values("Важность", ascending=False)

print("\nТоп-10 важных признаков:")
print(feature_importance.head(10).to_string(index=False))

# Примеры предсказаний
print("\n9. Примеры предсказаний на тестовых данных")
print("=" * 80)

predictions_comparison = pd.DataFrame({
    "Реальный пол": y_test.values[:10],
    "Предсказание (Logistic Regression)": y_pred_lr[:10],
    "Предсказание (Random Forest)": y_pred_rf[:10],
    "Верно LR": (y_test.values[:10] == y_pred_lr[:10]),
    "Верно RF": (y_test.values[:10] == y_pred_rf[:10])
})

print("\nПервые 10 предсказаний:")
print(predictions_comparison.to_string(index=False))

print("\n" + "=" * 80)
print("Обработка завершена")