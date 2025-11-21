import pandas as pd
import scipy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier


url = "https://raw.githubusercontent.com/aiedu-courses/eda_and_dev_tools/refs/heads/main/datasets/online_shoppers_intention.csv"
df = pd.read_csv(url)


num_col = df.select_dtypes(exclude=['bool','object']).columns
num_sign = [col for col in num_col if col != 'Revenue']

X = df[num_sign].fillna(df[num_sign].mean())
y = df['Revenue'].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Naive Bayes': GaussianNB(),
    'kNN': KNeighborsClassifier()
}

def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return{
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred)
    }

results = {}
for xuy, model in models.items():
    results[xuy] = evaluate_model(model, X_train_scaled, X_test_scaled, y_train, y_test)

results_df = pd.DataFrame(results).T
# print(results_df)

#Точность модели для Байеса и кнн хорошая, для кнн получше чуть-чуть конечно












from sklearn.model_selection import GridSearchCV  # импортируем GridSearchCV

param_grids = {
    'Naive Bayes': {},                            # для GaussianNB нет "важных" гиперпараметров, оставляем пусто
    'kNN': {
        'n_neighbors': [3, 5, 7, 9, 11],         # число соседей
        'weights': ['uniform', 'distance'],      # как взвешивать соседей
        'p': [1, 2]                              # метрика расстояния: p=1 — Manhattan, p=2 — Euclidean
    }
}

best_models = {}   # сюда положим лучшие модели после GridSearch
grid_results = {}  # сюда положим метрики лучших моделей

# Применяем GridSearchCV для каждой модели
for name, model in models.items():
    # print(f"\n==== GridSearchCV для: {name} ====")

    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],    # сетка гиперпараметров для данной модели
        cv=5,                            # количество фолдов кросс-валидации
        scoring='accuracy',              # метрика, которую GridSearch пытается оптимизировать
        n_jobs=-1                        # использовать все доступные ядра CPU
    )

    grid.fit(X_train_scaled, y_train)   # ищем лучшие параметры, обучаясь на train (CV внутри делает split на train/val)

    best_models[name] = grid.best_estimator_   # лучший найденный объект модели
    # print("Лучшие параметры:", grid.best_params_)

    # Оцениваем лучшую модель на отложенном тесте
    y_pred = best_models[name].predict(X_test_scaled)

    grid_results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        # zero_division=0 предотвращает ошибку/предупреждение, если модель не предсказала ни одного положительного класса
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0)
    }

# print("\n=== Результаты лучших моделей ===")
# print(pd.DataFrame(grid_results).T)

# видим, что для лучших гиперпараметрах метрики улучшились, незначительно, но всё же
























from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

# --- Выделяем категориальные признаки ---
cat_cols = df.select_dtypes(include=['object', 'bool']).columns.tolist()
cat_cols = [col for col in cat_cols if col != 'Revenue']  # исключаем целевую переменную

print("Категориальные признаки:", cat_cols)

# --- Полный набор признаков ---
X_full = df[num_sign + cat_cols]

# Импутация: числовые заполним mean, категориальные — most_frequent
from sklearn.impute import SimpleImputer

preprocess = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ]), num_sign),

        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(handle_unknown='ignore'))
        ]), cat_cols)
    ]
)

# Train/test split для полного набора признаков
X_train_full, X_test_full, y_train, y_test = train_test_split(
    X_full, y, test_size=0.2, random_state=42, stratify=y
)

# --- Лучшая модель из прошлой части: это kNN ---
from sklearn.neighbors import KNeighborsClassifier

pipeline = Pipeline([
    ('preprocess', preprocess),
    ('model', KNeighborsClassifier())
])

# --- Новая сетка гиперпараметров (учитываем категориальные признаки) ---
param_grid_full = {
    'model__n_neighbors': [3, 5, 7, 9, 11, 15],
    'model__weights': ['uniform', 'distance'],
    'model__p': [1, 2]
}

print("\n=== Запуск GridSearchCV c категориальными признаками ===")

grid_full = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid_full,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid_full.fit(X_train_full, y_train)

print("Лучшие параметры:", grid_full.best_params_)

# --- Лучшая модель ---
best_full_model = grid_full.best_estimator_

# --- Метрики ---
y_pred_full = best_full_model.predict(X_test_full)

results_full = {
    "Accuracy": accuracy_score(y_test, y_pred_full),
    "Precision": precision_score(y_test, y_pred_full, zero_division=0),
    "Recall": recall_score(y_test, y_pred_full, zero_division=0),
    "F1": f1_score(y_test, y_pred_full, zero_division=0)
}

print("\n=== Метрики модели с учетом категориальных признаков ===")
print(pd.DataFrame([results_full], index=["kNN_full"]))
#качество модели опять улучшилось, а гиперпараметры поменялись после добавления категориальных признаков











