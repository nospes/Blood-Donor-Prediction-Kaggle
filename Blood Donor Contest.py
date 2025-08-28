
import argparse
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_and_eval(model_name, model, preprocessor, X_train, y_train, X_val, y_val, label_enc):
    pipe = Pipeline(steps=[('pre', preprocessor), ('clf', model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"\n=== {model_name} ===")
    print(f"Accuracy (val): {acc:.4f}")
    print(classification_report(y_val, y_pred, target_names=label_enc.classes_))
    return acc, pipe

def main(csv_path: str):
    # Carregar dados
    df = pd.read_csv(csv_path)

    # Selecionar colunas úteis
    features = ['city', 'blood_group', 'months_since_first_donation', 'number_of_donation', 'pints_donated']
    target = 'availability'

    X = df[features].copy()
    y = df[target].copy()

    # Label encode do alvo (Yes/No -> 1/0)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Pré-processamento
    cat_cols = ['city', 'blood_group']
    num_cols = ['months_since_first_donation', 'number_of_donation', 'pints_donated']

    pre = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
            ('num', 'passthrough', num_cols)
        ]
    )

    # Split 
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    # 6) Modelos
    lr = LogisticRegression(max_iter=1000, solver='lbfgs', class_weight='balanced')
    rf = RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=1, random_state=42)

    acc_lr, pipe_lr = train_and_eval('Logistic Regression', lr, pre, X_train, y_train, X_val, y_val, le)
    acc_rf, pipe_rf = train_and_eval('Random Forest', rf, pre, X_train, y_train, X_val, y_val, le)

    # Escolher o melhor dos dois 
    if acc_lr >= acc_rf:
        best_name, best_model = 'LogReg', pipe_lr
    else:
        best_name, best_model = 'RF', pipe_rf

    print(f"\n>> Melhor na validação: {best_name}")

    preds_all = best_model.predict(X)
    pred_labels = le.inverse_transform(preds_all)
    print("\nContagem das previsões no dataset inteiro:")
    print(pd.Series(pred_labels).value_counts())

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default='blood_donor_dataset.csv', help='Caminho do CSV do Kaggle')
    args = parser.parse_args()
    main(args.csv)
