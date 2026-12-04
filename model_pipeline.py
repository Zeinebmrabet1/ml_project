import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


def load_data(data_path="Churn_Modelling.csv"):
    """Charge le fichier CSV dans un DataFrame."""
    data = pd.read_csv(data_path)
    return data


def clean_data(data):
    """Supprime les colonnes inutiles (Surname, Geography) et les lignes avec valeurs manquantes."""
    data = data.drop(["Surname", "Geography"], axis=1)
    data = data.dropna()
    return data


def encode_features(data):
    """Encode la colonne Gender (Female -> 0, Male -> 1)."""
    encoder = LabelEncoder()
    data["Gender"] = encoder.fit_transform(data["Gender"])
    return data


def split_features_target(data):
    """Sépare les caractéristiques X de la cible y (Exited)."""
    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]
    return X, y


def split_data(X, y, test_size=0.2, random_state=1):
    """Découpe en jeu d'entraînement (80 %) et jeu de test (20 %)."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def scale_data(x_train, x_test, scaler_path="scaler.joblib"):
    """Normalise les données et sauvegarde le scaler."""
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, scaler_path)
    return x_train_scaled, x_test_scaled


def prepare_data(data_path="Churn_Modelling.csv"):
    """Pipeline complet de préparation des données."""
    data = load_data(data_path)
    data = clean_data(data)
    data = encode_features(data)
    X, y = split_features_target(data)
    x_train, x_test, y_train, y_test = split_data(X, y)
    x_train_scaled, x_test_scaled = scale_data(x_train, x_test)
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):
    """Entraîne un RandomForest (100 arbres) et retourne le modèle."""
    model = RandomForestClassifier(n_estimators=100, random_state=1)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Calcule et affiche l'accuracy du modèle sur le jeu de test."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    return accuracy


def predict(features):
    """Charge le modèle sauvegardé et prédit sur les features fournies."""
    model = joblib.load("model.joblib")
    prediction = model.predict(features)
    return prediction


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge un modèle sauvegardé depuis un fichier joblib."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model
FEATURE_COLUMNS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def load_scaler(scaler_path="scaler.joblib"):
    """Charge le scaler sauvegardé à l'entraînement."""
    scaler = joblib.load(scaler_path)
    print(f"Scaler loaded from {scaler_path}")
    return scaler


def predict_one(model, scaler, features):
    """Prédit pour une observation (dict) : ordre des colonnes + scaler."""
    df = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    scaled = scaler.transform(df)
    return int(model.predict(scaled)[0])
