"""Tests unitaires de model_pipeline.py (cas normal + cas limite par fonction)."""
import numpy as np
import pandas as pd
import pytest

import model_pipeline as mp


@pytest.fixture
def sample_df():
    """Petit jeu de données synthétique, même structure que Churn_Modelling.csv."""
    n = 60
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(1000, 1000 + n),
            "Surname": ["Nom"] * n,
            "CreditScore": rng.integers(350, 850, n),
            "Geography": rng.choice(["France", "Spain", "Germany"], n),
            "Gender": rng.choice(["Male", "Female"], n),
            "Age": rng.integers(18, 80, n),
            "Tenure": rng.integers(0, 11, n),
            "Balance": rng.uniform(0, 200000, n),
            "NumOfProducts": rng.integers(1, 4, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.uniform(10000, 200000, n),
            "Exited": np.tile([0, 1], n // 2),
        }
    )


@pytest.fixture
def csv_path(sample_df, tmp_path):
    path = tmp_path / "churn.csv"
    sample_df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def small_model():
    """Petit modèle entraîné sur des données aléatoires."""
    rng = np.random.default_rng(1)
    x = rng.random((40, 3))
    y = np.tile([0, 1], 20)
    return mp.train_model(x, y), x, y


# ---------- load_data ----------
def test_load_data_normal(csv_path):
    assert mp.load_data(csv_path).shape == (60, 14)


def test_load_data_fichier_absent():
    with pytest.raises(FileNotFoundError):
        mp.load_data("fichier_inexistant.csv")


# ---------- clean_data ----------
def test_clean_data_normal(sample_df):
    result = mp.clean_data(sample_df)
    assert "Surname" not in result.columns
    assert "Geography" not in result.columns


def test_clean_data_supprime_valeurs_manquantes(sample_df):
    sample_df.loc[0, "Age"] = np.nan
    assert len(mp.clean_data(sample_df)) == 59


# ---------- encode_features ----------
def test_encode_features_normal(sample_df):
    result = mp.encode_features(mp.clean_data(sample_df))
    assert set(result["Gender"].unique()) <= {0, 1}


def test_encode_features_un_seul_genre(sample_df):
    sample_df["Gender"] = "Male"
    result = mp.encode_features(mp.clean_data(sample_df))
    assert set(result["Gender"].unique()) == {0}


# ---------- split_features_target ----------
def test_split_features_target_normal(sample_df):
    data = mp.encode_features(mp.clean_data(sample_df))
    x, y = mp.split_features_target(data)
    assert x.shape == (60, 9)
    assert "Exited" not in x.columns
    assert len(y) == 60


def test_split_features_target_sans_colonne_exited(sample_df):
    data = mp.clean_data(sample_df).drop(columns=["Exited"])
    with pytest.raises(KeyError):
        mp.split_features_target(data)


# ---------- split_data ----------
def test_split_data_normal(sample_df):
    x, y = mp.split_features_target(mp.encode_features(mp.clean_data(sample_df)))
    x_train, x_test, y_train, y_test = mp.split_data(x, y)
    assert len(x_train) == 48 and len(x_test) == 12


def test_split_data_test_size_invalide(sample_df):
    x, y = mp.split_features_target(mp.encode_features(mp.clean_data(sample_df)))
    with pytest.raises(ValueError):
        mp.split_data(x, y, test_size=1.5)


# ---------- scale_data ----------
def test_scale_data_normal(tmp_path):
    rng = np.random.default_rng(2)
    x_train, x_test = rng.random((30, 3)) * 100, rng.random((10, 3)) * 100
    scaler_file = tmp_path / "scaler.joblib"
    a, b = mp.scale_data(x_train, x_test, scaler_path=str(scaler_file))
    assert scaler_file.exists()
    assert np.allclose(a.mean(axis=0), 0, atol=1e-7)
    assert b.shape == x_test.shape


def test_scale_data_colonne_constante(tmp_path):
    x_train = np.column_stack([np.ones(20), np.arange(20)])
    x_test = np.column_stack([np.ones(5), np.arange(5)])
    a, _ = mp.scale_data(x_train, x_test, scaler_path=str(tmp_path / "s.joblib"))
    assert not np.isnan(a).any()


# ---------- prepare_data ----------
def test_prepare_data_normal(csv_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # le scaler est écrit dans le dossier courant
    x_train, x_test, y_train, y_test = mp.prepare_data(csv_path)
    assert x_train.shape == (48, 9) and x_test.shape == (12, 9)
    assert len(y_train) == 48 and len(y_test) == 12
    assert (tmp_path / "scaler.joblib").exists()


def test_prepare_data_fichier_absent():
    with pytest.raises(FileNotFoundError):
        mp.prepare_data("absent.csv")


# ---------- train_model ----------
def test_train_model_normal(small_model):
    model, x, _ = small_model
    assert model.n_estimators == 100
    assert len(model.predict(x)) == 40


def test_train_model_une_seule_classe():
    x = np.random.default_rng(3).random((10, 2))
    model = mp.train_model(x, np.zeros(10))
    assert set(model.predict(x)) == {0.0}


# ---------- evaluate_model ----------
def test_evaluate_model_normal(small_model):
    model, x, y = small_model
    assert 0.0 <= mp.evaluate_model(model, x, y) <= 1.0


def test_evaluate_model_une_seule_classe():
    x = np.random.default_rng(4).random((10, 2))
    y = np.zeros(10)
    assert mp.evaluate_model(mp.train_model(x, y), x, y) == 1.0


# ---------- save_model / load_model ----------
def test_save_model_normal(small_model, tmp_path):
    model, _, _ = small_model
    path = tmp_path / "m.joblib"
    mp.save_model(model, str(path))
    assert path.exists()


def test_save_model_dossier_inexistant(small_model, tmp_path):
    model, _, _ = small_model
    with pytest.raises(FileNotFoundError):
        mp.save_model(model, str(tmp_path / "absent" / "m.joblib"))


def test_load_model_normal(small_model, tmp_path):
    model, x, _ = small_model
    path = tmp_path / "m.joblib"
    mp.save_model(model, str(path))
    loaded = mp.load_model(str(path))
    assert (loaded.predict(x) == model.predict(x)).all()


def test_load_model_fichier_absent():
    with pytest.raises(FileNotFoundError):
        mp.load_model("absent.joblib")


# ---------- predict ----------
def test_predict_normal(small_model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # predict() lit "model.joblib" dans le dossier courant
    model, x, _ = small_model
    mp.save_model(model, "model.joblib")
    assert len(mp.predict(x[:5])) == 5


def test_predict_sans_modele(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        mp.predict(np.zeros((1, 3)))
