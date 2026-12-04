"""Pipeline MLOps orchestré avec Prefect (tasks + flows)."""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

PROJECT_DIR = Path(__file__).resolve().parent
PYTHON = sys.executable
# Uniquement nos 3 fichiers : sinon flake8/bandit scannent venv/ (très lent)
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
REPO_URL = "https://github.com/Zeinebmrabet1/ml_project.git"


def run_cmd(cmd):
    """Exécute une commande, journalise la sortie, lève une erreur si elle échoue."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(
        cmd, cwd=PROJECT_DIR, capture_output=True, text=True, check=False
    )
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Echec ({result.returncode}) : {' '.join(cmd)}")


# ---------------------------------------------------------------- TASKS
@task(name="Recuperer le projet (git)")
def git_sync_task():
    """Met à jour le dépôt s'il existe déjà, sinon le clone."""
    if (PROJECT_DIR / ".git").exists():
        run_cmd(["git", "pull", "--ff-only"])
    else:
        run_cmd(["git", "clone", REPO_URL, str(PROJECT_DIR.parent / "ml_project_repo")])


@task(name="Installer les dependances")
def install_task():
    run_cmd([PYTHON, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code (black)")
def format_task():
    run_cmd([PYTHON, "-m", "black", *FILES])


@task(name="Qualite du code (flake8)")
def quality_task():
    run_cmd([PYTHON, "-m", "flake8", "--max-line-length=100", *FILES])


@task(name="Securite du code (bandit)")
def security_task():
    # -ll : ne bloque que sur les alertes de sévérité moyenne ou haute
    run_cmd([PYTHON, "-m", "bandit", "-ll", *FILES])


@task(name="Tests unitaires (pytest)")
def tests_task():
    run_cmd([PYTHON, "-m", "pytest", "test_model_pipeline.py", "-q"])


@task(name="Preparation des donnees")
def prepare_task():
    run_cmd([PYTHON, "main.py", "--prepare"])


@task(name="Entrainement du modele")
def train_task():
    run_cmd([PYTHON, "main.py", "--train"])


@task(name="Sauvegarder le modele")
def save_task():
    run_cmd([PYTHON, "main.py", "--save"])


@task(name="Charger le modele")
def load_task():
    run_cmd([PYTHON, "main.py", "--load"])


@task(name="Evaluer le modele")
def evaluate_task():
    run_cmd([PYTHON, "main.py", "--evaluate"])


@task(name="Prediction")
def predict_task():
    run_cmd([PYTHON, "main.py", "--predict"])


@task(name="Nettoyage des fichiers generes")
def clean_task():
    run_cmd(
        ["rm", "-rf", "model.joblib", "scaler.joblib", "_pycache_", ".pytest_cache"]
    )
@task(name="Lancer l'API (uvicorn)")
def api_task():
    """Lance le serveur FastAPI (reste actif jusqu'à Ctrl+C)."""
    logger = get_run_logger()
    cmd = [
        PYTHON,
        "-m",
        "uvicorn",
        "app:app",
        "--reload",
        "--host",
        "0.0.0.0",  # nosec B104 : accès depuis Windows quand le serveur tourne dans WSL
        "--port",
        "8000",
    ]
    logger.info("Commande : %s", " ".join(cmd))
    subprocess.run(cmd, cwd=PROJECT_DIR, check=False)

# ---------------------------------------------------------------- FLOWS
@flow(name="install")
def install_flow():
    git_sync_task()
    install_task()


@flow(name="code")
def code_flow():
    git_sync_task()
    format_task()
    quality_task()
    security_task()
    tests_task()


@flow(name="train")
def train_flow():
    prepare_task()
    train_task()


@flow(name="evaluate")
def evaluate_flow():
    load_task()
    evaluate_task()


@flow(name="predict")
def predict_flow():
    predict_task()


@flow(name="clean")
def clean_flow():
    clean_task()


@flow(name="all")
def all_flow():
    git_sync_task()
    install_task()
    format_task()
    quality_task()
    security_task()
    tests_task()
    prepare_task()
    train_task()
    save_task()
    evaluate_task()


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "code": code_flow,
    "install": install_flow,
    "clean": clean_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
