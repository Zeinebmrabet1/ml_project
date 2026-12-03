"""Enregistre chaque flow comme déploiement avec sa planification."""
from prefect import serve

from pipeline_prefect import (
    all_flow,
    clean_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)

TZ = "Africa/Tunis"

try:  # Prefect >= 3.1
    from prefect.schedules import Cron
except ImportError:  # versions plus anciennes
    from prefect.client.schemas.schedules import CronSchedule as Cron


def cron(expression):
    """Planification cron avec fuseau explicite (sinon Prefect utilise l'UTC)."""
    return Cron(expression, timezone=TZ)


if __name__ == "__main__":
    serve(
        # Planifiés
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=cron("0 2 * * *"),  # chaque nuit à 2 h
            tags=["mlops", "full-pipeline"],
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedule=cron("0 3 * * 1"),  # chaque lundi à 3 h
            tags=["mlops", "training"],
        ),
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedule=cron("0 * * * *"),  # toutes les heures
            tags=["mlops", "prediction"],
        ),
        # Manuels (aucune planification)
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate", tags=["mlops"]),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["mlops"]),
        clean_flow.to_deployment(name="ml-pipeline-clean", tags=["mlops"]),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["mlops", "code"]),
    )
