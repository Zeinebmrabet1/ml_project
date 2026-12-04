"""Reçoit le webhook GitHub, vérifie la signature, déclenche un déploiement Prefect."""
import hashlib
import hmac
import os

from fastapi import FastAPI, Header, HTTPException, Request
from prefect.deployments import run_deployment

SECRET = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
DEPLOYMENT = os.environ.get("PREFECT_DEPLOYMENT", "code/ml-pipeline-code")

app = FastAPI()


def signature_valide(body: bytes, signature: str) -> bool:
    """Compare la signature HMAC-SHA256 envoyée par GitHub avec la nôtre."""
    if not SECRET or not signature:
        return False
    attendue = "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(attendue, signature)


@app.post("/webhook")
async def webhook(
    request: Request,
    x_github_event: str = Header(default=""),
    x_hub_signature_256: str = Header(default=""),
):
    body = await request.body()
    if not signature_valide(body, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="Signature invalide")
    if x_github_event == "ping":
        return {"status": "pong"}
    if x_github_event != "push":
        return {"status": "ignore", "event": x_github_event}
    flow_run = await run_deployment(name=DEPLOYMENT, timeout=0)
    return {"status": "declenche", "flow_run_id": str(flow_run.id)}
