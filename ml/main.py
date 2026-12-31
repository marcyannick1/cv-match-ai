import logging
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from ml.src.pipeline import pipeline as run_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Démarrage de CV Matcher AI")

    yield

    logger.info("Arrêt de CV Matcher AI")


app = FastAPI(
    title="CV Match AI API",
    description=(
        "Analyse de CV, extraction de compétences par BERT, "
        "matching sémantique et recommandations par LLM."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# --------------------------------------------------
# CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Schémas de réponse
# --------------------------------------------------

class AnalysisResponse(BaseModel):
    score: float
    competences_cv: list[str]
    competences_offre: list[str]
    competences_manquantes: list[str]
    recommendations: str


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "pipeline_loaded": True
    }


# --------------------------------------------------
# Analyse du CV
# --------------------------------------------------

@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_cv(
        cv_file: UploadFile = File(...),
        job_description: str = Form(...)
):
    # 1. Vérification du fichier

    if not cv_file.filename or Path(cv_file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Veuillez envoyer un fichier PDF."
        )

    # 2. Vérification de l'offre

    if len(job_description.strip()) < 20:
        raise HTTPException(
            status_code=400,
            detail="L'offre d'emploi est trop courte."
        )

    try:
        # 3. Lecture du PDF

        pdf_bytes = await cv_file.read()

        if not pdf_bytes.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Le fichier envoyé n'est pas un PDF valide."
            )

        if len(pdf_bytes) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Le fichier PDF ne doit pas dépasser 10 Mo."
            )

        # 4. Création d'un fichier temporaire

        with tempfile.NamedTemporaryFile(
                suffix=".pdf",
                delete=False
        ) as temp_file:

            temp_file.write(pdf_bytes)
            cv_path = temp_file.name

        try:
            # 5. Exécution du pipeline

            result = await run_in_threadpool(
                run_pipeline,
                cv_path,
                job_description
            )

        finally:
            # 6. Suppression du fichier temporaire

            Path(cv_path).unlink(missing_ok=True)

        # 7. Retour des résultats

        return AnalysisResponse(
            score=result["score"],
            competences_cv=result["competences_cv"],
            competences_offre=result["competences_offre"],
            competences_manquantes=result["competences_manquantes"],
            recommendations=result["recommendations"]
        )

    except HTTPException:
        raise


    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        await cv_file.close()
