"""Extraction des compétences d'un CV ou d'une offre avec le NER fine-tuné.

Usage : python extractor.py chemin/vers/cv.pdf
"""
import sys
from functools import lru_cache

from transformers import pipeline

from ml.src.parser import extraire_texte

CHEMIN_MODELE = "../models/ner_skills_final"
MOTS_PAR_BLOC = 150  # évite de dépasser les 512 tokens de BERT

@lru_cache(maxsize=1)
def charger_ner():
    """Charge le modèle une seule fois."""
    return pipeline("token-classification", model=CHEMIN_MODELE,
                    aggregation_strategy="first")


def _blocs(texte: str):
    """Découpe le texte ligne par ligne, et les lignes très longues en blocs."""
    for ligne in texte.split("\n"):
        mots = ligne.split()
        for i in range(0, len(mots), MOTS_PAR_BLOC):
            yield " ".join(mots[i:i + MOTS_PAR_BLOC])


def _fusionner(entites):
    """Recolle les entités qui se touchent (ex. 'Scikit' + '-learn')."""
    spans = []
    for e in entites:
        if spans and e["start"] == spans[-1][1]:
            spans[-1][1] = e["end"]
        else:
            spans.append([e["start"], e["end"]])
    return spans


def extraire_competences(texte: str) -> list[str]:
    """Retourne les compétences sans doublons, dans l'ordre d'apparition."""
    ner = charger_ner()
    competences = {}
    for bloc in _blocs(texte):
        for debut, fin in _fusionner(ner(bloc)):
            nom = bloc[debut:fin].strip(" ,;:()-•").rstrip(".")
            if nom and nom.lower():
                competences.setdefault(nom.lower(), nom)
    return list(competences.values())


if __name__ == "__main__":
    print(extraire_competences(extraire_texte("../cv.pdf")))