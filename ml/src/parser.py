"""Extraction du texte d'un CV (PDF, DOCX, TXT, image).

Usage : python -m src.ingestion.parser chemin/vers/cv.pdf
"""
import re
import sys
import unicodedata
from pathlib import Path

import pymupdf
MIN_CHARS_PAR_PAGE = 50  # en dessous, la page est considérée comme scannée


def _trouver_gouttiere(blocs: list, largeur: float) -> float | None:
    """Cherche une séparation verticale entre deux colonnes."""
    total = sum(len(b[4]) for b in blocs)
    if not total:
        return None
    meilleur = None
    for pct in range(25, 71):
        x = largeur * pct / 100
        gauche = sum(len(b[4]) for b in blocs if b[2] <= x)
        droite = sum(len(b[4]) for b in blocs if b[0] >= x)
        traversants = sum(1 for b in blocs if b[0] < x < b[2])
        # Les deux côtés doivent contenir une part réelle du texte
        if min(gauche, droite) / total < 0.15 or traversants > len(blocs) * 0.25:
            continue
        if meilleur is None or traversants < meilleur[0]:
            meilleur = (traversants, x)
    return meilleur[1] if meilleur else None


def _texte_page(page: pymupdf.Page) -> str:
    """Texte d'une page dans l'ordre de lecture (une ou deux colonnes)."""
    # On travaille ligne par ligne : un "bloc" peut chevaucher les deux colonnes
    blocs = []
    for bloc in page.get_text("dict")["blocks"]:
        for ligne in bloc.get("lines", []):
            texte = "".join(s["text"] for s in ligne["spans"])
            if texte.strip():
                blocs.append((*ligne["bbox"], texte))
    blocs.sort(key=lambda b: (b[1], b[0]))
    x = _trouver_gouttiere(blocs, page.rect.width)
    if x is None:
        return "\n".join(b[4] for b in blocs)

    sortie, gauche, droite = [], [], []
    for b in blocs:
        if b[2] <= x:
            gauche.append(b[4])
        elif b[0] >= x:
            droite.append(b[4])
        else:  # bloc pleine largeur : on vide les colonnes avant
            sortie += gauche + droite + [b[4]]
            gauche, droite = [], []
    return "\n".join(sortie + gauche + droite)


def extraire_pdf(chemin: Path) -> str:
    pages = []
    with pymupdf.open(chemin) as doc:
        if doc.needs_pass:
            raise ValueError("PDF protégé par mot de passe")
        for page in doc:
            texte = _texte_page(page)
            pages.append(texte)
    return "\n".join(pages)



def nettoyer(texte: str) -> str:
    texte = unicodedata.normalize("NFKC", texte)  # ligatures, espaces insécables
    texte = re.sub(r"[•▪●■◦►\uf0b7]", "-", texte)
    texte = re.sub(r"(?<=[a-zà-ÿ])-\n(?=[a-zà-ÿ])", "", texte)  # césures
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r" ?\n ?", "\n", texte)
    return re.sub(r"\n{3,}", "\n\n", texte).strip()


def extraire_texte(chemin: str | Path) -> str:
    chemin = Path(chemin)
    ext = chemin.suffix.lower()
    if ext == ".pdf":
        texte = extraire_pdf(chemin)
    else:
        raise ValueError(f"Format non pris en charge : {ext}")
    return nettoyer(texte)


if __name__ == "__main__":
    print(extraire_texte(sys.argv[1]))