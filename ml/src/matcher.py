from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


def comparer(comp_cv, comp_offre, seuil=0.6):

    if not comp_offre:
        return {
            "score": 0,
            "manquantes": []
        }

    if not comp_cv:
        return {
            "score": 0,
            "manquantes": comp_offre
        }

    embeddings_cv = model.encode(comp_cv, convert_to_tensor=True)
    embeddings_offre = model.encode(comp_offre, convert_to_tensor=True)

    sim = util.cos_sim(embeddings_offre, embeddings_cv)

    manquantes = [
        competence
        for competence, ligne in zip(comp_offre, sim)
        if ligne.max().item() < seuil
    ]

    score = 100 * (
        1 - len(manquantes) / len(comp_offre)
    )

    return {
        "score": round(score),
        "manquantes": manquantes
    }