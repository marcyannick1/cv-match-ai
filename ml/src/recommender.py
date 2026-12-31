
import ollama


def recommander(comp_cv, manquantes, offre):

    if not manquantes:
        return [
            "Les compétences identifiées dans votre CV couvrent celles détectées dans l'offre.",
            "Pensez à mettre en avant vos expériences concrètes liées à ces compétences.",
            "Adaptez votre CV aux missions et responsabilités du poste."
        ]

    prompt = f"""
Tu es un conseiller spécialisé dans l'analyse de CV et le recrutement.

## Informations sur le candidat

Compétences identifiées dans son CV :
{", ".join(comp_cv) if comp_cv else "Aucune compétence identifiée"}

Compétences recherchées mais non détectées dans son CV :
{", ".join(manquantes)}

## Ta mission

Formule exactement 3 recommandations personnalisées.

1. COMPÉTENCES : conseille au candidat comment développer
   les compétences manquantes.

2. CV : explique comment mieux valoriser les compétences
   et expériences déjà présentes dans son CV.

3. CANDIDATURE : donne un conseil concret pour améliorer
   sa candidature à cette offre.

## Règles

- Réponds exclusivement en français.
- Sois concret, concis et professionnel.
- N'invente aucune expérience, compétence ou qualification.
- Ne considère pas une compétence comme inexistante :
  elle est simplement non détectée dans le CV.
- Ne suppose pas que le candidat maîtrise les compétences manquantes.
- Ne répète pas les mêmes conseils.

Retourne uniquement les 3 recommandations numérotées.
"""

    try:
        reponse = ollama.chat(
            model="mistral",
            messages=[
                {"role": "user", "content": prompt}
            ],
            options={
                "temperature": 0.3
            }
        )

        return reponse["message"]["content"]

    except Exception as e:
        print(f"Erreur lors de la génération des recommandations : {e}")
        return "Impossible de générer les recommandations pour le moment."
