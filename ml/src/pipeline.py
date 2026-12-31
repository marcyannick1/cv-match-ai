from ml.src.extractor import extraire_competences
from ml.src.matcher import comparer
from ml.src.parser import extraire_texte
from ml.src.recommender import recommander


def pipeline(cv, offre):

    # 1. Extraction du texte du CV
    text_cv = extraire_texte(cv)

    # 2. Extraction des compétences
    comp_cv = extraire_competences(text_cv)
    comp_offre = extraire_competences(offre)

    # 3. Comparaison des compétences
    resultat = comparer(comp_cv, comp_offre)

    score = resultat["score"]
    manquantes = resultat["manquantes"]

    # 4. Recommandations
    recommendations = recommander(
        comp_cv,
        manquantes,
        offre
    )

    return {
        "score": score,
        "competences_cv": comp_cv,
        "competences_offre": comp_offre,
        "competences_manquantes": manquantes,
        "recommendations": recommendations
    }

if __name__ == "__main__":
    job_description = """
    ### About Qobra

    At Qobra, we are revolutionizing the way companies manage their sales compensation, creating a platform that is both scalable and intuitive. As a fast-growing 50-person startup, we're already making waves in the French and EU markets, helping companies streamline their compensation processes with cutting-edge technology. Doctolib, Welcome to the Jungle, ElevenLabs, and n8n are among the 350+ customers who use Qobra.

    👉 Want to know more? Discover our product on [**qobra.co**](http://qobra.co/), follow us on [**LinkedIn**](https://www.linkedin.com/company/qobra-co/) and [**Welcome to the Jungle**](https://www.welcometothejungle.com/fr/companies/qobra) for the latest news and career opportunities.

    💡 If you're applying, don't forget to prepare your interview with our [**Interview Guide**](https://careers.qobra.co/pages/interview-at-qobra).

    ### Your mission

    Our goal is to help users model their compensation plans, understand their results and make smarter decisions, through intelligent agents and intuitive interfaces. Qobra's AI is already live: one global AI surface and two specialised agents, one for compensation modeling and one for reporting.

    As a Fullstack Engineer, you'll build this experience end to end, **from the agent logic to the interface users rely on every day**.

    You'll join the Insights & Collaboration squad, which owns reporting and compensation modeling (closely tied to compensation plan setup). You'll work alongside a Tech Lead, a Product Manager and a Product Designer.

    ### What you'll do

    - **Make our AI agents better:** improve the modeling and reporting agents, contribute to evaluations and help keep them reliable and cost-efficient, so that complex compensation rules and financial data turn into guidance users can trust.
    - **Build outstanding user experiences** with Product and Design, turning sophisticated workflows into interfaces that feel simple.
    - **Ship end to end:** own features from design discussions to production, writing clean, tested code across our Vue frontend and Python backend.
    - **Shape how we build:** take part in architecture discussions, code reviews and product decisions, and help balance fast experimentation with engineering quality.

    ### What you'll bring

    - **3+ years in software engineering**, with strong fullstack skills and a sharp eye for frontend quality.
    - Product sense and a genuine interest in **UX, business logic and complex problems**.
    - Experience taking features from idea to production with a high degree of ownership.
    - A **solid understanding of the AI ecosystem** (LLMs, agents, MCP, evals, AI coding tools) and genuine curiosity about it.

    **Nice to have:** hands-on experience shipping LLM-powered features or agentic workflows to real users, with attention to reliability beyond the demo.

    ### Mission & Outcomes

    - **In 3 months: Get up to speed.** You've learned the squad's scope (reporting and compensation modeling), our customers' needs and how our AI agents work, and you've shipped your first features to production.
    - **In 6 months: Deliver real user value.** You own significant parts of the modeling and reporting experience, and your work is visibly improving how reliable the agents are and how much users adopt them.
    - **In 12 months: Make AI a differentiator.** You're a go-to engineer on the squad's AI and product topics. You help make Qobra's AI Sales Compensation expert a key product differentiator, built on a foundation that lets us ship new intelligent capabilities quickly.

    ### Tech Stack

    - **Frontend:** Vue 3, TypeScript, Pinia
    - **Backend:** Python, Flask, MongoDB, PostgreSQL, RabbitMQ, Redis
    - **Infrastructure:** AWS, GCP, Docker
    - **Data:** BigQuery, dbt, Airtable, Segment
    - **AI:** Claude, OpenAI, Claude Code, Codex, Cursor, LangGraph, AWS Bedrock
    - **Tools:** GitHub, Linear, Notion, Figma

    ### Recruitment Process 🏁

    1. HR Phone Call
    2. Algo Test
    3. CTO ITW
    4. Tech Case
    5. CEO + VP Product ITW
    """
    resultat = pipeline("../cv.pdf", job_description)

    import json

    print(json.dumps(resultat, indent=2, ensure_ascii=False))
