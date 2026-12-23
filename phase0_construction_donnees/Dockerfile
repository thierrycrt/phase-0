# Image de la phase 0 : construction des données.
# À construire depuis la racine du dépôt :
#   docker build -f phase0_construction_donnees/Dockerfile -t phase0 .
FROM python:3.12-slim

# Pas de fichiers .pyc, affichage immédiat des messages.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Les dépendances d'abord : Docker les garde en cache si elles ne changent pas.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# La configuration à la racine, le code dans son dossier (même organisation que le dépôt).
COPY configuration.toml .
COPY phase0_construction_donnees ./phase0_construction_donnees

# On n'exécute pas le programme en administrateur.
RUN useradd --create-home --uid 1000 utilisateur && mkdir -p /app/data && chown utilisateur /app/data
USER utilisateur

ENTRYPOINT ["python", "phase0_construction_donnees/construire_donnees.py"]
CMD ["--sortie", "/app/data/brut"]
