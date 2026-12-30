"""Lecture du fichier de configuration du générateur (format TOML).

Le fichier est lu avec tomllib, le lecteur TOML de la bibliothèque standard de Python :
il lit seulement des valeurs (nombres, textes, dates, listes), jamais du code.
Une clé inconnue ou mal écrite arrête le programme : une faute de frappe ne passe pas inaperçue.
"""
from __future__ import annotations

import calendar
import datetime as dt
import tomllib
from pathlib import Path

from .parametres import Parametres

# Fichier lu par défaut : à la racine du dépôt phase-0 (le dossier qui contient phase0_construction_donnees).
FICHIER_CONFIGURATION_PAR_DEFAUT = Path(__file__).resolve().parents[2] / "configuration.toml"
# Au-delà, ce n'est sûrement pas un fichier de configuration.
TAILLE_MAXIMUM_OCTETS = 100_000
DUREE_HISTORIQUE_MAXIMUM_MOIS = 72

# Sections et clés autorisées.
CLES_AUTORISEES = {
    "volume": {"nombre_pharmacies", "nombre_produits_catalogue", "avec_pharmacie_test"},
    "nombre_produits_par_pharmacie": {"petite", "moyenne", "grande"},
    "ventes_grandes_pharmacies": {"unites_par_semaine", "nombre_produits"},
    "historique": {"date_fin", "duree_mois"},
    "tetes_de_gondole": {"petite", "moyenne", "grande"},
    "vitrines": {"petite", "moyenne", "grande"},
    "ruptures": {"simultanees_par_pharmacie"},
    "execution": {"graine", "processus"},
}


def date_de_debut(date_fin: dt.date, duree_mois: int) -> dt.date:
    """Premier jour de l'historique : « duree_mois » mois avant le lendemain de date_fin.

    Exemple : fin le 30/11/2026 et 24 mois -> début le 01/12/2024.
    """
    lendemain = date_fin + dt.timedelta(days=1)
    numero_mois = lendemain.year * 12 + (lendemain.month - 1) - duree_mois
    annee, mois = divmod(numero_mois, 12)
    jour = min(lendemain.day, calendar.monthrange(annee, mois + 1)[1])
    return dt.date(annee, mois + 1, jour)


def en_fourchette(valeur):
    """Liste TOML -> tuple. Toute autre valeur est gardée telle quelle : Parametres la refusera avec un message clair."""
    return tuple(valeur) if isinstance(valeur, list) else valeur


def lire_configuration(chemin: Path) -> dict:
    """Lit et vérifie le fichier. Renvoie {"parametres": Parametres, "processus": int}.

    Lève ValueError avec un message clair si le fichier est absent, mal écrit ou hors bornes.
    """
    chemin = Path(chemin)
    if not chemin.is_file():
        raise ValueError(f"fichier de configuration introuvable : {chemin}")
    if chemin.stat().st_size > TAILLE_MAXIMUM_OCTETS:
        raise ValueError(f"fichier de configuration trop gros : {chemin}")
    try:
        contenu = tomllib.loads(chemin.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as erreur:
        raise ValueError(f"fichier de configuration mal écrit ({chemin.name}) : {erreur}") from None

    # Toutes les sections et clés doivent être connues, et toutes présentes.
    if set(contenu) != set(CLES_AUTORISEES):
        inconnues = sorted(set(contenu) - set(CLES_AUTORISEES))
        manquantes = sorted(set(CLES_AUTORISEES) - set(contenu))
        raise ValueError(f"sections inconnues : {inconnues}, sections manquantes : {manquantes}")
    for section, cles in CLES_AUTORISEES.items():
        if not isinstance(contenu[section], dict) or set(contenu[section]) != cles:
            raise ValueError(f"section [{section}] : clés attendues {sorted(cles)}, "
                             f"trouvées {sorted(contenu[section]) if isinstance(contenu[section], dict) else '?'}")

    historique = contenu["historique"]
    if not isinstance(historique["date_fin"], dt.date) or isinstance(historique["date_fin"], dt.datetime):
        raise ValueError("historique.date_fin doit être une date, par exemple 2026-11-30")
    duree_mois = historique["duree_mois"]
    if not isinstance(duree_mois, int) or isinstance(duree_mois, bool) or not 1 <= duree_mois <= DUREE_HISTORIQUE_MAXIMUM_MOIS:
        raise ValueError(f"historique.duree_mois doit être un entier entre 1 et {DUREE_HISTORIQUE_MAXIMUM_MOIS}")
    processus = contenu["execution"]["processus"]
    if not isinstance(processus, int) or isinstance(processus, bool):
        raise ValueError("execution.processus doit être un entier")

    volume = contenu["volume"]
    parametres = Parametres(
        nombre_pharmacies=volume["nombre_pharmacies"],
        nombre_produits_catalogue=volume["nombre_produits_catalogue"],
        nombre_produits_par_pharmacie=contenu["nombre_produits_par_pharmacie"],
        plafond_unites_par_semaine=contenu["ventes_grandes_pharmacies"]["unites_par_semaine"],
        plafond_nombre_produits=contenu["ventes_grandes_pharmacies"]["nombre_produits"],
        avec_pharmacie_test=volume["avec_pharmacie_test"],
        date_debut=date_de_debut(historique["date_fin"], duree_mois),
        date_fin=historique["date_fin"],
        graine_aleatoire=contenu["execution"]["graine"],
        tetes_de_gondole_par_taille={taille: en_fourchette(valeur) for taille, valeur in contenu["tetes_de_gondole"].items()},
        vitrines_par_taille={taille: en_fourchette(valeur) for taille, valeur in contenu["vitrines"].items()},
        ruptures_simultanees_par_pharmacie=en_fourchette(contenu["ruptures"]["simultanees_par_pharmacie"]),
    )
    return {"parametres": parametres, "processus": processus}
