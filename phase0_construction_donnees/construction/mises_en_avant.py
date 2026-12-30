"""Mises en avant : campagnes des laboratoires et diffusions en tête de gondole ou en vitrine.

Une diffusion = un produit exposé sur un emplacement pendant 1 à 6 semaines (lundi au dimanche).
Les ventes ne disent pas si le produit était en tête de gondole.
L'effet n'est visible que dans les volumes : c'est le sujet de l'analyse contrefactuelle.
L'effet réel de chaque diffusion est rangé à part, dans _verite_terrain.
"""
from __future__ import annotations

import datetime as dt
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .calendrier import facteur_saisonnier
from .parametres import Parametres

# Catégories d'achat d'impulsion : la tête de gondole y marche mieux.
BONUS_ACHAT_IMPULSION = {"Solaire": 1.15, "Hygiène bucco-dentaire": 1.1, "Anti-moustiques": 1.15, "Minceur": 1.1,
                         "Orthopédie": 0.8}


@dataclass
class Diffusion:
    """Une exposition d'un produit sur un emplacement."""
    code_emplacement: str
    type_emplacement: str
    position_produit: int        # position du produit dans le catalogue
    jour_debut: int              # numéro du jour depuis le début de la période
    jour_fin: int
    nombre_semaines: int
    code_campagne: str
    effet_reel: float            # multiplicateur de demande (2.0 = ventes doublées)


@dataclass
class Dotation:
    """Unités offertes par un laboratoire avant une campagne."""
    position_produit: int
    jour: int
    quantite: int
    code_campagne: str


@dataclass
class PlanningPharmacie:
    diffusions: list[Diffusion] = field(default_factory=list)
    dotations: list[Dotation] = field(default_factory=list)


def numeros_des_lundis(parametres: Parametres) -> list[int]:
    """Numéros de jour (depuis date_debut) de tous les lundis de la période."""
    premier_lundi = (7 - parametres.date_debut.weekday()) % 7
    return list(range(premier_lundi, parametres.nombre_jours, 7))


def jour_annee(parametres: Parametres, numero_jour: int) -> int:
    return (parametres.date_debut + dt.timedelta(days=numero_jour)).timetuple().tm_yday


# Colonnes et types de la table des campagnes, sans le code.
COLONNES_CAMPAGNES = {"date_debut": pl.Date, "date_fin": pl.Date, "nombre_semaines": pl.Int64, "categorie": pl.String,
                      "marque": pl.String, "libelle_campagne": pl.String, "codes_produits": pl.String}


def marques_les_plus_presentes(produits: pl.DataFrame) -> list[str]:
    """Les marques, de la plus présente à la moins présente. À égalité, la première rencontrée passe avant."""
    return [marque for marque, _nombre in Counter(produits["marque"]).most_common()]


def construire_campagnes(produits: pl.DataFrame, parametres: Parametres,
                         aleatoire: np.random.Generator) -> pl.DataFrame:
    """Campagnes nationales : mêmes dates et mêmes produits pour toutes les pharmacies qui participent."""
    categories = produits["categorie"].unique(maintain_order=True).to_list()
    lignes = []
    for lundi in numeros_des_lundis(parametres):
        # Une campagne démarre environ une semaine sur deux.
        if aleatoire.random() > 0.55:
            continue
        # On choisit plutôt une catégorie de saison (solaire en été...).
        jour_milieu = np.array([jour_annee(parametres, lundi + 14)])
        poids = np.array([facteur_saisonnier(categorie, jour_milieu)[0] ** 2 for categorie in categories])
        categorie = categories[int(aleatoire.choice(len(categories), p=poids / poids.sum()))]
        produits_categorie = produits.filter(pl.col("categorie") == categorie)
        marques_principales = marques_les_plus_presentes(produits_categorie)
        marque = marques_principales[int(aleatoire.integers(min(4, len(marques_principales))))]
        candidats = (produits_categorie.filter(pl.col("marque") == marque)
                     .sort("ventes_moyennes_jour", descending=True, maintain_order=True).head(8))
        nombre_produits = int(min(len(candidats), aleatoire.integers(2, 6)))
        # Même tirage que la première version du projet : la même graine donne toujours les mêmes campagnes.
        tirage = np.random.RandomState(int(aleatoire.integers(2**31)))
        produits_choisis = candidats[tirage.choice(len(candidats), size=nombre_produits, replace=False)]
        nombre_semaines = int(aleatoire.integers(2, 5))
        date_debut = parametres.date_debut + dt.timedelta(days=lundi)
        lignes.append({
            "date_debut": date_debut,
            "date_fin": date_debut + dt.timedelta(days=7 * nombre_semaines - 1),
            "nombre_semaines": nombre_semaines,
            "categorie": categorie,
            "marque": marque,
            "libelle_campagne": f"{marque} - {categorie} {date_debut:%m/%Y}",
            "codes_produits": " ".join(produits_choisis["code_produit"]),
        })
    codes_campagnes = pl.Series("code_campagne", [f"CAMP{numero + 1:03d}" for numero in range(len(lignes))], dtype=pl.String)
    return pl.DataFrame(lignes, schema=COLONNES_CAMPAGNES).insert_column(0, codes_campagnes)


def tirer_effet_reel(categorie: str, est_tete_de_gondole: bool, en_campagne: bool,
                     aleatoire: np.random.Generator) -> float:
    """Tire l'effet réel d'une diffusion.

    Tête de gondole : médiane ×1,75, entre ×1,1 et ×4,5.
    Vitrine : médiane ×1,25, entre ×1,05 et ×2.
    """
    if est_tete_de_gondole:
        effet = np.exp(aleatoire.normal(np.log(1.75), 0.30)) * BONUS_ACHAT_IMPULSION.get(categorie, 1.0)
        if en_campagne:
            effet *= 1.15      # la campagne nationale renforce l'effet
        return round(float(np.clip(effet, 1.1, 4.5)), 3)
    effet = np.exp(aleatoire.normal(np.log(1.25), 0.12))
    return round(float(np.clip(effet, 1.05, 2.0)), 3)


def planning_pharmacie(taille: str, emplacements: pl.DataFrame, positions_assortiment: np.ndarray,
                       produits: pl.DataFrame, campagnes: pl.DataFrame, parametres: Parametres,
                       aleatoire: np.random.Generator) -> PlanningPharmacie:
    """Planning des diffusions d'une pharmacie : campagnes nationales puis choix du pharmacien."""
    planning = PlanningPharmacie()
    position_du_code = {code: position for position, code in enumerate(produits["code_produit"])}
    categories = produits["categorie"].to_numpy()
    ventes_moyennes = produits["ventes_moyennes_jour"].to_numpy()
    unites_par_colis = produits["unites_par_colis"].to_numpy()
    est_dans_assortiment = np.zeros(len(produits), dtype=bool)
    est_dans_assortiment[positions_assortiment] = True
    # La saison est calculée une fois par catégorie, puis recopiée sur chaque produit (jusqu'à 50 000).
    noms_categories, rang_categorie = np.unique(categories[positions_assortiment], return_inverse=True)

    # Les grandes pharmacies participent plus souvent aux campagnes.
    probabilite_participation = {"petite": 0.20, "moyenne": 0.30, "grande": 0.45}[taille]
    type_emplacement = dict(zip(emplacements["code_emplacement"], emplacements["type_emplacement"]))
    premier_jour_libre = {code: 0 for code in emplacements["code_emplacement"]}
    campagnes_par_jour: dict[int, list] = {}
    for campagne in campagnes.iter_rows(named=True):
        numero_jour = (campagne["date_debut"] - parametres.date_debut).days
        campagnes_par_jour.setdefault(numero_jour, []).append(campagne)

    for lundi in numeros_des_lundis(parametres):
        # 1) Campagnes nationales qui démarrent ce lundi.
        for campagne in campagnes_par_jour.get(lundi, []):
            positions = [position_du_code[code] for code in campagne["codes_produits"].split()
                         if est_dans_assortiment[position_du_code[code]]]
            if not positions or aleatoire.random() > probabilite_participation:
                continue
            emplacements_libres = [code for code, jour in premier_jour_libre.items() if jour <= lundi]
            tetes_libres = [code for code in emplacements_libres if type_emplacement[code] == "TETE_DE_GONDOLE"]
            if not tetes_libres:
                continue
            emplacements_choisis = [tetes_libres[0]]
            vitrines_libres = [code for code in emplacements_libres if type_emplacement[code] == "VITRINE"]
            if vitrines_libres and aleatoire.random() < 0.4:
                emplacements_choisis.append(vitrines_libres[0])
            jour_fin = min(lundi + 7 * campagne["nombre_semaines"] - 1, parametres.nombre_jours - 1)
            for code_emplacement in emplacements_choisis:
                premier_jour_libre[code_emplacement] = jour_fin + 1
                est_tete = type_emplacement[code_emplacement] == "TETE_DE_GONDOLE"
                for position in positions:
                    planning.diffusions.append(Diffusion(
                        code_emplacement, type_emplacement[code_emplacement], position, lundi, jour_fin,
                        campagne["nombre_semaines"], campagne["code_campagne"],
                        tirer_effet_reel(categories[position], est_tete, True, aleatoire)))
            # Une fois sur deux, le laboratoire offre des unités avant le lancement.
            if aleatoire.random() < 0.5:
                for position in positions:
                    planning.dotations.append(Dotation(
                        position, max(0, lundi - int(aleatoire.integers(2, 7))),
                        int(max(2, unites_par_colis[position] // 4)), campagne["code_campagne"]))

        # 2) Choix du pharmacien sur les emplacements encore libres.
        # Il met en avant des produits qui se vendent bien en ce moment.
        jour_milieu = np.array([jour_annee(parametres, lundi + 7)])
        facteur_saison = np.array([facteur_saisonnier(categorie, jour_milieu)[0]
                                   for categorie in noms_categories])[rang_categorie]
        poids = ventes_moyennes[positions_assortiment] * facteur_saison ** 2
        poids = poids / poids.sum()
        for code_emplacement, jour_libre in premier_jour_libre.items():
            est_tete = type_emplacement[code_emplacement] == "TETE_DE_GONDOLE"
            probabilite_changement = 0.55 if est_tete else 0.35
            if jour_libre > lundi or aleatoire.random() > probabilite_changement:
                continue
            nombre_produits = int(aleatoire.integers(1, 4)) if est_tete else int(aleatoire.integers(1, 3))
            positions = aleatoire.choice(positions_assortiment, size=nombre_produits, replace=False, p=poids)
            nombre_semaines = int(aleatoire.integers(1, 4)) if est_tete else int(aleatoire.integers(2, 7))
            jour_fin = min(lundi + 7 * nombre_semaines - 1, parametres.nombre_jours - 1)
            premier_jour_libre[code_emplacement] = jour_fin + 1
            for position in positions:
                planning.diffusions.append(Diffusion(
                    code_emplacement, type_emplacement[code_emplacement], int(position), lundi, jour_fin,
                    nombre_semaines, "", tirer_effet_reel(categories[position], est_tete, False, aleatoire)))
    return planning
