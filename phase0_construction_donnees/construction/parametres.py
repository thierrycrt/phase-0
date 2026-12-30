"""Paramètres de la construction des données.

Chaque paramètre est vérifié dès la création.
Une valeur hors bornes arrête le programme avant toute écriture.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

# Les deux pharmacies test, sans aucun hasard (voir pharmacies_controle.py).
CODE_PHARMACIE_TEST_FIXE = "PH0000"         # mêmes ventes, commandes et réceptions chaque semaine
CODE_PHARMACIE_TEST_VARIABLE = "PH9999"     # variations connues : saison, hausse, tête de gondole...
CODES_PHARMACIES_TEST = (CODE_PHARMACIE_TEST_FIXE, CODE_PHARMACIE_TEST_VARIABLE)

# Bornes des réglages.
NOMBRE_PHARMACIES_MAXIMUM = 2000
NOMBRE_PRODUITS_CATALOGUE_MAXIMUM = 50000

# Codes produits : « PR » + 5 chiffres, soit 7 caractères (PR00001 à PR50000).
PREFIXE_CODE_PRODUIT = "PR"
CHIFFRES_CODE_PRODUIT = 5
# Les erreurs injectées inventent des produits inconnus à partir de PR70000.
# Ce numéro doit rester au-dessus du plus grand produit réel : aucun faux code ne tombe sur un vrai produit.
PREMIER_NUMERO_PRODUIT_INVENTE = 70000
if PREMIER_NUMERO_PRODUIT_INVENTE <= NOMBRE_PRODUITS_CATALOGUE_MAXIMUM:
    raise RuntimeError("les codes inventés doivent rester au-dessus du plus grand code produit réel")
# Les produits des pharmacies test commencent à PR60001 : entre les vrais produits et les produits inventés.
PREMIER_NUMERO_PRODUIT_TEST = 60001


# Bornes des emplacements et des ruptures.
TAILLES_DE_PHARMACIE = ("petite", "moyenne", "grande")
# Une rupture fournisseur commence au plus tard 10 jours avant la fin : il faut au moins 11 jours.
NOMBRE_JOURS_MINIMUM = 11
PRODUITS_PAR_PHARMACIE_MINIMUM = 10
TETES_DE_GONDOLE_MAXIMUM = 20
VITRINES_MAXIMUM = 10
RUPTURES_SIMULTANEES_MAXIMUM = 50


def verifier_fourchette(nom: str, fourchette, minimum_permis: int, maximum_permis: int) -> None:
    """Une fourchette = 2 entiers (minimum, maximum), dans les bornes, minimum <= maximum."""
    if (not isinstance(fourchette, (tuple, list)) or len(fourchette) != 2
            or not all(isinstance(valeur, int) and not isinstance(valeur, bool) for valeur in fourchette)):
        raise ValueError(f"{nom} doit être une fourchette de 2 nombres entiers, par exemple [3, 6]")
    minimum, maximum = fourchette
    if not minimum_permis <= minimum <= maximum <= maximum_permis:
        raise ValueError(f"{nom} : il faut {minimum_permis} <= minimum <= maximum <= {maximum_permis}")


def verifier_fourchettes_par_taille(nom: str, fourchettes: dict, maximum_permis: int, minimum_permis: int = 1) -> None:
    """Une fourchette pour chaque taille de pharmacie : petite, moyenne, grande."""
    if not isinstance(fourchettes, dict) or set(fourchettes) != set(TAILLES_DE_PHARMACIE):
        raise ValueError(f"{nom} doit donner une fourchette pour : {', '.join(TAILLES_DE_PHARMACIE)}")
    for taille, fourchette in fourchettes.items():
        verifier_fourchette(f"{nom}.{taille}", fourchette, minimum_permis, maximum_permis)


def code_produit(numero: int) -> str:
    """Code d'un produit à partir de son numéro (1 -> PR00001)."""
    return f"{PREFIXE_CODE_PRODUIT}{numero:0{CHIFFRES_CODE_PRODUIT}d}"


@dataclass(frozen=True)
class Parametres:
    nombre_pharmacies: int = 20          # pharmacies simulées, hors pharmacies test
    nombre_produits_catalogue: int = 2000
    # Assortiment : fourchette (minimum, maximum) par pharmacie, selon sa taille.
    # Un nombre seul est accepté : toutes les pharmacies ont alors ce nombre de produits.
    nombre_produits_par_pharmacie: dict | int = 1500
    # Grandes pharmacies : au plus environ 15 000 unités vendues par semaine pour 29 000 produits référencés.
    plafond_unites_par_semaine: int = 15000
    plafond_nombre_produits: int = 29000
    date_debut: dt.date = dt.date(2024, 12, 1)
    date_fin: dt.date = dt.date(2026, 11, 30)
    graine_aleatoire: int = 42           # même graine = mêmes fichiers
    avec_pharmacie_test: bool = True     # les deux pharmacies test, ou aucune
    # Têtes de gondole et vitrines : fourchette (minimum, maximum) par pharmacie, selon sa taille.
    tetes_de_gondole_par_taille: dict = field(default_factory=lambda: {
        "petite": (3, 4), "moyenne": (4, 6), "grande": (6, 8)})
    vitrines_par_taille: dict = field(default_factory=lambda: {
        "petite": (1, 1), "moyenne": (1, 2), "grande": (2, 2)})
    # Ruptures fournisseur en même temps dans une pharmacie : fourchette (minimum, maximum).
    # Chaque pharmacie reçoit un plafond tiré dans cette fourchette : elle ne subit jamais plus de ruptures en même temps.
    ruptures_simultanees_par_pharmacie: tuple = (1, 4)

    def __post_init__(self) -> None:
        # Types d'abord : un texte à la place d'un nombre (fichier mal rempli) est refusé clairement.
        for nom in ("nombre_pharmacies", "nombre_produits_catalogue", "plafond_unites_par_semaine",
                    "plafond_nombre_produits", "graine_aleatoire"):
            valeur = getattr(self, nom)
            if not isinstance(valeur, int) or isinstance(valeur, bool):
                raise ValueError(f"{nom} doit être un nombre entier")
        if not isinstance(self.avec_pharmacie_test, bool):
            raise ValueError("avec_pharmacie_test doit valoir true ou false")
        if not all(isinstance(date, dt.date) for date in (self.date_debut, self.date_fin)):
            raise ValueError("date_debut et date_fin doivent être des dates")
        if not 0 <= self.nombre_pharmacies <= NOMBRE_PHARMACIES_MAXIMUM:
            raise ValueError(f"nombre_pharmacies doit être entre 0 et {NOMBRE_PHARMACIES_MAXIMUM}")
        if not 50 <= self.nombre_produits_catalogue <= NOMBRE_PRODUITS_CATALOGUE_MAXIMUM:
            raise ValueError(f"nombre_produits_catalogue doit être entre 50 et {NOMBRE_PRODUITS_CATALOGUE_MAXIMUM}")
        fourchettes = self.nombre_produits_par_pharmacie
        if isinstance(fourchettes, int):
            fourchettes = {taille: (fourchettes, fourchettes) for taille in TAILLES_DE_PHARMACIE}
        # Au plus la taille du catalogue : une pharmacie ne référence pas deux fois un produit.
        verifier_fourchettes_par_taille("nombre_produits_par_pharmacie", fourchettes, self.nombre_produits_catalogue,
                                        minimum_permis=PRODUITS_PAR_PHARMACIE_MINIMUM)
        # Toujours rangé sous la même forme (object.__setattr__ : la classe est figée).
        object.__setattr__(self, "nombre_produits_par_pharmacie",
                           {taille: tuple(fourchette) for taille, fourchette in fourchettes.items()})
        if self.plafond_unites_par_semaine < 1 or self.plafond_nombre_produits < 1:
            raise ValueError("ventes_grandes_pharmacies : unites_par_semaine et nombre_produits doivent être au moins 1")
        if self.date_fin <= self.date_debut:
            raise ValueError("date_fin doit être après date_debut")
        if self.nombre_jours < NOMBRE_JOURS_MINIMUM:
            raise ValueError(f"la période doit durer au moins {NOMBRE_JOURS_MINIMUM} jours")
        if (self.date_fin - self.date_debut).days > 366 * 6:
            raise ValueError("la période est limitée à 6 ans")
        if not 0 <= self.graine_aleatoire < 2**32:
            raise ValueError("graine_aleatoire doit être un entier positif")
        if self.nombre_pharmacies == 0 and not self.avec_pharmacie_test:
            raise ValueError("il faut au moins une pharmacie")
        verifier_fourchettes_par_taille("tetes_de_gondole_par_taille", self.tetes_de_gondole_par_taille,
                                        TETES_DE_GONDOLE_MAXIMUM)
        verifier_fourchettes_par_taille("vitrines_par_taille", self.vitrines_par_taille, VITRINES_MAXIMUM)
        verifier_fourchette("ruptures_simultanees_par_pharmacie", self.ruptures_simultanees_par_pharmacie, 0,
                            RUPTURES_SIMULTANEES_MAXIMUM)

    @property
    def plafond_unites_par_produit(self) -> float:
        """Grandes pharmacies : unités vendues par semaine et par produit référencé, au plus."""
        return self.plafond_unites_par_semaine / self.plafond_nombre_produits

    @property
    def nombre_jours(self) -> int:
        """Nombre de jours de la période, bornes comprises."""
        return (self.date_fin - self.date_debut).days + 1
