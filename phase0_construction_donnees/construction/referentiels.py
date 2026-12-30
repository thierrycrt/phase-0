"""Référentiels : fournisseurs, produits, pharmacies, assortiments, tarifs,
emplacements, conditions d'unités gratuites et ruptures fournisseurs.

Les noms de marques rendent les données lisibles.
Les prix, volumes et ruptures sont fictifs.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from .parametres import CODE_PHARMACIE_TEST_FIXE, CODE_PHARMACIE_TEST_VARIABLE, Parametres, code_produit

# ---------------------------------------------------------------------------
# Fournisseurs
# ---------------------------------------------------------------------------
# Laboratoires : code, raison sociale, délai de livraison en jours, marques.
LABORATOIRES = [
    ("FRN01", "Pierre Fabre Dermo-Cosmétique", 4, ["Avène", "Klorane", "Ducray", "A-Derma", "René Furterer", "Elgydium"]),
    ("FRN02", "L'Oréal Cosmétique Active", 3, ["La Roche-Posay", "Vichy", "CeraVe"]),
    ("FRN03", "NAOS", 4, ["Bioderma"]),
    ("FRN04", "Laboratoires Expanscience", 5, ["Mustela"]),
    ("FRN05", "Laboratoire Nuxe", 5, ["Nuxe"]),
    ("FRN06", "Laboratoires Uriage", 5, ["Uriage"]),
    ("FRN07", "Arkopharma", 4, ["Arkopharma"]),
    ("FRN08", "Puressentiel", 6, ["Puressentiel"]),
    ("FRN09", "Thuasne", 7, ["Thuasne"]),
    ("FRN10", "Urgo Healthcare", 4, ["Urgo", "Mercurochrome"]),
    ("FRN11", "Colgate-Palmolive Pharma", 3, ["Elmex", "Meridol"]),
    ("FRN12", "Biocodex", 5, ["Biocodex"]),
    ("FRN13", "Juvamine", 6, ["Juvamine"]),
    ("FRN14", "Perrigo France", 5, ["Insect Ecran", "Physiomer"]),
]
# Grossistes : livrent à l'unité, le lendemain.
GROSSISTES = [
    ("GRS01", "OCP Répartition", 1),
    ("GRS02", "Alliance Healthcare", 1),
    ("GRS03", "CERP", 1),
]

# ---------------------------------------------------------------------------
# Catalogue. Pour chaque catégorie :
#   part du catalogue, taux de TVA, prix d'achat HT (min, max),
#   marques, types de produits, contenances.
# ---------------------------------------------------------------------------
CATEGORIES = {
    "Soins visage": (0.17, 20.0, (5, 28), ["Avène", "La Roche-Posay", "Vichy", "CeraVe", "Bioderma", "Nuxe", "Uriage", "Ducray"],
                     ["Crème hydratante", "Sérum anti-âge", "Eau micellaire", "Gel nettoyant", "Crème de nuit", "Masque purifiant",
                      "Contour des yeux", "Crème matifiante", "Lait démaquillant", "Exfoliant doux", "Crème apaisante",
                      "Baume réparateur", "Sérum vitamine C", "Fluide teinté", "Crème anti-imperfections", "Brume hydratante"],
                     ["30 ml", "40 ml", "50 ml", "100 ml", "200 ml", "400 ml"]),
    "Solaire": (0.08, 20.0, (6, 18), ["Avène", "La Roche-Posay", "Bioderma", "Uriage", "Mustela"],
                ["Spray SPF50", "Crème SPF50+ visage", "Lait solaire enfant", "Après-soleil", "Stick lèvres SPF30",
                 "Fluide invisible SPF50", "Huile sèche SPF30", "Brume solaire SPF50", "Gel-crème SPF50+"],
                ["4 g", "40 ml", "50 ml", "150 ml", "200 ml", "300 ml"]),
    "Capillaire": (0.10, 20.0, (4, 16), ["Klorane", "Ducray", "René Furterer", "Vichy"],
                   ["Shampooing antipelliculaire", "Shampooing doux", "Après-shampooing", "Shampooing sec", "Lotion antichute",
                    "Masque cheveux secs", "Sérum fortifiant", "Shampooing anti-poux"],
                   ["50 ml", "100 ml", "150 ml", "200 ml", "400 ml"]),
    "Corps & hygiène": (0.12, 20.0, (3, 14), ["Avène", "La Roche-Posay", "CeraVe", "Bioderma", "Nuxe", "Uriage", "Klorane", "A-Derma"],
                        ["Lait corps", "Huile lavante", "Crème mains", "Déodorant 48h", "Gel douche surgras", "Baume relipidant",
                         "Crème pieds", "Huile prodigieuse", "Savon surgras"],
                        ["50 ml", "100 ml", "200 ml", "400 ml", "500 ml", "1 L"]),
    "Hygiène bucco-dentaire": (0.07, 20.0, (1.5, 7), ["Elgydium", "Elmex", "Meridol"],
                               ["Dentifrice gencives", "Bain de bouche", "Brosse à dents souple", "Fil dentaire",
                                "Dentifrice blancheur", "Brossettes interdentaires", "Dentifrice enfant", "Dentifrice sensibilité"],
                               ["1 unité", "2 unités", "50 ml", "75 ml", "400 ml", "500 ml"]),
    "Bébé": (0.08, 20.0, (3, 12), ["Mustela", "A-Derma", "Klorane", "Uriage", "Bioderma"],
             ["Liniment oléo-calcaire", "Crème change", "Eau nettoyante bébé", "Lait corps bébé", "Gel lavant bébé",
              "Sérum physiologique 40u", "Lingettes bébé", "Crème croûtes de lait"],
             ["50 ml", "100 ml", "200 ml", "400 ml", "500 ml", "lot de 3"]),
    "Compléments alimentaires": (0.12, 5.5, (4, 20), ["Arkopharma", "Biocodex", "Juvamine"],
                                 ["Vitamine C 1000", "Magnésium B6", "Vitamine D3", "Probiotiques", "Oméga 3", "Fer + Vit C",
                                  "Gelée royale", "Multivitamines", "Mélatonine sommeil", "Zinc + Sélénium", "Spiruline",
                                  "Collagène"],
                                 ["15 gélules", "30 gélules", "60 gélules", "20 comprimés", "30 sticks", "120 gélules"]),
    "Minceur": (0.04, 5.5, (6, 18), ["Arkopharma", "Juvamine", "Vichy"],
                ["Draineur ananas", "Thé vert capsules", "Crème anti-cellulite", "Brûleur thermo", "Coupe-faim konjac",
                 "Gel jambes légères"],
                ["30 gélules", "60 gélules", "150 ml", "200 ml", "20 ampoules"]),
    "Premiers soins": (0.06, 20.0, (1.5, 9), ["Urgo", "Mercurochrome"],
                       ["Pansements assortis", "Compresses stériles", "Spray antiseptique", "Sparadrap", "Pansements ampoules",
                        "Bande extensible", "Gel arnica", "Pansements seconde peau"],
                       ["10 unités", "20 unités", "30 unités", "50 ml", "100 ml"]),
    "Rhume & hiver": (0.05, 20.0, (2.5, 9), ["Physiomer", "Puressentiel", "Arkopharma", "Juvamine"],
                      ["Spray nasal eau de mer", "Pastilles gorge miel", "Baume pectoral", "Mouchoirs aloe vera",
                       "Inhalation eucalyptus", "Sirop toux sèche (dispositif)", "Stick lèvres réparateur", "Crème mains froid"],
                      ["20 pastilles", "30 ml", "50 ml", "100 ml", "135 ml"]),
    "Allergies": (0.03, 20.0, (3, 11), ["Puressentiel", "Arkopharma", "Physiomer"],
                  ["Spray nasal allergies", "Collyre yeux irrités", "Gélules plantes allergies",
                   "Spray environnement anti-acariens"],
                  ["10 ml", "20 ml", "30 gélules", "150 ml"]),
    "Anti-moustiques": (0.03, 20.0, (3, 10), ["Insect Ecran", "Puressentiel", "Mercurochrome"],
                        ["Spray répulsif peau", "Spray répulsif enfant", "Roll-on après-piqûre", "Bracelet anti-moustiques",
                         "Spray vêtements"],
                        ["1 unité", "15 ml", "50 ml", "75 ml", "100 ml"]),
    "Orthopédie": (0.05, 20.0, (8, 35), ["Thuasne", "Urgo"],
                   ["Chevillère ligamentaire", "Genouillère", "Ceinture lombaire", "Bas de contention", "Attelle poignet",
                    "Collier cervical"],
                   ["taille 1", "taille 2", "taille 3", "taille 4"]),
}

# Variantes d'un produit, par catégorie : type de peau, parfum, goût, format...
# Chaque liste commence par "" (pas de variante). Une variante combine un élément de chaque liste.
# Elles permettent d'aller jusqu'à 50 000 produits tous différents.
VARIANTES = {
    "Soins visage": [["", "peau sèche", "peau grasse", "peau sensible", "peau mixte", "peau mature"],
                     ["", "sans parfum", "bio", "recharge"]],
    "Solaire": [["", "sans parfum", "teinté", "résistant à l'eau", "peau sensible", "peau claire"],
                ["", "format voyage", "édition été"]],
    "Capillaire": [["", "cheveux secs", "cheveux gras", "cheveux colorés", "cheveux fins", "cuir chevelu sensible",
                    "cheveux bouclés", "usage fréquent"],
                   ["", "sans sulfate", "bio", "recharge", "format familial"]],
    "Corps & hygiène": [["", "peau sèche", "peau atopique", "peau sensible", "peau normale"],
                        ["", "sans parfum", "parfum fleur d'oranger", "recharge"]],
    "Hygiène bucco-dentaire": [["", "menthe fraîche", "menthe douce", "citron", "sans menthe", "goût fruits"],
                               ["", "format voyage", "fluor", "sans fluor", "bio"]],
    "Bébé": [["", "peau atopique", "peau normale", "peau sèche", "nouveau-né", "sans parfum"],
             ["", "bio", "recharge", "format voyage"]],
    "Compléments alimentaires": [["", "goût orange", "goût fruits rouges", "goût citron", "sans sucre", "vegan"],
                                 ["", "bio", "cure 1 mois", "cure 3 mois", "format familial", "adulte", "enfant"]],
    "Minceur": [["", "goût ananas", "goût thé vert", "goût pêche", "goût citron", "sans sucre"],
                ["", "bio", "cure 10 jours", "cure 20 jours", "cure 1 mois"]],
    "Premiers soins": [["", "taille S", "taille M", "taille L", "assortiment", "enfant", "transparent", "imperméable"],
                       ["", "stérile", "hypoallergénique", "format poche", "format familial", "couleur chair"]],
    "Rhume & hiver": [["", "adulte", "enfant", "nourrisson", "sans sucre", "miel citron"],
                      ["", "bio", "format poche", "aux huiles essentielles"]],
    "Allergies": [["", "adulte", "enfant", "sans conservateur", "monodose", "aux huiles essentielles"],
                  ["", "bio", "format poche", "format voyage", "printemps", "longue durée", "recharge"]],
    "Anti-moustiques": [["", "zones tempérées", "zones tropicales", "peau sensible", "sans parfum", "enfant dès 6 mois"],
                        ["", "format voyage", "longue durée", "aux huiles essentielles", "recharge"]],
    "Orthopédie": [["", "côté gauche", "côté droit", "universel"], ["", "beige", "noir", "bleu marine", "gris"],
                   ["", "sport", "confort", "renforcé"]],
}


def variantes_de_la_categorie(categorie: str) -> list[str]:
    """Toutes les variantes d'une catégorie, de "" (aucune) à « peau sèche bio »."""
    combinaisons = [""]
    for liste in VARIANTES[categorie]:
        combinaisons = [f"{debut} {element}".strip() for debut in combinaisons for element in liste]
    return combinaisons


# Début des codes EAN fictifs (12 premiers chiffres, la clé est calculée ensuite).
PREMIER_DEBUT_EAN_INTERNE = 290000000000

# Gros vendeurs : 20 % d'un catalogue de référence.
PART_GROS_VENDEURS = 0.20
# Catalogue de référence = plus petit assortiment possible × 4/3 (le rapport 2 000 / 1 500 de la V3).
RAPPORT_CATALOGUE_ASSORTIMENT = 4 / 3
# Probabilité qu'une pharmacie référence un gros vendeur donné.
PROBABILITE_GROS_VENDEUR_REFERENCE = 0.90
# Fourchette des ventes moyennes d'un gros vendeur, en unités par semaine et par pharmacie.
VENTES_SEMAINE_MINIMUM = 3.0
VENTES_SEMAINE_MAXIMUM = 7.0
# Les petits vendeurs restent sous ce plafond.
PLAFOND_SEMAINE_PETITS_VENDEURS = 2.5
# Conversion « 1 unité par semaine » -> lignes de vente par jour.
# Une semaine pèse 6,1 jours (lundi à samedi, samedi plus fort).
# Un client prend en moyenne 1,12 unité par ligne.
LIGNES_JOUR_POUR_UNE_UNITE_SEMAINE = 1 / (6.1 * 1.12)

# Produits vendus plus souvent que les autres (best-sellers).
MOTS_BEST_SELLERS = "Eau micellaire|Dentifrice|Spray nasal|Crème mains|Magnésium|Vitamine D3|Spray SPF50"

VILLES = [
    ("75011", "Paris", "Île-de-France"), ("75015", "Paris", "Île-de-France"), ("92100", "Boulogne-Billancourt", "Île-de-France"),
    ("93100", "Montreuil", "Île-de-France"), ("78000", "Versailles", "Île-de-France"), ("69003", "Lyon", "Auvergne-Rhône-Alpes"),
    ("38000", "Grenoble", "Auvergne-Rhône-Alpes"), ("63000", "Clermont-Ferrand", "Auvergne-Rhône-Alpes"),
    ("13008", "Marseille", "Provence-Alpes-Côte d'Azur"), ("06000", "Nice", "Provence-Alpes-Côte d'Azur"),
    ("31000", "Toulouse", "Occitanie"), ("34000", "Montpellier", "Occitanie"), ("33000", "Bordeaux", "Nouvelle-Aquitaine"),
    ("64200", "Biarritz", "Nouvelle-Aquitaine"), ("44000", "Nantes", "Pays de la Loire"), ("35000", "Rennes", "Bretagne"),
    ("29200", "Brest", "Bretagne"), ("59000", "Lille", "Hauts-de-France"), ("67000", "Strasbourg", "Grand Est"),
    ("51100", "Reims", "Grand Est"), ("21000", "Dijon", "Bourgogne-Franche-Comté"), ("37000", "Tours", "Centre-Val de Loire"),
    ("76000", "Rouen", "Normandie"), ("14000", "Caen", "Normandie"), ("20000", "Ajaccio", "Corse"),
    ("24200", "Sarlat-la-Canéda", "Nouvelle-Aquitaine"), ("05000", "Gap", "Provence-Alpes-Côte d'Azur"),
    ("46000", "Cahors", "Occitanie"),
]
NOMS_PHARMACIE = ["du Centre", "de la Gare", "de la Mairie", "du Marché", "des Halles", "de l'Église", "du Parc",
                  "Saint-Michel", "des Remparts", "du Port", "de la Poste", "Pasteur", "des Écoles", "du Rond-Point",
                  "de la Place", "Victor Hugo", "des Arcades", "du Lac", "Jean Jaurès", "des Tilleuls"]
TYPOLOGIES = ["centre-ville", "quartier", "centre commercial", "rural"]
PROBABILITES_TYPOLOGIE = [0.35, 0.30, 0.15, 0.20]

# Tailles : probabilité, facteur de volume, surface m² (min, max).
# Les fourchettes de têtes de gondole et de vitrines sont dans les paramètres (fichier de configuration).
TAILLES = {
    "petite": (0.35, 0.55, (60, 120)),
    "moyenne": (0.45, 1.00, (120, 250)),
    "grande": (0.20, 2.10, (250, 600)),
}


def calculer_ean13(debuts_de_code: np.ndarray) -> list[str]:
    """Ajoute la clé de contrôle à des codes de 12 chiffres."""
    codes_complets = []
    for debut in debuts_de_code:
        texte = f"{int(debut):012d}"
        somme = sum(int(chiffre) * (3 if position % 2 else 1) for position, chiffre in enumerate(texte))
        codes_complets.append(texte + str((10 - somme % 10) % 10))
    return codes_complets


def construire_fournisseurs() -> pl.DataFrame:
    """Table des laboratoires et des grossistes."""
    lignes = [(code, nom, "LABORATOIRE", delai) for code, nom, delai, _marques in LABORATOIRES]
    lignes += [(code, nom, "GROSSISTE", delai) for code, nom, delai in GROSSISTES]
    return pl.DataFrame(lignes, schema=["code_fournisseur", "raison_sociale", "type_fournisseur", "delai_livraison_jours"],
                        orient="row")


def construire_produits(parametres: Parametres, aleatoire: np.random.Generator) -> pl.DataFrame:
    """Catalogue : un produit = une marque + un type + une contenance."""
    laboratoire_de_la_marque = {marque: code for code, _nom, _delai, marques in LABORATOIRES for marque in marques}
    noms_categories = list(CATEGORIES)
    parts = np.array([CATEGORIES[categorie][0] for categorie in noms_categories])
    produits_par_categorie = np.floor(parts / parts.sum() * parametres.nombre_produits_catalogue).astype(int)
    # Le reste de l'arrondi va dans la première catégorie.
    produits_par_categorie[0] += parametres.nombre_produits_catalogue - produits_par_categorie.sum()

    lignes = []
    for categorie, nombre in zip(noms_categories, produits_par_categorie):
        _part, taux_tva, (prix_min, prix_max), marques, types_produit, contenances = CATEGORIES[categorie]
        variantes = variantes_de_la_categorie(categorie)
        nombre_combinaisons = len(marques) * len(types_produit) * len(variantes) * len(contenances)
        tirages = aleatoire.choice(nombre_combinaisons, size=nombre, replace=nombre_combinaisons < nombre)
        libelles_deja_vus: dict[str, int] = {}
        for numero in tirages:
            # Le numéro tiré désigne une combinaison marque × type × variante × contenance.
            numero, rang_contenance = divmod(int(numero), len(contenances))
            numero, rang_variante = divmod(numero, len(variantes))
            rang_marque, rang_type = divmod(numero, len(types_produit))
            marque, type_produit = marques[rang_marque], types_produit[rang_type]
            contenance, variante = contenances[rang_contenance], variantes[rang_variante]
            libelle = " ".join(partie for partie in (marque, type_produit, variante, contenance) if partie)
            # Si le libellé existe déjà, on crée une variante « lot ».
            if libelle in libelles_deja_vus:
                libelles_deja_vus[libelle] += 1
                libelle = f"{libelle} lot de {libelles_deja_vus[libelle] + 1}"
            else:
                libelles_deja_vus[libelle] = 0
            lignes.append((categorie, taux_tva, prix_min, prix_max, marque, libelle, contenance))

    nombre_produits = len(lignes)
    # Mélange du catalogue. Même tirage que la première version : la même graine donne toujours le même catalogue.
    tirage = np.random.RandomState(int(aleatoire.integers(2**31)))
    ordre_melange = tirage.choice(nombre_produits, size=nombre_produits, replace=False)
    produits = pl.DataFrame(
        lignes, orient="row",
        schema={"categorie": pl.String, "taux_tva": pl.Float64, "prix_min": pl.Float64, "prix_max": pl.Float64,
                "marque": pl.String, "libelle": pl.String, "contenance": pl.String})[ordre_melange]
    # Codes EAN fictifs : préfixe 29, réservé par GS1 à l'usage interne (« circulation restreinte »).
    # Aucun produit vendu en magasin ne porte un tel code : jamais le code d'un vrai produit.
    debuts = PREMIER_DEBUT_EAN_INTERNE + aleatoire.choice(9_999_999, size=nombre_produits, replace=False)
    codes_ean13 = calculer_ean13(debuts)

    prix_min, prix_max = produits["prix_min"].to_numpy(), produits["prix_max"].to_numpy()
    prix_achat = (prix_min + (prix_max - prix_min) * aleatoire.beta(2, 3, nombre_produits)) * 0.72
    coefficient = aleatoire.uniform(1.55, 2.05, nombre_produits)
    prix_conseille = prix_achat * coefficient * (1 + produits["taux_tva"].to_numpy() / 100)
    # Prix « psychologiques » : 12,90 ; 12,99...
    centimes = aleatoire.choice([0.5, 0.9, 0.95, 0.99], size=nombre_produits)
    prix_public_conseille = np.round(np.floor(prix_conseille) + centimes, 2)
    # Colis du laboratoire : plus le produit est cher, plus le colis est petit.
    unites_par_colis = np.where(prix_achat > 11, 6, np.where(prix_achat > 4.5, 12, 24))
    # Popularité des petits vendeurs : la loi log-normale donne beaucoup de produits à moins d'1 vente par semaine.
    # Elle reste sous 3 ventes par semaine.
    popularite = aleatoire.lognormal(mean=-3.75, sigma=1.05, size=nombre_produits)
    plafond_petits_vendeurs = PLAFOND_SEMAINE_PETITS_VENDEURS * LIGNES_JOUR_POUR_UNE_UNITE_SEMAINE
    ventes_moyennes_jour = np.clip(popularite, 0.003, plafond_petits_vendeurs)
    # Gros vendeurs : les best-sellers d'abord, puis les produits les plus populaires.
    est_best_seller = produits["libelle"].str.contains(MOTS_BEST_SELLERS).to_numpy()
    # Le nombre de gros vendeurs suit le plus petit assortiment possible, pas la taille du catalogue :
    # sinon, un grand catalogue remplirait chaque pharmacie de gros vendeurs et gonflerait ses ventes.
    # Réglages V3 (2 000 produits, 1 500 par pharmacie) : 400 gros vendeurs, comme avant.
    # Une grande pharmacie a les mêmes gros vendeurs qu'une petite, et beaucoup plus de petits vendeurs.
    plus_petit_assortiment = min(minimum for minimum, _maximum in parametres.nombre_produits_par_pharmacie.values())
    catalogue_de_reference = min(nombre_produits, round(plus_petit_assortiment * RAPPORT_CATALOGUE_ASSORTIMENT))
    nombre_gros_vendeurs = round(catalogue_de_reference * PART_GROS_VENDEURS)
    ordre_de_popularite = np.lexsort((-popularite, ~est_best_seller))
    positions_gros_vendeurs = ordre_de_popularite[:nombre_gros_vendeurs]
    # Chaque gros vendeur vise entre 3 et 7 unités par semaine (avant saisons et mises en avant).
    ventes_semaine_visees = aleatoire.uniform(VENTES_SEMAINE_MINIMUM, VENTES_SEMAINE_MAXIMUM, nombre_gros_vendeurs)
    ventes_moyennes_jour[positions_gros_vendeurs] = ventes_semaine_visees * LIGNES_JOUR_POUR_UNE_UNITE_SEMAINE
    # La simulation travaille en lignes de vente par jour ouvert.
    return produits.select(
        pl.Series("code_produit", [code_produit(numero + 1) for numero in range(nombre_produits)]),
        pl.Series("code_ean13", codes_ean13),
        "categorie", "taux_tva", "marque", "libelle", "contenance",
        pl.Series("prix_achat_ht", np.round(prix_achat, 2)),
        pl.Series("prix_public_conseille_ttc", prix_public_conseille),
        pl.Series("unites_par_colis", unites_par_colis),
        code_laboratoire=pl.col("marque").replace_strict(laboratoire_de_la_marque, return_dtype=pl.String),
        ventes_moyennes_jour=pl.Series(np.round(ventes_moyennes_jour, 5)),
        date_creation=pl.lit(parametres.date_debut - dt.timedelta(days=400)))


def construire_pharmacies(parametres: Parametres, aleatoire: np.random.Generator) -> pl.DataFrame:
    """Une ligne par pharmacie, avec sa taille et son nombre d'emplacements."""
    noms_tailles = list(TAILLES)
    probabilites_taille = [TAILLES[taille][0] for taille in noms_tailles]
    lignes = []
    if parametres.avec_pharmacie_test:
        lignes.append((CODE_PHARMACIE_TEST_FIXE, "Pharmacie TEST fixe", "00000", "Ville-Test", "Test", "quartier",
                       "moyenne", 150, 4, 1, "GRS01", 1.0, 1.0, True))
    for numero in range(parametres.nombre_pharmacies):
        code_postal, ville, region = VILLES[int(aleatoire.integers(len(VILLES)))]
        taille = noms_tailles[int(aleatoire.choice(len(noms_tailles), p=probabilites_taille))]
        _proba, volume, (surface_min, surface_max) = TAILLES[taille]
        tg_min, tg_max = parametres.tetes_de_gondole_par_taille[taille]
        vitrine_min, vitrine_max = parametres.vitrines_par_taille[taille]
        typologie = TYPOLOGIES[int(aleatoire.choice(len(TYPOLOGIES), p=PROBABILITES_TYPOLOGIE))]
        # Les centres commerciaux vendent un peu moins cher, les pharmacies rurales un peu plus.
        indice_prix = {"centre commercial": 0.94, "rural": 1.04}.get(typologie, 1.0) * aleatoire.uniform(0.96, 1.04)
        lignes.append((
            f"PH{numero + 1:04d}",
            f"Pharmacie {NOMS_PHARMACIE[int(aleatoire.integers(len(NOMS_PHARMACIE)))]}",
            code_postal, ville, region, typologie, taille,
            int(aleatoire.integers(surface_min, surface_max + 1)),
            int(aleatoire.integers(tg_min, tg_max + 1)),
            int(aleatoire.integers(vitrine_min, vitrine_max + 1)),
            GROSSISTES[int(aleatoire.integers(len(GROSSISTES)))][0],
            round(volume * aleatoire.lognormal(0, 0.15), 3),
            round(indice_prix, 3),
            False,
        ))
    if parametres.avec_pharmacie_test:
        # En dernier : les autres pharmacies gardent exactement les mêmes données.
        lignes.append((CODE_PHARMACIE_TEST_VARIABLE, "Pharmacie TEST variations connues", "00000", "Ville-Test", "Test",
                       "quartier", "moyenne", 150, 4, 1, "GRS01", 1.0, 1.0, True))
    return pl.DataFrame(lignes, orient="row", schema=[
        "code_pharmacie", "nom_pharmacie", "code_postal", "ville", "region", "typologie", "taille", "surface_m2",
        "nombre_tetes_de_gondole", "nombre_vitrines", "code_grossiste_principal", "facteur_volume", "indice_prix",
        "est_pharmacie_test"])


def construire_emplacements(pharmacies: pl.DataFrame) -> pl.DataFrame:
    """Têtes de gondole et vitrines de chaque pharmacie."""
    lignes = []
    for pharmacie in pharmacies.iter_rows(named=True):
        code_pharmacie = pharmacie["code_pharmacie"]
        for numero in range(1, pharmacie["nombre_tetes_de_gondole"] + 1):
            lignes.append((f"{code_pharmacie}-TG{numero:02d}", code_pharmacie, "TETE_DE_GONDOLE",
                           f"Tête de gondole {numero}"))
        for numero in range(1, pharmacie["nombre_vitrines"] + 1):
            lignes.append((f"{code_pharmacie}-VIT{numero:02d}", code_pharmacie, "VITRINE", f"Vitrine {numero}"))
    return pl.DataFrame(lignes, schema=["code_emplacement", "code_pharmacie", "type_emplacement", "libelle_emplacement"],
                        orient="row")


def choisir_assortiments(tailles: list[str], produits: pl.DataFrame, parametres: Parametres,
                         aleatoire: np.random.Generator) -> list[np.ndarray]:
    """Pour chaque pharmacie (donnée par sa taille) : les positions des produits référencés, triées.

    Le nombre de produits est tiré dans la fourchette de sa taille. Ensuite :
    1. Les gros vendeurs sont presque partout : chacun est gardé avec une probabilité de 90 %.
    2. Le reste de l'assortiment est tiré parmi les petits vendeurs, en favorisant les plus populaires.
    Ainsi, les ventes d'une pharmacie ne dépendent pas de la taille du catalogue.
    """
    ventes = produits["ventes_moyennes_jour"].to_numpy()
    seuil_gros_vendeur = VENTES_SEMAINE_MINIMUM * LIGNES_JOUR_POUR_UNE_UNITE_SEMAINE * 0.999
    positions_gros_vendeurs = np.flatnonzero(ventes >= seuil_gros_vendeur)
    positions_petits_vendeurs = np.flatnonzero(ventes < seuil_gros_vendeur)
    poids_petits_vendeurs = np.sqrt(ventes[positions_petits_vendeurs])
    poids_petits_vendeurs = poids_petits_vendeurs / poids_petits_vendeurs.sum()
    assortiments = []
    for taille in tailles:
        minimum, maximum = parametres.nombre_produits_par_pharmacie[taille]
        taille_assortiment = int(aleatoire.integers(minimum, maximum + 1))
        gros_gardes = positions_gros_vendeurs[aleatoire.random(len(positions_gros_vendeurs)) < PROBABILITE_GROS_VENDEUR_REFERENCE]
        gros_gardes = gros_gardes[:taille_assortiment]
        nombre_petits = min(taille_assortiment - len(gros_gardes), len(positions_petits_vendeurs))
        petits_choisis = aleatoire.choice(positions_petits_vendeurs, size=nombre_petits, replace=False, p=poids_petits_vendeurs)
        positions = np.concatenate([gros_gardes, petits_choisis])
        # Petit catalogue : si les petits vendeurs ne suffisent pas, on complète avec les gros vendeurs restants.
        if len(positions) < taille_assortiment:
            restants = np.setdiff1d(positions_gros_vendeurs, gros_gardes)
            positions = np.concatenate([positions, restants[:taille_assortiment - len(positions)]])
        assortiments.append(np.sort(positions))
    return assortiments


def construire_tarifs_pharmacie(pharmacie: dict, produits: pl.DataFrame, positions: np.ndarray, annees: list[int],
                                aleatoire: np.random.Generator) -> pl.DataFrame:
    """Prix de vente TTC libres d'une pharmacie, par produit, revus chaque 1er janvier.

    Calculés pharmacie par pharmacie : la mémoire reste la même, quel que soit le nombre de pharmacies.
    """
    prix_conseille = produits["prix_public_conseille_ttc"].to_numpy()[positions]
    if pharmacie["est_pharmacie_test"]:
        ecart_produit = np.ones(len(positions))
    else:
        ecart_produit = aleatoire.uniform(0.95, 1.05, len(positions))
    prix_courant = prix_conseille * pharmacie["indice_prix"] * ecart_produit
    morceaux = []
    for rang_annee, annee in enumerate(annees):
        if rang_annee > 0 and not pharmacie["est_pharmacie_test"]:
            # Hausse annuelle de 1 à 3 %.
            prix_courant = prix_courant * aleatoire.uniform(1.01, 1.03, len(positions))
        morceaux.append(pl.DataFrame({
            "code_pharmacie": pharmacie["code_pharmacie"],
            "code_produit": produits["code_produit"][positions],
            "annee": annee,
            "prix_vente_ttc": np.round(prix_courant, 2),
        }))
    return pl.concat(morceaux)


def construire_conditions_unites_gratuites(produits: pl.DataFrame, parametres: Parametres,
                                           aleatoire: np.random.Generator) -> pl.DataFrame:
    """Offres des laboratoires : X unités gratuites par palier commandé.

    Environ 60 % des produits ont une offre. Elle ne vaut qu'en commande directe.
    """
    avec_offre = aleatoire.random(len(produits)) < 0.60
    produits_avec_offre = produits.filter(avec_offre)
    palier = produits_avec_offre["unites_par_colis"].to_numpy()
    unites_gratuites = np.maximum(1, palier // aleatoire.choice([4, 6, 12], size=len(produits_avec_offre)))
    return pl.DataFrame({
        "code_fournisseur": produits_avec_offre["code_laboratoire"],
        "code_produit": produits_avec_offre["code_produit"],
        "quantite_palier": palier,
        "unites_gratuites_par_palier": unites_gratuites,
        "date_debut_validite": parametres.date_debut - dt.timedelta(days=60),
        "date_fin_validite": parametres.date_fin + dt.timedelta(days=60),
    })


# Colonnes et types de la table des ruptures.
COLONNES_RUPTURES = {"code_rupture": pl.String, "code_produit": pl.String, "code_fournisseur": pl.String,
                     "date_debut": pl.Date, "date_fin": pl.Date, "motif": pl.String}


def construire_ruptures_fournisseurs(produits: pl.DataFrame, parametres: Parametres,
                                     aleatoire: np.random.Generator) -> pl.DataFrame:
    """Périodes où le laboratoire ne peut pas livrer un produit."""
    motifs = ["Tension d'approvisionnement matière première", "Incident de production", "Rappel de lot",
              "Changement de formule", "Forte demande nationale"]
    lignes = []
    for code_du_produit, code_laboratoire in zip(produits["code_produit"], produits["code_laboratoire"]):
        nombre_ruptures = aleatoire.choice([0, 1, 2], p=[0.93, 0.06, 0.01])
        for _rupture in range(nombre_ruptures):
            jour_debut = int(aleatoire.integers(0, parametres.nombre_jours - 10))
            duree_jours = int(aleatoire.integers(7, 61))
            date_debut = parametres.date_debut + dt.timedelta(days=jour_debut)
            date_fin = min(parametres.date_fin, date_debut + dt.timedelta(days=duree_jours - 1))
            lignes.append((code_du_produit, code_laboratoire, date_debut, date_fin,
                           motifs[int(aleatoire.integers(len(motifs)))]))
    # Numérotées par date de début, puis par produit.
    lignes.sort(key=lambda ligne: (ligne[2], ligne[0]))
    return pl.DataFrame([(f"RUP{numero:05d}", *ligne) for numero, ligne in enumerate(lignes, start=1)],
                        schema=COLONNES_RUPTURES, orient="row")


def choisir_ruptures_subies(jour_debut: np.ndarray, jour_fin: np.ndarray, position_produit: np.ndarray,
                            positions_assortiment: np.ndarray, nombre_jours: int, maximum_simultane: int) -> np.ndarray:
    """Renvoie les numéros des ruptures que la pharmacie subit, triés par date de début.

    On garde les ruptures du catalogue qui touchent un produit de son assortiment.
    On les prend dans l'ordre de leur début : une rupture est gardée en entier
    seulement si, sur toute sa durée, la pharmacie en subit déjà moins de « maximum_simultane ».
    """
    candidates = np.flatnonzero(np.isin(position_produit, positions_assortiment))
    candidates = candidates[np.lexsort((position_produit[candidates], jour_debut[candidates]))]
    ruptures_en_cours = np.zeros(nombre_jours, dtype=np.int64)
    gardees = []
    for numero in candidates:
        debut, fin = int(jour_debut[numero]), int(jour_fin[numero])
        if ruptures_en_cours[debut:fin + 1].max() < maximum_simultane:
            ruptures_en_cours[debut:fin + 1] += 1
            gardees.append(int(numero))
    return np.array(gardees, dtype=np.int64)
