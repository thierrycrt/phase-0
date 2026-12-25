"""Les deux pharmacies test : des données exactes, sans aucun hasard.

PH0000 : totalement fixe. Mêmes ventes, mêmes commandes et mêmes réceptions chaque semaine.
         La prévision doit tomber juste.
PH9999 : des variations connues. Chaque produit a un seul effet, écrit dans PRODUITS_VARIABLES.
         La prévision doit retrouver cet effet.

Règles communes aux deux pharmacies :
  - ouvertes du lundi au samedi, même les jours fériés ;
  - commande chaque lundi, réception chaque jeudi ;
  - pas de démarque, pas d'unité gratuite, commande à l'unité ;
  - stock de départ : 4 semaines de la plus forte vente.

À la fin des données, PH9999 a exactement 4 produits en rupture et 4 produits en risque de rupture.

Leurs produits sont créés pour elles (PR60001 et suivants) : aucune autre pharmacie ne les vend.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .mises_en_avant import Diffusion, PlanningPharmacie, numeros_des_lundis
from .parametres import (CODE_PHARMACIE_TEST_FIXE, CODE_PHARMACIE_TEST_VARIABLE, PREMIER_NUMERO_PRODUIT_TEST,
                         Parametres, code_produit)
from .referentiels import PREMIER_DEBUT_EAN_INTERNE, calculer_ean13
from .simulation import STATUT_COMPLETE, STATUT_RUPTURE, ResultatPharmacie, mesurer_diffusions

# Les effets possibles. Un produit n'en a qu'un.
EFFET_AUCUN = "AUCUN"
EFFET_SAMEDI = "SAMEDI"
EFFET_SAISON = "SAISON"
EFFET_HAUSSE = "HAUSSE"
EFFET_TETE_DE_GONDOLE = "TETE_DE_GONDOLE"
EFFET_VITRINE = "VITRINE"
EFFET_RUPTURE_PASSEE = "RUPTURE_PASSEE"
EFFET_COMMANDE_OUBLIEE = "COMMANDE_OUBLIEE"
EFFET_LIVRAISONS_PERDUES = "LIVRAISONS_PERDUES"
EFFET_RUPTURE_EN_COURS = "RUPTURE_EN_COURS"
EFFET_RUPTURE_PAR_OUBLI = "RUPTURE_PAR_OUBLI"

# Réglages des effets.
MULTIPLICATEUR_SAMEDI = 2                 # deux fois plus de ventes le samedi
AMPLITUDE_SAISON = 0.8                    # été : +80 %, hiver : -80 %
JOUR_DU_PIC_DE_SAISON = 196               # mi-juillet
HAUSSE_PAR_MOIS = 0.02                    # +2 % chaque mois
MULTIPLICATEUR_TETE_DE_GONDOLE = 2.0
MULTIPLICATEUR_VITRINE = 1.5
# Tête de gondole : 2 semaines sur 8. Vitrine : 4 semaines sur 12.
DUREE_TETE_DE_GONDOLE_SEMAINES, CYCLE_TETE_DE_GONDOLE_SEMAINES = 2, 8
DUREE_VITRINE_SEMAINES, CYCLE_VITRINE_SEMAINES = 4, 12
# Première mise en avant après 4 semaines normales, pour pouvoir comparer avant et pendant.
SEMAINES_AVANT_LA_PREMIERE_MISE_EN_AVANT = 4

# Approvisionnement.
# Avec 4 semaines, un produit normal n'est jamais annoncé en risque de rupture.
SEMAINES_DE_STOCK = 4
LUNDI, SAMEDI, DIMANCHE = 0, 5, 6
CODE_LABORATOIRE_TEST = "FRN02"           # ce laboratoire livre en 3 jours
DELAI_LIVRAISON_JOURS = 3                 # commande le lundi, réception le jeudi
# Livraisons du laboratoire perdues, en semaines.
DUREE_RUPTURE_PASSEE_SEMAINES = 6         # au milieu de la période : 2 semaines de stock vide
DUREE_LIVRAISONS_PERDUES_SEMAINES = 3     # à la fin : il reste moins d'une semaine de stock
DUREE_RUPTURE_EN_COURS_SEMAINES = 5       # à la fin : stock déjà vide
MOTIF_RUPTURE_TEST = "Rupture test à date connue"

# La vérité terrain va plus loin que les données, pour vérifier les prévisions des 4 semaines à venir.
SEMAINES_APRES_LA_FIN = 5

PRIX_ACHAT_HT = 4.0
PRIX_VENTE_TTC = 10.0
TAUX_TVA = 20.0


@dataclass(frozen=True)
class ProduitTest:
    """Un produit test : ses ventes par jour ouvert, hors effet, et son seul effet."""
    ventes_par_jour: int
    effet: str
    categorie: str
    jours_de_stock_a_la_fin: int = 0      # seulement pour l'effet COMMANDE_OUBLIEE


# PH0000 : 20 produits, 5 pour chaque niveau de vente.
PRODUITS_FIXES = [ProduitTest(ventes_par_jour, EFFET_AUCUN, "Corps & hygiène")
                  for ventes_par_jour in (1, 2, 5, 10) for _numero in range(5)]

# PH9999 : 26 produits. Une catégorie par groupe, car la saison se calcule par catégorie.
PRODUITS_VARIABLES = [
    *[ProduitTest(ventes_par_jour, EFFET_SAMEDI, "Capillaire") for ventes_par_jour in (1, 2, 5, 10)],
    *[ProduitTest(ventes_par_jour, EFFET_SAISON, "Solaire") for ventes_par_jour in (5, 10, 20, 40)],
    *[ProduitTest(ventes_par_jour, EFFET_HAUSSE, "Compléments alimentaires") for ventes_par_jour in (10, 20, 50, 100)],
    *[ProduitTest(ventes_par_jour, EFFET_TETE_DE_GONDOLE, "Soins visage") for ventes_par_jour in (2, 5, 10, 20)],
    ProduitTest(10, EFFET_VITRINE, "Bébé"),
    ProduitTest(5, EFFET_RUPTURE_PASSEE, "Premiers soins"),
    # 4 produits en risque de rupture : 2 commandes oubliées (reste 1 ou 3 jours de vente), 2 laboratoires en rupture.
    ProduitTest(2, EFFET_COMMANDE_OUBLIEE, "Premiers soins", jours_de_stock_a_la_fin=1),
    ProduitTest(10, EFFET_COMMANDE_OUBLIEE, "Premiers soins", jours_de_stock_a_la_fin=3),
    ProduitTest(5, EFFET_LIVRAISONS_PERDUES, "Premiers soins"),
    ProduitTest(20, EFFET_LIVRAISONS_PERDUES, "Premiers soins"),
    # 4 produits en rupture, stock vide à la fin : 2 laboratoires en rupture, 2 commandes oubliées.
    # Pas plus de 4 ruptures de laboratoire en même temps, comme dans les autres pharmacies.
    ProduitTest(2, EFFET_RUPTURE_EN_COURS, "Premiers soins"),
    ProduitTest(5, EFFET_RUPTURE_EN_COURS, "Premiers soins"),
    ProduitTest(10, EFFET_RUPTURE_PAR_OUBLI, "Premiers soins"),
    ProduitTest(20, EFFET_RUPTURE_PAR_OUBLI, "Premiers soins"),
]
PRODUITS_PAR_PHARMACIE_TEST = {CODE_PHARMACIE_TEST_FIXE: PRODUITS_FIXES, CODE_PHARMACIE_TEST_VARIABLE: PRODUITS_VARIABLES}
NOMBRE_PRODUITS_TEST = sum(len(produits) for produits in PRODUITS_PAR_PHARMACIE_TEST.values())


# ----------------------------------------------------------------------
# Référentiels.
# ----------------------------------------------------------------------
def construire_produits_test(parametres: Parametres) -> pd.DataFrame:
    """Les produits des deux pharmacies test, avec les mêmes colonnes que le catalogue."""
    lignes = []
    for code_pharmacie, produits in PRODUITS_PAR_PHARMACIE_TEST.items():
        for produit in produits:
            numero = len(lignes)
            nom_effet = produit.effet.replace("_", " ").lower()
            lignes.append({
                "code_produit": code_produit(PREMIER_NUMERO_PRODUIT_TEST + numero),
                "categorie": produit.categorie, "taux_tva": TAUX_TVA, "marque": "Marque test",
                "libelle": f"Produit test {numero + 1:02d} effet {nom_effet} {produit.ventes_par_jour} par jour",
                "contenance": "1 unité", "prix_achat_ht": PRIX_ACHAT_HT, "prix_public_conseille_ttc": PRIX_VENTE_TTC,
                "unites_par_colis": 1, "code_laboratoire": CODE_LABORATOIRE_TEST,
                "ventes_moyennes_jour": float(produit.ventes_par_jour),
                "date_creation": parametres.date_debut - dt.timedelta(days=400)})
    produits_test = pd.DataFrame(lignes)
    # Codes EAN internes, placés après ceux du catalogue : jamais deux fois le même.
    debuts_ean = PREMIER_DEBUT_EAN_INTERNE + 10_000_000 + np.arange(len(produits_test))
    produits_test.insert(1, "code_ean13", calculer_ean13(debuts_ean))
    return produits_test


def positions_des_produits(code_pharmacie: str, position_premier_produit_test: int) -> np.ndarray:
    """Positions, dans le catalogue complet, des produits d'une pharmacie test."""
    debut = position_premier_produit_test
    for code, produits in PRODUITS_PAR_PHARMACIE_TEST.items():
        if code == code_pharmacie:
            return np.arange(debut, debut + len(produits))
        debut += len(produits)
    raise ValueError(f"{code_pharmacie} n'est pas une pharmacie test")


def construire_ruptures_test(produits_test: pd.DataFrame, parametres: Parametres, premier_numero: int) -> pd.DataFrame:
    """Ruptures du laboratoire, à des dates connues, pour les produits de PH9999 en rupture.

    Une rupture commence toujours un lundi. Si la période est trop courte pour elle, elle n'existe pas.
    """
    lundis = lundis_des_semaines_completes(parametres)
    lignes = []
    effets = [produit.effet for produits in PRODUITS_PAR_PHARMACIE_TEST.values() for produit in produits]
    for code, effet in zip(produits_test.code_produit, effets):
        if effet == EFFET_RUPTURE_PASSEE:
            rang_debut = len(lundis) // 2
            duree_semaines = DUREE_RUPTURE_PASSEE_SEMAINES
            # Il faut du temps avant et après la rupture.
            est_possible = len(lundis) >= 4 * duree_semaines
        elif effet in (EFFET_LIVRAISONS_PERDUES, EFFET_RUPTURE_EN_COURS):
            duree_semaines = (DUREE_LIVRAISONS_PERDUES_SEMAINES if effet == EFFET_LIVRAISONS_PERDUES
                              else DUREE_RUPTURE_EN_COURS_SEMAINES)
            rang_debut = len(lundis) - duree_semaines
            est_possible = rang_debut >= 1
        else:
            continue
        if not est_possible:
            continue
        date_debut = parametres.date_debut + dt.timedelta(days=lundis[rang_debut])
        # Les ruptures de fin de période durent jusqu'au dernier jour des données.
        date_fin = (date_debut + dt.timedelta(days=7 * duree_semaines - 1) if effet == EFFET_RUPTURE_PASSEE
                    else parametres.date_fin)
        lignes.append((f"RUP{premier_numero + len(lignes):05d}", code, CODE_LABORATOIRE_TEST, date_debut, date_fin,
                       MOTIF_RUPTURE_TEST))
    return pd.DataFrame(lignes, columns=["code_rupture", "code_produit", "code_fournisseur", "date_debut", "date_fin", "motif"])


def lundis_des_semaines_completes(parametres: Parametres) -> list[int]:
    """Numéros de jour des lundis dont la semaine finit avant la fin de la période."""
    return [lundi for lundi in numeros_des_lundis(parametres) if lundi + 6 < parametres.nombre_jours]


# ----------------------------------------------------------------------
# Demande des clients.
# ----------------------------------------------------------------------
def calculer_demande_normale(produits: list[ProduitTest], date_debut: dt.date, nombre_jours: int) -> np.ndarray:
    """Demande de chaque jour et de chaque produit, sans mise en avant : un tableau d'entiers (jours, produits).

    La saison et la hausse sont calculées une fois par semaine, le lundi. Dans une semaine, les jours sont égaux.
    """
    demande = np.zeros((nombre_jours, len(produits)), dtype=np.int64)
    for jour in range(nombre_jours):
        date = date_debut + dt.timedelta(days=jour)
        if date.weekday() == DIMANCHE:
            continue
        lundi = date - dt.timedelta(days=date.weekday())
        jours_depuis_le_pic = lundi.timetuple().tm_yday - JOUR_DU_PIC_DE_SAISON
        facteur_saison = 1 + AMPLITUDE_SAISON * np.cos(2 * np.pi * jours_depuis_le_pic / 365.25)
        mois_ecoules = max(0, 12 * (lundi.year - date_debut.year) + lundi.month - date_debut.month)
        facteur_hausse = (1 + HAUSSE_PAR_MOIS) ** mois_ecoules
        for rang, produit in enumerate(produits):
            facteur = 1.0
            if produit.effet == EFFET_SAMEDI and date.weekday() == SAMEDI:
                facteur = MULTIPLICATEUR_SAMEDI
            elif produit.effet == EFFET_SAISON:
                facteur = facteur_saison
            elif produit.effet == EFFET_HAUSSE:
                facteur = facteur_hausse
            demande[jour, rang] = round(produit.ventes_par_jour * facteur)
    return demande


def construire_planning(code_pharmacie: str, positions: np.ndarray, parametres: Parametres) -> PlanningPharmacie:
    """Mises en avant à dates fixes : un produit par emplacement, toujours le même."""
    planning = PlanningPharmacie()
    lundis = lundis_des_semaines_completes(parametres)
    numero_tete_de_gondole = 0
    for position, produit in zip(positions, PRODUITS_PAR_PHARMACIE_TEST[code_pharmacie]):
        if produit.effet == EFFET_TETE_DE_GONDOLE:
            numero_tete_de_gondole += 1
            code_emplacement = f"{code_pharmacie}-TG{numero_tete_de_gondole:02d}"
            duree_semaines, cycle_semaines = DUREE_TETE_DE_GONDOLE_SEMAINES, CYCLE_TETE_DE_GONDOLE_SEMAINES
            effet = MULTIPLICATEUR_TETE_DE_GONDOLE
            # Les têtes de gondole se suivent : une seule est occupée à la fois.
            decalage_semaines = (numero_tete_de_gondole - 1) * duree_semaines
        elif produit.effet == EFFET_VITRINE:
            code_emplacement = f"{code_pharmacie}-VIT01"
            duree_semaines, cycle_semaines = DUREE_VITRINE_SEMAINES, CYCLE_VITRINE_SEMAINES
            effet = MULTIPLICATEUR_VITRINE
            decalage_semaines = 0
        else:
            continue
        premiere_semaine = SEMAINES_AVANT_LA_PREMIERE_MISE_EN_AVANT + decalage_semaines
        for rang_semaine in range(premiere_semaine, len(lundis) - duree_semaines + 1, cycle_semaines):
            jour_debut = lundis[rang_semaine]
            planning.diffusions.append(Diffusion(
                code_emplacement=code_emplacement, type_emplacement=produit.effet, position_produit=int(position),
                jour_debut=jour_debut, jour_fin=jour_debut + 7 * duree_semaines - 1, nombre_semaines=duree_semaines,
                code_campagne="", effet_reel=effet))
    return planning


# ----------------------------------------------------------------------
# Simulation.
# ----------------------------------------------------------------------
def reduire_dernieres_commandes(quantite_commandee: np.ndarray, jour: int, stock: np.ndarray, demande: np.ndarray,
                                produits: list[ProduitTest], parametres: Parametres) -> np.ndarray:
    """Commande du lundi, corrigée pour les produits que la pharmacie oublie à la fin des données.

    COMMANDE_OUBLIEE : une dernière commande trop petite, 4 semaines avant la fin, puis plus rien.
                       Le dernier jour, il reste le nombre de jours de stock prévu.
    RUPTURE_PAR_OUBLI : aucune commande pendant les 4 dernières semaines. Le stock est vide à la fin.
    Aucune livraison n'est attendue.
    """
    lundis = lundis_des_semaines_completes(parametres)
    if len(lundis) <= SEMAINES_DE_STOCK or jour < lundis[-SEMAINES_DE_STOCK]:
        return quantite_commandee
    quantite_corrigee = quantite_commandee.copy()
    for rang, produit in enumerate(produits):
        if produit.effet == EFFET_RUPTURE_PAR_OUBLI:
            quantite_corrigee[rang] = 0
        if produit.effet != EFFET_COMMANDE_OUBLIEE:
            continue
        est_derniere_commande = jour == lundis[-SEMAINES_DE_STOCK]
        ventes_jusqu_a_la_fin = demande[jour:parametres.nombre_jours, rang].sum()
        stock_voulu_a_la_fin = produit.ventes_par_jour * produit.jours_de_stock_a_la_fin
        quantite_corrigee[rang] = (ventes_jusqu_a_la_fin + stock_voulu_a_la_fin - stock[rang]
                                   if est_derniere_commande else 0)
    return quantite_corrigee


def simuler_pharmacie_test(code_pharmacie: str, positions: np.ndarray, planning: PlanningPharmacie,
                           est_en_rupture: np.ndarray, rang_laboratoire: int, parametres: Parametres) -> ResultatPharmacie:
    """Simule une pharmacie test, jour par jour. Renvoie les mêmes tables que simuler_pharmacie.

    Chaque lundi, la commande = ventes prévues de la semaine + ce qui manque pour revenir au stock de départ.
    Sans rupture, il ne manque rien : la commande est donc égale aux ventes de la semaine.
    """
    nombre_jours = parametres.nombre_jours
    produits = PRODUITS_PAR_PHARMACIE_TEST[code_pharmacie]
    rang_du_produit = {int(position): rang for rang, position in enumerate(positions)}
    # 6 jours de plus : la dernière commande couvre une semaine entière.
    demande_normale = calculer_demande_normale(produits, parametres.date_debut, nombre_jours + 6)
    effet_des_diffusions = np.ones(demande_normale.shape)
    for diffusion in planning.diffusions:
        effet_des_diffusions[diffusion.jour_debut:diffusion.jour_fin + 1,
                             rang_du_produit[diffusion.position_produit]] = diffusion.effet_reel
    demande = np.rint(demande_normale * effet_des_diffusions).astype(np.int64)

    # Stock de départ : 4 semaines de la plus forte vente. Un samedi double compte dans la semaine.
    demande_par_semaine = np.array([demande[jour:jour + 7].sum(axis=0) for jour in range(nombre_jours)])
    stock_de_depart = SEMAINES_DE_STOCK * demande_par_semaine.max(axis=0)
    stock = stock_de_depart.copy()
    quantite_a_recevoir = np.zeros((nombre_jours + DELAI_LIVRAISON_JOURS, len(produits)), dtype=np.int64)
    ventes = np.zeros((nombre_jours, len(produits)), dtype=np.int64)
    lignes_commandes = []
    resultat = ResultatPharmacie(stock_initial=stock_de_depart.copy(), stock_cible_initial=stock_de_depart.copy(),
                                 code_fournisseur_habituel=np.full(len(produits), rang_laboratoire))

    for jour in range(nombre_jours):
        date = parametres.date_debut + dt.timedelta(days=jour)
        # 1) Commande du lundi, avant les ventes du jour. Toute commande précédente est déjà arrivée.
        if date.weekday() == LUNDI:
            quantite_commandee = demande[jour:jour + 7].sum(axis=0) + stock_de_depart - stock
            quantite_commandee = reduire_dernieres_commandes(quantite_commandee, jour, stock, demande, produits, parametres)
            quantite_livree = np.where(est_en_rupture[jour], 0, quantite_commandee)
            quantite_a_recevoir[jour + DELAI_LIVRAISON_JOURS] = quantite_livree
            lignes_du_lundi = pd.DataFrame({
                "jour": jour, "rang_produit": np.arange(len(produits)), "rang_fournisseur": rang_laboratoire,
                "quantite_commandee": quantite_commandee, "unites_gratuites_prevues": 0,
                "quantite_livree": quantite_livree, "unites_gratuites_livrees": 0,
                "jour_livraison": jour + DELAI_LIVRAISON_JOURS,
                "statut": np.where(est_en_rupture[jour], STATUT_RUPTURE, STATUT_COMPLETE)})
            # Un produit oublié n'a pas de ligne de commande.
            lignes_commandes.append(lignes_du_lundi[lignes_du_lundi.quantite_commandee > 0])
        # 2) Réception du jeudi, puis ventes, limitées au stock.
        stock += quantite_a_recevoir[jour]
        ventes[jour] = np.minimum(demande[jour], stock)
        stock -= ventes[jour]
        # 3) Inventaire de fin de mois.
        est_fin_de_mois = (date + dt.timedelta(days=1)).day == 1
        if est_fin_de_mois or jour == nombre_jours - 1:
            resultat.inventaires.append((jour, stock.copy()))
            premier_jour_du_mois = max(0, jour - date.day + 1)
            demande_du_mois = demande[premier_jour_du_mois:jour + 1].sum(axis=0)
            ventes_du_mois = ventes[premier_jour_du_mois:jour + 1].sum(axis=0)
            resultat.demande_perdue_par_mois.append((jour, demande_du_mois - ventes_du_mois))

    demande_perdue = demande[:nombre_jours] - ventes
    resultat.ventes = lignes_non_nulles(ventes)
    resultat.ventes.insert(2, "nombre_lignes", resultat.ventes.quantite)     # une unité par ligne
    resultat.manquants = lignes_non_nulles(demande_perdue)
    resultat.demarque = pd.DataFrame(columns=["jour", "rang_produit", "quantite", "motif"])
    resultat.dotations = pd.DataFrame(columns=["jour", "rang_produit", "quantite", "code_campagne"])
    resultat.commandes = (pd.concat(lignes_commandes, ignore_index=True) if lignes_commandes
                          else pd.DataFrame())
    resultat.verite_diffusions = mesurer_diffusions(planning, rang_du_produit, demande_normale[:nombre_jours],
                                                    effet_des_diffusions[:nombre_jours], ventes, demande_perdue,
                                                    nombre_jours)
    return resultat


def lignes_non_nulles(quantites: np.ndarray) -> pd.DataFrame:
    """Transforme un tableau (jours, produits) en lignes, sans les zéros."""
    jours, rangs_produits = np.nonzero(quantites)
    return pd.DataFrame({"jour": jours, "rang_produit": rangs_produits, "quantite": quantites[jours, rangs_produits]})


# ----------------------------------------------------------------------
# Vérité terrain : la demande exacte, semaine par semaine.
# ----------------------------------------------------------------------
def construire_demande_attendue(code_pharmacie: str, codes_produits: np.ndarray, planning: PlanningPharmacie,
                                positions: np.ndarray, parametres: Parametres) -> pd.DataFrame:
    """Demande de chaque semaine entière, et des semaines qui suivent la fin des données.

    Après la fin des données, aucune mise en avant n'est prévue.
    """
    produits = PRODUITS_PAR_PHARMACIE_TEST[code_pharmacie]
    premier_lundi = (7 - parametres.date_debut.weekday()) % 7
    lundis = range(premier_lundi, parametres.nombre_jours + 7 * SEMAINES_APRES_LA_FIN, 7)
    demande = calculer_demande_normale(produits, parametres.date_debut, lundis[-1] + 7).astype(float)
    rang_du_produit = {int(position): rang for rang, position in enumerate(positions)}
    for diffusion in planning.diffusions:
        demande[diffusion.jour_debut:diffusion.jour_fin + 1,
                rang_du_produit[diffusion.position_produit]] *= diffusion.effet_reel
    morceaux = [pd.DataFrame({
        "code_pharmacie": code_pharmacie, "code_produit": codes_produits, "effet": [produit.effet for produit in produits],
        "semaine": parametres.date_debut + dt.timedelta(days=lundi),
        "quantite_attendue": np.rint(demande[lundi:lundi + 7].sum(axis=0)).astype(np.int64)}) for lundi in lundis]
    return pd.concat(morceaux, ignore_index=True)
