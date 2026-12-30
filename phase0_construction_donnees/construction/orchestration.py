"""Enchaînement de la construction : référentiels, mises en avant, simulation, fichiers."""
from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from . import referentiels
from .calendrier import construire_calendrier
from .ecriture import EcrivainCsv
from .mises_en_avant import PlanningPharmacie, construire_campagnes, planning_pharmacie
from .parametres import CODE_PHARMACIE_TEST_FIXE, CODE_PHARMACIE_TEST_VARIABLE, Parametres
from .pharmacies_controle import (construire_demande_attendue, construire_planning, construire_produits_test,
                                  construire_ruptures_test, positions_des_produits, simuler_pharmacie_test)
from .simulation import (MARGE_LIVRAISON_JOURS, STATUT_PARTIELLE, STATUT_RUPTURE, ProduitsPharmacie,
                         ResultatPharmacie, simuler_pharmacie)
from .tickets import construire_tickets

# Le grossiste facture un peu plus cher que le laboratoire.
SURCOUT_GROSSISTE = 1.05
# Compteurs affichés à la fin et notés dans le manifeste.
NOMS_TOTAUX = ("tickets", "lignes_tickets", "lignes_commande", "diffusions", "manquants")
# Nombre maximum de processus : la limite de Python sous Windows. Au-delà, le disque devient de toute façon le frein.
NOMBRE_PROCESSUS_MAXIMUM = 61
# Colonnes et types de la table des diffusions (utiles quand elle est vide).
COLONNES_DIFFUSIONS = {
    "code_diffusion": pl.String, "code_pharmacie": pl.String, "code_emplacement": pl.String,
    "type_emplacement": pl.String, "code_produit": pl.String, "date_debut": pl.Date, "date_fin": pl.Date,
    "nombre_semaines": pl.Int64, "code_campagne": pl.String}


@dataclass
class ContexteCommun:
    """Tout ce qui est commun aux pharmacies : référentiels, calendrier, ruptures, générateurs aléatoires."""
    parametres: Parametres
    calendrier: pl.DataFrame
    produits: pl.DataFrame
    pharmacies: pl.DataFrame
    emplacements: pl.DataFrame
    assortiments: list
    campagnes: pl.DataFrame
    annees: list
    codes_laboratoires: list
    delai_par_laboratoire: np.ndarray
    rang_laboratoire: np.ndarray
    quantite_palier: np.ndarray
    unites_gratuites_par_palier: np.ndarray
    ruptures: pl.DataFrame                 # ruptures fournisseur du catalogue
    rupture_jour_debut: np.ndarray         # jour de début de chaque rupture (0 = premier jour)
    rupture_jour_fin: np.ndarray
    rupture_position_produit: np.ndarray   # position du produit dans le catalogue
    codes_produits: np.ndarray
    prix_achat_ht: np.ndarray
    generateurs_pharmacies: list
    generateurs_tarifs: list
    generateurs_ruptures: list


def creer_generateurs_aleatoires(graine: int, nombre: int) -> list[np.random.Generator]:
    """Crée des générateurs indépendants à partir d'une seule graine (résultats reproductibles)."""
    return [np.random.default_rng(graine_fille) for graine_fille in np.random.SeedSequence(graine).spawn(nombre)]


def construire_jeu_de_donnees(parametres: Parametres, dossier_sortie: Path, afficher=print,
                             nombre_processus: int = 1) -> dict:
    """Construit tout le jeu de données et renvoie un résumé.

    nombre_processus : nombre de pharmacies simulées en même temps (1 = une après l'autre).
    Le jeu obtenu est le même, quel que soit ce nombre.
    """
    if not 1 <= nombre_processus <= NOMBRE_PROCESSUS_MAXIMUM:
        raise ValueError(f"nombre_processus doit être entre 1 et {NOMBRE_PROCESSUS_MAXIMUM}")
    heure_depart = time.time()
    ecrivain = EcrivainCsv(dossier_sortie)
    nombre_jours = parametres.nombre_jours

    # ------------------------------------------------------------------
    # 1) Calendrier et référentiels.
    # ------------------------------------------------------------------
    calendrier = construire_calendrier(parametres.date_debut, nombre_jours + MARGE_LIVRAISON_JOURS)
    dates = calendrier["date"]
    alea_referentiels, alea_campagnes = creer_generateurs_aleatoires(parametres.graine_aleatoire, 2)
    fournisseurs = referentiels.construire_fournisseurs()
    produits = referentiels.construire_produits(parametres, alea_referentiels)
    pharmacies = referentiels.construire_pharmacies(parametres, alea_referentiels)
    emplacements = referentiels.construire_emplacements(pharmacies)
    # Un tirage par pharmacie, sauf la seconde pharmacie test. Celui de PH0000 est remplacé plus bas :
    # il est gardé pour que les autres pharmacies aient toujours les mêmes données.
    nombre_tirages = parametres.nombre_pharmacies + (1 if parametres.avec_pharmacie_test else 0)
    assortiments = referentiels.choisir_assortiments(pharmacies["taille"].to_list()[:nombre_tirages], produits, parametres,
                                                    alea_referentiels)
    conditions = referentiels.construire_conditions_unites_gratuites(produits, parametres, alea_referentiels)
    ruptures = referentiels.construire_ruptures_fournisseurs(produits, parametres, alea_referentiels)
    annees = sorted({date.year for date in dates[:nombre_jours]})
    campagnes = construire_campagnes(produits, parametres, alea_campagnes)
    if parametres.avec_pharmacie_test:
        # Produits et ruptures des pharmacies test : ajoutés après tous les tirages au hasard.
        produits_test = construire_produits_test(parametres)
        ruptures_test = construire_ruptures_test(produits_test, parametres, premier_numero=len(ruptures) + 1)
        premiere_position = len(produits)
        assortiments[0] = positions_des_produits(CODE_PHARMACIE_TEST_FIXE, premiere_position)
        assortiments.append(positions_des_produits(CODE_PHARMACIE_TEST_VARIABLE, premiere_position))
        produits = pl.concat([produits, produits_test])
        ruptures = pl.concat([ruptures, ruptures_test])
    afficher(f"Référentiels : {len(pharmacies)} pharmacies, {len(produits)} produits, {len(campagnes)} campagnes")

    ecrivain.ecrire("referentiels", "fournisseurs", fournisseurs)
    ecrivain.ecrire("referentiels", "produits", produits)
    ecrivain.ecrire("referentiels", "pharmacies", pharmacies)
    ecrivain.ecrire("referentiels", "emplacements", emplacements)
    ecrivain.ecrire("referentiels", "conditions_unites_gratuites", conditions)
    ecrivain.ecrire("achats", "ruptures_fournisseurs", ruptures)
    ecrivain.ecrire("marketing", "campagnes", campagnes)

    # ------------------------------------------------------------------
    # 2) Tableaux communs à toutes les pharmacies.
    # ------------------------------------------------------------------
    codes_laboratoires = [code for code, _nom, _delai, _marques in referentiels.LABORATOIRES]
    delai_par_laboratoire = np.array([delai for _code, _nom, delai, _marques in referentiels.LABORATOIRES])
    rang_du_laboratoire = {code: rang for rang, code in enumerate(codes_laboratoires)}
    rang_laboratoire = produits["code_laboratoire"].replace_strict(rang_du_laboratoire, return_dtype=pl.Int64).to_numpy()
    offres = produits.select("code_produit").join(conditions, on="code_produit", how="left", maintain_order="left")
    quantite_palier = offres["quantite_palier"].fill_null(0).to_numpy()
    unites_gratuites_par_palier = offres["unites_gratuites_par_palier"].fill_null(0).to_numpy()
    # Ruptures : jours de début et de fin, et position du produit dans le catalogue.
    # Chaque pharmacie choisira ensuite celles qu'elle subit (au plus 4 en même temps).
    position_du_code = {code: position for position, code in enumerate(produits["code_produit"])}
    rupture_jour_debut = np.array([(date - parametres.date_debut).days for date in ruptures["date_debut"]], dtype=np.int64)
    rupture_jour_fin = np.array([(date - parametres.date_debut).days for date in ruptures["date_fin"]], dtype=np.int64)
    rupture_position_produit = np.array([position_du_code[code] for code in ruptures["code_produit"]], dtype=np.int64)
    codes_produits = produits["code_produit"].to_numpy()
    prix_achat_ht = produits["prix_achat_ht"].to_numpy()

    # ------------------------------------------------------------------
    # 3) Simulation des pharmacies : une après l'autre, ou plusieurs à la fois.
    # ------------------------------------------------------------------
    contexte = ContexteCommun(
        parametres=parametres, calendrier=calendrier, produits=produits, pharmacies=pharmacies,
        emplacements=emplacements, assortiments=assortiments, campagnes=campagnes, annees=annees,
        codes_laboratoires=codes_laboratoires, delai_par_laboratoire=delai_par_laboratoire,
        rang_laboratoire=rang_laboratoire, quantite_palier=quantite_palier,
        unites_gratuites_par_palier=unites_gratuites_par_palier, ruptures=ruptures,
        rupture_jour_debut=rupture_jour_debut, rupture_jour_fin=rupture_jour_fin,
        rupture_position_produit=rupture_position_produit,
        codes_produits=codes_produits, prix_achat_ht=prix_achat_ht,
        generateurs_pharmacies=creer_generateurs_aleatoires(parametres.graine_aleatoire + 1, len(pharmacies)),
        generateurs_tarifs=creer_generateurs_aleatoires(parametres.graine_aleatoire + 2, len(pharmacies)),
        generateurs_ruptures=creer_generateurs_aleatoires(parametres.graine_aleatoire + 3, len(pharmacies)))
    totaux = {nom: 0 for nom in NOMS_TOTAUX}
    for totaux_pharmacie, message in simuler_toutes_les_pharmacies(contexte, ecrivain, nombre_processus):
        for nom in NOMS_TOTAUX:
            totaux[nom] += totaux_pharmacie[nom]
        afficher(message)

    resume = {
        "parametres": {nom: str(valeur) for nom, valeur in vars(parametres).items()},
        "totaux": totaux,
        "fichiers": ecrivain.fichiers_ecrits,
        "duree_secondes": round(time.time() - heure_depart, 1),
    }
    (Path(dossier_sortie) / "manifeste.json").write_text(json.dumps(resume, ensure_ascii=False, indent=2), encoding="utf-8")
    return resume


def marquer_jours_en_rupture(contexte: ContexteCommun, positions: np.ndarray, ruptures_subies: np.ndarray) -> np.ndarray:
    """Tableau (jours, produits) à True quand le laboratoire ne livre pas."""
    rang_dans_assortiment = {int(position): rang for rang, position in enumerate(positions)}
    est_en_rupture = np.zeros((contexte.parametres.nombre_jours, len(positions)), dtype=bool)
    for numero in ruptures_subies:
        rang = rang_dans_assortiment[int(contexte.rupture_position_produit[numero])]
        est_en_rupture[contexte.rupture_jour_debut[numero]:contexte.rupture_jour_fin[numero] + 1, rang] = True
    return est_en_rupture


def simuler_pour_controle(contexte: ContexteCommun, code_pharmacie: str,
                          positions: np.ndarray) -> tuple[PlanningPharmacie, np.ndarray, ResultatPharmacie]:
    """Pharmacie test : aucun hasard. Elle subit toutes les ruptures prévues pour ses produits."""
    planning = construire_planning(code_pharmacie, positions, contexte.parametres)
    ruptures_subies = np.flatnonzero(np.isin(contexte.rupture_position_produit, positions))
    est_en_rupture = marquer_jours_en_rupture(contexte, positions, ruptures_subies)
    # Tous les produits test viennent du même laboratoire.
    rang_laboratoire = int(contexte.rang_laboratoire[positions[0]])
    resultat = simuler_pharmacie_test(code_pharmacie, positions, planning, est_en_rupture, rang_laboratoire,
                                      contexte.parametres)
    return planning, ruptures_subies, resultat


def simuler_au_hasard(contexte: ContexteCommun, numero_pharmacie: int, pharmacie: dict,
                      positions: np.ndarray) -> tuple[PlanningPharmacie, np.ndarray, ResultatPharmacie]:
    """Pharmacie réaliste : planning, ruptures et ventes tirés au hasard."""
    aleatoire = contexte.generateurs_pharmacies[numero_pharmacie]
    nombre_jours = contexte.parametres.nombre_jours
    emplacements = contexte.emplacements.filter(pl.col("code_pharmacie") == pharmacie["code_pharmacie"])
    planning = planning_pharmacie(pharmacie["taille"], emplacements, positions, contexte.produits, contexte.campagnes,
                                  contexte.parametres, aleatoire)
    # Ruptures subies par cette pharmacie : son plafond de ruptures en même temps est tiré dans la fourchette.
    minimum_simultane, maximum_simultane = contexte.parametres.ruptures_simultanees_par_pharmacie
    plafond_ruptures = int(contexte.generateurs_ruptures[numero_pharmacie].integers(minimum_simultane, maximum_simultane + 1))
    ruptures_subies = referentiels.choisir_ruptures_subies(
        contexte.rupture_jour_debut, contexte.rupture_jour_fin, contexte.rupture_position_produit, positions, nombre_jours,
        maximum_simultane=plafond_ruptures)
    est_en_rupture = marquer_jours_en_rupture(contexte, positions, ruptures_subies)
    produits_pharmacie = ProduitsPharmacie(
        ventes_moyennes_jour=contexte.produits["ventes_moyennes_jour"].to_numpy()[positions],
        categories=contexte.produits["categorie"].to_numpy()[positions],
        unites_par_colis=contexte.produits["unites_par_colis"].to_numpy()[positions],
        rang_laboratoire=contexte.rang_laboratoire[positions],
        delai_laboratoire_jours=contexte.delai_par_laboratoire[contexte.rang_laboratoire[positions]],
        quantite_palier=contexte.quantite_palier[positions],
        unites_gratuites_par_palier=contexte.unites_gratuites_par_palier[positions],
        est_en_rupture=est_en_rupture,
    )
    resultat = simuler_pharmacie(produits_pharmacie, pharmacie["facteur_volume"], pharmacie["taille"], planning, positions,
                                 contexte.calendrier, nombre_jours, len(contexte.codes_laboratoires), aleatoire,
                                 contexte.parametres.plafond_unites_par_produit)
    return planning, ruptures_subies, resultat


def simuler_une_pharmacie(contexte: ContexteCommun, numero_pharmacie: int, ecrivain: EcrivainCsv) -> tuple[dict, str]:
    """Simule une pharmacie et écrit ses fichiers. Renvoie ses totaux et un message de suivi."""
    pharmacie = contexte.pharmacies.row(numero_pharmacie, named=True)
    positions = contexte.assortiments[numero_pharmacie]
    aleatoire = contexte.generateurs_pharmacies[numero_pharmacie]
    nombre_jours = contexte.parametres.nombre_jours
    dates = contexte.calendrier["date"]
    codes_laboratoires = contexte.codes_laboratoires
    codes_produits = contexte.codes_produits
    totaux_pharmacie = {nom: 0 for nom in NOMS_TOTAUX}
    if pharmacie["est_pharmacie_test"]:
        planning, ruptures_subies, resultat = simuler_pour_controle(contexte, pharmacie["code_pharmacie"], positions)
    else:
        planning, ruptures_subies, resultat = simuler_au_hasard(contexte, numero_pharmacie, pharmacie, positions)
    codes_assortiment = codes_produits[positions]
    code_pharmacie = pharmacie["code_pharmacie"]

    # Assortiment de la pharmacie.
    fournisseur_habituel = np.where(resultat.code_fournisseur_habituel >= 0,
                                    np.array(codes_laboratoires)[np.maximum(resultat.code_fournisseur_habituel, 0)],
                                    pharmacie["code_grossiste_principal"])
    ecrivain.ecrire("referentiels", "assortiment", pl.DataFrame({
        "code_pharmacie": code_pharmacie, "code_produit": codes_assortiment,
        "code_fournisseur_habituel": fournisseur_habituel, "stock_cible_initial": resultat.stock_cible_initial}))

    # Ventes : tickets et lignes, un fichier par mois.
    tarifs_pharmacie = referentiels.construire_tarifs_pharmacie(pharmacie, contexte.produits, positions, contexte.annees,
                                                                 contexte.generateurs_tarifs[numero_pharmacie])
    ecrivain.ecrire("referentiels", "tarifs_vente", tarifs_pharmacie)
    # Les tarifs de chaque année sont dans l'ordre de l'assortiment.
    prix_par_annee = {annee: tarifs_pharmacie.filter(pl.col("annee") == annee)["prix_vente_ttc"].to_numpy()
                      for annee in contexte.annees}
    tickets, lignes_tickets = construire_tickets(resultat.ventes, code_pharmacie, codes_assortiment, prix_par_annee,
                                                 dates, pharmacie["est_pharmacie_test"], aleatoire)
    ecrivain.ecrire_par_mois("ventes", "tickets", tickets, "date_vente")
    ecrivain.ecrire_par_mois("ventes", "lignes_tickets", lignes_tickets.with_columns(code_pharmacie=pl.lit(code_pharmacie)),
                             "date_vente")
    # Manquants : demandes non servies notées au comptoir, un fichier par mois.
    manquants = resultat.manquants
    ecrivain.ecrire_par_mois("ventes", "manquants", pl.DataFrame({
        "code_pharmacie": code_pharmacie,
        "date_manquant": dates[manquants["jour"]],
        "code_produit": codes_assortiment[manquants["rang_produit"].to_numpy()],
        "quantite_non_servie": manquants["quantite"]}), "date_manquant")
    totaux_pharmacie["tickets"] += len(tickets)
    totaux_pharmacie["lignes_tickets"] += len(lignes_tickets)
    totaux_pharmacie["manquants"] += len(manquants)

    # Achats : commandes, lignes de commande, réceptions.
    ecrire_achats(ecrivain, resultat.commandes, code_pharmacie, pharmacie["code_grossiste_principal"], codes_laboratoires,
                  codes_assortiment, contexte.prix_achat_ht[positions], dates, nombre_jours)
    totaux_pharmacie["lignes_commande"] += len(resultat.commandes)

    # Stock : stock initial, inventaires de fin de mois, démarque, dotations.
    ecrivain.ecrire("stock", "stock_initial", pl.DataFrame({
        "code_pharmacie": code_pharmacie, "code_produit": codes_assortiment,
        "date_stock": contexte.parametres.date_debut, "quantite_en_stock": resultat.stock_initial}))
    for jour, stock in resultat.inventaires:
        ecrivain.ecrire_par_mois("stock", "inventaires", pl.DataFrame({
            "code_pharmacie": code_pharmacie, "code_produit": codes_assortiment,
            "date_inventaire": dates[jour], "quantite_en_stock": stock}), "date_inventaire")
    demarque = resultat.demarque
    ecrivain.ecrire("stock", "demarque", pl.DataFrame({
        "code_pharmacie": code_pharmacie, "date_demarque": dates[demarque["jour"]],
        "code_produit": codes_assortiment[demarque["rang_produit"].to_numpy()],
        "quantite": demarque["quantite"], "motif": demarque["motif"]}))
    dotations = resultat.dotations
    ecrivain.ecrire("stock", "dotations_gratuites", pl.DataFrame({
        "code_pharmacie": code_pharmacie, "date_reception": dates[dotations["jour"]],
        "code_produit": codes_assortiment[dotations["rang_produit"].to_numpy()],
        "quantite": dotations["quantite"], "code_campagne": dotations["code_campagne"]}))

    # Mises en avant : ce que voit la pharmacie, puis la vérité terrain à part.
    diffusions = pl.DataFrame([{
        "code_diffusion": f"DIF-{code_pharmacie}-{numero + 1:05d}", "code_pharmacie": code_pharmacie,
        "code_emplacement": diffusion.code_emplacement, "type_emplacement": diffusion.type_emplacement,
        "code_produit": codes_produits[diffusion.position_produit], "date_debut": dates[diffusion.jour_debut],
        "date_fin": dates[diffusion.jour_fin], "nombre_semaines": diffusion.nombre_semaines,
        "code_campagne": diffusion.code_campagne} for numero, diffusion in enumerate(planning.diffusions)],
        schema=COLONNES_DIFFUSIONS)     # PH0000 n'a aucune diffusion
    ecrivain.ecrire("marketing", "diffusions", diffusions)
    if len(diffusions):
        verite = resultat.verite_diffusions.select(
            diffusions["code_diffusion"],
            pl.Series("effet_reel", [diffusion.effet_reel for diffusion in planning.diffusions], dtype=pl.Float64),
            pl.all())
        ecrivain.ecrire("_verite_terrain", "effet_reel_diffusions", verite)
    totaux_pharmacie["diffusions"] += len(diffusions)
    ecrivain.ecrire("_verite_terrain", "ruptures_subies", contexte.ruptures[ruptures_subies].select(
        pl.lit(code_pharmacie).alias("code_pharmacie"), "code_rupture", "code_produit", "date_debut", "date_fin"))
    for jour, quantite_perdue in resultat.demande_perdue_par_mois:
        avec_perte = quantite_perdue > 0
        ecrivain.ecrire("_verite_terrain", "demande_perdue_par_mois", pl.DataFrame({
            "code_pharmacie": code_pharmacie, "mois": f"{dates[jour]:%Y-%m}",
            "code_produit": codes_assortiment[avec_perte], "quantite_perdue": quantite_perdue[avec_perte]}))
    if pharmacie["est_pharmacie_test"]:
        # Demande exacte de chaque semaine, y compris après la fin des données : sert à noter les prévisions.
        ecrivain.ecrire("_verite_terrain", "demande_attendue_pharmacies_test", construire_demande_attendue(
            code_pharmacie, codes_assortiment, planning, positions, contexte.parametres))
    message = f"  {code_pharmacie} : {len(tickets)} tickets, {len(resultat.commandes)} lignes de commande"
    return totaux_pharmacie, message



def ecrire_achats(ecrivain: EcrivainCsv, commandes: pl.DataFrame, code_pharmacie: str, code_grossiste: str,
                  codes_laboratoires: list[str], codes_assortiment: np.ndarray, prix_achat_ht: np.ndarray,
                  dates: pl.Series, nombre_jours: int) -> None:
    """Transforme les commandes simulées en trois fichiers : en-têtes, lignes de commande, lignes de réception."""
    if commandes.is_empty():
        return
    rang_fournisseur = commandes["rang_fournisseur"].to_numpy()
    rang_produit = commandes["rang_produit"].to_numpy()
    est_grossiste = rang_fournisseur < 0
    prix = prix_achat_ht[rang_produit]
    commandes = commandes.with_columns(
        code_fournisseur=np.where(est_grossiste, code_grossiste,
                                  np.array(codes_laboratoires)[np.maximum(rang_fournisseur, 0)]),
        date_commande=dates[commandes["jour"]],
        date_livraison_prevue=dates[commandes["jour_livraison"]],
        code_produit=pl.Series(codes_assortiment[rang_produit], dtype=pl.String),
        prix_achat_ht=np.round(np.where(est_grossiste, prix * SURCOUT_GROSSISTE, prix), 2))
    # Une commande = une pharmacie + un fournisseur + un jour.
    commandes = commandes.with_columns(
        code_commande=pl.format("CMD-{}-{}-{}", pl.lit(code_pharmacie), pl.col("date_commande").dt.strftime("%Y%m%d"),
                                pl.col("code_fournisseur"))
    ).sort("code_commande", "code_produit").with_columns(
        numero_ligne=pl.int_range(1, pl.len() + 1).over("code_commande"))

    entetes = commandes.group_by("code_commande").agg(
        pl.lit(code_pharmacie).alias("code_pharmacie"), pl.col("code_fournisseur").first(),
        pl.col("date_commande").first(), pl.col("date_livraison_prevue").first(),
        nombre_lignes=pl.len()).sort("code_commande")
    ecrivain.ecrire_par_mois("achats", "commandes", entetes, "date_commande")
    ecrivain.ecrire_par_mois("achats", "lignes_commande", commandes.select(
        "code_commande", "numero_ligne", "code_produit", "quantite_commandee", "unites_gratuites_prevues",
        "prix_achat_ht", "date_commande"), "date_commande")

    # Réceptions : seulement pour les livraisons arrivées avant la fin de la période.
    motif_selon_statut = {STATUT_RUPTURE: "RUPTURE_FOURNISSEUR", STATUT_PARTIELLE: "LIVRAISON_PARTIELLE"}
    receptions = commandes.filter(pl.col("jour_livraison") < nombre_jours).select(
        "code_commande", "numero_ligne", "code_produit",
        date_reception="date_livraison_prevue", quantite_recue="quantite_livree",
        unites_gratuites_recues="unites_gratuites_livrees",
        motif_ecart=pl.col("statut").replace_strict(motif_selon_statut, default="", return_dtype=pl.String),
        code_pharmacie=pl.lit(code_pharmacie))
    ecrivain.ecrire_par_mois("achats", "lignes_reception", receptions, "date_reception")


# ----------------------------------------------------------------------
# Simulation en parallèle.
# Chaque processus simule une pharmacie dans un dossier temporaire.
# Le processus principal recopie ensuite ses fichiers, dans l'ordre des pharmacies.
# Ainsi, les fichiers finaux sont les mêmes qu'avec un seul processus.
# ----------------------------------------------------------------------
contexte_du_processus: ContexteCommun | None = None


def preparer_processus(contexte: ContexteCommun) -> None:
    """Appelé une fois au démarrage de chaque processus : garde le contexte commun en mémoire."""
    global contexte_du_processus
    contexte_du_processus = contexte


def simuler_dans_un_dossier(numero_pharmacie: int, dossier_pharmacie: Path) -> tuple[dict, str, EcrivainCsv]:
    """Simule une pharmacie dans son propre dossier (exécuté dans un processus à part)."""
    ecrivain_pharmacie = EcrivainCsv(dossier_pharmacie)
    totaux_pharmacie, message = simuler_une_pharmacie(contexte_du_processus, numero_pharmacie, ecrivain_pharmacie)
    return totaux_pharmacie, message, ecrivain_pharmacie


@contextmanager
def un_coeur_par_processus():
    """Les processus lancés ici n'utilisent qu'un cœur pour Polars : ils se partagent déjà les cœurs."""
    ancienne_valeur = os.environ.get("POLARS_MAX_THREADS")
    os.environ["POLARS_MAX_THREADS"] = "1"
    try:
        yield
    finally:
        if ancienne_valeur is None:
            del os.environ["POLARS_MAX_THREADS"]
        else:
            os.environ["POLARS_MAX_THREADS"] = ancienne_valeur


def simuler_toutes_les_pharmacies(contexte: ContexteCommun, ecrivain: EcrivainCsv, nombre_processus: int):
    """Simule les pharmacies dans l'ordre et renvoie, pour chacune, ses totaux et son message."""
    nombre_pharmacies = len(contexte.pharmacies)
    if nombre_processus == 1:
        for numero_pharmacie in range(nombre_pharmacies):
            yield simuler_une_pharmacie(contexte, numero_pharmacie, ecrivain)
        return
    # Dossier temporaire dans le dossier de sortie (même disque), supprimé à la fin, même en cas d'erreur.
    with tempfile.TemporaryDirectory(prefix="_temporaire_", dir=ecrivain.dossier_sortie) as dossier_temporaire, \
            un_coeur_par_processus(), \
            ProcessPoolExecutor(max_workers=nombre_processus, mp_context=multiprocessing.get_context("spawn"),
                                initializer=preparer_processus, initargs=(contexte,)) as processus:
        # Mode « spawn » : des processus Python neufs. Polars peut se bloquer dans un processus copié (« fork »).
        # On lance au plus 2 pharmacies d'avance par processus, pour limiter la place prise sur le disque.
        en_cours = deque()
        prochaine_pharmacie = 0
        while prochaine_pharmacie < nombre_pharmacies or en_cours:
            while prochaine_pharmacie < nombre_pharmacies and len(en_cours) < 2 * nombre_processus:
                dossier_pharmacie = Path(dossier_temporaire) / f"pharmacie_{prochaine_pharmacie:05d}"
                en_cours.append(processus.submit(simuler_dans_un_dossier, prochaine_pharmacie, dossier_pharmacie))
                prochaine_pharmacie += 1
            # On attend la plus ancienne pharmacie lancée : l'ordre des fichiers est ainsi respecté.
            totaux_pharmacie, message, ecrivain_pharmacie = en_cours.popleft().result()
            ecrivain.regrouper(ecrivain_pharmacie)
            shutil.rmtree(ecrivain_pharmacie.dossier_sortie)
            yield totaux_pharmacie, message
