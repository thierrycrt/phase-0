#!/usr/bin/env python3
"""Contrôle de cohérence d'un jeu construit par la phase 0.

Le script relit uniquement les fichiers CSV : il ne réutilise pas le code de la simulation.
Code retour : 0 si tout est cohérent, 1 sinon, 2 si le jeu contient des erreurs injectées, 3 s'il est trop gros.

Exemple :
    python phase0_construction_donnees/controler_coherence.py --donnees data/brut
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

# Types imposés : ces colonnes peuvent être vides, et Polars ne pourrait pas deviner leur type.
TYPES_IMPOSES = {"code_campagne": pl.String, "motif_ecart": pl.String, "quantite": pl.Int64,
                 "quantite_non_servie": pl.Int64, "quantite_perdue": pl.Int64, "quantite_recue": pl.Int64,
                 "unites_gratuites_recues": pl.Int64, "quantite_commandee": pl.Int64}
CLE_PRODUIT = ["code_pharmacie", "code_produit"]
DIMANCHE = 7          # Polars compte les jours de 1 (lundi) à 7 (dimanche)


def lire(dossier: Path, sous_dossier: str, motif: str) -> pl.DataFrame:
    """Lit et assemble tous les fichiers sous_dossier/motif (exemple : ventes/tickets_*.csv)."""
    fichiers = sorted((dossier / sous_dossier).glob(motif))
    if not fichiers:
        return pl.DataFrame()
    # Le type de chaque colonne est deviné sur le fichier entier, pas seulement sur ses premières lignes.
    tables = [pl.read_csv(fichier, separator=";", decimal_comma=True, schema_overrides=TYPES_IMPOSES,
                          infer_schema_length=None) for fichier in fichiers]
    # Un fichier sans ligne n'a pas de types fiables : on l'écarte s'il y en a d'autres.
    tables_remplies = [table for table in tables if len(table)]
    return pl.concat(tables_remplies or tables[:1], how="vertical_relaxed")


def somme_par_produit(table: pl.DataFrame, colonne_date: str, colonne_quantite: str, date_limite: str) -> pl.DataFrame:
    """Somme des quantités par (pharmacie, produit) jusqu'à date_limite incluse."""
    if table.is_empty():
        return pl.DataFrame(schema={"code_pharmacie": pl.String, "code_produit": pl.String, "quantite_totale": pl.Int64})
    # Les dates sont au format AAAA-MM-JJ : l'ordre du texte est l'ordre des dates.
    return (table.filter(pl.col(colonne_date) <= date_limite)
            .group_by(CLE_PRODUIT).agg(quantite_totale=pl.col(colonne_quantite).sum()))


def controle_equation_stock(dossier: Path) -> list[str]:
    """C01 : stock de fin de mois = stock initial + reçu + gratuit + dotations - vendu - démarque."""
    erreurs = []
    stock_initial = lire(dossier, "stock", "stock_initial.csv").select(*CLE_PRODUIT, stock_initial="quantite_en_stock")
    inventaires = lire(dossier, "stock", "inventaires_*.csv")
    lignes_ventes = lire(dossier, "ventes", "lignes_tickets_*.csv")
    receptions = lire(dossier, "achats", "lignes_reception_*.csv")
    receptions = receptions.with_columns(quantite_avec_gratuites=pl.col("quantite_recue") + pl.col("unites_gratuites_recues"))
    demarque = lire(dossier, "stock", "demarque.csv")
    dotations = lire(dossier, "stock", "dotations_gratuites.csv")
    # Chaque mouvement de stock : son nom, sa table, sa date, sa quantité.
    mouvements = [("recu", receptions, "date_reception", "quantite_avec_gratuites"),
                  ("dotation", dotations, "date_reception", "quantite"),
                  ("vendu", lignes_ventes, "date_vente", "quantite"),
                  ("demarque", demarque, "date_demarque", "quantite")]
    for date_inventaire in inventaires["date_inventaire"].unique().sort():
        comparaison = (inventaires.filter(pl.col("date_inventaire") == date_inventaire)
                       .join(stock_initial, on=CLE_PRODUIT, how="left"))
        for nom_mouvement, table, colonne_date, colonne_quantite in mouvements:
            sommes = somme_par_produit(table, colonne_date, colonne_quantite, date_inventaire)
            comparaison = comparaison.join(sommes.rename({"quantite_totale": nom_mouvement}), on=CLE_PRODUIT, how="left")
        # Un produit sans mouvement compte pour 0.
        comparaison = comparaison.with_columns(
            pl.col("stock_initial", "recu", "dotation", "vendu", "demarque").fill_null(0))
        stock_calcule = (pl.col("stock_initial") + pl.col("recu") + pl.col("dotation")
                         - pl.col("vendu") - pl.col("demarque"))
        nombre_ecarts = len(comparaison.filter(pl.col("quantite_en_stock") != stock_calcule))
        if nombre_ecarts:
            erreurs.append(f"C01 {date_inventaire} : {nombre_ecarts} produits avec un écart de stock")
    return erreurs


def controle_stock_positif(dossier: Path) -> list[str]:
    """C02 : aucun stock négatif."""
    inventaires = lire(dossier, "stock", "inventaires_*.csv")
    nombre_negatifs = len(inventaires.filter(pl.col("quantite_en_stock") < 0))
    return [f"C02 : {nombre_negatifs} stocks négatifs"] if nombre_negatifs else []


def controle_tickets(dossier: Path) -> list[str]:
    """C03 : le montant d'un ticket = la somme de ses lignes."""
    tickets = lire(dossier, "ventes", "tickets_*.csv")
    lignes = lire(dossier, "ventes", "lignes_tickets_*.csv")
    totaux = lignes.group_by("code_ticket").agg(montant_des_lignes=pl.col("montant_ttc").sum(),
                                                nombre_de_lignes_trouvees=pl.len())
    comparaison = tickets.join(totaux, on="code_ticket", how="left")
    erreurs = []
    if comparaison["montant_des_lignes"].has_nulls():
        erreurs.append("C03 : ticket sans ligne")
    nombre_ecarts = len(comparaison.filter((pl.col("montant_ttc") - pl.col("montant_des_lignes")).abs() > 0.011))
    if nombre_ecarts:
        erreurs.append(f"C03 : {nombre_ecarts} tickets dont le montant ne correspond pas aux lignes")
    if len(comparaison.filter(pl.col("nombre_lignes").ne_missing(pl.col("nombre_de_lignes_trouvees")))):
        erreurs.append("C03 : nombre de lignes incorrect")
    return erreurs


def controle_prix_et_jours(dossier: Path) -> list[str]:
    """C04 : prix vendu = tarif de l'année ; pas de vente le dimanche ; produit référencé."""
    lignes = lire(dossier, "ventes", "lignes_tickets_*.csv").with_columns(pl.col("date_vente").str.to_date())
    tarifs = lire(dossier, "referentiels", "tarifs_vente.csv")
    assortiment = lire(dossier, "referentiels", "assortiment.csv")
    avec_tarif = (lignes.with_columns(annee=pl.col("date_vente").dt.year().cast(pl.Int64))
                  .join(tarifs, on=[*CLE_PRODUIT, "annee"], how="left"))
    erreurs = []
    if avec_tarif["prix_vente_ttc"].has_nulls():
        erreurs.append("C04 : produit vendu sans tarif")
    if len(avec_tarif.filter((pl.col("prix_unitaire_ttc") - pl.col("prix_vente_ttc")).abs() > 0.001)):
        erreurs.append("C04 : prix vendu différent du tarif")
    if len(lignes.filter(pl.col("date_vente").dt.weekday() == DIMANCHE)):
        erreurs.append("C04 : vente un dimanche")
    if len(lignes.join(assortiment, on=CLE_PRODUIT, how="anti")):
        erreurs.append("C04 : produit vendu hors assortiment")
    return erreurs


def controle_achats(dossier: Path) -> list[str]:
    """C05 : reçu <= commandé, réception après la commande, unités gratuites conformes aux conditions."""
    lignes_commande = lire(dossier, "achats", "lignes_commande_*.csv")
    receptions = lire(dossier, "achats", "lignes_reception_*.csv")
    commandes = lire(dossier, "achats", "commandes_*.csv")
    conditions = lire(dossier, "referentiels", "conditions_unites_gratuites.csv")
    jointure = (receptions.join(lignes_commande, on=["code_commande", "numero_ligne", "code_produit"], how="left")
                .join(commandes.select("code_commande", "code_fournisseur"), on="code_commande", how="left"))
    erreurs = []
    if jointure["quantite_commandee"].has_nulls():
        erreurs.append("C05 : réception sans ligne de commande")
    if len(jointure.filter(pl.col("quantite_recue") > pl.col("quantite_commandee"))):
        erreurs.append("C05 : quantité reçue supérieure à la commande")
    if len(jointure.filter(pl.col("date_reception") <= pl.col("date_commande"))):
        erreurs.append("C05 : réception avant ou le jour de la commande")
    # Sans offre du laboratoire, on n'attend aucune unité gratuite.
    unites_attendues = pl.when(pl.col("quantite_palier") > 0).then(
        pl.col("quantite_recue") // pl.col("quantite_palier") * pl.col("unites_gratuites_par_palier")).otherwise(0)
    avec_offre = jointure.join(conditions, on=["code_fournisseur", "code_produit"], how="left")
    if len(avec_offre.filter(pl.col("unites_gratuites_recues") != unites_attendues)):
        erreurs.append("C05 : unités gratuites différentes des conditions commerciales")
    return erreurs


def controle_diffusions(dossier: Path) -> list[str]:
    """C06 : sur un emplacement, deux mises en avant successives ne se chevauchent pas."""
    diffusions = lire(dossier, "marketing", "diffusions.csv")
    periodes = (diffusions.unique(["code_emplacement", "date_debut"], keep="first", maintain_order=True)
                .sort("code_emplacement", "date_debut"))
    fin_precedente = pl.col("date_fin").shift().over("code_emplacement")
    chevauchements = len(periodes.filter(pl.col("date_debut") <= fin_precedente))
    return [f"C06 : {chevauchements} chevauchements"] if chevauchements else []


def controle_manquants(dossier: Path) -> list[str]:
    """C07 : manquants positifs, en jour ouvert, sur un produit référencé ; total = demande perdue de la vérité terrain."""
    manquants = lire(dossier, "ventes", "manquants_*.csv")
    assortiment = lire(dossier, "referentiels", "assortiment.csv")
    verite = lire(dossier, "_verite_terrain", "demande_perdue_par_mois.csv")
    # Un petit jeu peut n'avoir aucune rupture : tables vides avec leurs colonnes.
    if manquants.is_empty():
        manquants = pl.DataFrame(schema={"code_pharmacie": pl.String, "date_manquant": pl.String,
                                         "code_produit": pl.String, "quantite_non_servie": pl.Int64})
    if verite.is_empty():
        verite = pl.DataFrame(schema={"code_pharmacie": pl.String, "mois": pl.String,
                                      "code_produit": pl.String, "quantite_perdue": pl.Int64})
    erreurs = []
    if len(manquants.filter(pl.col("quantite_non_servie") <= 0)):
        erreurs.append("C07 : manquant avec une quantité nulle ou négative")
    if len(manquants.filter(pl.col("date_manquant").str.to_date().dt.weekday() == DIMANCHE)):
        erreurs.append("C07 : manquant un dimanche")
    if len(manquants.join(assortiment, on=CLE_PRODUIT, how="anti")):
        erreurs.append("C07 : manquant hors assortiment")
    # Chaque unité perdue de la vérité terrain doit être notée dans les manquants.
    cle = ["code_pharmacie", "mois", "code_produit"]
    # Le mois est le début de la date : 2025-06-15 -> 2025-06.
    notes = (manquants.with_columns(mois=pl.col("date_manquant").str.head(7))
             .group_by(cle).agg(pl.col("quantite_non_servie").sum()))
    attendus = verite.group_by(cle).agg(pl.col("quantite_perdue").sum())
    comparaison = notes.join(attendus, on=cle, how="full", coalesce=True)
    nombre_ecarts = len(comparaison.filter(
        pl.col("quantite_non_servie").fill_null(0) != pl.col("quantite_perdue").fill_null(0)))
    if nombre_ecarts:
        erreurs.append(f"C07 : {nombre_ecarts} produits-mois dont les manquants diffèrent de la demande perdue")
    return erreurs


# Le contrôle charge tout le jeu en mémoire : au-delà, il faudrait le réécrire (par exemple en DuckDB).
NOMBRE_PHARMACIES_MAXIMUM_CONTROLE = 302   # 300 pharmacies + les 2 pharmacies test
NOMBRE_PRODUITS_REFERENCES_MAXIMUM_CONTROLE = 500_000   # total des assortiments : 300 × 1 500, avec un peu de marge


CONTROLES = [controle_equation_stock, controle_stock_positif, controle_tickets, controle_prix_et_jours,
             controle_achats, controle_diffusions, controle_manquants]


def controler(dossier: Path) -> list[str]:
    """Lance tous les contrôles et renvoie la liste des erreurs (vide si tout va bien)."""
    erreurs = []
    for controle in CONTROLES:
        erreurs += controle(dossier)
    return erreurs


def main(arguments: list[str] | None = None) -> int:
    lecteur = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    lecteur.add_argument("--donnees", type=Path, required=True, help="dossier construit par la phase 0")
    options = lecteur.parse_args(arguments)
    if not (options.donnees / "manifeste.json").is_file():
        raise SystemExit(f"{options.donnees} ne contient pas de jeu construit par la phase 0.")
    if (options.donnees / "_verite_terrain" / "erreurs_injectees.csv").exists():
        print("Ce jeu contient des erreurs injectées : ces contrôles ne valent que pour un jeu propre.")
        print("Le nettoyage est le rôle de la phase 1.")
        return 2
    nombre_pharmacies = len(lire(options.donnees, "referentiels", "pharmacies.csv"))
    if nombre_pharmacies > NOMBRE_PHARMACIES_MAXIMUM_CONTROLE:
        print(f"Refus : le contrôle charge tout le jeu en mémoire, il est limité à {NOMBRE_PHARMACIES_MAXIMUM_CONTROLE} "
              f"pharmacies ({nombre_pharmacies} ici).")
        return 3
    nombre_references = len(lire(options.donnees, "referentiels", "assortiment.csv"))
    if nombre_references > NOMBRE_PRODUITS_REFERENCES_MAXIMUM_CONTROLE:
        print(f"Refus : le contrôle charge tout le jeu en mémoire, il est limité à "
              f"{NOMBRE_PRODUITS_REFERENCES_MAXIMUM_CONTROLE} produits référencés au total ({nombre_references} ici).")
        return 3
    erreurs = controler(options.donnees)
    for erreur in erreurs:
        print("ERREUR", erreur)
    print("Jeu cohérent." if not erreurs else f"{len(erreurs)} contrôle(s) en échec.")
    return 0 if not erreurs else 1


if __name__ == "__main__":
    sys.exit(main())
