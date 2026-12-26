"""Découpe des ventes journalières en tickets de caisse.

Entrée : pour une pharmacie, les ventes par jour et par produit.
Sortie : les en-têtes de tickets et les lignes de tickets.
"""
from __future__ import annotations

import numpy as np
import polars as pl

MODES_PAIEMENT = np.array(["CB", "ESPECES", "SANS_CONTACT_MOBILE", "CHEQUE"])
PROBABILITES_PAIEMENT = [0.78, 0.15, 0.05, 0.02]
PART_TICKETS_CARTE_FIDELITE = 0.08
REMISE_CARTE_FIDELITE = 0.05


# Colonnes des deux tables produites, avec leur type.
COLONNES_TICKETS = {
    "code_ticket": pl.String, "code_pharmacie": pl.String, "date_vente": pl.Date, "heure_vente": pl.String,
    "nombre_lignes": pl.Int64, "nombre_articles": pl.Int64, "montant_avant_remise_ttc": pl.Float64,
    "remise_ttc": pl.Float64, "montant_ttc": pl.Float64, "mode_paiement": pl.String}
COLONNES_LIGNES = {
    "code_ticket": pl.String, "numero_ligne": pl.Int64, "code_produit": pl.String, "quantite": pl.Int64,
    "prix_unitaire_ttc": pl.Float64, "remise_ttc": pl.Float64, "montant_ttc": pl.Float64, "date_vente": pl.Date}


def arrondir(nom_colonne: str, valeurs: np.ndarray) -> pl.Series:
    """Colonne de montants arrondis au centime."""
    return pl.Series(nom_colonne, np.round(valeurs, 2))


def eclater_en_lignes(ventes: pl.DataFrame) -> pl.DataFrame:
    """Transforme « 3 unités en 2 lignes » en deux lignes : une de 2 unités, une de 1 unité."""
    lignes = ventes[np.repeat(np.arange(len(ventes)), ventes["nombre_lignes"].to_numpy())]
    est_premiere_ligne = pl.int_range(pl.len()).over("jour", "rang_produit") == 0
    # Les unités en plus vont toutes sur la première ligne de la vente.
    unites_en_plus = pl.when(est_premiere_ligne).then(pl.col("quantite") - pl.col("nombre_lignes")).otherwise(0)
    return lignes.select("jour", "rang_produit", quantite=1 + unites_en_plus)


def tirer_minutes(nombre_tickets: int, aleatoire: np.random.Generator) -> np.ndarray:
    """Heure de passage en caisse, en minutes depuis minuit.

    Deux pics : fin de matinée et fin d'après-midi. Ouverture de 9 h à 19 h 30.
    """
    tirage = aleatoire.random(nombre_tickets)
    minutes = np.where(tirage < 0.45, aleatoire.normal(11.3 * 60, 60, nombre_tickets),
                       np.where(tirage < 0.90, aleatoire.normal(17.5 * 60, 65, nombre_tickets),
                                aleatoire.uniform(9 * 60, 19.5 * 60, nombre_tickets)))
    return np.clip(minutes, 9 * 60, 19 * 60 + 29).astype(np.int64)


def construire_tickets(ventes: pl.DataFrame, code_pharmacie: str, codes_produits: np.ndarray, prix_par_annee: dict,
                       dates: pl.Series, est_reguliere: bool,
                       aleatoire: np.random.Generator) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Regroupe les lignes de vente d'une pharmacie en tickets.

    prix_par_annee : {année: tableau des prix TTC, dans l'ordre de l'assortiment}.
    """
    if ventes.is_empty():
        return pl.DataFrame(schema=COLONNES_TICKETS), pl.DataFrame(schema=COLONNES_LIGNES)

    lignes = eclater_en_lignes(ventes)
    # Mélange des lignes d'une même journée, puis répartition dans les tickets.
    tri_hasard = aleatoire.random(len(lignes)) if not est_reguliere else np.arange(len(lignes))
    lignes = lignes.with_columns(tri_hasard=tri_hasard).sort("jour", "tri_hasard", maintain_order=True)
    if est_reguliere:
        # Pharmacies test : toujours 2 lignes par ticket.
        numero_ticket_du_jour = lignes.select(pl.int_range(pl.len()).over("jour") // 2).to_series()
    else:
        # Un panier moyen compte entre 1,6 et 2 lignes.
        lignes_par_jour = lignes.select(pl.len().over("jour")).to_series().to_numpy()
        tickets_par_jour = np.maximum(1, np.round(lignes_par_jour / aleatoire.uniform(1.6, 2.0, len(lignes)))).astype(np.int64)
        numero_ticket_du_jour = (aleatoire.random(len(lignes)) * tickets_par_jour).astype(np.int64)
    # Un même produit deux fois dans un ticket : on fusionne les lignes.
    lignes = (lignes.with_columns(numero_ticket_du_jour=numero_ticket_du_jour)
              .group_by("jour", "numero_ticket_du_jour", "rang_produit").agg(pl.col("quantite").sum())
              .sort("jour", "numero_ticket_du_jour", "rang_produit"))

    tickets = lignes.select("jour", "numero_ticket_du_jour").unique(maintain_order=True)
    nombre_tickets = len(tickets)
    if est_reguliere:
        tickets = tickets.with_columns(minutes=9 * 60 + (pl.col("numero_ticket_du_jour") * 5) % (10 * 60),
                                       carte_fidelite=pl.lit(False), mode_paiement=pl.lit("CB"))
    else:
        # L'ordre des tirages compte : même graine, mêmes fichiers.
        minutes = tirer_minutes(nombre_tickets, aleatoire)
        carte_fidelite = aleatoire.random(nombre_tickets) < PART_TICKETS_CARTE_FIDELITE
        mode_paiement = MODES_PAIEMENT[aleatoire.choice(len(MODES_PAIEMENT), size=nombre_tickets, p=PROBABILITES_PAIEMENT)]
        tickets = tickets.with_columns(minutes=minutes, carte_fidelite=carte_fidelite, mode_paiement=mode_paiement)
    # Les tickets sont numérotés dans l'ordre de la journée : 0001, 0002...
    tickets = tickets.sort("jour", "minutes", "numero_ticket_du_jour")
    tickets = tickets.with_columns(date_vente=dates[tickets["jour"]],
                                   numero_chrono=pl.int_range(1, pl.len() + 1).over("jour"))
    tickets = tickets.with_columns(
        code_ticket=pl.format("{}-{}-{}", pl.lit(code_pharmacie), pl.col("date_vente").dt.strftime("%Y%m%d"),
                              pl.col("numero_chrono").cast(pl.String).str.zfill(4)),
        heure_vente=pl.format("{}:{}", (pl.col("minutes") // 60).cast(pl.String).str.zfill(2),
                              (pl.col("minutes") % 60).cast(pl.String).str.zfill(2)))

    # Prix et remises ligne par ligne.
    lignes = lignes.join(tickets.select("jour", "numero_ticket_du_jour", "code_ticket", "carte_fidelite", "date_vente"),
                         on=["jour", "numero_ticket_du_jour"], maintain_order="left")
    annees = lignes["date_vente"].dt.year().to_numpy()
    rangs_produits = lignes["rang_produit"].to_numpy()
    prix_unitaire = np.empty(len(lignes))
    for annee, prix in prix_par_annee.items():
        dans_annee = annees == annee
        prix_unitaire[dans_annee] = prix[rangs_produits[dans_annee]]
    montant_brut = np.round(lignes["quantite"].to_numpy() * prix_unitaire, 2)
    remise = np.where(lignes["carte_fidelite"].to_numpy(), np.round(montant_brut * REMISE_CARTE_FIDELITE, 2), 0.0)
    lignes = (lignes.with_columns(pl.Series("prix_unitaire_ttc", prix_unitaire), pl.Series("remise_ttc", remise),
                                  arrondir("montant_ttc", montant_brut - remise),
                                  pl.Series("code_produit", codes_produits[rangs_produits], dtype=pl.String))
              .sort("code_ticket", "code_produit")
              .with_columns(numero_ligne=pl.int_range(1, pl.len() + 1).over("code_ticket")))

    # En-têtes : totaux du ticket = somme de ses lignes.
    totaux = lignes.group_by("code_ticket").agg(
        nombre_lignes=pl.len(), nombre_articles=pl.col("quantite").sum(), remise_ttc=pl.col("remise_ttc").sum(),
        montant_ttc=pl.col("montant_ttc").sum())
    tickets = tickets.join(totaux, on="code_ticket", maintain_order="left")
    montant_ttc = np.round(tickets["montant_ttc"].to_numpy(), 2)
    remise_ttc = np.round(tickets["remise_ttc"].to_numpy(), 2)
    tickets = (tickets.with_columns(pl.Series("montant_ttc", montant_ttc), pl.Series("remise_ttc", remise_ttc),
                                    arrondir("montant_avant_remise_ttc", montant_ttc + remise_ttc),
                                    code_pharmacie=pl.lit(code_pharmacie))
               .sort("date_vente", "heure_vente", "code_ticket"))
    return tickets.select(list(COLONNES_TICKETS)), lignes.select(list(COLONNES_LIGNES))
