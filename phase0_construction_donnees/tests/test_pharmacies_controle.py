"""Tests des deux pharmacies test. Tout est recalculé à partir des fichiers CSV, avec les règles du README."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

import controler_coherence
from conftest import PARAMETRES_ESSAI
from controler_coherence import lire
from construction.orchestration import construire_jeu_de_donnees
from construction.parametres import Parametres

DATE_DEBUT = pd.Timestamp(PARAMETRES_ESSAI.date_debut)
DATE_FIN = pd.Timestamp(PARAMETRES_ESSAI.date_fin)
PREMIER_LUNDI = DATE_DEBUT + pd.Timedelta(days=(7 - DATE_DEBUT.weekday()) % 7)
# Lundis des semaines entières de la période.
SEMAINES_ENTIERES = [lundi for lundi in pd.date_range(PREMIER_LUNDI, DATE_FIN, freq="7D")
                     if lundi + pd.Timedelta(days=6) <= DATE_FIN]
VENTES_PAR_JOUR_PH0000 = [1] * 5 + [2] * 5 + [5] * 5 + [10] * 5


def quantites_par_jour(jeu, sous_dossier, motif, colonne_date, colonne_quantite, code_pharmacie):
    """Tableau : une ligne par jour de la période, une colonne par produit."""
    table = lire(jeu, sous_dossier, motif)
    if "code_pharmacie" in table.columns:
        table = table[table.code_pharmacie == code_pharmacie]
    else:
        table = table[table.code_commande.str.startswith(f"CMD-{code_pharmacie}-")]
    table = table.assign(date=pd.to_datetime(table[colonne_date]))
    tableau = table.pivot_table(index="date", columns="code_produit", values=colonne_quantite, aggfunc="sum")
    return tableau.reindex(pd.date_range(DATE_DEBUT, DATE_FIN)).fillna(0).astype(int)


def ventes(jeu, code_pharmacie):
    return quantites_par_jour(jeu, "ventes", "lignes_tickets_*.csv", "date_vente", "quantite", code_pharmacie)


def commandes(jeu, code_pharmacie):
    return quantites_par_jour(jeu, "achats", "lignes_commande_*.csv", "date_commande", "quantite_commandee", code_pharmacie)


def receptions(jeu, code_pharmacie):
    return quantites_par_jour(jeu, "achats", "lignes_reception_*.csv", "date_reception", "quantite_recue", code_pharmacie)


# --- PH0000 : totalement fixe -------------------------------------------------
def test_ph0000_memes_ventes_tous_les_jours_ouverts(jeu_essai):
    """Du lundi au samedi, même un jour férié : exactement les ventes prévues. Rien le dimanche."""
    par_jour = ventes(jeu_essai, "PH0000")
    est_dimanche = par_jour.index.weekday == 6
    assert (par_jour[est_dimanche] == 0).all(axis=None)
    assert (par_jour[~est_dimanche] == VENTES_PAR_JOUR_PH0000).all(axis=None)
    assert par_jour.loc["2025-05-01"].sum() == 90       # 1er mai


def test_ph0000_meme_commande_chaque_lundi(jeu_essai):
    par_jour = commandes(jeu_essai, "PH0000")
    est_lundi = par_jour.index.weekday == 0
    assert (par_jour[~est_lundi] == 0).all(axis=None)
    # La toute première commande est déjà égale à une semaine de ventes, plus les ventes d'avant ce lundi.
    premiere = par_jour.loc[PREMIER_LUNDI]
    jours_ouverts_avant = sum(jour.weekday() != 6 for jour in pd.date_range(DATE_DEBUT, PREMIER_LUNDI, inclusive="left"))
    assert premiere.tolist() == [(6 + jours_ouverts_avant) * quantite for quantite in VENTES_PAR_JOUR_PH0000]
    suivantes = par_jour[est_lundi].iloc[1:]
    assert len(suivantes) > 45
    assert (suivantes == [6 * quantite for quantite in VENTES_PAR_JOUR_PH0000]).all(axis=None)


def test_ph0000_meme_reception_chaque_jeudi(jeu_essai):
    par_jour = receptions(jeu_essai, "PH0000")
    est_jeudi = par_jour.index.weekday == 3
    assert (par_jour[~est_jeudi] == 0).all(axis=None)
    recues = par_jour[est_jeudi & (par_jour.index > PREMIER_LUNDI + pd.Timedelta(days=7))]
    assert (recues == [6 * quantite for quantite in VENTES_PAR_JOUR_PH0000]).all(axis=None)


def test_ph0000_sans_rien_qui_derange(jeu_essai):
    """Ni mise en avant, ni rupture, ni manquant, ni unité gratuite."""
    for sous_dossier, motif in [("marketing", "diffusions.csv"), ("_verite_terrain", "ruptures_subies.csv"),
                                ("ventes", "manquants_*.csv"), ("stock", "demarque.csv"),
                                ("stock", "dotations_gratuites.csv")]:
        assert (lire(jeu_essai, sous_dossier, motif).code_pharmacie != "PH0000").all(), motif
    recues = lire(jeu_essai, "achats", "lignes_reception_*.csv")
    recues = recues[recues.code_pharmacie.isin(["PH0000", "PH9999"])]
    assert (recues.unites_gratuites_recues == 0).all()


# --- PH9999 : variations connues ----------------------------------------------
def ventes_semaine(jeu):
    """Ventes de PH9999 par semaine entière."""
    par_jour = ventes(jeu, "PH9999")
    return pd.DataFrame({lundi: par_jour.loc[lundi:lundi + pd.Timedelta(days=6)].sum() for lundi in SEMAINES_ENTIERES}).T


def test_ph9999_samedi_double(jeu_essai):
    par_jour = ventes(jeu_essai, "PH9999")
    for code, quantite in zip(["PR60021", "PR60022", "PR60023", "PR60024"], [1, 2, 5, 10]):
        assert (par_jour[code][par_jour.index.weekday < 5] == quantite).all()
        assert (par_jour[code][par_jour.index.weekday == 5] == 2 * quantite).all()


def test_ph9999_saison(jeu_essai):
    par_semaine = ventes_semaine(jeu_essai)
    for code, quantite in zip(["PR60025", "PR60026", "PR60027", "PR60028"], [5, 10, 20, 40]):
        attendu = [6 * round(quantite * (1 + 0.8 * np.cos(2 * np.pi * (lundi.dayofyear - 196) / 365.25)))
                   for lundi in SEMAINES_ENTIERES]
        assert par_semaine[code].tolist() == attendu
    assert par_semaine["PR60028"].max() == 6 * 72 and par_semaine["PR60028"].min() == 6 * 8


def test_ph9999_hausse_de_2_pourcent_par_mois(jeu_essai):
    par_semaine = ventes_semaine(jeu_essai)
    for code, quantite in zip(["PR60029", "PR60030", "PR60031", "PR60032"], [10, 20, 50, 100]):
        attendu = [6 * round(quantite * 1.02 ** (lundi.month - 1)) for lundi in SEMAINES_ENTIERES]
        assert par_semaine[code].tolist() == attendu


def test_ph9999_mises_en_avant(jeu_essai):
    """Ventes ×2 en tête de gondole, ×1,5 en vitrine, normales le reste du temps."""
    par_semaine = ventes_semaine(jeu_essai)
    diffusions = lire(jeu_essai, "marketing", "diffusions.csv")
    diffusions = diffusions[diffusions.code_pharmacie == "PH9999"]
    cas = [("PR60033", 2, 2, "TETE_DE_GONDOLE"), ("PR60034", 5, 2, "TETE_DE_GONDOLE"),
           ("PR60035", 10, 2, "TETE_DE_GONDOLE"), ("PR60036", 20, 2, "TETE_DE_GONDOLE"), ("PR60037", 10, 1.5, "VITRINE")]
    assert set(diffusions.code_produit) == {code for code, *_reste in cas}
    for code, quantite, effet, emplacement in cas:
        diffusions_du_produit = diffusions[diffusions.code_produit == code]
        assert set(diffusions_du_produit.type_emplacement) == {emplacement}
        semaines_exposees = {lundi for diffusion in diffusions_du_produit.itertuples()
                             for lundi in pd.date_range(diffusion.date_debut, diffusion.date_fin, freq="7D")}
        assert len(semaines_exposees) >= 8
        attendu = [6 * quantite * (effet if lundi in semaines_exposees else 1) for lundi in SEMAINES_ENTIERES]
        assert par_semaine[code].tolist() == attendu


def test_ph9999_rupture_passee(jeu_essai):
    """4 semaines de stock, puis 2 semaines sans vente, puis retour à la normale."""
    ruptures = lire(jeu_essai, "_verite_terrain", "ruptures_subies.csv").set_index("code_produit")
    par_semaine = ventes_semaine(jeu_essai)
    debut = pd.Timestamp(ruptures.date_debut["PR60038"])
    sans_vente = par_semaine.index[par_semaine["PR60038"] == 0].tolist()
    assert sans_vente == [debut + pd.Timedelta(weeks=4), debut + pd.Timedelta(weeks=5)]
    assert par_semaine["PR60038"].iloc[-1] == 30


def test_ph9999_4_ruptures_et_4_risques_a_la_fin(jeu_essai):
    """Le dernier jour : 4 stocks vides, 4 stocks de quelques jours, et au moins 3 semaines pour les autres."""
    stock_final = lire(jeu_essai, "stock", f"inventaires_{DATE_FIN:%Y-%m}.csv")
    stock_final = stock_final[pd.to_datetime(stock_final.date_inventaire) == DATE_FIN]
    stock_final = stock_final[stock_final.code_pharmacie == "PH9999"].set_index("code_produit").quantite_en_stock
    en_risque = ["PR60039", "PR60040", "PR60041", "PR60042"]
    en_rupture = ["PR60043", "PR60044", "PR60045", "PR60046"]
    # Livraisons perdues : une semaine de stock à la fin de la dernière semaine entière, moins les ventes depuis.
    jours_restants = 6 - sum(jour.weekday() != 6 for jour in pd.date_range(
        SEMAINES_ENTIERES[-1] + pd.Timedelta(days=7), DATE_FIN))
    # Ventes par jour x jours restants.
    assert stock_final[en_risque].tolist() == [2 * 1, 10 * 3, 5 * jours_restants, 20 * jours_restants]
    assert stock_final[en_rupture].tolist() == [0, 0, 0, 0]
    ventes_par_jour_max = ventes(jeu_essai, "PH9999").iloc[-28:].max()
    autres = stock_final.index.difference(en_risque + en_rupture)
    assert len(autres) == 18
    assert (stock_final[autres] >= 18 * ventes_par_jour_max[autres] / 2).all()
    # Les produits oubliés n'ont plus aucune commande pendant les 3 dernières semaines.
    oublies = en_risque[:2] + en_rupture[2:]
    dernieres_commandes = commandes(jeu_essai, "PH9999").loc[SEMAINES_ENTIERES[-3]:]
    assert (dernieres_commandes[oublies] == 0).all(axis=None)


def test_ph9999_commande_les_ventes_de_la_semaine(jeu_essai):
    """Sans rupture, la commande du lundi est égale aux ventes de la semaine."""
    par_semaine = ventes_semaine(jeu_essai)
    commandees = commandes(jeu_essai, "PH9999").loc[SEMAINES_ENTIERES]
    produits_sans_rupture = [f"PR600{numero}" for numero in range(21, 38)]
    assert (commandees[produits_sans_rupture].iloc[1:] == par_semaine[produits_sans_rupture].iloc[1:]).all(axis=None)


# --- Vérité terrain et isolement ----------------------------------------------
def test_demande_attendue_egale_aux_ventes(jeu_essai):
    """La demande attendue = ventes + manquants, et elle continue 4 semaines entières après la fin."""
    attendue = lire(jeu_essai, "_verite_terrain", "demande_attendue_pharmacies_test.csv")
    attendue["semaine"] = pd.to_datetime(attendue.semaine)
    for code_pharmacie in ("PH0000", "PH9999"):
        tableau = attendue[attendue.code_pharmacie == code_pharmacie].pivot(
            index="semaine", columns="code_produit", values="quantite_attendue")
        demande = ventes(jeu_essai, code_pharmacie)
        if code_pharmacie == "PH9999":
            demande = demande.add(quantites_par_jour(jeu_essai, "ventes", "manquants_*.csv", "date_manquant",
                                                     "quantite_non_servie", code_pharmacie), fill_value=0)
        for lundi in SEMAINES_ENTIERES:
            assert (tableau.loc[lundi] == demande.loc[lundi:lundi + pd.Timedelta(days=6)].sum()).all(), lundi
        assert SEMAINES_ENTIERES[-1] + pd.Timedelta(weeks=4) in tableau.index


def test_produits_test_a_part(jeu_essai):
    """Aucune autre pharmacie ne vend un produit test, et tous les codes EAN sont différents."""
    assortiment = lire(jeu_essai, "referentiels", "assortiment.csv")
    est_produit_test = assortiment.code_produit.str.startswith("PR600")
    assert (assortiment.code_pharmacie.isin(["PH0000", "PH9999"]) == est_produit_test).all()
    produits = lire(jeu_essai, "referentiels", "produits.csv")
    assert produits.code_produit.is_unique and produits.code_ean13.is_unique and produits.libelle.is_unique


@pytest.mark.parametrize("nombre_jours", [12, 20, 40, 100])
def test_courte_periode_avec_les_seules_pharmacies_test(tmp_path, nombre_jours):
    date_debut = dt.date(2025, 1, 7)
    parametres = Parametres(nombre_pharmacies=0, nombre_produits_catalogue=50, nombre_produits_par_pharmacie=10,
                            date_debut=date_debut, date_fin=date_debut + dt.timedelta(days=nombre_jours - 1))
    construire_jeu_de_donnees(parametres, tmp_path, afficher=lambda message: None)
    assert controler_coherence.controler(tmp_path) == []


def test_sans_pharmacies_test(tmp_path):
    parametres = Parametres(nombre_pharmacies=1, nombre_produits_catalogue=60, nombre_produits_par_pharmacie=20,
                            date_debut=dt.date(2025, 1, 1), date_fin=dt.date(2025, 2, 28), avec_pharmacie_test=False)
    construire_jeu_de_donnees(parametres, tmp_path, afficher=lambda message: None)
    assert lire(tmp_path, "referentiels", "pharmacies.csv").code_pharmacie.tolist() == ["PH0001"]
    assert len(lire(tmp_path, "referentiels", "produits.csv")) == 60
    assert not (tmp_path / "_verite_terrain" / "demande_attendue_pharmacies_test.csv").exists()
