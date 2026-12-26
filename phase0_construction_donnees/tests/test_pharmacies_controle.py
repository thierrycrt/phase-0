"""Tests des deux pharmacies test. Tout est recalculé à partir des fichiers CSV, avec les règles du README."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

import controler_coherence
from conftest import PARAMETRES_ESSAI
from controler_coherence import lire
from construction.orchestration import construire_jeu_de_donnees
from construction.parametres import Parametres

DATE_DEBUT = PARAMETRES_ESSAI.date_debut
DATE_FIN = PARAMETRES_ESSAI.date_fin
UN_JOUR = dt.timedelta(days=1)
UNE_SEMAINE = dt.timedelta(weeks=1)
# Tous les jours de la période.
JOURS = [DATE_DEBUT + numero * UN_JOUR for numero in range(PARAMETRES_ESSAI.nombre_jours)]
PREMIER_LUNDI = next(jour for jour in JOURS if jour.weekday() == 0)
# Lundis des semaines entières de la période.
SEMAINES_ENTIERES = [jour for jour in JOURS if jour.weekday() == 0 and jour + 6 * UN_JOUR <= DATE_FIN]
VENTES_PAR_JOUR_PH0000 = [1] * 5 + [2] * 5 + [5] * 5 + [10] * 5


def quantites_par_jour(jeu, sous_dossier, motif, colonne_date, colonne_quantite, code_pharmacie):
    """Tableau : une ligne par jour de la période, une colonne « date », puis une colonne par produit."""
    table = lire(jeu, sous_dossier, motif)
    if "code_pharmacie" in table.columns:
        table = table.filter(pl.col("code_pharmacie") == code_pharmacie)
    else:
        table = table.filter(pl.col("code_commande").str.starts_with(f"CMD-{code_pharmacie}-"))
    tableau = (table.select("code_produit", pl.col(colonne_quantite), date=pl.col(colonne_date).str.to_date())
               .sort("code_produit")
               .pivot(on="code_produit", index="date", values=colonne_quantite, aggregate_function="sum"))
    return pl.DataFrame({"date": JOURS}).join(tableau, on="date", how="left", maintain_order="left").fill_null(0)


def quantites(tableau):
    """Les quantités seules : un tableau d'entiers (jours ou semaines, produits)."""
    return tableau.drop("date").to_numpy()


def par_semaine_entiere(par_jour):
    """Somme des 7 jours de chaque semaine entière. La date est le lundi."""
    return (par_jour.group_by(pl.col("date").dt.truncate("1w")).agg(pl.all().exclude("date").sum())
            .filter(pl.col("date").is_in(SEMAINES_ENTIERES)).sort("date"))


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
    est_dimanche = pl.col("date").dt.weekday() == 7
    assert (quantites(par_jour.filter(est_dimanche)) == 0).all()
    assert (quantites(par_jour.filter(~est_dimanche)) == VENTES_PAR_JOUR_PH0000).all()
    assert quantites(par_jour.filter(pl.col("date") == dt.date(2025, 5, 1))).sum() == 90       # 1er mai


def test_ph0000_meme_commande_chaque_lundi(jeu_essai):
    par_jour = commandes(jeu_essai, "PH0000")
    est_lundi = pl.col("date").dt.weekday() == 1
    assert (quantites(par_jour.filter(~est_lundi)) == 0).all()
    commandes_du_lundi = quantites(par_jour.filter(est_lundi))
    # La toute première commande est déjà égale à une semaine de ventes, plus les ventes d'avant ce lundi.
    premiere, suivantes = commandes_du_lundi[0], commandes_du_lundi[1:]
    jours_ouverts_avant = sum(jour.weekday() != 6 for jour in JOURS if jour < PREMIER_LUNDI)
    assert premiere.tolist() == [(6 + jours_ouverts_avant) * quantite for quantite in VENTES_PAR_JOUR_PH0000]
    assert len(suivantes) > 45
    assert (suivantes == [6 * quantite for quantite in VENTES_PAR_JOUR_PH0000]).all()


def test_ph0000_meme_reception_chaque_jeudi(jeu_essai):
    par_jour = receptions(jeu_essai, "PH0000")
    est_jeudi = pl.col("date").dt.weekday() == 4
    assert (quantites(par_jour.filter(~est_jeudi)) == 0).all()
    recues = quantites(par_jour.filter(est_jeudi & (pl.col("date") > PREMIER_LUNDI + UNE_SEMAINE)))
    assert len(recues) > 45
    assert (recues == [6 * quantite for quantite in VENTES_PAR_JOUR_PH0000]).all()


def test_ph0000_sans_rien_qui_derange(jeu_essai):
    """Ni mise en avant, ni rupture, ni manquant, ni unité gratuite."""
    for sous_dossier, motif in [("marketing", "diffusions.csv"), ("_verite_terrain", "ruptures_subies.csv"),
                                ("ventes", "manquants_*.csv"), ("stock", "demarque.csv"),
                                ("stock", "dotations_gratuites.csv")]:
        assert (lire(jeu_essai, sous_dossier, motif)["code_pharmacie"] != "PH0000").all(), motif
    recues = lire(jeu_essai, "achats", "lignes_reception_*.csv")
    recues = recues.filter(pl.col("code_pharmacie").is_in(["PH0000", "PH9999"]))
    assert len(recues) > 0
    assert (recues["unites_gratuites_recues"] == 0).all()


# --- PH9999 : variations connues ----------------------------------------------
def ventes_semaine(jeu):
    """Ventes de PH9999 par semaine entière."""
    return par_semaine_entiere(ventes(jeu, "PH9999"))


def test_ph9999_samedi_double(jeu_essai):
    par_jour = ventes(jeu_essai, "PH9999")
    for code, quantite in zip(["PR60021", "PR60022", "PR60023", "PR60024"], [1, 2, 5, 10]):
        assert (par_jour.filter(pl.col("date").dt.weekday() < 6)[code] == quantite).all()
        assert (par_jour.filter(pl.col("date").dt.weekday() == 6)[code] == 2 * quantite).all()


def test_ph9999_saison(jeu_essai):
    par_semaine = ventes_semaine(jeu_essai)
    for code, quantite in zip(["PR60025", "PR60026", "PR60027", "PR60028"], [5, 10, 20, 40]):
        attendu = [6 * round(quantite * (1 + 0.8 * np.cos(2 * np.pi * (lundi.timetuple().tm_yday - 196) / 365.25)))
                   for lundi in SEMAINES_ENTIERES]
        assert par_semaine[code].to_list() == attendu
    assert par_semaine["PR60028"].max() == 6 * 72 and par_semaine["PR60028"].min() == 6 * 8


def test_ph9999_hausse_de_2_pourcent_par_mois(jeu_essai):
    par_semaine = ventes_semaine(jeu_essai)
    for code, quantite in zip(["PR60029", "PR60030", "PR60031", "PR60032"], [10, 20, 50, 100]):
        attendu = [6 * round(quantite * 1.02 ** (lundi.month - 1)) for lundi in SEMAINES_ENTIERES]
        assert par_semaine[code].to_list() == attendu


def test_ph9999_mises_en_avant(jeu_essai):
    """Ventes ×2 en tête de gondole, ×1,5 en vitrine, normales le reste du temps."""
    par_semaine = ventes_semaine(jeu_essai)
    diffusions = lire(jeu_essai, "marketing", "diffusions.csv")
    diffusions = (diffusions.filter(pl.col("code_pharmacie") == "PH9999")
                  .with_columns(pl.col("date_debut", "date_fin").str.to_date()))
    cas = [("PR60033", 2, 2, "TETE_DE_GONDOLE"), ("PR60034", 5, 2, "TETE_DE_GONDOLE"),
           ("PR60035", 10, 2, "TETE_DE_GONDOLE"), ("PR60036", 20, 2, "TETE_DE_GONDOLE"), ("PR60037", 10, 1.5, "VITRINE")]
    assert set(diffusions["code_produit"]) == {code for code, *_reste in cas}
    for code, quantite, effet, emplacement in cas:
        diffusions_du_produit = diffusions.filter(pl.col("code_produit") == code)
        assert set(diffusions_du_produit["type_emplacement"]) == {emplacement}
        semaines_exposees = {lundi for lundi in SEMAINES_ENTIERES
                             for debut, fin in diffusions_du_produit.select("date_debut", "date_fin").rows()
                             if debut <= lundi <= fin}
        assert len(semaines_exposees) >= 8
        attendu = [6 * quantite * (effet if lundi in semaines_exposees else 1) for lundi in SEMAINES_ENTIERES]
        assert par_semaine[code].to_list() == attendu


def test_ph9999_rupture_passee(jeu_essai):
    """4 semaines de stock, puis 2 semaines sans vente, puis retour à la normale."""
    ruptures = lire(jeu_essai, "_verite_terrain", "ruptures_subies.csv")
    par_semaine = ventes_semaine(jeu_essai)
    debut = dt.date.fromisoformat(ruptures.filter(pl.col("code_produit") == "PR60038")["date_debut"].item())
    sans_vente = par_semaine.filter(pl.col("PR60038") == 0)["date"].to_list()
    assert sans_vente == [debut + 4 * UNE_SEMAINE, debut + 5 * UNE_SEMAINE]
    assert par_semaine["PR60038"][-1] == 30


def test_ph9999_4_ruptures_et_4_risques_a_la_fin(jeu_essai):
    """Le dernier jour : 4 stocks vides, 4 stocks de quelques jours, et au moins 3 semaines pour les autres."""
    stock_final = lire(jeu_essai, "stock", f"inventaires_{DATE_FIN:%Y-%m}.csv")
    stock_final = stock_final.filter(pl.col("date_inventaire") == DATE_FIN.isoformat(),
                                     pl.col("code_pharmacie") == "PH9999")
    stock_du_produit = dict(stock_final.select("code_produit", "quantite_en_stock").rows())
    en_risque = ["PR60039", "PR60040", "PR60041", "PR60042"]
    en_rupture = ["PR60043", "PR60044", "PR60045", "PR60046"]
    # Livraisons perdues : une semaine de stock à la fin de la dernière semaine entière, moins les ventes depuis.
    jours_restants = 6 - sum(jour.weekday() != 6 for jour in JOURS if jour >= SEMAINES_ENTIERES[-1] + UNE_SEMAINE)
    # Ventes par jour x jours restants.
    assert [stock_du_produit[code] for code in en_risque] == [2 * 1, 10 * 3, 5 * jours_restants, 20 * jours_restants]
    assert [stock_du_produit[code] for code in en_rupture] == [0, 0, 0, 0]
    dernieres_ventes = ventes(jeu_essai, "PH9999").tail(28)
    autres = set(stock_du_produit) - {*en_risque, *en_rupture}
    assert len(autres) == 18
    for code in autres:
        assert stock_du_produit[code] >= 18 * dernieres_ventes[code].max() / 2, code
    # Les produits oubliés n'ont plus aucune commande pendant les 3 dernières semaines.
    oublies = en_risque[:2] + en_rupture[2:]
    dernieres_commandes = commandes(jeu_essai, "PH9999").filter(pl.col("date") >= SEMAINES_ENTIERES[-3])
    assert (dernieres_commandes.select(oublies).to_numpy() == 0).all()


def test_ph9999_commande_les_ventes_de_la_semaine(jeu_essai):
    """Sans rupture, la commande du lundi est égale aux ventes de la semaine."""
    par_semaine = ventes_semaine(jeu_essai)
    commandees = commandes(jeu_essai, "PH9999").filter(pl.col("date").is_in(SEMAINES_ENTIERES))
    produits_sans_rupture = [f"PR600{numero}" for numero in range(21, 38)]
    assert commandees.select(produits_sans_rupture)[1:].equals(par_semaine.select(produits_sans_rupture)[1:])


# --- Vérité terrain et isolement ----------------------------------------------
def test_demande_attendue_egale_aux_ventes(jeu_essai):
    """La demande attendue = ventes + manquants, et elle continue 4 semaines entières après la fin."""
    attendue = lire(jeu_essai, "_verite_terrain", "demande_attendue_pharmacies_test.csv")
    attendue = attendue.with_columns(pl.col("semaine").str.to_date())
    for code_pharmacie in ("PH0000", "PH9999"):
        tableau = attendue.filter(pl.col("code_pharmacie") == code_pharmacie).pivot(
            on="code_produit", index="semaine", values="quantite_attendue").sort("semaine")
        demande = ventes(jeu_essai, code_pharmacie)
        if code_pharmacie == "PH9999":
            manquants = quantites_par_jour(jeu_essai, "ventes", "manquants_*.csv", "date_manquant",
                                           "quantite_non_servie", code_pharmacie)
            demande = demande.with_columns(demande[code] + manquants[code] for code in manquants.columns if code != "date")
        demande_par_semaine = par_semaine_entiere(demande)
        semaines_passees = tableau.filter(pl.col("semaine").is_in(SEMAINES_ENTIERES))
        assert len(semaines_passees) == len(SEMAINES_ENTIERES)
        for code in tableau.columns[1:]:
            assert semaines_passees[code].to_list() == demande_par_semaine[code].to_list(), code
        assert SEMAINES_ENTIERES[-1] + 4 * UNE_SEMAINE in tableau["semaine"].to_list()


def test_produits_test_a_part(jeu_essai):
    """Aucune autre pharmacie ne vend un produit test, et tous les codes EAN sont différents."""
    assortiment = lire(jeu_essai, "referentiels", "assortiment.csv")
    est_produit_test = assortiment["code_produit"].str.starts_with("PR600")
    assert (assortiment["code_pharmacie"].is_in(["PH0000", "PH9999"]) == est_produit_test).all()
    produits = lire(jeu_essai, "referentiels", "produits.csv")
    for colonne in ("code_produit", "code_ean13", "libelle"):
        assert produits[colonne].is_unique().all(), colonne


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
    assert lire(tmp_path, "referentiels", "pharmacies.csv")["code_pharmacie"].to_list() == ["PH0001"]
    assert len(lire(tmp_path, "referentiels", "produits.csv")) == 60
    assert not (tmp_path / "_verite_terrain" / "demande_attendue_pharmacies_test.csv").exists()
