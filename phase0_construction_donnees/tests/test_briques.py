"""Tests des briques : paramètres, calendrier, référentiels, écriture."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from construction.calendrier import construire_calendrier, date_de_paques, facteur_saisonnier, jours_feries
from construction.ecriture import EcrivainCsv
from construction.mises_en_avant import Diffusion, PlanningPharmacie
from construction.parametres import Parametres
from construction.simulation import calculer_effets_diffusions, plafonner_petits_vendeurs
from construction import referentiels


# --- Paramètres -------------------------------------------------------------
def test_parametres_par_defaut_valides():
    parametres = Parametres()
    assert parametres.nombre_jours == 730


@pytest.mark.parametrize("valeurs_fausses", [
    {"nombre_pharmacies": -1},
    {"nombre_produits_catalogue": 10},
    {"nombre_produits_par_pharmacie": 5000},
    {"date_debut": dt.date(2026, 1, 1), "date_fin": dt.date(2025, 1, 1)},
    {"date_debut": dt.date(2010, 1, 1), "date_fin": dt.date(2025, 1, 1)},
    {"nombre_pharmacies": 0, "avec_pharmacie_test": False},
    {"date_debut": dt.date(2026, 11, 25), "date_fin": dt.date(2026, 11, 30)},       # moins de 11 jours
])
def test_parametres_hors_bornes_refuses(valeurs_fausses):
    with pytest.raises(ValueError):
        Parametres(**valeurs_fausses)


# --- Mises en avant ---------------------------------------------------------
def test_fin_d_une_diffusion_n_annule_pas_une_autre_en_cours():
    """Un produit exposé à deux endroits : la baisse après achat attend la fin de la dernière exposition."""
    longue = Diffusion("TG01", "TETE_DE_GONDOLE", 0, 0, 27, 4, "", 1.7)
    courte = Diffusion("TG02", "TETE_DE_GONDOLE", 0, 7, 13, 1, "", 1.4)
    effet, _prevu = calculer_effets_diffusions(PlanningPharmacie([longue, courte]), {0: 0}, 40, 1)
    assert (effet[2:28, 0] == 1.7).all()
    assert (effet[28:35, 0] == 0.85).all()
    assert (effet[35:, 0] == 1.0).all()


# --- Plafond des grandes pharmacies ------------------------------------------
@pytest.mark.parametrize("taille, nombre_produits, unites_attendues", [
    ("grande", 29000, 15000 / 0.93), ("moyenne", 29000, 29000), ("petite", 8000, 8000), ("grande", 1500, 1500)])
def test_plafond_des_petits_vendeurs(taille, nombre_produits, unites_attendues):
    """Une unité par produit et par semaine au départ : seule la grande pharmacie bien fournie est plafonnée."""
    unite_semaine = referentiels.LIGNES_JOUR_POUR_UNE_UNITE_SEMAINE
    demande = np.full(nombre_produits, 1.0 * unite_semaine)
    est_gros_vendeur = np.arange(nombre_produits) < 500
    petits = plafonner_petits_vendeurs(demande, demande, est_gros_vendeur, taille, Parametres().plafond_unites_par_produit)
    total = np.where(est_gros_vendeur, demande, petits).sum() / unite_semaine
    assert total == pytest.approx(unites_attendues)


# --- Calendrier -------------------------------------------------------------
@pytest.mark.parametrize("annee, paques_attendu", [
    (2024, dt.date(2024, 3, 31)), (2025, dt.date(2025, 4, 20)), (2026, dt.date(2026, 4, 5)),
])
def test_date_de_paques(annee, paques_attendu):
    assert date_de_paques(annee) == paques_attendu


def test_onze_jours_feries():
    feries_2025 = jours_feries(2025)
    assert len(feries_2025) == 11
    assert dt.date(2025, 6, 9) in feries_2025          # lundi de Pentecôte 2025


def test_fermeture_dimanche_et_feries():
    calendrier = construire_calendrier(dt.date(2025, 1, 1), 365)
    assert not calendrier["est_ouvert"][0]                     # 1er janvier
    dimanches = calendrier.filter(pl.col("jour_semaine") == 6)
    assert len(dimanches) == 52 and not dimanches["est_ouvert"].any()
    # Le prochain jour ouvert d'un jour ouvert est lui-même.
    ouverts = calendrier.with_row_index("numero_jour").filter(pl.col("est_ouvert"))
    assert ouverts["prochain_jour_ouvert"].to_list() == ouverts["numero_jour"].to_list()


def test_solaire_plus_fort_en_ete():
    juillet, janvier = facteur_saisonnier("Solaire", np.array([196, 15]))
    assert juillet > 3 * janvier


# --- Référentiels -----------------------------------------------------------
def test_produits_coherents():
    aleatoire = np.random.default_rng(1)
    produits = referentiels.construire_produits(Parametres(nombre_produits_catalogue=500, nombre_produits_par_pharmacie=100), aleatoire)
    assert len(produits) == 500
    for colonne in ("code_produit", "code_ean13", "libelle"):
        assert produits[colonne].is_unique().all(), colonne
    assert (produits["prix_public_conseille_ttc"] > produits["prix_achat_ht"]).all()
    assert not produits["code_laboratoire"].has_nulls()


def test_gros_vendeurs_entre_3_et_7_par_semaine():
    aleatoire = np.random.default_rng(1)
    produits = referentiels.construire_produits(Parametres(nombre_produits_catalogue=500, nombre_produits_par_pharmacie=100), aleatoire)
    # Ventes visées en unités par semaine.
    ventes_semaine = produits["ventes_moyennes_jour"] / referentiels.LIGNES_JOUR_POUR_UNE_UNITE_SEMAINE
    gros_vendeurs = ventes_semaine.filter(ventes_semaine >= 3 - 0.01)
    # 20 % du catalogue de référence (assortiment × 4/3 = 133 produits), tous entre 3 et 7.
    assert len(gros_vendeurs) == 27
    assert gros_vendeurs.max() <= 7 + 0.01
    # Les autres restent sous 2,5 par semaine.
    assert ventes_semaine.filter(ventes_semaine < 3 - 0.01).max() <= 2.5 + 0.01
    # Les best-sellers passent en premier : tous gros vendeurs s'il y a de la place,
    # sinon tous les gros vendeurs sont des best-sellers.
    est_best_seller = produits["libelle"].str.contains(referentiels.MOTS_BEST_SELLERS)
    est_gros_vendeur = ventes_semaine >= 3 - 0.01
    if est_best_seller.sum() <= est_gros_vendeur.sum():
        assert est_gros_vendeur.filter(est_best_seller).all()
    else:
        assert est_best_seller.filter(est_gros_vendeur).all()


def test_cle_ean13():
    # Exemple connu : 400638133393 donne la clé 1.
    assert referentiels.calculer_ean13(np.array([400638133393])) == ["4006381333931"]


def test_pharmacies_test_presentes():
    pharmacies = referentiels.construire_pharmacies(Parametres(nombre_pharmacies=3), np.random.default_rng(1))
    # PH0000 en premier, PH9999 en dernier.
    assert pharmacies.filter(pl.col("est_pharmacie_test"))["code_pharmacie"].to_list() == ["PH0000", "PH9999"]
    assert pharmacies["code_pharmacie"].to_list() == ["PH0000", "PH0001", "PH0002", "PH0003", "PH9999"]


# --- Écriture ---------------------------------------------------------------
@pytest.mark.parametrize("sous_dossier, nom", [
    ("../ailleurs", "fichier"), ("ventes", "../../evasion"), ("ventes", "nom avec espace"), ("inconnu", "fichier"),
])
def test_ecriture_refuse_les_noms_dangereux(tmp_path, sous_dossier, nom):
    ecrivain = EcrivainCsv(tmp_path)
    with pytest.raises(ValueError):
        ecrivain.ecrire(sous_dossier, nom, pl.DataFrame({"colonne": [1]}))


def test_ecriture_ajoute_sans_repeter_l_entete(tmp_path):
    ecrivain = EcrivainCsv(tmp_path)
    ecrivain.ecrire("ventes", "essai", pl.DataFrame({"quantite": [1], "prix": [2.5]}))
    ecrivain.ecrire("ventes", "essai", pl.DataFrame({"quantite": [3], "prix": [4.5]}))
    relu = pl.read_csv(tmp_path / "ventes" / "essai.csv", separator=";", decimal_comma=True)
    assert relu["quantite"].to_list() == [1, 3]
    assert relu["prix"].to_list() == [2.5, 4.5]


def test_format_des_valeurs_ecrites(tmp_path):
    """Virgule décimale, dates AAAA-MM-JJ, True / False, et rien pour un texte vide ou une case vide."""
    table = pl.DataFrame({"prix": [10.0, 2.55], "date": [dt.date(2025, 1, 31), None], "est_test": [True, False],
                          "motif": ["", "VOL"]})
    EcrivainCsv(tmp_path).ecrire("ventes", "essai", table)
    assert (tmp_path / "ventes" / "essai.csv").read_bytes() == (
        b"prix;date;est_test;motif\n10,0;2025-01-31;True;\n2,55;;False;VOL\n")
