"""Tests des grands volumes : limites, codes produits, catalogue, ruptures, tarifs, disque."""
from __future__ import annotations

import re
import shutil
from collections import namedtuple

import numpy as np
import polars as pl
import pytest

import construire_donnees
import controler_coherence
from construction import referentiels
from construction.erreurs import injecter_erreurs
from construction.parametres import (NOMBRE_PHARMACIES_MAXIMUM, NOMBRE_PRODUITS_CATALOGUE_MAXIMUM,
                                     PREMIER_NUMERO_PRODUIT_INVENTE, Parametres, code_produit)
from conftest import PARAMETRES_ESSAI

FORMAT_CODE_PRODUIT = r"^PR\d{5}$"


def lire(dossier, sous_dossier, motif):
    return controler_coherence.lire(dossier, sous_dossier, motif)


# --- Limites ---------------------------------------------------------------

def test_limites_hautes_acceptees():
    Parametres(nombre_pharmacies=2000, nombre_produits_catalogue=50000, nombre_produits_par_pharmacie=5000)


@pytest.mark.parametrize("reglages", [{"nombre_pharmacies": 2001}, {"nombre_produits_catalogue": 50001}])
def test_au_dela_des_limites_refuse(reglages):
    with pytest.raises(ValueError):
        Parametres(**reglages)


# --- Codes produits ----------------------------------------------------------

def test_code_produit_pr_et_5_chiffres():
    assert code_produit(1) == "PR00001"
    assert code_produit(NOMBRE_PRODUITS_CATALOGUE_MAXIMUM) == "PR50000"
    assert len(code_produit(60)) == 7


def test_codes_inventes_au_dessus_des_vrais_produits():
    assert PREMIER_NUMERO_PRODUIT_INVENTE > NOMBRE_PRODUITS_CATALOGUE_MAXIMUM


def test_jeu_construit_codes_au_bon_format(jeu_essai):
    produits = lire(jeu_essai, "referentiels", "produits.csv")
    assert produits["code_produit"].str.contains(FORMAT_CODE_PRODUIT).all()


def test_faux_codes_jamais_sur_un_vrai_produit(jeu_essai, tmp_path):
    """Produits recréés, EAN invalides et produits inconnus : codes inventés, absents du catalogue d'origine."""
    copie = tmp_path / "jeu"
    shutil.copytree(jeu_essai, copie)
    codes_reels = set(lire(jeu_essai, "referentiels", "produits.csv")["code_produit"])
    journal = injecter_erreurs(copie, multiplicateur=1.0, graine=7)
    for type_erreur in ("PRODUIT_RECREE", "EAN_INVALIDE", "PRODUIT_INCONNU"):
        lignes = journal.filter(pl.col("type_erreur") == type_erreur)["ligne_injectee"]
        codes_inventes = {code for ligne in lignes for code in re.findall(r"PR\d{5}", ligne)
                          if int(code[2:]) >= PREMIER_NUMERO_PRODUIT_INVENTE}
        assert codes_inventes, type_erreur
        assert not codes_inventes & codes_reels, type_erreur


# --- Catalogue ----------------------------------------------------------------

def test_catalogue_de_50000_produits_tous_differents():
    produits = referentiels.construire_produits(
        Parametres(nombre_produits_catalogue=50000, nombre_produits_par_pharmacie=1500), np.random.default_rng(3))
    assert len(produits) == 50000
    assert produits["code_produit"].is_unique().all()
    assert produits["libelle"].is_unique().all()
    assert produits["code_produit"].str.contains(FORMAT_CODE_PRODUIT).all()


def test_assez_de_variantes_dans_chaque_categorie():
    """Chaque catégorie a assez de combinaisons pour sa part de 50 000 produits, sans « lot de » inventé."""
    for categorie, (part, _tva, _prix, marques, types_produit, contenances) in referentiels.CATEGORIES.items():
        combinaisons = (len(marques) * len(types_produit) * len(contenances)
                        * len(referentiels.variantes_de_la_categorie(categorie)))
        assert combinaisons >= part * NOMBRE_PRODUITS_CATALOGUE_MAXIMUM * 1.1, categorie


# --- Ruptures -----------------------------------------------------------------

def test_au_plus_4_ruptures_en_meme_temps():
    """6 ruptures sur la même période, plafond de 4 : la pharmacie n'en subit que 4."""
    jour_debut = np.array([10, 10, 12, 15, 15, 20])
    jour_fin = np.array([40, 40, 40, 40, 40, 40])
    position_produit = np.array([1, 2, 3, 4, 5, 6])
    gardees = referentiels.choisir_ruptures_subies(jour_debut, jour_fin, position_produit, np.arange(10), 100, 4)
    assert list(gardees) == [0, 1, 2, 3]       # les premières dans l'ordre de leur début


def test_plafond_zero_aucune_rupture():
    gardees = referentiels.choisir_ruptures_subies(np.array([5]), np.array([9]), np.array([1]), np.array([1]), 20, 0)
    assert len(gardees) == 0


def test_rupture_hors_assortiment_ignoree():
    gardees = referentiels.choisir_ruptures_subies(np.array([5]), np.array([9]), np.array([7]), np.array([1, 2]), 20, 4)
    assert len(gardees) == 0


def test_rupture_gardee_apres_la_fin_des_autres():
    """Une 5e rupture qui commence après la fin des 4 premières est gardée."""
    jour_debut = np.array([0, 0, 0, 0, 50])
    jour_fin = np.array([20, 20, 20, 20, 60])
    gardees = referentiels.choisir_ruptures_subies(jour_debut, jour_fin, np.arange(5), np.arange(5), 100, 4)
    assert len(gardees) == 5


def test_jeu_construit_respecte_la_fourchette(jeu_essai):
    subies = lire(jeu_essai, "_verite_terrain", "ruptures_subies.csv")
    if subies.is_empty():
        pytest.skip("aucune rupture subie dans le petit jeu")
    maximum_permis = PARAMETRES_ESSAI.ruptures_simultanees_par_pharmacie[1]
    # Une ligne par pharmacie et par jour de rupture, puis le nombre de ruptures de chaque jour.
    jours_de_rupture = subies.with_columns(pl.col("date_debut", "date_fin").str.to_date()).select(
        "code_pharmacie", jour=pl.date_ranges("date_debut", "date_fin")).explode("jour")
    ruptures_par_jour = jours_de_rupture.group_by("code_pharmacie", "jour").len()
    assert ruptures_par_jour["len"].max() <= maximum_permis


def test_livraison_en_rupture_seulement_pendant_une_rupture_subie(jeu_essai):
    receptions = lire(jeu_essai, "achats", "lignes_reception_*.csv")
    en_rupture = receptions.filter(pl.col("motif_ecart") == "RUPTURE_FOURNISSEUR")
    subies = lire(jeu_essai, "_verite_terrain", "ruptures_subies.csv")
    assert en_rupture.join(subies, on=["code_pharmacie", "code_produit"], how="anti").is_empty()


# --- Tarifs -------------------------------------------------------------------

def test_un_tarif_par_pharmacie_produit_et_annee(jeu_essai):
    tarifs = lire(jeu_essai, "referentiels", "tarifs_vente.csv")
    assortiment = lire(jeu_essai, "referentiels", "assortiment.csv")
    assert not tarifs.select("code_pharmacie", "code_produit", "annee").is_duplicated().any()
    assert len(tarifs) == len(assortiment) * tarifs["annee"].n_unique()


def test_tarifs_de_la_pharmacie_test_sans_hasard():
    pharmacie = {"code_pharmacie": "PH0000", "est_pharmacie_test": True, "indice_prix": 1.0}
    produits = pl.DataFrame({"code_produit": ["PR00001", "PR00002"], "prix_public_conseille_ttc": [10.0, 20.0]})
    tarifs = referentiels.construire_tarifs_pharmacie(pharmacie, produits, np.array([0, 1]),
                                                      [2025, 2026], np.random.default_rng(1))
    assert tarifs["prix_vente_ttc"].to_list() == [10.0, 20.0, 10.0, 20.0]


# --- Disque et limites des outils lourds --------------------------------------

def test_refuse_si_disque_trop_petit(tmp_path, monkeypatch):
    EspaceDisque = namedtuple("EspaceDisque", "total used free")
    monkeypatch.setattr(construire_donnees.shutil, "disk_usage", lambda chemin: EspaceDisque(10, 10, 1000))
    sortie = tmp_path / "sortie"
    with pytest.raises(SystemExit):
        construire_donnees.main(["--sortie", str(sortie), "--pharmacies", "2"])
    assert not sortie.exists()


def test_estimation_de_la_taille():
    parametres = Parametres(nombre_pharmacies=2000, nombre_produits_par_pharmacie=1500)
    taille_go = construire_donnees.estimer_taille_du_jeu(parametres) / 1024 ** 3
    assert 50 < taille_go < 70          # environ 60 Go mesurés sur 2 ans


def test_erreurs_refusees_au_dela_de_300_pharmacies(tmp_path):
    sortie = tmp_path / "sortie"
    with pytest.raises(SystemExit):
        construire_donnees.main(["--sortie", str(sortie), "--pharmacies", "301", "--erreurs"])
    assert not sortie.exists()


@pytest.mark.parametrize("options", [["--pharmacies", "0"], ["--pharmacies", "300", "--assortiment", "5000"]])
def test_erreurs_refusees_sans_pharmacie_ou_avec_trop_de_produits(tmp_path, options):
    sortie = tmp_path / "sortie"
    with pytest.raises(SystemExit, match="erreurs"):
        construire_donnees.main(["--sortie", str(sortie), "--erreurs", *options])
    assert not sortie.exists()


def test_controle_refuse_trop_de_produits_references(jeu_essai, monkeypatch):
    monkeypatch.setattr(controler_coherence, "NOMBRE_PRODUITS_REFERENCES_MAXIMUM_CONTROLE", 10)
    assert controler_coherence.main(["--donnees", str(jeu_essai)]) == 3


def test_remplacer_compte_la_place_de_l_ancien_jeu(tmp_path, monkeypatch):
    """L'ancien jeu sera supprimé : sa place compte comme libre, seulement avec --remplacer."""
    EspaceDisque = namedtuple("EspaceDisque", "total used free")
    parametres = Parametres(nombre_pharmacies=0)
    necessaire = construire_donnees.ESPACE_A_LAISSER_LIBRE_OCTETS
    construire_donnees.preparer_dossier_sortie(tmp_path, remplacer=False)
    (tmp_path / "ventes").mkdir()
    (tmp_path / "ventes" / "ancien.csv").write_bytes(b"x" * 1000)
    monkeypatch.setattr(construire_donnees.shutil, "disk_usage", lambda chemin: EspaceDisque(0, 0, necessaire - 500))
    with pytest.raises(SystemExit):
        construire_donnees.verifier_espace_disque(tmp_path, parametres)
    construire_donnees.verifier_espace_disque(tmp_path, parametres, remplacer=True)


def test_controle_refuse_au_dela_de_300_pharmacies(jeu_essai, tmp_path):
    copie = tmp_path / "jeu"
    shutil.copytree(jeu_essai, copie)
    pharmacies = lire(copie, "referentiels", "pharmacies.csv")
    grand_referentiel = pl.concat([pharmacies] * 120)       # 480 lignes
    grand_referentiel.write_csv(copie / "referentiels" / "pharmacies.csv", separator=";", decimal_comma=True)
    assert controler_coherence.main(["--donnees", str(copie)]) == 3


@pytest.mark.parametrize("taille_catalogue", [2000, 50000])
def test_part_des_gros_vendeurs_stable(taille_catalogue):
    """Quel que soit le catalogue, environ 20 à 25 % de l'assortiment sont des gros vendeurs."""
    parametres = Parametres(nombre_pharmacies=3, nombre_produits_catalogue=taille_catalogue, nombre_produits_par_pharmacie=1500)
    aleatoire = np.random.default_rng(5)
    produits = referentiels.construire_produits(parametres, aleatoire)
    assortiments = referentiels.choisir_assortiments(["petite", "moyenne", "grande"], produits, parametres, aleatoire)
    seuil = referentiels.VENTES_SEMAINE_MINIMUM * referentiels.LIGNES_JOUR_POUR_UNE_UNITE_SEMAINE * 0.999
    for positions in assortiments:
        assert len(positions) == 1500 and len(set(positions)) == 1500
        part_gros_vendeurs = (produits["ventes_moyennes_jour"].to_numpy()[positions] >= seuil).mean()
        assert 0.18 < part_gros_vendeurs < 0.27


def test_assortiment_selon_la_taille_de_la_pharmacie():
    """Chaque pharmacie est dans la fourchette de sa taille, jusqu'au catalogue entier, sans doublon."""
    fourchettes = {"petite": (2000, 8000), "moyenne": (8000, 20000), "grande": (50000, 50000)}
    parametres = Parametres(nombre_produits_catalogue=50000, nombre_produits_par_pharmacie=fourchettes)
    aleatoire = np.random.default_rng(6)
    produits = referentiels.construire_produits(parametres, aleatoire)
    tailles = ["petite", "petite", "moyenne", "moyenne", "grande"]
    assortiments = referentiels.choisir_assortiments(tailles, produits, parametres, aleatoire)
    for taille, positions in zip(tailles, assortiments):
        minimum, maximum = fourchettes[taille]
        assert minimum <= len(positions) <= maximum
        assert len(np.unique(positions)) == len(positions)
    assert len(assortiments[0]) != len(assortiments[1])


def test_codes_ean_internes_jamais_reels():
    """Les codes EAN commencent par 29 (usage interne GS1) et leur clé de contrôle est juste."""
    produits = referentiels.construire_produits(
        Parametres(nombre_produits_catalogue=5000, nombre_produits_par_pharmacie=1500), np.random.default_rng(8))
    assert produits["code_ean13"].str.contains(r"^29\d{11}$").all()
    assert produits["code_ean13"].is_unique().all()
    debuts = produits["code_ean13"].str.head(12).cast(pl.Int64).to_numpy()
    assert produits["code_ean13"].to_list() == referentiels.calculer_ean13(debuts)
