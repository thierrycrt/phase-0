"""Tests des grands volumes : limites, codes produits, catalogue, ruptures, tarifs, disque."""
from __future__ import annotations

import re
import shutil
from collections import namedtuple

import numpy as np
import pandas as pd
import pytest

import construire_donnees
import controler_coherence
from construction import referentiels
from construction.erreurs import injecter_erreurs
from construction.parametres import (NOMBRE_PHARMACIES_MAXIMUM, NOMBRE_PRODUITS_CATALOGUE_MAXIMUM,
                                     PREMIER_NUMERO_PRODUIT_INVENTE, Parametres, code_produit)
from conftest import PARAMETRES_ESSAI

FORMAT_CODE_PRODUIT = re.compile(r"^PR\d{5}$")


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
    assert produits.code_produit.str.match(FORMAT_CODE_PRODUIT).all()


def test_faux_codes_jamais_sur_un_vrai_produit(jeu_essai, tmp_path):
    """Produits recréés, EAN invalides et produits inconnus : codes inventés, absents du catalogue d'origine."""
    copie = tmp_path / "jeu"
    shutil.copytree(jeu_essai, copie)
    codes_reels = set(lire(jeu_essai, "referentiels", "produits.csv").code_produit)
    journal = injecter_erreurs(copie, multiplicateur=1.0, graine=7)
    for type_erreur in ("PRODUIT_RECREE", "EAN_INVALIDE", "PRODUIT_INCONNU"):
        lignes = journal[journal.type_erreur == type_erreur].ligne_injectee
        codes_inventes = {code for ligne in lignes for code in re.findall(r"PR\d{5}", ligne)
                          if int(code[2:]) >= PREMIER_NUMERO_PRODUIT_INVENTE}
        assert codes_inventes, type_erreur
        assert not codes_inventes & codes_reels, type_erreur


# --- Catalogue ----------------------------------------------------------------

def test_catalogue_de_50000_produits_tous_differents():
    produits = referentiels.construire_produits(
        Parametres(nombre_produits_catalogue=50000, nombre_produits_par_pharmacie=1500), np.random.default_rng(3))
    assert len(produits) == 50000
    assert produits.code_produit.is_unique
    assert produits.libelle.is_unique
    assert produits.code_produit.str.match(FORMAT_CODE_PRODUIT).all()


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
    if subies.empty:
        pytest.skip("aucune rupture subie dans le petit jeu")
    maximum_permis = PARAMETRES_ESSAI.ruptures_simultanees_par_pharmacie[1]
    for _code_pharmacie, ruptures in subies.groupby("code_pharmacie"):
        jours = pd.concat([pd.Series(pd.date_range(ligne.date_debut, ligne.date_fin)) for ligne in ruptures.itertuples()])
        assert jours.value_counts().max() <= maximum_permis


def test_livraison_en_rupture_seulement_pendant_une_rupture_subie(jeu_essai):
    receptions = lire(jeu_essai, "achats", "lignes_reception_*.csv")
    en_rupture = receptions[receptions.motif_ecart == "RUPTURE_FOURNISSEUR"]
    subies = lire(jeu_essai, "_verite_terrain", "ruptures_subies.csv")
    couples_subis = set(zip(subies.code_pharmacie, subies.code_produit)) if not subies.empty else set()
    assert set(zip(en_rupture.code_pharmacie, en_rupture.code_produit)) <= couples_subis


# --- Tarifs -------------------------------------------------------------------

def test_un_tarif_par_pharmacie_produit_et_annee(jeu_essai):
    tarifs = lire(jeu_essai, "referentiels", "tarifs_vente.csv")
    assortiment = lire(jeu_essai, "referentiels", "assortiment.csv")
    assert not tarifs.duplicated(["code_pharmacie", "code_produit", "annee"]).any()
    assert len(tarifs) == len(assortiment) * tarifs.annee.nunique()


def test_tarifs_de_la_pharmacie_test_sans_hasard():
    Pharmacie = namedtuple("Pharmacie", "code_pharmacie est_pharmacie_test indice_prix")
    produits = pd.DataFrame({"code_produit": ["PR00001", "PR00002"], "prix_public_conseille_ttc": [10.0, 20.0]})
    tarifs = referentiels.construire_tarifs_pharmacie(Pharmacie("PH0000", True, 1.0), produits, np.array([0, 1]),
                                                      [2025, 2026], np.random.default_rng(1))
    assert list(tarifs.prix_vente_ttc) == [10.0, 20.0, 10.0, 20.0]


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


def test_controle_refuse_au_dela_de_300_pharmacies(jeu_essai, tmp_path):
    copie = tmp_path / "jeu"
    shutil.copytree(jeu_essai, copie)
    pharmacies = lire(copie, "referentiels", "pharmacies.csv")
    grand_referentiel = pd.concat([pharmacies] * 120, ignore_index=True)       # 360 lignes
    grand_referentiel.to_csv(copie / "referentiels" / "pharmacies.csv", sep=";", decimal=",", index=False)
    assert controler_coherence.main(["--donnees", str(copie)]) == 3


@pytest.mark.parametrize("taille_catalogue", [2000, 50000])
def test_part_des_gros_vendeurs_stable(taille_catalogue):
    """Quel que soit le catalogue, environ 20 à 25 % de l'assortiment sont des gros vendeurs."""
    parametres = Parametres(nombre_pharmacies=3, nombre_produits_catalogue=taille_catalogue, nombre_produits_par_pharmacie=1500)
    aleatoire = np.random.default_rng(5)
    produits = referentiels.construire_produits(parametres, aleatoire)
    assortiments = referentiels.choisir_assortiments(3, produits, parametres, aleatoire)
    seuil = referentiels.VENTES_SEMAINE_MINIMUM * referentiels.LIGNES_JOUR_POUR_UNE_UNITE_SEMAINE * 0.999
    for positions in assortiments:
        assert len(positions) == 1500 and len(set(positions)) == 1500
        part_gros_vendeurs = (produits.ventes_moyennes_jour.to_numpy()[positions] >= seuil).mean()
        assert 0.18 < part_gros_vendeurs < 0.27


def test_codes_ean_internes_jamais_reels():
    """Les codes EAN commencent par 29 (usage interne GS1) et leur clé de contrôle est juste."""
    produits = referentiels.construire_produits(
        Parametres(nombre_produits_catalogue=5000, nombre_produits_par_pharmacie=1500), np.random.default_rng(8))
    assert produits.code_ean13.str.match(r"^29\d{11}$").all()
    assert produits.code_ean13.is_unique
    debuts = produits.code_ean13.str[:12].astype("int64").to_numpy()
    assert list(produits.code_ean13) == referentiels.calculer_ean13(debuts)
