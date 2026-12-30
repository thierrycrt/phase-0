"""Tests du fichier de configuration (configuration.toml)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

import construire_donnees
from construction import referentiels
from construction.configuration import FICHIER_CONFIGURATION_PAR_DEFAUT, date_de_debut, lire_configuration
from construction.parametres import Parametres

TEXTE_PAR_DEFAUT = FICHIER_CONFIGURATION_PAR_DEFAUT.read_text(encoding="utf-8")


def ecrire_configuration(dossier, texte):
    chemin = dossier / "configuration.toml"
    chemin.write_text(texte, encoding="utf-8")
    return chemin


def test_fichier_par_defaut_valide():
    """Les volumes du fichier changent selon le besoin : on vérifie seulement qu'il est lu et accepté."""
    configuration = lire_configuration(FICHIER_CONFIGURATION_PAR_DEFAUT)
    assert configuration["parametres"].nombre_produits_par_pharmacie == {
        "petite": (2000, 8000), "moyenne": (8000, 20000), "grande": (20000, 50000)}


def test_option_assortiment_vaut_pour_toutes_les_tailles(tmp_path):
    options = construire_donnees.lire_arguments(["--sortie", str(tmp_path / "s"), "--assortiment", "1500"])
    parametres, _processus = construire_donnees.parametres_et_processus(options)
    assert set(parametres.nombre_produits_par_pharmacie.values()) == {(1500, 1500)}


@pytest.mark.parametrize("date_fin, duree_mois, debut_attendu", [
    (dt.date(2026, 11, 30), 24, dt.date(2024, 12, 1)),
    (dt.date(2026, 11, 30), 12, dt.date(2025, 12, 1)),
    (dt.date(2025, 12, 31), 6, dt.date(2025, 7, 1)),
])
def test_date_de_debut_selon_la_duree(date_fin, duree_mois, debut_attendu):
    assert date_de_debut(date_fin, duree_mois) == debut_attendu


def test_historique_de_36_mois(tmp_path):
    chemin = ecrire_configuration(tmp_path, TEXTE_PAR_DEFAUT.replace("duree_mois = 24", "duree_mois = 36"))
    parametres = lire_configuration(chemin)["parametres"]
    assert parametres.date_debut == dt.date(2023, 12, 1)


@pytest.mark.parametrize("ancien, nouveau", [
    ("nombre_pharmacies = 20", "nombre_pharmacies = \"20\""),      # texte au lieu d'un nombre
    ("nombre_pharmacies = 20", "nombre_pharmacies = 2001"),        # au-delà de la limite
    ("duree_mois = 24", "duree_mois = 0"),
    ("duree_mois = 24", "duree_mois = 73"),
    ("petite = [3, 4]", "petite = [4, 3]"),                        # fourchette à l'envers
    ("petite = [3, 4]", "petite = [0, 4]"),                        # au moins 1 tête de gondole
    ("petite = [2000, 8000]", "petite = [8000, 2000]"),
    ("petite = [2000, 8000]", "petite = 2000"),                    # un nombre au lieu d'une fourchette
    ("grande = [20000, 50000]", "grande = [20000, 50001]"),        # plus que le catalogue
    ("simultanees_par_pharmacie = [1, 4]", "simultanees_par_pharmacie = [1]"),
    ("unites_par_semaine = 15000", "unites_par_semaine = 0"),
    ("nombre_produits = 29000", "nombre_produits = \"29000\""),
    ("petite = [1, 1]", "petite = 1"),                             # crochets oubliés
    ("simultanees_par_pharmacie = [1, 4]", "simultanees_par_pharmacie = 4"),
    ("graine = 42", "grainee = 42"),                               # clé mal écrite
    ("[execution]", "[execution]\nautre = 1"),                     # clé inconnue
    ("date_fin = 2026-11-30", "date_fin = \"30/11/2026\""),
])
def test_valeur_fausse_refusee(tmp_path, ancien, nouveau):
    assert TEXTE_PAR_DEFAUT.count(ancien) == 1
    chemin = ecrire_configuration(tmp_path, TEXTE_PAR_DEFAUT.replace(ancien, nouveau))
    with pytest.raises(ValueError):
        lire_configuration(chemin)


def test_fichier_mal_ecrit_ou_absent(tmp_path):
    with pytest.raises(ValueError):
        lire_configuration(ecrire_configuration(tmp_path, "[volume\nnombre = "))
    with pytest.raises(ValueError):
        lire_configuration(tmp_path / "absent.toml")


def test_ligne_de_commande_remplace_le_fichier(tmp_path):
    chemin = ecrire_configuration(tmp_path, TEXTE_PAR_DEFAUT.replace("processus = 1", "processus = 3"))
    options = construire_donnees.lire_arguments(["--sortie", str(tmp_path / "s"), "--config", str(chemin),
                                                 "--pharmacies", "7", "--fin", "2025-12-31"])
    parametres, processus = construire_donnees.parametres_et_processus(options)
    assert parametres.nombre_pharmacies == 7
    assert parametres.date_fin == dt.date(2025, 12, 31)
    assert parametres.nombre_jours == Parametres().nombre_jours      # même durée d'historique
    assert processus == 3


def test_configuration_invalide_arrete_avant_ecriture(tmp_path):
    chemin = ecrire_configuration(tmp_path, TEXTE_PAR_DEFAUT.replace("moyenne = [4, 6]", "moyenne = [4, 60]"))
    sortie = tmp_path / "sortie"
    with pytest.raises(SystemExit):
        construire_donnees.main(["--sortie", str(sortie), "--config", str(chemin)])
    assert not sortie.exists()


def test_fourchettes_de_tetes_de_gondole_respectees():
    fourchettes = {"petite": (2, 2), "moyenne": (5, 5), "grande": (9, 10)}
    parametres = Parametres(nombre_pharmacies=60, tetes_de_gondole_par_taille=fourchettes)
    pharmacies = referentiels.construire_pharmacies(parametres, np.random.default_rng(4))
    pharmacies = pharmacies.filter(~pl.col("est_pharmacie_test"))
    for pharmacie in pharmacies.iter_rows(named=True):
        minimum, maximum = fourchettes[pharmacie["taille"]]
        assert minimum <= pharmacie["nombre_tetes_de_gondole"] <= maximum
