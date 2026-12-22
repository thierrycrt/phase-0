"""Tests de la simulation en parallèle (option --processus)."""
from __future__ import annotations

import json

import pytest

import construire_donnees
from construction.orchestration import construire_jeu_de_donnees
from conftest import PARAMETRES_ESSAI


def lister_fichiers(dossier):
    """Chemins relatifs de tous les fichiers du jeu, sauf le manifeste (il contient la durée)."""
    return sorted(str(chemin.relative_to(dossier)) for chemin in dossier.rglob("*")
                  if chemin.is_file() and chemin.name != "manifeste.json")


def test_parallele_donne_les_memes_fichiers(jeu_essai, tmp_path):
    """Avec la même graine, 3 processus donnent exactement les mêmes fichiers qu'un seul."""
    construire_jeu_de_donnees(PARAMETRES_ESSAI, tmp_path, afficher=lambda message: None, nombre_processus=3)
    fichiers_un_processus = lister_fichiers(jeu_essai)
    assert lister_fichiers(tmp_path) == fichiers_un_processus
    for fichier in fichiers_un_processus:
        assert (tmp_path / fichier).read_bytes() == (jeu_essai / fichier).read_bytes(), fichier


def test_parallele_meme_manifeste(jeu_essai, tmp_path):
    """Les totaux et le nombre de lignes par fichier sont les mêmes, dans le même ordre."""
    construire_jeu_de_donnees(PARAMETRES_ESSAI, tmp_path, afficher=lambda message: None, nombre_processus=2)
    manifeste_un = json.loads((jeu_essai / "manifeste.json").read_text(encoding="utf-8"))
    manifeste_deux = json.loads((tmp_path / "manifeste.json").read_text(encoding="utf-8"))
    assert manifeste_deux["totaux"] == manifeste_un["totaux"]
    assert list(manifeste_deux["fichiers"].items()) == list(manifeste_un["fichiers"].items())


def test_aucun_dossier_temporaire_laisse(tmp_path):
    construire_jeu_de_donnees(PARAMETRES_ESSAI, tmp_path, afficher=lambda message: None, nombre_processus=2)
    assert not [chemin for chemin in tmp_path.iterdir() if chemin.name.startswith("_temporaire_")]


@pytest.mark.parametrize("nombre_processus", [0, -1, 1000])
def test_nombre_de_processus_invalide_refuse(tmp_path, nombre_processus):
    sortie = tmp_path / "sortie"
    with pytest.raises(SystemExit):
        construire_donnees.main(["--sortie", str(sortie), "--processus", str(nombre_processus)])
    assert not sortie.exists()
    with pytest.raises(ValueError):
        construire_jeu_de_donnees(PARAMETRES_ESSAI, tmp_path, afficher=lambda message: None,
                                  nombre_processus=nombre_processus)
