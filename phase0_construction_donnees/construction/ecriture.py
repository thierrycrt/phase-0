"""Écriture des fichiers CSV, confinée au dossier de sortie.

Format : UTF-8, séparateur « ; », décimale « , » (comme un export de logiciel d'officine).
Lecture avec Polars : pl.read_csv(fichier, separator=";", decimal_comma=True)
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import polars as pl
import polars.selectors as selecteurs

SOUS_DOSSIERS_AUTORISES = ("referentiels", "ventes", "achats", "stock", "marketing", "_verite_terrain")
# Un nom de fichier : lettres minuscules, chiffres, « _ » et « - » seulement.
FORMAT_NOM_FICHIER = re.compile(r"^[a-z0-9_\-]{1,80}$")


def preparer_pour_csv(table: pl.DataFrame) -> pl.DataFrame:
    """Garde l'écriture habituelle des fichiers : True / False pour les booléens, rien pour un texte vide."""
    return table.with_columns(
        selecteurs.boolean().replace_strict({True: "True", False: "False"}, return_dtype=pl.String),
        selecteurs.string().replace("", None))


class EcrivainCsv:
    """Écrit des tables dans dossier_sortie/sous_dossier/nom.csv, sans jamais sortir du dossier."""

    def __init__(self, dossier_sortie: Path) -> None:
        self.dossier_sortie = Path(dossier_sortie).resolve()
        self.fichiers_ecrits: dict[str, int] = {}   # chemin relatif -> nombre de lignes

    def chemin(self, sous_dossier: str, nom: str) -> Path:
        """Construit le chemin et refuse tout nom dangereux."""
        if sous_dossier not in SOUS_DOSSIERS_AUTORISES:
            raise ValueError(f"sous-dossier non autorisé : {sous_dossier!r}")
        if not FORMAT_NOM_FICHIER.match(nom):
            raise ValueError(f"nom de fichier non autorisé : {nom!r}")
        chemin = (self.dossier_sortie / sous_dossier / f"{nom}.csv").resolve()
        # Double vérification : le fichier doit rester dans le dossier de sortie.
        if self.dossier_sortie not in chemin.parents:
            raise ValueError("écriture hors du dossier de sortie refusée")
        return chemin

    def ecrire(self, sous_dossier: str, nom: str, table: pl.DataFrame) -> None:
        """Écrit la table. Si le fichier a déjà été écrit pendant cette exécution, on ajoute les lignes à la fin."""
        chemin = self.chemin(sous_dossier, nom)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        cle = f"{sous_dossier}/{nom}.csv"
        deja_ecrit = cle in self.fichiers_ecrits
        with open(chemin, "ab" if deja_ecrit else "wb") as ecriture:
            preparer_pour_csv(table).write_csv(ecriture, separator=";", decimal_comma=True,
                                               include_header=not deja_ecrit, date_format="%Y-%m-%d")
        self.fichiers_ecrits[cle] = self.fichiers_ecrits.get(cle, 0) + len(table)

    def ecrire_par_mois(self, sous_dossier: str, prefixe: str, table: pl.DataFrame, colonne_date: str) -> None:
        """Un fichier par mois : prefixe_AAAA-MM.csv."""
        if table.is_empty():
            return
        mois = table[colonne_date].dt.strftime("%Y-%m")
        for valeur_mois in mois.unique().sort():
            self.ecrire(sous_dossier, f"{prefixe}_{valeur_mois}", table.filter(mois == valeur_mois))

    def regrouper(self, ecrivain_pharmacie: "EcrivainCsv") -> None:
        """Ajoute à la fin de nos fichiers ceux écrits par un autre écrivain (une pharmacie simulée à part).

        Les fichiers sont recopiés dans l'ordre où l'autre écrivain les a créés.
        L'en-tête n'est gardé que si le fichier n'existe pas encore chez nous.
        Le résultat est identique, octet par octet, à une écriture directe.
        """
        for cle, nombre_lignes in ecrivain_pharmacie.fichiers_ecrits.items():
            sous_dossier, nom_fichier = cle.split("/")
            source = ecrivain_pharmacie.chemin(sous_dossier, nom_fichier.removesuffix(".csv"))
            destination = self.chemin(sous_dossier, nom_fichier.removesuffix(".csv"))
            destination.parent.mkdir(parents=True, exist_ok=True)
            deja_ecrit = cle in self.fichiers_ecrits
            with open(source, "rb") as lecture, open(destination, "ab" if deja_ecrit else "wb") as ecriture:
                if deja_ecrit:
                    lecture.readline()          # on saute l'en-tête, déjà présent
                shutil.copyfileobj(lecture, ecriture)
            self.fichiers_ecrits[cle] = self.fichiers_ecrits.get(cle, 0) + nombre_lignes
