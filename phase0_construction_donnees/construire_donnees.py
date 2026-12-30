#!/usr/bin/env python3
"""Phase 0 : construit un jeu de données de parapharmacie réaliste.

Les réglages sont dans configuration.toml, à la racine du dépôt (nombre de pharmacies, de produits, historique, têtes de gondole,
vitrines, ruptures, processus). Une option de la ligne de commande remplace la valeur du fichier.

Exemples :
    python phase0_construction_donnees/construire_donnees.py --sortie data/brut
    python phase0_construction_donnees/construire_donnees.py --sortie data/brut --config ma_configuration.toml
    python phase0_construction_donnees/construire_donnees.py --sortie data/essai --pharmacies 3
    python phase0_construction_donnees/construire_donnees.py --sortie data/brut --remplacer
    python phase0_construction_donnees/construire_donnees.py --sortie data/brut_300 --pharmacies 300 --processus 8

Sécurité :
  * pas d'accès réseau, pas de commande système ;
  * le script écrit uniquement dans le dossier --sortie ;
  * un dossier déjà rempli n'est vidé qu'avec --remplacer,
    et seulement s'il contient le fichier témoin laissé par ce script.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import shutil
import sys
from pathlib import Path

# Le dossier du script est ajouté au chemin pour trouver le paquet « construction ».
sys.path.insert(0, str(Path(__file__).resolve().parent))

from construction.configuration import FICHIER_CONFIGURATION_PAR_DEFAUT, lire_configuration  # noqa: E402
from construction.ecriture import SOUS_DOSSIERS_AUTORISES  # noqa: E402
from construction.erreurs import FICHIER_JOURNAL, injecter_erreurs  # noqa: E402
from construction.orchestration import NOMBRE_PROCESSUS_MAXIMUM, construire_jeu_de_donnees  # noqa: E402
from construction.parametres import Parametres  # noqa: E402
from construction.referentiels import TAILLES  # noqa: E402

FICHIER_TEMOIN = "JEU_CONSTRUIT_PAR_PHASE0.txt"

# Taille des CSV mesurée : environ 28 octets par produit référencé et par jour, pour chaque pharmacie.
OCTETS_PAR_PRODUIT_ET_PAR_JOUR = 28
# On garde 20 % de marge, et 1 Go libre en plus pour le système.
MARGE_ESPACE_DISQUE = 1.2
ESPACE_A_LAISSER_LIBRE_OCTETS = 1024 ** 3
# L'injection d'erreurs charge des mois entiers en mémoire : on la limite aux jeux moyens.
NOMBRE_PHARMACIES_MAXIMUM_AVEC_ERREURS = 300
# Une pharmacie peut avoir jusqu'à 50 000 produits : on limite aussi le total (300 pharmacies × 1 500 produits).
NOMBRE_PRODUITS_REFERENCES_MAXIMUM_AVEC_ERREURS = 450_000


def estimer_produits_references(parametres: Parametres) -> float:
    """Nombre total de produits référencés attendu : somme des assortiments de toutes les pharmacies."""
    # Les pharmacies test n'ont que 20 et 26 produits : leur taille ne compte pas.
    # Assortiment moyen : milieu de chaque fourchette, pondéré par la part de chaque taille de pharmacie.
    assortiment_moyen = sum(TAILLES[taille][0] * (minimum + maximum) / 2
                            for taille, (minimum, maximum) in parametres.nombre_produits_par_pharmacie.items())
    return parametres.nombre_pharmacies * assortiment_moyen


def estimer_taille_du_jeu(parametres: Parametres) -> int:
    """Taille approximative des CSV produits, en octets."""
    return int(estimer_produits_references(parametres) * parametres.nombre_jours * OCTETS_PAR_PRODUIT_ET_PAR_JOUR)


def taille_a_remplacer(dossier_sortie: Path) -> int:
    """Octets libérés par --remplacer : les fichiers de l'ancien jeu, si le dossier vient bien de ce script."""
    if not (dossier_sortie / FICHIER_TEMOIN).is_file():
        return 0
    sous_dossiers = [dossier_sortie / nom for nom in SOUS_DOSSIERS_AUTORISES]
    return sum(fichier.stat().st_size for sous_dossier in sous_dossiers if not sous_dossier.is_symlink()
               for fichier in sous_dossier.glob("*.csv"))


def verifier_espace_disque(dossier_sortie: Path, parametres: Parametres, remplacer: bool = False) -> None:
    """Refuse de commencer si le disque n'a pas assez de place pour le jeu estimé."""
    dossier_existant = dossier_sortie.resolve()
    while not dossier_existant.exists():
        dossier_existant = dossier_existant.parent
    espace_libre = shutil.disk_usage(dossier_existant).free
    if remplacer:
        espace_libre += taille_a_remplacer(dossier_sortie)
    espace_necessaire = int(estimer_taille_du_jeu(parametres) * MARGE_ESPACE_DISQUE) + ESPACE_A_LAISSER_LIBRE_OCTETS
    if espace_libre < espace_necessaire:
        raise SystemExit(f"Refus : il faut environ {espace_necessaire / 1024 ** 3:.1f} Go libres, "
                         f"le disque n'en a que {espace_libre / 1024 ** 3:.1f}.")


def preparer_dossier_sortie(dossier_sortie: Path, remplacer: bool) -> None:
    """Vérifie le dossier de sortie avant d'écrire quoi que ce soit."""
    dossier = dossier_sortie.resolve()
    if dossier == Path(dossier.anchor) or dossier == Path.home().resolve():
        raise SystemExit("Refus : choisis un sous-dossier dédié, pas la racine ni le dossier personnel.")
    if dossier.exists():
        if not dossier.is_dir():
            raise SystemExit(f"Refus : {dossier} existe et n'est pas un dossier.")
        if any(dossier.iterdir()):
            if not remplacer:
                raise SystemExit(f"Refus : {dossier} n'est pas vide. Ajoute --remplacer pour reconstruire le jeu.")
            if not (dossier / FICHIER_TEMOIN).is_file():
                raise SystemExit(f"Refus : {dossier} ne vient pas de ce script ({FICHIER_TEMOIN} absent).")
            # On ne supprime que ce que le script a créé.
            for nom in SOUS_DOSSIERS_AUTORISES:
                sous_dossier = dossier / nom
                if sous_dossier.is_dir() and not sous_dossier.is_symlink():
                    shutil.rmtree(sous_dossier)
            (dossier / "manifeste.json").unlink(missing_ok=True)
    dossier.mkdir(parents=True, exist_ok=True)
    (dossier / FICHIER_TEMOIN).write_text("Jeu de données construit par phase0_construction_donnees.\n", encoding="utf-8")


def lire_arguments(arguments: list[str] | None) -> argparse.Namespace:
    lecteur = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    lecteur.add_argument("--sortie", type=Path, required=True, help="dossier de sortie (créé si besoin)")
    lecteur.add_argument("--config", type=Path, default=FICHIER_CONFIGURATION_PAR_DEFAUT,
                         help="fichier de configuration (défaut : configuration.toml à la racine du dépôt)")
    # Les options suivantes remplacent la valeur du fichier de configuration quand elles sont données.
    lecteur.add_argument("--pharmacies", type=int, help="nombre de pharmacies, hors pharmacies test (2000 au plus)")
    lecteur.add_argument("--produits", type=int, help="taille du catalogue (50000 au plus)")
    lecteur.add_argument("--assortiment", type=int, help="produits référencés par pharmacie : le même nombre pour toutes les tailles")
    lecteur.add_argument("--debut", type=dt.date.fromisoformat, help="AAAA-MM-JJ (remplace la durée d'historique)")
    lecteur.add_argument("--fin", type=dt.date.fromisoformat, help="AAAA-MM-JJ")
    lecteur.add_argument("--graine", type=int, help="même graine = mêmes fichiers")
    lecteur.add_argument("--sans-pharmacie-test", action="store_true",
                         help="ne construit pas les deux pharmacies test (PH0000 et PH9999)")
    lecteur.add_argument("--processus", type=int, help="pharmacies simulées en même temps. Le jeu obtenu est le même.")
    lecteur.add_argument("--remplacer", action="store_true", help="reconstruire un jeu existant")
    lecteur.add_argument("--erreurs", type=float, nargs="?", const=1.0, default=None, metavar="MULTIPLICATEUR",
                         help="ajoute des erreurs réalistes pour tester la phase 1 (1 = taux normal, 2 = double)")
    return lecteur.parse_args(arguments)


def parametres_et_processus(options: argparse.Namespace) -> tuple[Parametres, int]:
    """Valeurs du fichier de configuration, remplacées par les options données en ligne de commande."""
    configuration = lire_configuration(options.config)
    parametres = configuration["parametres"]
    remplacements = {
        "nombre_pharmacies": options.pharmacies, "nombre_produits_catalogue": options.produits,
        "nombre_produits_par_pharmacie": options.assortiment, "graine_aleatoire": options.graine,
        "date_fin": options.fin, "date_debut": options.debut,
    }
    if options.fin is not None and options.debut is None:
        # Nouvelle fin, même durée d'historique.
        remplacements["date_debut"] = options.fin - (parametres.date_fin - parametres.date_debut)
    if options.sans_pharmacie_test:
        remplacements["avec_pharmacie_test"] = False
    parametres = dataclasses.replace(parametres, **{nom: valeur for nom, valeur in remplacements.items()
                                                    if valeur is not None})
    processus = options.processus if options.processus is not None else configuration["processus"]
    return parametres, processus


def main(arguments: list[str] | None = None) -> int:
    options = lire_arguments(arguments)
    try:
        parametres, processus = parametres_et_processus(options)
    except ValueError as erreur:
        raise SystemExit(f"Paramètre invalide : {erreur}")
    if not 1 <= processus <= NOMBRE_PROCESSUS_MAXIMUM:
        raise SystemExit(f"Paramètre invalide : processus doit être entre 1 et {NOMBRE_PROCESSUS_MAXIMUM}")
    if options.erreurs is not None and not 0 < options.erreurs <= 20:
        raise SystemExit("Paramètre invalide : --erreurs doit être entre 0 et 20")
    if options.erreurs is not None and parametres.nombre_pharmacies > NOMBRE_PHARMACIES_MAXIMUM_AVEC_ERREURS:
        raise SystemExit(f"Paramètre invalide : --erreurs est limité à {NOMBRE_PHARMACIES_MAXIMUM_AVEC_ERREURS} pharmacies "
                         "(l'injection charge des mois entiers en mémoire).")
    if options.erreurs is not None and parametres.nombre_pharmacies == 0:
        raise SystemExit("Paramètre invalide : --erreurs demande au moins une pharmacie "
                         "(les pharmacies test ne sont jamais abîmées).")
    if (options.erreurs is not None
            and estimer_produits_references(parametres) > NOMBRE_PRODUITS_REFERENCES_MAXIMUM_AVEC_ERREURS):
        raise SystemExit("Paramètre invalide : trop de données pour --erreurs, qui charge des mois entiers en mémoire. "
                         "Réduis --pharmacies ou --assortiment (pharmacies × produits par pharmacie : "
                         f"{NOMBRE_PRODUITS_REFERENCES_MAXIMUM_AVEC_ERREURS} au plus).")
    verifier_espace_disque(options.sortie, parametres, options.remplacer)
    print(f"Configuration : {options.config.resolve()}")
    print(f"{parametres.nombre_pharmacies} pharmacies, {parametres.nombre_produits_catalogue} produits, "
          f"du {parametres.date_debut} au {parametres.date_fin}, {processus} processus")
    print(f"Taille estimée du jeu : {estimer_taille_du_jeu(parametres) / 1024 ** 3:.1f} Go")
    preparer_dossier_sortie(options.sortie, options.remplacer)
    resume = construire_jeu_de_donnees(parametres, options.sortie, nombre_processus=processus)
    if options.erreurs is not None:
        journal = injecter_erreurs(options.sortie, options.erreurs, parametres.graine_aleatoire)
        print(f"Erreurs injectées : {len(journal)} (liste : _verite_terrain/{FICHIER_JOURNAL})")
    print(f"Terminé en {resume['duree_secondes']} s : {options.sortie.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
