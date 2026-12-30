# Phase 0 — Comment ça marche

Ce document explique, en une page, comment la phase 0 construit les données.
Pour lancer le script et connaître les options, voir le [README](../README.md).

## Le principe

On ne tire pas des ventes au hasard.
On **simule des pharmacies** jour par jour : des clients achètent, le stock baisse, le pharmacien recommande, les livraisons arrivent.
Les fichiers sont le journal de cette simulation. Ils sont donc cohérents entre eux, comme dans un vrai logiciel.

## Les étapes

```mermaid
flowchart LR
    A[1. Référentiels] --> B[2. Mises en avant]
    B --> C[3. Simulation<br>jour par jour]
    C --> D[4. Tickets de caisse]
    D --> E[5. Fichiers CSV]
    E -. option --erreurs .-> F[6. Erreurs injectées]
```

1. **Référentiels** (`referentiels.py`) : on crée les fournisseurs, le catalogue de produits, les pharmacies,
   leur assortiment, leurs prix de vente, les offres d'unités gratuites et les périodes de rupture.
2. **Mises en avant** (`mises_en_avant.py`) : on planifie les campagnes des laboratoires,
   puis, pour chaque pharmacie, quel produit va en tête de gondole ou en vitrine, et quand.
3. **Simulation** (`simulation.py`) : pour chaque pharmacie, on calcule d'abord la demande des clients,
   puis on avance jour par jour (voir plus bas).
4. **Tickets** (`tickets.py`) : les ventes du jour sont réparties en tickets de caisse, avec une heure et un mode de paiement.
5. **Fichiers** (`ecriture.py`) : tout est écrit en CSV, un fichier par mois pour les gros volumes.
6. **Erreurs** (`erreurs.py`, facultatif) : on abîme une partie des fichiers pour tester la phase 1.

`orchestration.py` enchaîne ces étapes. `construire_donnees.py` est le point d'entrée.

## Une journée dans une pharmacie

Pour un jour ouvert, la simulation fait, dans l'ordre :

| Étape | Ce qui se passe |
|---|---|
| 1. Réception | Les commandes livrées ce jour entrent en stock, avec leurs unités gratuites et les dotations. |
| 2. Ventes | Les clients achètent. On ne vend jamais plus que le stock : le reste est une vente perdue, notée dans les manquants. |
| 3. Démarque | Quelques unités disparaissent : vol, casse, produits périmés. |
| 4. Commande | Si le stock prévu passe sous le stock cible, le pharmacien commande au laboratoire ou au grossiste. |

Le dimanche et les jours fériés, il ne se passe rien.

## D'où vient la demande

Pour chaque produit et chaque jour, la demande multiplie plusieurs facteurs :

> popularité du produit × taille de la pharmacie × saison × jour de la semaine × tendance × effet de mise en avant

Il y a deux sortes de produits :

* **gros vendeurs** (environ 480 par pharmacie avec les réglages par défaut, quelle que soit sa taille) : chacun vise entre 3 et 7 unités par semaine ;
* **petits vendeurs** (les autres) : souvent moins d'1 unité par semaine, jamais plus de 2,5 en moyenne.
  Dans une grande pharmacie, leur total est plafonné (section `[ventes_grandes_pharmacies]` de la configuration) : environ 15 000 unités par semaine, gros vendeurs compris, pour 29 000 produits.

Résultat avec 1 500 produits par pharmacie : environ 160 tickets par jour et 2 200 unités par semaine par pharmacie.

Le hasard est ajouté par-dessus, pour que les ventes soient irrégulières comme dans la réalité.
Exemple : un spray solaire se vend 2 fois plus en juillet. S'il est en tête de gondole, il se vend encore environ 1,75 fois plus.

## Ce qui est caché exprès

Les tickets **ne disent pas** si un produit était en tête de gondole.
L'effet n'est visible que dans les volumes : c'est le sujet de l'analyse à venir.

La vraie valeur des effets est rangée dans `_verite_terrain/`.
Ce dossier sert uniquement à **noter** les modèles, jamais à les construire.

## Comment on sait que les données sont justes

* **La pharmacie test `PH0000`** : totalement fixe. Mêmes ventes, commandes et réceptions chaque semaine.
* **La pharmacie test `PH9999`** : des variations connues (samedi, saison, hausse, tête de gondole ×2, vitrine ×1,5, ruptures).
  On peut tout recalculer à la main.
* **Le contrôle de cohérence** (`controler_coherence.py`) relit les fichiers sans utiliser le code de la simulation.
  Par exemple : stock de fin de mois = stock initial + reçu − vendu − démarque.
* **Les tests** (`tests/`) vérifient les briques, la cohérence, la reproductibilité (même graine = mêmes fichiers),
  le réalisme (saisons, effet des têtes de gondole) et la sécurité.
* **Les erreurs injectées** sont toutes notées dans un journal. On peut retrouver le jeu propre exactement.
