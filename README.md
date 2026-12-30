# Phase 0 — Construction des données

Cette phase fabrique des données de parapharmacie **fictives mais réalistes**.
Les fichiers ressemblent aux exports d'un logiciel de pharmacie.
La phase 1 les lira comme une vraie source : on pourra plus tard les remplacer par de vraies données.

Pour comprendre comment les données sont construites : [FONCTIONNEMENT.md](phase0_construction_donnees/FONCTIONNEMENT.md).

## Ce qui est construit (réglages par défaut)

* 2 000 pharmacies + 2 pharmacies test, `PH0000` et `PH9999` ;
* 50 000 produits au catalogue (+ 46 produits test), de 2 000 à 50 000 produits par pharmacie selon sa taille ;
* 2 ans de données jour par jour (01/12/2024 → 30/11/2026), fermé le dimanche et les jours fériés ;
* ventes en tickets de caisse, commandes, réceptions, unités gratuites, dotations, ruptures, démarque, inventaires ;
* têtes de gondole et vitrines, avec un effet réel sur les ventes **qui n'apparaît pas dans les tickets**.

## Lancer

Depuis la racine du dépôt, sous Linux ou Windows :

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows : .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest phase0_construction_donnees                                       # tests (quelques secondes)
python phase0_construction_donnees/construire_donnees.py --sortie data/brut --pharmacies 20 --produits 2000 --assortiment 1500   # petit jeu : 1 à 2 minutes
python phase0_construction_donnees/controler_coherence.py --donnees data/brut      # « Jeu cohérent. »
```

Avec Docker, depuis la racine du dépôt (l'image contient le code, `requirements.txt` et `configuration.toml`) :

```bash
mkdir data                                   # à créer avant, pour garder vos droits sur le dossier
docker build -f phase0_construction_donnees/Dockerfile -t phase0 .
# Petit jeu dans data/brut. Sans ces options : les volumes de configuration.toml (2 000 pharmacies, des centaines de Go).
docker run --rm --network none -v "$PWD/data:/app/data" phase0 --sortie /app/data/brut --pharmacies 20 --produits 2000 --assortiment 1500
```

Options : `--pharmacies N`, `--produits N`, `--assortiment N`, `--debut` et `--fin` (AAAA-MM-JJ),
`--graine N` (même graine = mêmes fichiers), `--sans-pharmacie-test`, `--remplacer`, `--processus N`,
`--erreurs` (voir plus bas).

## Configuration (`configuration.toml`)

Tous les réglages modifiables sont dans `configuration.toml`, **à la racine du dépôt**, à côté de ce README. Il suffit de changer une valeur et de relancer.
Docker : l'image copie `configuration.toml` au moment du `docker build`. Après une modification, reconstruire l'image.

| Section | Réglages | Par défaut |
|---|---|---|
| `[volume]` | nombre de pharmacies (2 000 au plus), taille du catalogue (50 000 au plus), pharmacies test | 2 000, 50 000, oui |
| `[nombre_produits_par_pharmacie]` | fourchette de produits référencés par pharmacie, selon sa taille (petite, moyenne, grande) | [2000, 8000], [8000, 20000], [20000, 50000] |
| `[ventes_grandes_pharmacies]` | plafond des ventes d'une grande pharmacie : unités par semaine, pour un nombre de produits référencés | 15 000 pour 29 000 |
| `[historique]` | date du dernier jour, temps d'historique en mois (72 au plus) | 30/11/2026, 24 mois |
| `[tetes_de_gondole]` | fourchette par pharmacie, selon sa taille (petite, moyenne, grande) | [3, 4], [4, 6], [6, 8] |
| `[vitrines]` | fourchette par pharmacie, selon sa taille | [1, 1], [1, 2], [2, 2] |
| `[ruptures]` | fourchette de ruptures fournisseur **en même temps** dans une pharmacie | [1, 4] |
| `[execution]` | graine du hasard, nombre de processus | 42, 1 |

* Une option de la ligne de commande (`--pharmacies`, `--produits`, `--processus`…) remplace la valeur du fichier.
* `--assortiment N` donne N produits à toutes les pharmacies. Avec `--produits N`, l'ajouter si le catalogue devient plus petit que les fourchettes.
* `--config autre_fichier.toml` lit un autre fichier, par exemple un fichier par taille de jeu.
* Le fichier est lu par `tomllib` (bibliothèque standard de Python) : il ne contient que des valeurs, jamais de code.
* Une clé inconnue, une faute de frappe ou une valeur hors bornes arrête le script avant toute écriture.

## Gros volumes (`--processus`)

`--processus N` simule N pharmacies en même temps, une par cœur du processeur.
Le jeu obtenu est **exactement le même** qu'avec un seul processus (vérifié par `tests/test_parallele.py`).
Chaque pharmacie est écrite dans un dossier temporaire `_temporaire_…`, puis recopiée dans l'ordre et supprimée.

```bash
# Jeu de référence de la V3
python phase0_construction_donnees/construire_donnees.py --sortie data/brut_21 --pharmacies 20 --produits 2000 --assortiment 1500 --processus 4
# Jeux de montée en charge de la V4
python phase0_construction_donnees/construire_donnees.py --sortie data/brut_100 --pharmacies 100 --produits 2000 --assortiment 1500 --processus 4
python phase0_construction_donnees/construire_donnees.py --sortie data/brut_300 --pharmacies 300 --produits 2000 --assortiment 1500 --processus 4
```

Repères mesurés sur un PC Linux à 4 cœurs (2 ans, 1 500 produits par pharmacie) :

| Pharmacies | 1 processus | 4 processus | Taille des CSV |
|---|---|---|---|
| 8 (+ test) | 58 s | 21 s | ≈ 0,2 Go |
| 100 (+ test) | ≈ 10 min (estimé) | ≈ 3,5 min (estimé) | ≈ 2,6 Go (estimé) |
| 300 (+ test) | ≈ 30 min (estimé) | ≈ 10 min (estimé) | ≈ 8 Go (estimé) |

Mémoire : environ 400 Mo par processus avec 1 500 produits par pharmacie, mais jusqu'à 5 Go avec 50 000 produits (sur 2 ans).
Choisir `--processus` selon la mémoire disponible. Le nombre de processus est limité à 61 (limite de Python sous Windows).

## Jusqu'à 2 000 pharmacies et 50 000 produits

```bash
python phase0_construction_donnees/construire_donnees.py --sortie data_2000/brut --pharmacies 2000 --produits 50000 --processus 4
```

| Règle | Détail |
|---|---|
| Limites | 2 000 pharmacies et 50 000 produits au plus |
| Codes produits | `PR` + 5 chiffres, soit 7 caractères : `PR00001` à `PR50000`. Produits test : `PR60001` à `PR60046` |
| Codes inventés par `--erreurs` | à partir de `PR70001` : jamais le code d'un vrai produit |
| Codes EAN | fictifs, préfixe `29` réservé par GS1 à l'usage interne : aucun produit vendu en magasin ne les porte |
| Catalogue | marque × type × variante (peau, goût, parfum, format…) × contenance : 50 000 produits tous différents |
| Assortiment | tiré dans la fourchette de la taille de la pharmacie. Le nombre de gros vendeurs est calculé sur la plus petite fourchette : il est à peu près le même partout, une grande pharmacie a surtout plus de petits vendeurs |
| Ruptures | chaque pharmacie reçoit un plafond de ruptures **en même temps**, tiré dans la fourchette `[ruptures]` de la configuration |
| Tarifs | calculés pharmacie par pharmacie : la mémoire ne grandit pas avec le nombre de pharmacies |
| Disque | le script estime la taille du jeu (≈ 28 octets par produit référencé et par jour) et refuse de commencer s'il manque de la place |
| `--erreurs` et `controler_coherence.py` | limités à 300 pharmacies et à 450 000 produits référencés au total (300 × 1 500) : avec les fourchettes par défaut, environ 30 pharmacies. Ils chargent des mois entiers en mémoire |

Taille estimée sur 2 ans avec 1 500 produits par pharmacie : environ 60 Go pour 2 000 pharmacies.
Essai mesuré : 12 pharmacies, catalogue de 50 000 produits, 4 processus : 38 s, jeu cohérent.

## Erreurs injectées (`--erreurs`)

Un vrai export n'est jamais propre. `--erreurs` abîme le jeu pour tester la phase 1.
`--erreurs 2` double le nombre d'erreurs. Les pharmacies test `PH0000` et `PH9999` ne sont jamais abîmées.

| Famille | Type d'erreur | Action attendue en phase 1 |
|---|---|---|
| Doublon | ligne de vente exportée deux fois ; ticket ré-exporté avec une autre heure ; produit recréé avec le même EAN ; pharmacie ou fournisseur saisi deux fois avec d'autres majuscules ou accents | REJETER |
| Technique | quantité ou prix vide ; quantité « deux » ; clé EAN fausse | REJETER |
| Bruit de texte | catégorie ou marque avec d'autres majuscules, accents ou espaces ; espaces autour d'un code ; point au lieu de virgule | CORRIGER |
| Métier | date dans le futur ; quantité reçue supérieure à la commande ; stock négatif | REJETER |
| Métier | retour client (quantité et montant négatifs) | ISOLER |
| Référence | produit vendu absent du catalogue | REJETER |
| Piège | produit offert à 0 € | GARDER |

Chaque erreur est notée dans `_verite_terrain/erreurs_injectees.csv`, avec la ligne d'origine et la ligne abîmée.
On peut donc retrouver le jeu propre exactement (c'est vérifié par `tests/test_erreurs.py`).
Les retours, dates futures, produits inconnus et produits offerts ajoutent un ticket : deux lignes au journal (en-tête et ligne).

Sur un jeu avec erreurs, `controler_coherence.py` s'arrête avec le code 2 : le nettoyage est le rôle de la phase 1.

## Fichiers produits

Format : CSV UTF-8, séparateur `;`, décimale `,`. Lecture : `polars.read_csv(fichier, separator=";", decimal_comma=True)`.

| Dossier | Fichiers | Contenu |
|---|---|---|
| `referentiels/` | `pharmacies`, `produits`, `fournisseurs`, `assortiment`, `tarifs_vente`, `emplacements`, `conditions_unites_gratuites` | données de base ; prix libres par pharmacie, revus chaque 1er janvier |
| `ventes/` | `tickets_AAAA-MM`, `lignes_tickets_AAAA-MM`, `manquants_AAAA-MM` | un ticket = heure, montant, remise fidélité, paiement ; ses lignes = produit, quantité, prix ; manquants = unités demandées mais pas servies (stock vide), notées au comptoir |
| `achats/` | `commandes_AAAA-MM`, `lignes_commande_AAAA-MM`, `lignes_reception_AAAA-MM`, `ruptures_fournisseurs` | commandes au laboratoire ou au grossiste ; réceptions avec unités gratuites et motif d'écart |
| `stock/` | `stock_initial`, `inventaires_AAAA-MM`, `demarque`, `dotations_gratuites` | stock de départ, stock de fin de mois, pertes, unités offertes |
| `marketing/` | `campagnes`, `diffusions` | campagnes des laboratoires ; produits exposés par emplacement et par période |
| `_verite_terrain/` | `effet_reel_diffusions`, `demande_perdue_par_mois`, `ruptures_subies`, `demande_attendue_pharmacies_test`, `erreurs_injectees` | **réservé à l'évaluation** des modèles : à ne pas utiliser pour les analyser |

## Règles métier simulées

1. **Demande** : popularité du produit × taille de la pharmacie × saison (solaire l'été, rhume l'hiver)
   × jour de la semaine × tendance annuelle × effet des mises en avant, avec du hasard.
2. **Ventes** : jamais plus que le stock. La demande non servie est perdue.
3. **Commandes** : le pharmacien recommande quand le stock passe sous un stock cible.
   En direct labo (1 fois par semaine ou toutes les 2 semaines, par colis, livré en 3 à 7 jours)
   ou au grossiste (chaque jour, à l'unité, livré le lendemain).
4. **Unités gratuites** : X unités offertes par palier commandé, en direct labo, selon `conditions_unites_gratuites`.
5. **Ruptures** : le laboratoire ne livre pas pendant 1 à 8 semaines. Une pharmacie en subit en même temps
   au plus le plafond tiré dans la fourchette de la configuration (1 à 4 par défaut)
   (la liste est dans `_verite_terrain/ruptures_subies`). Livraisons partielles occasionnelles.
6. **Démarque** : vol, casse, produits périmés.
7. **Têtes de gondole** : effet entre ×1,1 et ×4,5 (médiane ×1,75), montée en 2 jours,
   puis baisse pendant 7 jours (les clients ont déjà acheté). Vitrine : effet plus faible.

## Pharmacies test PH0000 et PH9999

Elles servent à contrôler les prévisions. Aucun hasard : on peut tout recalculer à la main.

Points communs :

* 20 produits pour `PH0000`, 26 pour `PH9999`, créés pour elles (`PR60001` à `PR60046`) ; aucune autre pharmacie ne les vend ;
* ouvertes du lundi au samedi, même les jours fériés ;
* commande chaque lundi, réception chaque jeudi, à l'unité ;
* stock de départ : 4 semaines de la plus forte vente ;
* pas de démarque ni d'unité gratuite ; deux lignes par ticket, paiement CB.

**`PH0000`, totalement fixe.** 5 produits à 1 vente par jour, 5 à 2, 5 à 5 et 5 à 10.
Chaque semaine : 540 ventes, 540 unités commandées, 540 unités reçues. La prévision doit tomber juste.

**`PH9999`, des variations connues.** Un seul effet par produit :

| Produits | Effet | Règle exacte |
|---|---|---|
| `PR60021` à `PR60024` | samedi | 2 fois plus de ventes le samedi |
| `PR60025` à `PR60028` | saison (solaire) | +80 % mi-juillet, −80 % mi-janvier |
| `PR60029` à `PR60032` | hausse | +2 % chaque mois |
| `PR60033` à `PR60036` | tête de gondole | ventes ×2, 2 semaines sur 8 |
| `PR60037` | vitrine | ventes ×1,5, 4 semaines sur 12 |
| `PR60038` | rupture passée | 6 livraisons perdues au milieu de la période : 2 semaines sans vente |
| `PR60039`, `PR60040` | risque de rupture : commande oubliée | plus de commande depuis 3 semaines : il reste 1 et 3 jours de vente à la fin |
| `PR60041`, `PR60042` | risque de rupture : laboratoire | 3 dernières livraisons perdues : il reste moins d'une semaine de stock |
| `PR60043`, `PR60044` | rupture en cours : laboratoire | 5 dernières livraisons perdues : stock vide à la fin |
| `PR60045`, `PR60046` | rupture en cours : commande oubliée | plus de commande depuis 4 semaines : stock vide à la fin |

À la fin des données, `PH9999` a donc 4 produits en rupture et 4 en risque de rupture. `PH0000` n'en a aucun.

La saison et la hausse sont calculées chaque lundi, puis arrondies à l'unité.
La demande exacte de chaque semaine, et des 4 semaines après la fin des données, est dans
`_verite_terrain/demande_attendue_pharmacies_test.csv`.

Jeu réduit aux deux pharmacies test (quelques secondes) : `--pharmacies 0`.
Pour noter les prévisions : `controler_predictions.py`, dans la phase 2 du projet V4.

## Contrôles de cohérence

`controler_coherence.py` relit les fichiers, sans réutiliser le code de la simulation :

| Code | Vérification |
|---|---|
| C01 | stock fin de mois = stock initial + reçu + gratuit + dotations − vendu − démarque |
| C02 | aucun stock négatif |
| C03 | montant d'un ticket = somme de ses lignes |
| C04 | prix vendu = tarif ; pas de vente le dimanche ; produit référencé |
| C05 | reçu ≤ commandé ; réception après la commande ; unités gratuites conformes |
| C06 | pas de chevauchement sur un emplacement |
| C07 | manquants : jour ouvert, produit référencé, total = demande perdue de la vérité terrain |

## Sécurité

* Pas d'accès réseau, pas de commande système, pas d'`eval` ni de `pickle` : vérifié par `tests/test_securite.py`.
* Avec `--processus`, Python transmet les données entre processus par son module standard `multiprocessing`.
  Seules nos propres données passent ainsi : aucun fichier extérieur n'est relu de cette façon.
* Écriture uniquement dans le dossier `--sortie`, avec des noms de fichiers contrôlés.
* Un dossier rempli n'est vidé qu'avec `--remplacer`, s'il contient `JEU_CONSTRUIT_PAR_PHASE0.txt`.
  Seuls les sous-dossiers créés par le script sont supprimés.
* Dans Docker : utilisateur sans droits d'administrateur, pas de réseau.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `phase0_construction_donnees/construire_donnees.py` | point d'entrée en ligne de commande |
| `phase0_construction_donnees/controler_coherence.py` | contrôles indépendants du jeu produit |
| `configuration.toml` (racine) | tous les réglages modifiables |
| `requirements.txt` (racine) | dépendances Python |
| `phase0_construction_donnees/construction/configuration.py` | lecture et vérification du fichier de configuration |
| `phase0_construction_donnees/construction/parametres.py` | réglages et leurs bornes |
| `phase0_construction_donnees/construction/calendrier.py` | jours fériés, ouverture, saisonnalité |
| `phase0_construction_donnees/construction/referentiels.py` | fournisseurs, produits, pharmacies, tarifs, unités gratuites, ruptures |
| `phase0_construction_donnees/construction/mises_en_avant.py` | campagnes, têtes de gondole, vitrines |
| `phase0_construction_donnees/construction/pharmacies_controle.py` | les deux pharmacies test, sans hasard |
| `phase0_construction_donnees/construction/simulation.py` | boucle jour par jour d'une pharmacie |
| `phase0_construction_donnees/construction/tickets.py` | découpe des ventes en tickets de caisse |
| `phase0_construction_donnees/construction/ecriture.py` | écriture sécurisée des CSV |
| `phase0_construction_donnees/construction/erreurs.py` | injection d'erreurs réalistes et journal |
| `phase0_construction_donnees/construction/orchestration.py` | enchaînement de toutes les étapes, simulation en parallèle |

Les marques citées rendent les données lisibles. Les prix, volumes et ruptures sont fictifs.
