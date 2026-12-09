# MM-CTR : Prédiction multimodale du CTR sur des vidéos courtes

Gate adaptatif multimodal (Task 1) et DIN avec similarité multimodale (Task 2), sur le challenge **MM-CTR** (EReL@MIR, WWW 2025).

Python · PyTorch · FuxiCTR · Kaggle (GPU T4 x2) · BERT · CLIP · InfoNCE · DIN

## 🎥 Vidéo de présentation

**[▶ Regarder la vidéo de présentation]([LIEN_DE_LA_VIDEO](https://drive.google.com/file/d/1s3ILGyJdfFFB1-EnUJV--kWDde_h0Ivp/view?usp=sharing))**

## Table des matières

- [Introduction](#introduction)
- [Données](#données)
- [Architecture du projet](#architecture-du-projet)
- [Partie 1 - Baseline DIN](#partie-1---baseline-din)
- [Partie 2 - Task 1 : embeddings multimodaux avec gate adaptatif](#partie-2---task-1--embeddings-multimodaux-avec-gate-adaptatif)
- [Partie 3 - Task 2 : DIN + similarité multimodale](#partie-3---task-2--din--similarité-multimodale)
- [Partie 4 - Cascade T1 + T2](#partie-4---cascade-t1--t2)
- [Résultats](#résultats)
- [Installation et utilisation](#installation-et-utilisation)
- [Conclusion](#conclusion)

## Introduction

### Description

Sur une plateforme de vidéos courtes, il faut prédire si un utilisateur va **cliquer** sur une vidéo. C'est le **CTR** (Click-Through Rate). Ce projet utilise le contenu des vidéos (le **texte** du titre et l'**image** de couverture) en plus de l'historique de l'utilisateur.

Le challenge comporte deux tâches :

- **Task 1** : construire un bon embedding multimodal pour chaque vidéo.
- **Task 2** : construire un modèle CTR qui utilise ces embeddings.

La métrique est l'**AUC de validation**.

### Objectifs

- Reproduire la baseline officielle (DIN) sur MicroLens_1M_x2
- Fusionner texte et image avec un **gate adaptatif** entraîné en contrastif (InfoNCE)
- Ajouter au DIN un module de **similarité multimodale** entre la vidéo cible et l'historique
- Combiner les deux tâches en **cascade** et mesurer le gain par rapport à la baseline

### Structure du projet

```
mmctr-multimodal-ctr/
├── notebooks/
│   ├── 01_baseline_DIN.ipynb               # Baseline officielle (grille de 4 essais)
│   ├── 02_task1_gate_multimodal.ipynb      # Task 1 : PCA, V1 à V4, gate adaptatif
│   ├── 03_task2_transformer_dcn_v1.ipynb   # Essai Transformer + DCN (sur-apprentissage)
│   └── 04_task2_DIN_sim_cascade.ipynb      # Task 2 (DIN + similarité) et cascade
├── src/
│   ├── DIN_Sim.py                          # Modèle DIN + module de similarité (FuxiCTR)
│   └── Transformer_DCN_Sim.py              # Modèle Transformer + DCNv2 (essai)
├── figures/                                # Schémas des architectures
├── rapport/
│   └── Rapport_MMCTR_complet.pdf           # Rapport détaillé (26 pages)
├── requirements.txt
└── README.md
```

## Données

Jeu **MicroLens_1M_x2**, téléchargé depuis le miroir ModelScope (`reczoo/MicroLens_1M_x2`, 866 Mo).

| Fichier | Lignes | Contenu |
|---|---|---|
| train | 6 155 540 | utilisateur, vidéo cible, historique, clic (0/1) |
| valid | 340 220 | mêmes colonnes (utilisé pour l'AUC) |
| test | 343 025 | sans label |
| item_info | 91 718 | 91 717 vidéos + ligne 0 (padding) : id, tags |
| item_raw_feature | 91 717 | embedding texte BERT (768), embedding image CLIP RN50 (1024), titre |

- **Historique** : les 64 dernières vidéos vues, complétées par des zéros à gauche.
- **CTR moyen** : environ 20 % de clics.
- **Limite** : les images brutes, l'audio et les vidéos ne sont pas disponibles (le serveur d'origine renvoie une erreur 403). Le projet utilise donc les embeddings BERT et CLIP fournis.

## Architecture du projet

```
 Texte (BERT 768)  ─┐
 Image (CLIP 1024) ─┼─► Modèle 1 : gate adaptatif ─► Table d'embeddings gelée
 Embedding de base ─┘        (InfoNCE)                        │
                                                              ▼
 Utilisateur + historique (64 vidéos) ──────► Modèle 2 : DIN + similarité ─► Probabilité de clic
```

| Composant | Technologie |
|---|---|
| Langage | Python 3 |
| Framework CTR | FuxiCTR 2.3.10 (dépôt officiel du challenge) |
| Deep learning | PyTorch |
| Données | Polars, NumPy, scikit-learn (PCA) |
| Calcul | Kaggle, 2 GPU T4, mode « Save & Run All » |

## Partie 1 - Baseline DIN

### Objectif

Obtenir le score de référence avec le modèle officiel **DIN** (Deep Interest Network).

### Fonctionnement

- Clonage du dépôt officiel et installation de FuxiCTR
- Lancement de la grille officielle de **4 configurations** avec `run_param_tuner.py`
- Meilleure configuration : embedding 64, lr 1e-3, batch 8192, dropout 0,1, attention [512, 256], MLP [1024, 512, 256]

**AUC de validation de la baseline : 0,7604**

Cette configuration est gardée telle quelle dans la suite, pour que le gain vienne de l'architecture et non d'un meilleur réglage.

## Partie 2 - Task 1 : embeddings multimodaux avec gate adaptatif

![Task 1](figures/task1_gate.png)

### Principe

1. **Réduction** : une PCA par modalité (texte 768 → 128, image 1024 → 128), avec 92,5 % et 73,8 % de variance gardée.
2. **Projection** : chaque modalité passe par Linear → GELU → Linear → LayerNorm, pour être dans le même espace.
3. **Gate** : un petit MLP (384 → 128 → 3) avec softmax donne un poids à chaque modalité (texte, image, base).
4. **Fusion pondérée** : somme des vecteurs multipliés par leurs poids, puis normalisation.

### Entraînement contrastif (InfoNCE)

Il n'y a pas de label de similarité entre vidéos. On utilise donc l'hypothèse suivante : **deux vidéos vues l'une après l'autre par un utilisateur sont proches**.

- 6 045 031 paires consécutives extraites des historiques
- Perte **InfoNCE** : rapproche les deux vidéos d'une paire et les éloigne des autres vidéos du batch
- Hyperparamètres standard : τ = 0,07, batch 4096, AdamW lr 1e-3, 3 époques
- Le gate a 166 019 paramètres

**Poids moyens appris** sur les 91 717 vidéos : texte **0,28**, image **0,33**, base **0,39**.

### Comparaison des variantes (DIN, AUC de validation)

| Variante | AUC |
|---|---|
| V1 : texte seul | 0,7559 |
| V2 : image seule | 0,7571 |
| V3 : concaténation puis PCA | 0,7542 |
| V4 : PCA par modalité puis concaténation | 0,7594 |
| **Gate adaptatif** | **0,7771** |

## Partie 3 - Task 2 : DIN + similarité multimodale

![Task 2](figures/task2_dinsim.png)

### Principe

- **Embedding de chaque vidéo** (192) : identifiant (64) + tags (64) + vecteur de la table multimodale projeté (64)
- **Attention DIN** : compare la vidéo cible à chaque vidéo de l'historique et donne un poids à chacune
- **Similarité multimodale** : cosinus entre la vidéo cible et les 64 vidéos de l'historique, résumé en 5 scores (max, moyenne, moyenne du top-5, moyenne des 16 plus récentes, fraction > 0,5), puis Linear (5 → 32) + ReLU
- **Concaténation** (544) → MLP → sigmoïde → probabilité de clic, entraîné avec la perte BCE

### Pourquoi les deux ?

L'attention du DIN apprend, à partir des clics, ce qui ressemble aux goûts de l'utilisateur. Le module de similarité apporte une information fixe et explicite sur le contenu (texte et image). Les deux sont complémentaires.

**AUC de validation : 0,7645** (avec la table officielle).

### Essai abandonné : Transformer + DCNv2

Inspiré de la solution gagnante du challenge. Avec 91,4 M de paramètres, il sur-apprend sur ce jeu : AUC 0,7490 (0,7433 avec la similarité), et environ 1 h par époque. Le DIN a donc été gardé.

## Partie 4 - Cascade T1 + T2

![Cascade](figures/cascade.png)

Le **modèle 1** (gate) produit la table d'embeddings gelée. Le **modèle 2** (DIN + similarité) l'utilise pour prédire le clic.

**AUC de validation : 0,7809**, soit **+0,0206** par rapport à la baseline.

## Résultats

| Modèle | AUC validation | Gain |
|---|---|---|
| Baseline DIN (officielle) | 0,7604 | – |
| Task 2 : DIN + similarité | 0,7645 | +0,0041 |
| Task 1 : gate adaptatif + DIN | 0,7771 | +0,0167 |
| **Cascade T1 + T2** | **0,7809** | **+0,0206** |
| Transformer + DCNv2 (essai) | 0,7490 | −0,0114 |

**Remarque** : ces scores sont sur la version **x2** du jeu de données. Ils ne sont pas comparables aux scores de la version x1 ni à ceux du classement Codabench.

## Installation et utilisation

### Prérequis

- Un compte **Kaggle** avec GPU (T4 x2 recommandé)
- Environ 31 Go de RAM

### Exécution sur Kaggle

1. Créer un notebook Kaggle et activer **GPU T4 x2** et **Internet**.
2. Importer un notebook du dossier `notebooks/` (File → Import Notebook).
3. Lancer avec **Save Version → Save & Run All (Commit)** : le notebook tourne en arrière-plan, même si le navigateur est fermé.
4. Ordre d'exécution :

```
01_baseline_DIN.ipynb               # 1. Baseline
02_task1_gate_multimodal.ipynb      # 2. Task 1 (crée la table d'embeddings)
04_task2_DIN_sim_cascade.ipynb      # 3. Task 2 + cascade (utilise la sortie du 2)
```

Chaque notebook clone le dépôt officiel et télécharge les données lui-même.

### Installation locale (optionnel)

```bash
git clone https://github.com/chaymaesemnoun24/mmctr-multimodal-ctr.git
cd mmctr-multimodal-ctr
pip install -r requirements.txt
```

## Conclusion

### Enseignements clés

- Une **fusion adaptative** (gate) fait mieux qu'une simple concaténation : 0,7771 contre 0,7594.
- L'entraînement **contrastif** sur les historiques donne de bons embeddings sans aucun label de similarité.
- La **similarité explicite** sur le contenu complète l'attention du DIN.
- Un modèle plus gros n'est pas toujours meilleur : le Transformer + DCNv2 a sur-appris.

### Limitations

- Images brutes inaccessibles : impossible de recalculer de meilleurs embeddings d'image
- Hyperparamètres du gate choisis à partir de valeurs standard, sans recherche systématique
- Une seule exécution par configuration (pas de moyenne sur plusieurs graines)

### Perspectives

- **Texte** : remplacer BERT par **bge-m3** ou **SBERT** multilingue, appliqué directement au titre chinois
- **Image** : remplacer CLIP RN50 par **SigLIP** ou **OpenCLIP ViT-L/14**, une fois les images brutes accessibles

## Références

- Dépôt officiel du challenge : [reczoo/WWW2025_MMCTR_Challenge](https://github.com/reczoo/WWW2025_MMCTR_Challenge)
- Zhou et al., *Deep Interest Network for Click-Through Rate Prediction*, KDD 2018
- Rapport détaillé : [rapport/Rapport_MMCTR_complet.pdf](rapport/Rapport_MMCTR_complet.pdf)

## Auteur

Chaymae Semnoun

Encadré par : M. Nfaoui

## Licence

Projet réalisé dans un cadre pédagogique : Master WISD, module Web Mining.

Faculté des Sciences Dhar El Mahraz (FSDM), Fès · A.U. 2026/2027
