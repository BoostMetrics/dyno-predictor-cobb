# dyno-predictor-cobb

[![CI](https://github.com/BoostMetrics/dyno-predictor-cobb/actions/workflows/ci.yml/badge.svg)](https://github.com/BoostMetrics/dyno-predictor-cobb/actions/workflows/ci.yml)

**Try it / Essayer :** [dyno-predictor-cobb.streamlit.app](https://dyno-predictor-cobb.streamlit.app)

[English](#english) · [Français](#français)

---

## English

### The question

Before buying parts, a client asks the tuner: **"How much power will I make?"**
This project answers with a range, not a single number:

> Power: about X hp (Y to Z in 8 cases out of 10)

It is a decision aid before a build, not a dyno certificate.

### Results

Two LightGBM models, one for peak power and one for peak torque, trained on
4,346 dyno runs of the 17 most tested models, from the Kaggle dataset
[COBB Tuning dyno data](https://www.kaggle.com/datasets/paxtonjacob/cobb-tuning-dyno-data).

| Model | MAPE | MAE |
|---|---|---|
| Baseline (median power by make) | 15.6 % | — |
| Power | **7.97 %** | **27.0 hp** |
| Torque | **6.15 %** | **28.3 Nm** |

Validation: 5-fold GroupKFold by vehicle (year and model), so a car is never in
training and test at the same time, like a new client. The baseline was measured
on all 4,888 runs, before the data fixes.

### How it works

```
Kaggle (COBB dyno runs)
  → raw      download, load timestamp (Europe/Paris)
  → clean    parse the free-text build sheet: boost, fuel, parts, stage
  → marts    one row per run: peaks, area under the curve, factory values
  → model    train, evaluate, upload to the Hugging Face Hub
  → app      Streamlit form, downloads the models from the Hub
```

Key choices:

- **Ratio target.** The model predicts `measured / factory` rather than raw
  horsepower. It learns the effect of the mods; the car is neutralised.
- **Factory reference.** `reference/factory_hp.csv` holds the factory power,
  torque and engine of each model and period (26 rows, one source per row).
- **Range from out-of-fold errors.** The 10 % and 90 % quantiles of
  `true / predicted`, per factory power band, give the 80 % range.
- **Data checked by hand.** Developer and economy maps excluded from training, typos such as
  "185psi" set to empty, GT-R runs typed as "Tesla" fixed, octane 98+
  classified as race fuel. Every step is logged with its score.

### Limits

- **Wheel power, not crank power.** The dyno measures at the wheels; the factory
  figure is at the crank.
- **COBB data.** Almost every car with upgraded parts is tuned, so "parts
  without a tune" is barely represented. The app warns when it meets that case.
- **17 models only.** On a model never seen in training, the error rises to
  about 13 % (measured on an earlier version of the data).
- **Free-text build sheets.** Parts are found with regular expressions, so some
  are missed. Octane is the US index (AKI).

### Run it

Python 3.14.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app downloads the models from the public Hugging Face repo
[BoostMetrics/dyno-predictor-cobb](https://huggingface.co/BoostMetrics/dyno-predictor-cobb).

To rebuild the data and retrain, add a `.env` file with `SEL` (salt for owner
names) and `HF_TOKEN` (Hugging Face write token), then:

```bash
python src/raw/download_data.py
python src/clean/clean.py
python src/marts/marts.py
python src/model/train.py
```

Owner names are hashed with the salt and never exported.

---

## Français

### La question

Avant d'acheter des pièces, le client demande au préparateur : **« Combien de
chevaux je vais sortir ? »** Ce projet répond par une fourchette, pas par un
chiffre unique :

> Power: about X hp (Y to Z in 8 cases out of 10)

C'est une aide à la décision avant une préparation, pas un certificat de banc.

### Résultats

Deux modèles LightGBM, un pour la puissance maximale et un pour le couple
maximal, entraînés sur 4 346 passages au banc des 17 modèles les plus testés, issus du
dataset Kaggle
[COBB Tuning dyno data](https://www.kaggle.com/datasets/paxtonjacob/cobb-tuning-dyno-data).

| Modèle | MAPE | MAE |
|---|---|---|
| Référence de base (médiane de puissance par marque) | 15,6 % | — |
| Puissance | **7,97 %** | **27,0 hp** |
| Couple | **6,15 %** | **28,3 Nm** |

Validation : GroupKFold à 5 paquets par véhicule (année et modèle). Une voiture
n'est jamais à la fois en entraînement et en test, comme un nouveau client. La
référence de base a été mesurée sur les 4 888 runs, avant les corrections de
données.

### Fonctionnement

```
Kaggle (runs de banc COBB)
  → raw      téléchargement, date de chargement (Europe/Paris)
  → clean    lecture de la fiche en texte libre : boost, carburant, pièces, stage
  → marts    une ligne par run : pics, aire sous la courbe, valeurs d'origine
  → model    entraînement, évaluation, envoi sur Hugging Face Hub
  → app      formulaire Streamlit, qui télécharge les modèles depuis le Hub
```

Choix principaux :

- **Cible en rapport.** Le modèle prédit `mesuré / origine` plutôt que des
  chevaux bruts. Il apprend l'effet des modifications ; la voiture est
  neutralisée.
- **Table de référence.** `reference/factory_hp.csv` contient la puissance, le
  couple et le moteur d'origine de chaque modèle et période (26 lignes, une
  source par ligne).
- **Fourchette tirée des erreurs hors paquet.** Les quantiles 10 % et 90 % de
  `vraie / prédite`, par tranche de puissance d'origine, donnent la fourchette à
  80 %.
- **Données vérifiées à la main.** Cartos de développement et économiques
  exclues de l'entraînement, fautes comme « 185psi » vidées, GT-R saisies « Tesla » corrigées,
  octane 98+ classé en carburant de course. Chaque étape est notée avec son
  score.

### Limites

- **Puissance aux roues, pas au moteur.** Le banc mesure aux roues ; la valeur
  d'origine est au vilebrequin.
- **Données COBB.** Presque toutes les voitures avec des pièces sont
  reprogrammées : le cas « pièces sans reprog » est quasi absent. L'app
  l'indique quand elle le rencontre.
- **17 modèles seulement.** Sur un modèle jamais vu à l'entraînement, l'erreur
  monte à environ 13 % (mesuré sur une version antérieure des données).
- **Fiches en texte libre.** Les pièces sont repérées par expressions
  régulières, certaines échappent. L'octane est l'indice américain (AKI).

### Lancer le projet

Python 3.14.

```bash
pip install -r requirements.txt
streamlit run app.py
```

L'app télécharge les modèles depuis le dépôt public Hugging Face
[BoostMetrics/dyno-predictor-cobb](https://huggingface.co/BoostMetrics/dyno-predictor-cobb).

Pour reconstruire les données et réentraîner, ajoute un fichier `.env` avec
`SEL` (sel pour les noms de propriétaires) et `HF_TOKEN` (token Hugging Face en
écriture), puis :

```bash
python src/raw/download_data.py
python src/clean/clean.py
python src/marts/marts.py
python src/model/train.py
```

Les noms des propriétaires sont hachés avec le sel et jamais exportés.