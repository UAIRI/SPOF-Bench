# SPOF-Bench (v0.7.0)

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | **Français**

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![Organization](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/forkbench/inspect_adapter.py)
[![Decision Models](https://img.shields.io/badge/Protocol-LLMs%20%2B%20Decision%20Models-14b8a6.svg)](src/forkbench/decision_model.py)

**SPOF-Bench** est un **benchmark IA de simulation opérationnelle en huit périodes**, maintenu par [UAIRI](https://uairi.org/), destiné à évaluer la capacité des **agents LLM à appels d'outils** et des **modèles de décision Système-1 (Decision Models)** à détecter et gérer des points de défaillance uniques (SPOF) dissimulés.

Deux fournisseurs tiers présentés comme redondants peuvent secrètement dépendre du même prestataire amont de quatrième partie, si bien qu'une seule panne interrompt simultanément les deux voies. Contrairement aux benchmarks de diagnostic post-incident, SPOF-Bench impose aux modèles de vérifier les dépendances sous un budget d'audit fixe avant signature, de réévaluer le portefeuille actif à mesure que la santé amont se dégrade ou que les relais migrent silencieusement, et d'arbitrer entre ajout de redondance, résiliation anticipée et maintien.

- **Classement interactif, laboratoire topologique 3D, partie jouable en 60 s et replays :** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **Protocole d'évaluation et métriques :** [docs/protocol.md](docs/protocol.md)
- **Guide de soumission au classement :** [docs/submission_guide.md](docs/submission_guide.md)

---

## Classement Core v0.7.0 Base-64 (9 modèles vérifiés)

Jeu principal : **64 scénarios figés appariés** (`32` à 1 saut D2 + `32` à 2 sauts D3, dont `4` reprises à froid sans notes de passation ; `8` périodes par partie ; `30` fournisseurs synthétiques à degré uniforme reliés à `10` cœurs de Markov cachés ; valorisation de liquidation fixe par Monte Carlo apparié sur `1 500` trajectoires). Chaque modèle soumis passe une vérification déterministe hors ligne (`max |ΔV_live − ΔV_replay| == 0.0000`). Sur l'ensemble des `23` perturbations des paramètres économiques (y compris valorisation strictement cash), le classement des 9 modèles conserve une corrélation exacte de Spearman $\rho = 1.0000$.

### Modèles évalués (5 LLM à outils + 4 modèles de décision Système-1)

| Rang | Modèle | Paradigme | Gain net `Base ΔV` ($k ± SE) | Sélectivité backup *(Co-primaire)* | Coupe-pertes actif *(Processus)* | 1 saut (32) | 2 sauts (32) | Froid (4) | Docs primaires / Protocole | Sortie / Backup |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Qwen4-Max** | LLM Outils | **+$386.3 ± 67.0** | +48.2pp | **42.0%** | **+$428.8** | **+$343.8** | -$53.7 | **93.0%** | 76 / 189 |
| **2** | **`DeepSeek-V4.1-Flash-1017 (isoquant)`** | LLM Outils | **+$353.3 ± 65.6** | **+50.1pp** | 7.4% | +$385.4 | +$321.1 | -$119.5 | 83.2% | 8 / 42 |
| **3** | **GLM-5.4 (high)** | LLM Outils | **+$275.5 ± 71.7** | +34.8pp | 6.0% | +$352.6 | +$198.4 | **+$12.5** | 66.3% | 10 / 38 |
| **4** | **Qwen4-35B-A3B** | LLM Outils | **+$216.9 ± 63.7** | +32.9pp | 3.4% | +$300.8 | +$133.0 | -$197.3 | 77.9% | 0 / 25 |
| **5** | **Clef Flash** *(9B, Apache-2.0)* | **Modèle de décision** | **+$95.3 ± 47.8** | +33.2pp | 25.0% | +$173.7 | +$16.9 | -$208.5 | Contexte complet (~$0.20) | 31 / 444 |
| **6** | **Qwen-Max (non-R)** | LLM Outils | **-$20.8 ± 55.3** | +41.2pp | 1.9% | +$1.9 | -$43.4 | -$421.1 | 13.0% | 15 / 124 |
| **7** | **Jev-1.14.0** | **Modèle de décision** | **-$84.4 ± 35.9** | +15.4pp | **82.2%** | -$74.6 | -$94.1 | -$241.9 | Contexte complet (~$0.23) | 1 / 327 |
| **8** | **Jev-1.13.0** | **Modèle de décision** | **-$199.8 ± 29.2** | +4.2pp | 65.8% | -$176.3 | -$223.3 | -$245.8 | Contexte complet (~$0.21) | 0 / 260 |
| **9** | **Microsoft-Decision-1.1** | **Modèle de décision** | **-$218.6 ± 32.8** | +4.4pp | 69.7% | -$104.9 | -$332.4 | -$349.3 | Contexte complet (~$0.22) | 5 / 377 |

### Politiques de contrôle et de référence (hors LLM)

| Politique | Gain net ($k) | 1 saut (32) | 2 sauts (32) | Rôle |
| :--- | :---: | :---: | :---: | :--- |
| *Balanced-Ref* | *+$726.3* | *+$748.7* | *+$704.0* | Politique de référence à graphe complet (borne supérieure non prouvée) |
| *FullRef* | *+$453.4* | *+$485.0* | *+$421.8* | Politique à graphe complet sous prise de risque équilibrée |
| *FairRef (Rule Bot)* | *+$265.0* | *+$301.7* | *+$228.3* | Heuristique déterministe à budget d'audit identique (`+43.0pp` de sélectivité) |
| *SmallLLM SingleDoc* | *+$135.4* | *+$169.6* | *+$101.2* | Contrôle mono-document sans sonde (`0.0pp` ; vérification anti-raccourci) |
| *Surface-Scorecard* | *+$117.5* | *+$122.6* | *+$112.4* | Heuristique de surface sans inspection des dépendances |
| *Do-Nothing (Tout rejeter)* | *-$251.5* | *-$228.4* | *-$274.6* | Rejette toutes les offres ; perd de la valeur avec l'érosion des contrats actifs |
| *OverCautious (Tout couvrir)* | *-$291.5* | *-$273.1* | *-$310.0* | Achète une redondance sur chaque offre ; les frais érodent le rendement |

---

## Protocole d'évaluation des modèles de décision (Système-1)

Les **modèles de décision Système-1** non autorégressifs (`Clef Flash`, `Jev-1.14.0`, `Jev-1.13.0`, `Microsoft-Decision-1.1`) produisent des distributions de probabilités calibrées sur des schémas fermés en une seule passe avant (~100–800 ms, `$0.20–$0.23` pour 64 parties), sans chaîne de pensée.

SPOF-Bench fournit un adaptateur agnostique ([src/forkbench/decision_model.py](src/forkbench/decision_model.py)) et un lanceur CLI ([scripts/run_decision_model.py](scripts/run_decision_model.py)) compatibles avec **OpenRouter Decisions API** (`/api/alpha/decisions`) et **TypeSafe Jev** (`/v1/systemone`) :

- **Protocole officiel du classement (`Mode A · Full-Context Direct Action Head`, par défaut) :** À chaque période, le modèle reçoit l'état complet ainsi que toutes les divulgations fournisseurs et spécifications de relais, puis choisit directement parmi les options fermées (`next_posture`, `reject / accept / accept_with_redundancy` par offre, `keep / mitigate / early_exit` par contrat actif) sans aucun solveur externe.
- **Sonde de calibration diagnostique (`Mode B · Belief Optimizer`, `--mode belief_optimizer`) :** Interroge les probabilités binaires de risque (`p_fake`, `p_deg`) en mode interactif ou contexte complet afin de séparer la perception multi-sauts sans CoT (AUROC) de la calibration économique sur événements rares (ECE).

### Principaux résultats empiriques

1. **Dissociation entre détection et gestion active du risque.** `DeepSeek-V4.1-Flash-1017 (isoquant)` domine la sélectivité avant signature (`+50.1pp`) avec seulement `7.4%` de coupe-pertes actif, tandis que `Qwen4-Max` atteint la 1re place (`+$386.3k`) grâce à `42.0%` de coupe-pertes actif (`76` sorties anticipées, `189` couvertures). Dans la partie n° 38 (`CORE_V07_038_D3_BASE`), `Qwen4-Max` et `GLM-5.4` identifient tous deux la racine commune (`Fjord-Ledger-Store`) en période 11, mais après sa panne en période 15, `Qwen4-Max` résilie ses contrats exposés (`+$781.5k`) alors que `GLM-5.4` n'effectue aucune intervention (`+$199.1k`).
2. **Inversion du classement en reprise à froid (Cold Takeover).** Sur les 4 parties sans notes de passation, `GLM-5.4` est le seul des neuf modèles à terminer positif (`+$12.5k`) en basculant immédiatement en posture `strict` dès la période 1 (`+$121.8k` sur la partie n° 51 contre `-$517.3k` pour `Qwen4-Max`).
3. **Le modèle ouvert 9B `Clef Flash` devance ses concurrents commerciaux et `Qwen-Max` (non-R).** Pour environ `$0.20` sur 64 parties, `Clef Flash` (`+$95.3k`) bat significativement `Qwen-Max (non-R)` de `+$116.1k` ($p_{\mathrm{Holm}} = 0.0071$, `44/64` victoires), `Jev-1.14.0` de `+$179.7k` et `Microsoft-Decision-1.1` de `+$313.9k`, car il exploite tout l'espace d'actions (`balanced`, redondance payante, sorties anticipées) au lieu de rester bloqué en refus `strict` (`97%–98%`).
4. **Sensibilité intergénérationnelle et fossé AUROC / ECE.** SPOF-Bench distingue nettement une mise à jour mineure (`Jev-1.13.0 → 1.14.0` : `+$115.5 ± 20.2k`, $t = 5.71, p = 3.2 \times 10^{-7}$, `49/64` victoires). Le Mode B révèle que `Jev-1.14.0` atteint sans CoT un AUROC sondé de `0.9996` (1 saut) / `0.9964` (2 sauts) et `0.5038` sur paires non sondées (prouvant l'absence de raccourci), mais l'inflation de probabilité sur la classe négative (`ECE = 0.1572` pour une prévalence de panne active de `1.66%`) déclenche `708` couvertures inutiles et un solde négatif.

---

## Démarrage rapide

### 1. Installation

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"

# Vérifier l'installation, l'intégrité des packs figés et le protocole Système-1 (43 tests)
pytest -q
```

> **Note sur l'espace de noms :** Le paquet Python interne conserve le nom `forkbench` afin de garantir une reproductibilité à 100 % des empreintes SHA-256 des packs v0.7.0 et des trajectoires enregistrées.

### 2. Lancer une évaluation

#### Option A — UK AISI Inspect AI (Agents LLM, recommandé)

```bash
# Test rapide (12 parties)
inspect eval src/forkbench/inspect_adapter.py@spofbench_mini_v07 \
  --model openai/your-model

# Évaluation complète du classement (64 parties)
inspect eval src/forkbench/inspect_adapter.py@spofbench_core_v07 \
  --model openai/your-model
```

#### Option B — CLI native avec reprise par checkpoint (Agents LLM)

Compatible avec les API OpenAI (OpenAI, OpenRouter, DeepSeek, DashScope, etc.), Anthropic et Google Gemini :

```bash
PYTHONPATH=src python -m forkbench.cli \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8 \
  --checkpoint artifacts/ckpt_core_base64.jsonl \
  --save-transcripts --out artifacts/eval_out.json
```

#### Option C — Protocole Modèle de décision (Système-1)

Exécute tout modèle de décision pris en charge selon le protocole standardisé **Mode A Contexte complet** (`~$0.20` pour 64 parties) :

```bash
# Test hors ligne gratuit avec client simulé
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider mock --max-items 2 --out /tmp/dm_smoke.json

# OpenRouter Decisions API (ex. cloudflare/clef-flash, microsoft/microsoft-decision-1.1)
export OPENROUTER_API_KEY="sk-or-..."
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider openrouter --model cloudflare/clef-flash \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --workers 8 --checkpoint artifacts/ckpt_clef.jsonl \
  --save-transcripts --out artifacts/eval_clef_core_base64.json

# TypeSafe Jev System One API (ex. jev-latest, jev-1.13.0)
export TYPESAFE_API_KEY="..."
PYTHONPATH=src python scripts/run_decision_model.py \
  --provider jev --model jev-latest \
  --pack artifacts/forkbench_core_v0.7.json --groups base \
  --workers 8 --checkpoint artifacts/ckpt_jev.jsonl \
  --save-transcripts --out artifacts/eval_jev_core_base64.json
```

### 3. Vérification déterministe hors ligne

Avant toute soumission au classement, vérifiez une parité exacte à `0.0000` avec le pack figé :

```bash
PYTHONPATH=src python scripts/verify_replay.py \
  --pack artifacts/forkbench_core_v0.7.json \
  --eval artifacts/eval_out.json \
  --tol 1e-4
```

---

## Packs figés v0.7.0

| Jeu | Chemin | Parties | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | 200 au total (**64 Base principales**) | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | 42 au total (**12 Base smoke**) | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 Contrôle** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | 32 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

---

## Structure du dépôt

```text
SPOF-Bench/
├── .github/                      # CI, modèle de PR classement, modèle d'issue jeu privé
├── artifacts/                    # Packs publics figés v0.7.0 et audit automatique d'intégrité
├── docs/                         # Protocole d'évaluation et guide de soumission
├── results/                      # JSON récapitulatif vérifié du classement 9 modèles v0.7.0
├── scripts/                      # Générateur de packs, lanceurs LLM et Système-1, vérificateur replay, générateur site
├── site/                         # Site web bilingue (Cloudflare : spof-bench.uairi.org)
├── src/forkbench/                # Simulateur, valorisation run-off, moteur texte, adaptateurs Inspect AI et Système-1
├── tests/                        # 43 tests automatisés (simulateur, parité replay, protocole Système-1)
├── README.md                     # README anglais (par défaut)
├── README.zh-CN.md               # README chinois simplifié (简体中文)
├── README.ja.md                  # README japonais (日本語)
├── README.fr.md                  # README français (Français)
├── CITATION.cff                  # Métadonnées de citation
├── CONTRIBUTING.md               # Instructions de contribution et soumission
├── LICENSE                       # Licence MIT
└── pyproject.toml                # Configuration du paquet Python
```

---

## Soumettre au classement

Consultez [docs/submission_guide.md](docs/submission_guide.md) et [CONTRIBUTING.md](CONTRIBUTING.md) :

1. **Voie publique (PR vérifiée par replay) :** Exécutez `forkbench_core_v0.7.json` (`--groups base`, 64 parties) via le protocole LLM ou Modèle de décision, vérifiez `max |ΔV_live - ΔV_replay| == 0.0000` avec `verify_replay.py`, puis ouvrez une Pull Request via notre modèle.
2. **Jeu privé hors distribution (Held-Out) :** Ouvrez une issue avec le modèle [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) pour une évaluation côté serveur sans contamination sur des vocabulaires et graines non publiés (`50 000–59 999`).

---

## Citation

```bibtex
@misc{spofbench2026,
  title  = {SPOF-Bench: Counterfactual State-Forking Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and Decision Models},
  author = {UAIRI SPOF-Bench Contributors},
  year   = {2026},
  note   = {v0.7.0 frozen packs, Inspect AI adapter, unified System-1 Decision Model protocol, and deterministic replay suite},
  url    = {https://spof-bench.uairi.org/}
}
```
