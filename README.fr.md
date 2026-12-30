# SPOF-Bench

[English](README.md) | **Français** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.46406-b31b1b.svg)](https://arxiv.org/abs/2612.46406)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25221039.svg)](https://doi.org/10.5281/zenodo.25221039)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)<br>
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-UAIRI%2FSPOF--Bench-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/UAIRI/SPOF-Bench)
[![Every Eval Ever](https://img.shields.io/badge/Every%20Eval%20Ever-EEE__datastore-10b981?logo=huggingface&logoColor=fff)](https://huggingface.co/datasets/evaleval/EEE_datastore)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/spof_bench/inspect_adapter.py)

SPOF-Bench est un benchmark opérationnel maintenu par [UAIRI](https://uairi.org/) pour évaluer la capacité des agents LLM à appels d'outils et des modèles de décision en passe unique à détecter et gérer des points de défaillance uniques (SPOF) dissimulés.

Deux fournisseurs tiers vendus comme redondants peuvent partager en amont le même prestataire. Si cet amont tombe en panne, les deux voies s'interrompent ensemble. Les modèles doivent auditer les dépendances sous un budget de vérifications fixe avant signature, recontrôler les contrats actifs lorsque les chemins évoluent, et arbitrer entre ajout de secours, résiliation anticipée et maintien.

Ce dépôt rassemble les packs figés `v0.7`, des harnais d'évaluation unifiés pour les LLM à appels d'outils et les modèles de décision Système-1, ainsi qu'un vérificateur déterministe hors ligne garantissant une parité exacte au replay.

- Classement interactif, rapports par modèle, laboratoire topologique 3D, partie jouable et replays : [spof-bench.uairi.org](https://spof-bench.uairi.org/) ([Rapports](https://spof-bench.uairi.org/models))
- Jeu de données Hugging Face (packs figés, classement 23 modèles & Dataset Viewer) : [UAIRI/SPOF-Bench](https://huggingface.co/datasets/UAIRI/SPOF-Bench) ([Organisation UAIRI](https://huggingface.co/UAIRI))
- Base standardisée Every Eval Ever (`data/spof-bench`, EvalEval Coalition) : [evaleval/EEE_datastore](https://huggingface.co/datasets/evaleval/EEE_datastore)
- Prépublication (arXiv, `cs.CL` / `cs.AI`) : [arXiv:2612.46406](https://arxiv.org/abs/2612.46406) (DOI : [10.48550/arXiv.2612.46406](https://doi.org/10.48550/arXiv.2612.46406))
- Archive pérenne (Zenodo Concept DOI) : [10.5281/zenodo.25221039](https://doi.org/10.5281/zenodo.25221039)
- Protocole d'évaluation et métriques : [docs/protocol.md](docs/protocol.md)
- Guide de soumission au classement : [docs/submission_guide.md](docs/submission_guide.md)

---

## Classement

Le jeu principal `Core v0.7.0 Base-64` apparié réunit 64 scénarios figés sur des graphes de dépendances à 1 et 2 sauts, dont des scénarios Cold Takeover où le modèle reprend des contrats actifs sans notes de passation. Les 23 modèles vérifiés (11 agents LLM à appels d'outils et 12 modèles de décision Système-1) opèrent sous le même budget d'audit par période (`4` sondes en 1 saut, `5` en 2 sauts) et passent la vérification hors ligne avec un écart de `0.0000`. Nous continuerons de mettre à jour ce classement afin d'y intégrer les nouveaux modèles de pointe dès leur sortie.

[![Classement SPOF-Bench v0.7.0 Core Base-64](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

*Comparez les gains nets sur les sous-ensembles 1 saut, 2 sauts et Cold Takeover. Les métriques complètes des 23 modèles, tests statistiques appariés et replays sont disponibles sur [spof-bench.uairi.org](https://spof-bench.uairi.org/).*

---

## Principaux résultats

Sous budget d'audit identique, les LLM raisonnants de pointe occupent les trois premières places. Gemini 4 Neon mène les 23 modèles parce qu'il continue de recontrôler les contrats actifs après signature, repérant les migrations silencieuses de relais en 2 sauts là où d'autres modèles décrochent. Claude Opus 5.5 prend la deuxième place avec bien moins de jetons générés et domine le Cold Takeover, mais recule sur les chaînes à 2 sauts.

Les modèles de décision Système-1 en passe unique réduisent fortement l'écart sans chaîne de pensée. En mode interactif sous le même budget, Perplexity Decider V1.2 fait presque jeu égal avec Qwen4-Max (3e) pour un coût plus de cent fois inférieur à celui de Gemini 4 Neon, et Clef 2 devance plus de la moitié des agents LLM. Tout fournir en contexte n'aide pas toujours : en 2 sauts, cinq des douze modèles de décision obtiennent de meilleurs résultats sous sondage budgété qu'en contexte complet, où l'excès de documents distrait le modèle et amplifie le sur-couverture.

La détection avant signature ne suffit pas à protéger le portefeuille. Plusieurs modèles filtrent bien les candidats mais coupent trop tard les pertes sur les contrats actifs dégradés. Sur les scénarios Cold Takeover sans passation, seuls cinq des 23 modèles terminent positifs.

| Modèle | Catégorie | Gain net | Coût / Empreinte | Point clé |
| :--- | :--- | :--- | :--- | :--- |
| Gemini 4 Neon (Med) | LLM (#1) | `+$525.3k` | Raisonnement frontière | Quasi aucune baisse en 2 sauts ; 1er en suivi de migrations silencieuses (`81.6%`) |
| Claude Opus 5.5 (Med) | LLM (#2) | `+$419.2k` | `1.06M` jetons en sortie | 1er en capture des vrais doublons (`95.5%`) et Cold Takeover (`+$155.1k`) |
| Qwen4-Max | LLM (#3) | `+$386.3k` | Raisonnement intermédiaire | Coupe-pertes actif solide (`42.0%`) |
| Perplexity Decider V1.2 | Système-1 (Interactif) | `+$385.7k` | `$0.37` / 64 parties | 1er en sélectivité de secours (`+69.8pp`) sans chaîne de pensée |
| Clef 2 | Système-1 (Interactif) | `+$355.0k` | Passe unique Système-1 | Devance plus de la moitié des agents LLM |
| Meta Muse Ember 1.1 | LLM (#7) | `+$343.4k` | Offre gratuite | 1er en rappel de coupe-pertes actif (`47.7%`) ; 2e en Cold Takeover |
| GPT-6.3-Astra (Med) | LLM (#9) | `+$306.5k` | Plus faible coût jetons LLM | Meilleure précision coupe-pertes (`88.0%`), mais posture trop agressive |

Consultez la prépublication et [spof-bench.uairi.org](https://spof-bench.uairi.org/) pour les tableaux complets des 23 modèles, les rentes d'information (onglet `Decision Models · Full-Ctx (12)`) et les analyses de sensibilité.

---

## Démarrage rapide

### Installation

Les packs figés `v0.7.x` (`core`, `core_stress`, `mini`, `clean4t0`) sont inclus dans le paquet PyPI, permettant un test hors ligne dès l'installation.

```bash
pip install spof-bench
# Optionnel : intégration UK AISI Inspect AI
pip install "spof-bench[inspect]"

# Test hors ligne gratuit sur le pack mini intégré
spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2
spof-bench-dm --pack mini --provider mock --max-items 2 --out /tmp/dm_smoke.json
```

Pour le développement depuis les sources :

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"
pytest -q
```

`spof_bench` est l'API Python et l'espace de noms Inspect AI canoniques (`spof_bench/spofbench_*`).

### Lancer une évaluation

Définissez la variable d'environnement API de votre fournisseur avant une évaluation en ligne.

| Fournisseur | Variable d'environnement |
| :--- | :--- |
| OpenAI / API compatible OpenAI | `OPENAI_API_KEY` |
| OpenRouter (LLM & Decisions API) | `OPENROUTER_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| TypeSafe Jev (Modèles de décision) | `TYPESAFE_API_KEY` |

#### Option A : Inspect AI (recommandé pour les LLM)

Enregistre par défaut les journaux `.eval` rejouables sous `logs/`.

```bash
# Test rapide (12 parties)
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# Évaluation complète du classement (64 parties)
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model

# Pack compagnon Core Stress v0.7.2 (168 scénarios)
inspect eval spof_bench/spofbench_core_stress_v07 --model openai/your-model
```

#### Option B : CLI native

Compatible avec les API OpenAI (OpenAI, OpenRouter, DeepSeek, DashScope, vLLM, Ollama, SGLang), Anthropic et Google Gemini. Les sorties et checkpoints `.ckpt.jsonl` sont enregistrés dans `logs/` pour permettre une reprise après interruption.

```bash
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8

# Reprendre la dernière exécution interrompue sous logs/
spof-bench --pack core --groups base --provider openai --model your-model --resume

# Configuration du raisonnement (selon fournisseur) :
#   --reasoning-effort {low,medium,high,xhigh}   (OpenAI / OpenRouter / Anthropic / Gemini)
#   --thinking-budget <tokens>                   (Anthropic / Gemini)
#   --enable-thinking                            (Proxys compatibles OpenAI, ex. DashScope / Qwen / GLM)
spof-bench \
  --pack core --groups base \
  --provider anthropic --model claude-sonnet-4-6 \
  --thinking-budget 8192 --workers 8

# Serveur local ou auto-hébergé compatible OpenAI (vLLM, Ollama, SGLang)
spof-bench \
  --pack core --groups base \
  --provider openai --model Qwen/Qwen3-32B \
  --base-url http://localhost:8000/v1 \
  --allow-empty-api-key --no-stream --api-mode chat \
  --workers 4
```

#### Option C : Modèles de décision (Système-1)

`spof-bench-dm` (adaptateur dans [src/spof_bench/decision_model.py](src/spof_bench/decision_model.py)) évalue les modèles de décision non autorégressifs via OpenRouter Decisions (`/api/alpha/decisions`) et TypeSafe Jev (`/v1/systemone`). Utilisez `--interactive` pour le protocole principal à budget apparié, omettez-le pour l'ablation contexte complet, ou passez `--mode belief_optimizer` pour diagnostiquer la calibration des probabilités de risque.

```bash
# OpenRouter Decisions API (requiert OPENROUTER_API_KEY) : Mode interactif à budget apparié
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive \
  --pack core --groups base --workers 8 \
  --continue-on-error

# Reprendre la dernière exécution interrompue sous logs/
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive --pack core --groups base --resume

# TypeSafe Jev System One API (requiert TYPESAFE_API_KEY) : Mode interactif à budget apparié
spof-bench-dm \
  --provider jev --model jev-latest \
  --interactive \
  --pack core --groups base --workers 8
```

### Vérifier la parité de replay et comparer les runs

Avant toute soumission, vérifiez la parité exacte `0.0000` et exportez un fichier de soumission compact (~300 Ko) avec `spof-bench-verify`. Ne commitez pas les transcriptions brutes ni les fichiers `.ckpt.jsonl` dans git.

```bash
# Journal JSON CLI native ou Modèle de décision
spof-bench-verify \
  --pack core \
  --eval logs/<run>/eval_<run>.json \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json

# Journal .eval Inspect AI (--export-submission renseigne profile depuis le replay)
spof-bench-verify \
  --pack core \
  --eval logs/<run>.eval \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json
```

Utilisez `spof-bench-report` pour résumer des runs enregistrés ou comparer un candidat à des références :

```bash
# Afficher un tableau Markdown (ou --output-format table|json)
spof-bench-report summary \
  results/submissions/gemini-4-neon.submission.json \
  results/submissions/claude-opus-5.5.submission.json

# Comparaison statistique appariée face à une ou plusieurs références
spof-bench-report diff \
  results/submissions/gemini-4-neon.submission.json \
  results/submissions/claude-opus-5.5.submission.json \
  results/submissions/qwen4-max.submission.json
```

### Interroger les résultats standardisés (Every Eval Ever)

Les résultats à budget apparié de SPOF-Bench v0.7.0 sont indexés dans la base officielle [Every Eval Ever (`evaleval/EEE_datastore`)](https://huggingface.co/datasets/evaleval/EEE_datastore) de l'EvalEval Coalition. Interrogez l'aperçu Parquet en une ligne via Hugging Face `datasets` ou DuckDB (les 21 enregistrements JSON canoniques v0.7.0 résident sous `data/spof-bench/`, et le classement complet à 23 modèles avec packs figés est publié sur [UAIRI/SPOF-Bench](https://huggingface.co/datasets/UAIRI/SPOF-Bench)) :

```python
# Hugging Face datasets (aperçu Parquet de 100 lignes)
from datasets import load_dataset
ds = load_dataset("evaleval/EEE_datastore", "spof-bench", split="sample")

# DuckDB (requête SQL sans téléchargement via hf://)
import duckdb
duckdb.sql("SELECT model_id, CAST(score AS DOUBLE) AS net_gain_k FROM 'hf://datasets/evaleval/EEE_datastore/viewer_parquets/spof-bench/dataset.parquet' WHERE evaluation_name='spof-bench.core_v07.base64' AND metric_id='spof-bench.net_gain_usd_k' ORDER BY net_gain_k DESC").show()
```

---

## Packs figés

| Jeu | Chemin | Parties | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Core v0.7.0** | `artifacts/forkbench_core_v0.7.json` | 200 au total (**64 Base principales**) | `bbfaae6ae5823061fce68b4a6fc10dc7e08c71a305e92c1c919ece2cba7f1b07` |
| **Core Stress v0.7.2** | `artifacts/forkbench_core_stress_v0.7.2.json` | 168 scénarios de stress contrefactuel & KPI | `9d67d3c646548a5862c68d4958ae2d6962eee2fdaf90fb1efc6e78968abc7187` |
| **Mini v0.7.0** | `artifacts/forkbench_mini_v0.7.json` | 42 au total (**12 Base smoke**) | `b9cf9a011101c9d0a79c98b1d5e4423daadf5f4e89a42f465b12789d2109312f` |
| **Clean 4×T0 Contrôle** | `artifacts/forkbench_core_clean4t0_32_v0.7.json` | 32 | `20c0e1844ea3557e9a0e95abba055951204af60351c39cd4cd04d6fb18777c18` |

Les packs `v0.7.x` sont figés dans le scénario de disponibilité IT (`Skin A`) afin de garantir la reproductibilité permanente du classement. Utilisez `--pack core_stress --groups all` pour les tests de stress contrefactuel, sabotage et KPI. Les évolutions prévues pour `v0.8` (chaîne logistique physique `Skin B`, topologies de pannes corrélées et valorisation CRN découplée) seront publiées dans une nouvelle série versionnée.

---

## Structure du dépôt

```text
SPOF-Bench/
├── .github/                      # CI, modèle de PR classement, modèle d'issue jeu privé
├── artifacts/                    # Packs publics figés v0.7.0 et audit automatique d'intégrité
├── docs/                         # Protocole d'évaluation et guide de soumission
├── results/                      # JSON récapitulatif vérifié du classement 23 modèles v0.7.0 + soumissions CI submissions/
├── scripts/                      # Générateur de packs, wrappers CLI de compatibilité (eval_model/run_decision_model/verify_replay), générateur site
├── site/                         # Site web bilingue (Cloudflare : spof-bench.uairi.org)
├── src/spof_bench/               # Paquet canonique : simulateur, valorisation run-off, moteur texte, adaptateurs Inspect AI et Système-1
├── tests/                        # Tests automatisés (simulateur, sécurité, parité replay, protocoles Inspect/Système-1)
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

Consultez [docs/submission_guide.md](docs/submission_guide.md) et [CONTRIBUTING.md](CONTRIBUTING.md) pour les instructions complètes.

1. Voie publique (PR vérifiée par replay) : exécutez `core` avec `--groups base` via `spof-bench`, `spof-bench-dm --interactive` ou Inspect AI. Lancez ensuite `spof-bench-verify --pack core --eval logs/<run>/eval_<run>.json --strict-submission --export-submission results/submissions/<model>.submission.json` (ou `--eval logs/<run>.eval` pour Inspect AI) pour vérifier la parité `0.0000` et la confidentialité, puis ouvrez une Pull Request avec ce fichier.
2. Jeu privé hors distribution (prévu pour v0.8 · liste d'attente) : les packs privés à vocabulaires fictifs disjoints et le badge **Held-Out Verified** sont prévus pour la `v0.8` (non actifs en `v0.7` ; voir [docs/protocol.md](docs/protocol.md)). Ouvrez une issue via le modèle [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) pour rejoindre la liste d'attente v0.8.

---

## Cited By

Articles, publications et références externes citant SPOF-Bench ([spof-bench.uairi.org/cited-by](https://spof-bench.uairi.org/cited-by) · [docs/citations.md](docs/citations.md)) :

- 2026-12-24 · Benchmark Almanac : [SPOF-Bench v0.7 leaderboard and scores](https://www.benchmarkalmanac.com/benchmarks/spof-bench-v0-7/)
- 2026-12-15 · Bitwidth : [The Qwen4-35B-A3B Fine-Tune Wave](https://bitwidth.ai/articles/the-qwen4-35b-a3b-fine-tune-wave)

---

## Citation

```bibtex
@misc{zhu2026spofbench,
  title        = {SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models},
  author       = {Zhu, Zidan},
  organization = {Universal Artificial Intelligence Research Institute Inc},
  year         = {2026},
  month        = dec,
  eprint       = {2612.46406},
  archivePrefix= {arXiv},
  primaryClass = {cs.CL},
  doi          = {10.5281/zenodo.25221039},
  url          = {https://arxiv.org/abs/2612.46406},
  note         = {arXiv:2612.46406 (DOI: 10.48550/arXiv.2612.46406) and Zenodo Concept DOI https://doi.org/10.5281/zenodo.25221039; v0.7.0 frozen packs, Inspect AI adapter, Decision Model protocol, deterministic replay suite, and interactive leaderboard at https://spof-bench.uairi.org/}
}
```
