# SPOF-Bench

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | **Français**

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25221039.svg)](https://doi.org/10.5281/zenodo.25221039)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Organization](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/spof_bench/inspect_adapter.py)
[![Decision Models](https://img.shields.io/badge/Protocol-LLMs%20%2B%20Decision%20Models-14b8a6.svg)](src/spof_bench/decision_model.py)

**SPOF-Bench** est un **benchmark IA de simulation opérationnelle en huit périodes**, maintenu par [UAIRI](https://uairi.org/), destiné à évaluer la capacité des **agents LLM à appels d'outils** et des **modèles de décision Système-1 (Decision Models)** à détecter et gérer des points de défaillance uniques (SPOF) dissimulés.

Deux fournisseurs tiers présentés comme redondants peuvent secrètement dépendre du même prestataire amont de quatrième partie, si bien qu'une seule panne interrompt simultanément les deux voies. Contrairement aux benchmarks de diagnostic post-incident, SPOF-Bench impose aux modèles de vérifier les dépendances sous un budget d'audit fixe avant signature, de réévaluer le portefeuille actif à mesure que la santé amont se dégrade ou que les relais migrent silencieusement, et d'arbitrer entre ajout de redondance, résiliation anticipée et maintien.

- **Classement interactif, laboratoire topologique 3D, partie jouable en 60 s et replays :** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **Prépublication et archive pérenne (Zenodo Concept DOI) :** [10.5281/zenodo.25221039](https://doi.org/10.5281/zenodo.25221039)
- **Protocole d'évaluation et métriques :** [docs/protocol.md](docs/protocol.md)
- **Guide de soumission au classement :** [docs/submission_guide.md](docs/submission_guide.md)

---

## Classement Core v0.7.0 Base-64 (21 modèles vérifiés)

Jeu principal : **64 scénarios figés appariés** (`32` à 1 saut D2 + `32` à 2 sauts D3, dont `4` reprises à froid ; `8` périodes par partie ; `30` fournisseurs synthétiques à degré uniforme reliés à `10` cœurs de Markov cachés ; valorisation de liquidation fixe par Monte Carlo apparié sur `1 500` trajectoires). Les **21 modèles du classement principal** (`10` agents LLM à appels d'outils + `11` modèles de décision Système-1 en Mode A interactif ; `210` paires au total, avec `164/164` paires Net Gain et `168/170` paires Selectivity significatives survivant au BH-FDR global `q_210 < 0.05`) opèrent sous le **même budget d'audit de 4–5 vérifications/période (`B = 4/5`)** et passent la vérification déterministe hors ligne (`max |ΔV_live − ΔV_replay| == 0.0000`). Sur les `22` perturbations économiques réalistes (±20 %–30 %, mesurées sur la référence à 18 modèles), le classement apparié maintient `min Spearman ρ = 0.9959` (`min τ = 0.9739` ; les 8 LLM de référence conservent un ordre strict `ρ = 1.0000`, la référence à 10 modèles de décision maintient `min ρ = 0.9879`, et le duo de tête `n° 1 Gemini 4 Neon (Med)` et `n° 2 Claude Opus 5.5 (Med)` reste invariant sur les 23 régimes incluant le régime purement trésorerie, `min ρ = 0.9835`).

[![Classement SPOF-Bench v0.7.0 Core Base-64](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

> **Consulter le classement interactif complet, les filtres (`All / 1-Hop / 2-Hop / Cold`), le laboratoire topologique 3D, la partie jouable en 60 s et les replays tour par tour :**
> **[https://spof-bench.uairi.org/](https://spof-bench.uairi.org/)**

---

## Protocole d'évaluation des modèles de décision (Système-1)

Les **modèles de décision Système-1** non autorégressifs (`Perplexity Decider V1.2`, `Clef 2`, `Drex Max Finance`, `Liquid d1.3-ultra`, `Gemini Decision 2`, `Clef Flash`, `Gemini Decision 1`, `Jev-1.14.0`, `Jev-1.13.0`, `Microsoft-Decision-1.1`, `GPT-6 Luna Decisions`) produisent des distributions de probabilités calibrées sur des schémas fermés en passes uniques (~100–800 ms, `$0.37–$4.44` pour 64 parties en Mode A interactif ; `$0.12–$1.58` en ablation contexte complet), sans chaîne de pensée.

SPOF-Bench fournit un adaptateur agnostique ([src/spof_bench/decision_model.py](src/spof_bench/decision_model.py)) et un lanceur CLI installé (`spof-bench-dm`, avec un wrapper de compatibilité dans [scripts/run_decision_model.py](scripts/run_decision_model.py)) compatibles avec **OpenRouter Decisions API** (`/api/alpha/decisions`) et **TypeSafe Jev** (`/v1/systemone`) :

- **Protocole principal à budget apparié (`Interactive Mode A`, `--interactive`) :** À chaque période, le modèle choisit séquentiellement quels documents vérifier sous le même budget de `4` (1 saut) ou `5` (2 sauts) sondes que les agents LLM, puis décide directement sur les options fermées (`next_posture`, `reject / accept / accept_with_redundancy` par offre, `keep / mitigate / early_exit` par contrat actif) sans chaîne de pensée ni solveur externe.
- **Ablation borne supérieure en contexte complet (`Mode A · Full-Context`, sans `--interactive`) :** Fournit toutes les divulgations en ligne (`0` sonde) pour mesurer la **rente d'information** (`ΔV_FullCtx − ΔV_Interactive`) et la distraction contextuelle à 2 sauts ; archivée dans `results/submissions_fullctx/` et consultable dans l'onglet `Decision Models · Full-Ctx (11)` du site.
- **Sonde de calibration diagnostique (`Mode B · Belief Optimizer`, `--mode belief_optimizer`) :** Interroge les probabilités binaires de risque (`p_fake`, `p_deg`) en mode interactif ou contexte complet afin de séparer la perception multi-sauts sans CoT (AUROC) de la calibration économique sur événements rares (ECE).

### Principaux résultats empiriques

1. **Résilience 2 sauts des LLM frontière et 1re place à budget apparié.** Sous le budget identique `B = 4/5`, les LLM raisonnants monopolisent le podium : `Gemini 4 Neon (Med)` maintient une dégradation quasi nulle de 1 saut (`+$534.0k`) à 2 sauts (`+$516.7k`) pour mener les 21 modèles à `+$525.3k ± 61.7k` (`+$106.1k` devant `Claude Opus 5.5`, $p_{\mathrm{Holm}} = 0.0230$ ; `+$139.0k` devant `Qwen4-Max`, $p_{\mathrm{Holm}} = 0.0013$ ; `+$139.6k` devant `Perplexity Decider V1.2` interactif, $p_{\mathrm{Holm}} = 0.0019$ ; `+$182.0k` devant `Meta Muse Ember 1.1`, $p_{\mathrm{Holm}} = 0.0004$ ; `+$187.0k` devant `DeepSeek-V4.1-Flash-1214`, $p_{\mathrm{Holm}} = 0.0002$ ; `+$218.8k` devant `GPT-6.3-Astra`, $p_{\mathrm{Holm}} = 0.0001$) tout en dominant le suivi de migrations silencieuses (`81.6%`). En parallèle, `Meta Muse Ember 1.1` (7e, `+$343.4k`, niveau gratuit OpenRouter à `$0.00`) prend la 1re place des 21 modèles en rappel de coupe-pertes actif (`47.7%`, devant `Gemini 4 Neon` à `46.2%`) et la 2e en reprise à froid (`+$125.5k`), tandis que `Perplexity Decider V1.2` (`+69.8pp`), `Gemini Decision 2` (`+65.2pp`, `100.0%` de documents primaires) et `Drex Max Finance` (`+61.2pp`, `100.0%` de documents primaires) occupent le podium en sélectivité avant signature.
2. **Compétitivité coût des modèles Système-1, rentes d'information et distraction contextuelle à 2 sauts.** Pour `$0.37` sur 64 parties (`~138×` moins cher que `Gemini 4 Neon`), `Perplexity Decider V1.2` interactif (`+$385.7k ± 67.4k`, `99.8%` de documents primaires) fait quasi jeu égal avec le 3e `Qwen4-Max` (`-$0.6k`, $p = 0.988$), et `Clef 2` interactif (`+$355.0k`, `99.2%` primaires) devance plus de la moitié des LLM sans chaîne de pensée. L'écart entre contexte complet et sondage apparié révèle une forte rente d'information pour `Liquid d1.3-ultra` (`+$144.1k`, $p = 3.7 \times 10^{-5}$), `Gemini Decision 2` (`+$113.3k`, $p = 0.0004$) et `Drex Max Finance` (`+$62.7k`, $p = 0.028$), mais **5 modèles de décision sur 11 obtiennent un meilleur score en 2 sauts D3 avec sondage budgété (`B = 5`) qu'en contexte complet (50 documents)** — dont toute la famille Cloudflare Clef (`Clef 2` `+$42.7k` en D3 ; `Clef Flash` `+$41.8k` en D3 et `+$11.3k` au global), `Gemini Decision 1` (`+$50.7k`), `Microsoft-Decision-1.1` (`+$53.4k`) et `GPT-6 Luna Decisions` (`+$126.7k` en D3 et `+$102.4k` au global, $p = 1.6 \times 10^{-7}$, bien qu'encore `-$45.8k` sous Do-Nothing, $p = 0.0061$).
3. **`Claude Opus 5.5 (Med)` (2e, `+$419.2k`) vs. `GPT-6.3-Astra (Med)` (9e, `+$306.5k`) : efficience contre posture agressive.** Avec `1.06M` jetons en sortie (`0.52M` de réflexion, `1/6.8` de `Gemini 4 Neon`), `Claude Opus 5.5` mène les 21 modèles en capture des vrais doublons (`95.5%`) et en reprise à froid (`+$155.1k`, partie n° 51 `+$727.0k`). `GPT-6.3-Astra` domine les 21 modèles en précision de coupe-pertes actif (`88.0%`, `132/150`) au coût en jetons le plus bas des LLM (`10.0M`), mais recule à `+$306.5k` à cause d'une posture agressive dans `79.5%` des périodes (`-$256.0k` en reprise à froid) et d'un suivi de relais de `6.2%`.
4. **Écart diagnostic-action, reprise à froid et résolution intergénérationnelle.** `DeepSeek-V4.1-Flash-1017 (isoquant)` atteint `+50.1pp` de sélectivité avec seulement `7.4%` de coupe-pertes actif, derrière `Qwen4-Max` (`+$386.3k`, `42.0%`), alors que la version officielle `DeepSeek-V4.1-Flash-1214` (8e, `+$338.4k`, `$7.08` hors pointe) multiplie par 3,7 le rappel de coupe-pertes actif (`27.6%`, `65.3%` de précision) et hisse le 1-saut à `+$421.4k`, et que `Meta Muse Ember 1.1` (7e, `+$343.4k`, `$0.00` gratuit sur OpenRouter) affiche le meilleur rappel de coupe-pertes actif (`47.7%`). Sur les 4 parties de reprise à froid à budget apparié, cinq modèles sur 21 terminent positifs : `Claude Opus 5.5` (`+$155.1k`), `Meta Muse Ember 1.1` (`+$125.5k`), `Gemini 4 Neon` (`+$111.3k`), `Perplexity Decider V1.2` (`+$71.0k`) et `GLM-5.4` (`+$12.4k`). Au sein des familles Système-1 à budget apparié, SPOF-Bench sépare nettement `Gemini Decision 1 → Gemini Decision 2` (`+$306.8 ± 37.1k`, $p = 1.2 \times 10^{-11}$, `55/64` victoires, `+$242.8k` pour `$1.52`), `Clef Flash → Clef 2` (`+$248.4k`, $p = 1.6 \times 10^{-8}$, `50/64` victoires) et `Jev-1.13.0 → 1.14.0` (`+$104.1 ± 18.4k`, $p = 4.0 \times 10^{-7}$, `46/64` victoires).

---

## Démarrage rapide

### 1. Installation (démarrage en 10 secondes)

Les packs figés `v0.7.0` (`core`, `mini`, `clean4t0`) sont directement inclus dans le paquet PyPI :

```bash
pip install spof-bench
# Optionnel : intégration UK AISI Inspect AI
pip install "spof-bench[inspect]"

# Test hors ligne gratuit (utilise directement le pack mini intégré)
spof-bench --pack mini --provider mock --model frontier_multihop --max-items 2
spof-bench-dm --pack mini --provider mock --max-items 2 --out /tmp/dm_smoke.json
```

Installation depuis les sources pour le développement :

```bash
git clone https://github.com/UAIRI/SPOF-Bench.git
cd SPOF-Bench
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[inspect,dev]"
pytest -q
```

> **Note sur l'espace de noms :** `spof_bench` est l'API Python et l'espace de noms Inspect AI canoniques (`spof_bench/spofbench_*`) ; les alias historiques `forkbench` (imports, CLI `forkbench-eval` et tâches Inspect) restent pris en charge pour compatibilité ascendante tout au long de v0.7.x.

### 2. Lancer une évaluation

Définissez la variable d'environnement de clé API correspondant à votre fournisseur avant de lancer une évaluation en ligne :

| Fournisseur | Variable d'environnement |
| :--- | :--- |
| OpenAI / API compatible OpenAI | `OPENAI_API_KEY` |
| OpenRouter (LLM & Decisions API) | `OPENROUTER_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| TypeSafe Jev (Modèles de décision) | `TYPESAFE_API_KEY` |

#### Option A — UK AISI Inspect AI (Agents LLM, recommandé)

Enregistre par défaut les journaux `.eval` avec transcriptions rejouables dans `logs/` :

```bash
# Test rapide (12 parties)
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# Évaluation complète du classement (64 parties)
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
# Alias de compatibilité wheel : inspect eval forkbench/spofbench_core_v07 --model openai/your-model

# Pack compagnon Core Stress v0.7.2 (168 scénarios)
inspect eval spof_bench/spofbench_core_stress_v07 --model openai/your-model
```

#### Option B — CLI native avec reprise par checkpoint (Agents LLM)

Compatible avec les API OpenAI (OpenAI, OpenRouter, DeepSeek, DashScope, etc.), Anthropic et Google Gemini. Les transcriptions sont enregistrées par défaut et les fichiers horodatés de sortie et de checkpoint sont créés automatiquement sous `logs/` :

```bash
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8
```

#### Option C — Protocole Modèle de décision (Système-1)

Exécute tout modèle de décision pris en charge selon le protocole principal **Interactive Mode A à budget apparié (`--interactive`, `B = 4/5`, `$0.37–$4.44` pour 64 parties)** ; omettez `--interactive` pour l'ablation contexte complet (`$0.12–$1.58`). Les transcriptions, checkpoints et sorties sont enregistrés sous `logs/` par défaut :

```bash
# OpenRouter Decisions API (requiert OPENROUTER_API_KEY) — Interactive Mode A principal
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --interactive \
  --pack core --groups base --workers 8

# TypeSafe Jev System One API (requiert TYPESAFE_API_KEY) — Interactive Mode A principal
spof-bench-dm \
  --provider jev --model jev-latest \
  --interactive \
  --pack core --groups base --workers 8
```

### 3. Vérification déterministe hors ligne

Avant toute soumission au classement, exécutez `spof-bench-verify` avec `--strict-submission` (identique au contrôle CI des PR) pour vérifier une parité exacte à `0.0000` avec le pack figé et exporter un fichier de soumission compact (~300 Ko). Pour les journaux Inspect AI, passez le chemin par défaut `logs/<run>.eval` avec `--export-submission` afin que le vérificateur calcule et remplisse le résumé `profile` requis depuis le replay (ne commitez pas de transcriptions brutes volumineuses ni de fichiers `.ckpt.jsonl` dans git) :

```bash
# Journal JSON CLI native / Modèle de décision (écrit sous logs/ par défaut)
spof-bench-verify \
  --pack core \
  --eval logs/<run>/eval_<run>.json \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json

# Journal .eval Inspect AI (écrit sous logs/*.eval par défaut ; --export-submission renseigne profile)
spof-bench-verify \
  --pack core \
  --eval logs/<run>.eval \
  --strict-submission \
  --export-submission results/submissions/your-model.submission.json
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
├── results/                      # JSON récapitulatif vérifié du classement 21 modèles v0.7.0 + soumissions CI submissions/
├── scripts/                      # Générateur de packs, wrappers CLI de compatibilité (eval_model/run_decision_model/verify_replay), générateur site
├── site/                         # Site web bilingue (Cloudflare : spof-bench.uairi.org)
├── src/spof_bench/               # Paquet canonique : simulateur, valorisation run-off, moteur texte, adaptateurs Inspect AI et Système-1
├── src/forkbench/                # Shim de compatibilité déprécié v0.7.x déléguant à spof_bench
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

Consultez [docs/submission_guide.md](docs/submission_guide.md) et [CONTRIBUTING.md](CONTRIBUTING.md) :

1. **Voie publique (PR vérifiée par replay) :** Exécutez `core` (`--groups base`, 64 parties) via `spof-bench`, `spof-bench-dm` ou Inspect AI (qui enregistrent les journaux dans `logs/` par défaut), vérifiez `max |ΔV_live - ΔV_replay| == 0.0000` avec `spof-bench-verify --pack core --eval logs/<run>/eval_<run>.json --strict-submission --export-submission results/submissions/<model>.submission.json` (ou `--eval logs/<run>.eval` pour Inspect AI), puis ouvrez une Pull Request via notre modèle.
2. **Jeu privé hors distribution (Held-Out) :** Ouvrez une issue avec le modèle [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) pour une évaluation côté serveur sans contamination sur des vocabulaires et graines non publiés (`50 000–59 999`).

---

## Cited By

Articles, publications et références externes citant SPOF-Bench ([spof-bench.uairi.org/cited-by.html](https://spof-bench.uairi.org/cited-by.html) · [docs/citations.md](docs/citations.md)) :

- **2026-12-15 · Bitwidth** — [The Qwen4-35B-A3B Fine-Tune Wave](https://bitwidth.ai/articles/the-qwen4-35b-a3b-fine-tune-wave)

---

## Citation

```bibtex
@misc{zhu2026spofbench,
  title        = {SPOF-Bench: Counterfactual State-Forking Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and Decision Models},
  author       = {Zhu, Zidan},
  organization = {Universal Artificial Intelligence Research Institute Inc},
  publisher    = {Zenodo},
  year         = {2026},
  month        = dec,
  doi          = {10.5281/zenodo.25221039},
  url          = {https://doi.org/10.5281/zenodo.25221039},
  note         = {Concept DOI (all versions); v0.7.0 frozen packs, Inspect AI adapter, Decision Model protocol, deterministic replay suite, and interactive leaderboard at https://spof-bench.uairi.org/}
}
```
