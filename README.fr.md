# SPOF-Bench

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | **Français**

[![Website](https://img.shields.io/badge/Website-spof--bench.uairi.org-2563eb)](https://spof-bench.uairi.org/)
[![PyPI](https://img.shields.io/badge/PyPI-spof--bench-0284c7)](https://pypi.org/project/spof-bench/)
[![Organization](https://img.shields.io/badge/By-UAIRI-0ea5e9)](https://uairi.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-34d399.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Inspect AI](https://img.shields.io/badge/Inspect%20AI-Compatible-a78bfa.svg)](src/spof_bench/inspect_adapter.py)
[![Decision Models](https://img.shields.io/badge/Protocol-LLMs%20%2B%20Decision%20Models-14b8a6.svg)](src/spof_bench/decision_model.py)

**SPOF-Bench** est un **benchmark IA de simulation opérationnelle en huit périodes**, maintenu par [UAIRI](https://uairi.org/), destiné à évaluer la capacité des **agents LLM à appels d'outils** et des **modèles de décision Système-1 (Decision Models)** à détecter et gérer des points de défaillance uniques (SPOF) dissimulés.

Deux fournisseurs tiers présentés comme redondants peuvent secrètement dépendre du même prestataire amont de quatrième partie, si bien qu'une seule panne interrompt simultanément les deux voies. Contrairement aux benchmarks de diagnostic post-incident, SPOF-Bench impose aux modèles de vérifier les dépendances sous un budget d'audit fixe avant signature, de réévaluer le portefeuille actif à mesure que la santé amont se dégrade ou que les relais migrent silencieusement, et d'arbitrer entre ajout de redondance, résiliation anticipée et maintien.

- **Classement interactif, laboratoire topologique 3D, partie jouable en 60 s et replays :** [spof-bench.uairi.org](https://spof-bench.uairi.org/)
- **Protocole d'évaluation et métriques :** [docs/protocol.md](docs/protocol.md)
- **Guide de soumission au classement :** [docs/submission_guide.md](docs/submission_guide.md)

---

## Classement Core v0.7.0 Base-64 (18 modèles vérifiés)

Jeu principal : **64 scénarios figés appariés** (`32` à 1 saut D2 + `32` à 2 sauts D3, dont `4` reprises à froid ; `8` périodes par partie ; `30` fournisseurs synthétiques à degré uniforme reliés à `10` cœurs de Markov cachés ; valorisation de liquidation fixe par Monte Carlo apparié sur `1 500` trajectoires). Chaque modèle passe la vérification déterministe hors ligne (`max |ΔV_live − ΔV_replay| == 0.0000`). Sur les `22` perturbations économiques réalistes (±20 %–30 %), le classement des 18 modèles maintient `min Spearman ρ = 0.9856` (`min τ = 0.9346` ; les 8 LLM à appels d'outils conservent un ordre strict `ρ = 1.0000`, le podium `n° 1 Gemini 4 Neon (Med)`, `n° 2 Perplexity Decider V1.2` et `n° 3 Claude Opus 5.5 (Med)` reste invariant sur les 22 régimes ; `12/23` ordres exacts incluant le régime purement trésorerie, `min ρ = 0.9422`).

[![Classement SPOF-Bench v0.7.0 Core Base-64](https://raw.githubusercontent.com/UAIRI/SPOF-Bench/main/assets/spof_bench_v07_leaderboard.png)](https://spof-bench.uairi.org/)

> **Consulter le classement interactif complet, les filtres (`All / 1-Hop / 2-Hop / Cold`), le laboratoire topologique 3D, la partie jouable en 60 s et les replays tour par tour :**
> **[https://spof-bench.uairi.org/](https://spof-bench.uairi.org/)**

---

## Protocole d'évaluation des modèles de décision (Système-1)

Les **modèles de décision Système-1** non autorégressifs (`Perplexity Decider V1.2`, `Liquid d1.3-ultra`, `Clef 2`, `Drex Max Finance`, `Clef Flash`, `Gemini Decision 1`, `Jev-1.14.0`, `Jev-1.13.0`, `Microsoft-Decision-1.1`, `GPT-6 Luna Decisions`) produisent des distributions de probabilités calibrées sur des schémas fermés en une seule passe avant (~100–800 ms, `$0.12–$1.58` pour 64 parties), sans chaîne de pensée.

SPOF-Bench fournit un adaptateur agnostique ([src/spof_bench/decision_model.py](src/spof_bench/decision_model.py)) et un lanceur CLI installé (`spof-bench-dm`, avec un wrapper de compatibilité dans [scripts/run_decision_model.py](scripts/run_decision_model.py)) compatibles avec **OpenRouter Decisions API** (`/api/alpha/decisions`) et **TypeSafe Jev** (`/v1/systemone`) :

- **Protocole officiel du classement (`Mode A · Full-Context Direct Action Head`, par défaut) :** À chaque période, le modèle reçoit l'état complet ainsi que toutes les divulgations fournisseurs et spécifications de relais, puis choisit directement parmi les options fermées (`next_posture`, `reject / accept / accept_with_redundancy` par offre, `keep / mitigate / early_exit` par contrat actif) sans aucun solveur externe.
- **Sonde de calibration diagnostique (`Mode B · Belief Optimizer`, `--mode belief_optimizer`) :** Interroge les probabilités binaires de risque (`p_fake`, `p_deg`) en mode interactif ou contexte complet afin de séparer la perception multi-sauts sans CoT (AUROC) de la calibration économique sur événements rares (ECE).

### Principaux résultats empiriques

1. **Résilience 2 sauts des LLM frontière et 1re place sur 18 modèles.** Les trois LLM frontière occidentaux sont ex æquo au sommet de la sélectivité avant signature parmi les LLM à appels d'outils (`Gemini 4 Neon +58.0pp`, `GPT-6.3-Astra +56.9pp`, `Claude Opus 5.5 +56.7pp` ; tous $p \ge 0.60$), mais divergent de `$218.8k` en valeur nette ($p_{\mathrm{Holm}} = 0.0001$). Même sous budget de 4–5 vérifications/période, `Gemini 4 Neon (Med)` conserve une dégradation quasi nulle de 1 saut (`+$534.0k`) à 2 sauts (`+$516.7k`) pour mener les 18 modèles à `+$525.3k ± 61.7k` (`+$79.5k` devant `Perplexity Decider V1.2`, $p = 0.0222$ ; `+$106.1k` devant `Claude Opus 5.5`, $p_{\mathrm{Holm}} = 0.0230$ ; `+$139.0k` devant `Qwen4-Max`, $p_{\mathrm{Holm}} = 0.0013$) tout en dominant les 8 LLM à appels d'outils en rappel de coupe-pertes actif (`46.2%`) et suivi de migrations silencieuses (`81.6%`).
2. **`Claude Opus 5.5 (Med)` (3e, `+$419.2k`) vs. `GPT-6.3-Astra (Med)` (9e, `+$306.5k`) : efficience contre posture agressive.** Avec `1.06M` jetons en sortie (`0.52M` de réflexion, `1/6.8` de `Gemini 4 Neon`), `Claude Opus 5.5` mène les 18 modèles en capture des vrais doublons (`95.5%`) et les LLM à appels d'outils sur la reprise à froid (`+$155.1k`, partie n° 51 `+$727.0k`). `GPT-6.3-Astra` domine les 18 modèles en précision de coupe-pertes actif (`88.0%`, `132/150`) et les LLM en part de documents primaires (`97.7%`) au coût en jetons le plus bas des LLM (`10.0M`), mais recule à `+$306.5k` car une posture agressive dans `79.5%` des périodes injecte `+18pp` de sélection adverse (reprise à froid `-$256.0k`) et réduit le suivi de relais à `6.2%`.
3. **Bifurcation spectaculaire de `$845.4k` parmi les 10 modèles de décision Système-1 (`+$445.8k` à `-$399.6k`).** En contexte complet pour `$0.12` sur 64 parties (`425×` moins cher que `Gemini 4 Neon`), le modèle ouvert 27B `Perplexity Decider V1.2` se classe 2e au général (`+$445.8k ± 58.6k`) tout en menant les 18 modèles en sélectivité (`+83.8pp`), reprise à froid (`+$285.0k`) et capture mono-fournisseur sûre (`84.9%`), avec `+$416.6k` en 2 sauts. `Liquid d1.3-ultra` (`+$388.5k`, `$0.26`) prend la 4e place (2e en reprise à froid `+$174.8k`, baisse 2 sauts de seulement `-$30.7k`), et `Drex Max Finance` (`+$312.1k`, `$0.33`) atteint `+80.8pp` de sélectivité (`7.0%` de faux doublons nus) avec `+$88.3k` en reprise à froid. À l'inverse, `Clef 2` (`+$382.0k`, `$1.58`) domine en 1 saut (`+$548.9k`, `76.9%` de précision active) avant de chuter de `-$333.7k` en 2 sauts, tandis que les déclinaisons généralistes s'effondrent par aversion excessive au risque : `Gemini Decision 1` (`-$40.9k`, `$0.47`, `93.2%` de rappel à `9.9%` de précision sur `609` sorties) cède `-$566.3k` à `Gemini 4 Neon` ($p < 10^{-10}$), et `GPT-6 Luna Decisions` (`-$399.6k`, `$0.38`, `97.5%` de refus, `7.2%` de précision active) termine `-$148.1k` sous Do-Nothing.
4. **Écart diagnostic-action, reprise à froid et résolution intergénérationnelle.** `DeepSeek-V4.1-Flash-1017 (isoquant)` atteint `+50.1pp` de sélectivité avec seulement `7.4%` de coupe-pertes actif, derrière `Qwen4-Max` (`+$386.3k`, `42.0%`). Sur les 4 parties de reprise à froid, six modèles sur 18 terminent positifs : `Perplexity Decider V1.2` (`+$285.0k`), `Liquid d1.3-ultra` (`+$174.8k`), `Claude Opus 5.5` (`+$155.1k`), `Gemini 4 Neon` (`+$111.3k`), `Drex Max Finance` (`+$88.3k`) et `GLM-5.4` (`+$12.4k`). Au sein des familles Système-1, SPOF-Bench sépare nettement `Clef Flash → Clef 2` (`+$286.7k`, $p = 9.4 \times 10^{-9}$) et la mise à jour mineure `Jev-1.13.0 → 1.14.0` (`+$115.5 ± 20.2k`, $p = 3.2 \times 10^{-7}$, `49/64` victoires).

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

```bash
# Test rapide (12 parties)
inspect eval spof_bench/spofbench_mini_v07 --model openai/your-model

# Évaluation complète du classement (64 parties, enregistre les transcriptions par défaut)
inspect eval spof_bench/spofbench_core_v07 --model openai/your-model
# Alias de compatibilité wheel : inspect eval forkbench/spofbench_core_v07 --model openai/your-model
```

#### Option B — CLI native avec reprise par checkpoint (Agents LLM)

Compatible avec les API OpenAI (OpenAI, OpenRouter, DeepSeek, DashScope, etc.), Anthropic et Google Gemini :

```bash
export OPENAI_API_KEY="sk-..."   # ou OPENROUTER_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY
spof-bench \
  --pack core --groups base \
  --provider openai --model your-model \
  --max-tool-rounds 12 --workers 8 \
  --checkpoint ckpt_core_base64.jsonl \
  --save-transcripts --out eval_out.json
```

#### Option C — Protocole Modèle de décision (Système-1)

Exécute tout modèle de décision pris en charge selon le protocole standardisé **Mode A Contexte complet** (`$0.12–$1.58` pour 64 parties) :

```bash
# OpenRouter Decisions API (ex. perplexity/pplx-decider-v1.2, liquid/d1.3-ultra, cloudflare/clef-2, nace-ai/drex-max-finance)
export OPENROUTER_API_KEY="sk-or-..."
spof-bench-dm \
  --provider openrouter --model perplexity/pplx-decider-v1.2 \
  --pack core --groups base --workers 8 \
  --checkpoint ckpt_pplx12.jsonl --save-transcripts --out eval_pplx12_core_base64.json

# TypeSafe Jev System One API (ex. jev-latest, jev-1.13.0)
export TYPESAFE_API_KEY="..."
spof-bench-dm \
  --provider jev --model jev-latest \
  --pack core --groups base --workers 8 \
  --checkpoint ckpt_jev.jsonl --save-transcripts --out eval_jev_core_base64.json
```

### 3. Vérification déterministe hors ligne

Avant toute soumission au classement, vérifiez une parité exacte à `0.0000` avec le pack figé et exportez un fichier de soumission compact vérifiable en CI (ne commitez pas de transcriptions brutes volumineuses ni de fichiers `.ckpt.jsonl` dans git) :

```bash
spof-bench-verify \
  --pack core \
  --eval eval_out.json \
  --tol 1e-4 \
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
├── results/                      # JSON récapitulatif vérifié du classement 18 modèles v0.7.0 + soumissions CI submissions/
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

1. **Voie publique (PR vérifiée par replay) :** Exécutez `forkbench_core_v0.7.json` (`--groups base`, 64 parties) via le protocole LLM ou Modèle de décision, vérifiez `max |ΔV_live - ΔV_replay| == 0.0000` avec `verify_replay.py`, puis ouvrez une Pull Request via notre modèle.
2. **Jeu privé hors distribution (Held-Out) :** Ouvrez une issue avec le modèle [Held-Out Evaluation Request](https://github.com/UAIRI/SPOF-Bench/issues/new?template=held_out_eval_request.md) pour une évaluation côté serveur sans contamination sur des vocabulaires et graines non publiés (`50 000–59 999`).

---

## Citation

```bibtex
@misc{spofbench2026uairi,
  title        = {SPOF-Bench: Eight-Round Simulated-Operations AI Benchmark for Detecting and Managing Hidden Single Points of Failure},
  author       = {Universal Artificial Intelligence Research Institute (UAIRI)},
  organization = {UAIRI},
  year         = {2026},
  note         = {v0.7.0 frozen packs, Inspect AI adapter, Decision Model protocol, and deterministic replay suite},
  url          = {https://spof-bench.uairi.org/}
}
```
