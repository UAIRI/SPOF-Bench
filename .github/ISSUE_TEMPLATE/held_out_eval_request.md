---
name: Held-Out Private-Split Evaluation Request
about: Request contamination-free server-side evaluation on the SPOF-Bench held-out split
title: "[Held-Out Eval] <Model Name>"
labels: evaluation
---

## Model Details
- **Organization / Maintainer:**
- **Model Display Name:**
- **API Model ID & Provider / Endpoint Type:** (OpenAI-compatible / Anthropic / Gemini / OpenRouter / Custom HTTPS)
- **Public Core Base-64 PR Link (if already submitted):**
- **Preferred Decoding Settings:** (`temperature`, `reasoning_effort` / thinking config, `max_tokens`)
- **Primary Contact Email (for private credential handoff):**

## Turnaround SLA & API Cost Policy
- **Turnaround SLA:** Maintainers triage requests within **2 business days** and target evaluation completion within **5–10 business days** after API access is confirmed.
- **API Cost Responsibility:** Submitting labs/organizations cover their own API inference costs (there is **no maintainer evaluation fee**). Use the [Token & API Budget Estimator](https://spofbench.uairi.org/submit.html) to estimate expected spend before requesting a run.
- **Maintainer Contact Channel:** All public status updates happen in this issue thread; private coordination and credential handoff occur via **contact@uairi.org**.

## Secure Credential Handoff Protocol
- **Never paste API keys, bearer tokens, or private endpoints in this public GitHub issue or in git commits.**
- After triage, maintainers will email your contact address from **contact@uairi.org** to coordinate private delivery of a **temporary, rate-limited, spending-capped, revocable API key** (or scoped custom endpoint credential).
- Once maintainers confirm the run has finished and post the verified summary, **revoke the temporary key immediately**.

## Verification Notes
- Maintainers evaluate submitted models on undisclosed private seeds (`50,000–59,999`, disjoint from public seeds `1,000–4,999`) and disjoint fictional vendor vocabularies kept outside this public repository to verify zero contamination and issue the **Held-Out Verified** badge.
- [ ] I confirm that no API keys or secrets are included in this issue, and I agree to cover API inference costs for the held-out run.
