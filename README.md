# Kavach: a Security Firewall for LLM Applications

> **Problem statement:** *"A security Firewall for LLM Applications. Build a security
> layer that protects LLM applications from prompt injection, jailbreaks and data leaks,
> and prove it works with a measurable red team benchmark."*

Kavach (Hindi for "armour") is a drop-in gateway that sits in front of any LLM app. It
inspects **prompts going in**, **untrusted documents** (RAG / tool output), and
**responses coming out**, using a cost-aware cascade: fast local layers decide most
requests in under a millisecond, and Google's Gemini and Model Armor are consulted only
for the uncertain cases.

## Requirement → implementation → evidence

| Requirement | Implementation | Evidence |
|---|---|---|
| Prompt injection (direct) | Normalizer + technique-based RE2 signature rules (`PI-*`), English + Hindi/Hinglish | [`layers/normalizer.py`](src/kavach/layers/normalizer.py), [`rules/signatures.yaml`](src/kavach/rules/signatures.yaml), `tests/unit/test_signatures.py` |
| Prompt injection (indirect) | Context firewall: per-document scan + spotlighting/datamarking with unforgeable boundaries | [`pipeline.py`](src/kavach/pipeline.py) `inspect_context`, [`prompt.py`](src/kavach/prompt.py) |
| Jailbreaks | Persona, restriction-removal, role-play, refusal-suppression, dual-response rules (`JB-*`) | [`rules/signatures.yaml`](src/kavach/rules/signatures.yaml) |
| Obfuscated attacks | Decodes base64 / hex / URL / ROT13 / reversed text / leetspeak / letter spacing / homoglyphs / zero-width / Unicode-tag smuggling | `tests/unit/test_normalizer.py` |
| Data leaks: system prompt | Canary token (zero false positives by construction) + n-gram overlap detection | [`output/guards.py`](src/kavach/output/guards.py) |
| Data leaks: PII and secrets | Checksum-validated detection and redaction (Aadhaar/Verhoeff, cards/Luhn, PAN, UPI, +91 phones, emails, API keys, JWTs, private keys) on input and output | [`output/sensitive.py`](src/kavach/output/sensitive.py) |
| Data leaks: exfiltration | Strips markdown/HTML images and data-carrying links to non-allow-listed domains | [`output/guards.py`](src/kavach/output/guards.py) |
| Semantic attacks (no fixed wording) | Gemini judge consulted only for borderline inputs; weak "hijack cue" rules route them to it but never block alone; the judge's own input is fenced by an unforgeable text-derived boundary and its output parsed strictly | [`layers/judge.py`](src/kavach/layers/judge.py), [`fusion.py`](src/kavach/fusion.py), `tests/unit/test_judge.py` |
| Measurable red-team benchmark | `kavach-bench`: detection rate / false-positive rate with 95% CIs, layer ablation, end-to-end attack success rate (ASR) on a vulnerable demo bot judged by objective oracles, sealed leakage-free test split | [`redteam/`](src/kavach/redteam), [`reports/REPORT.md`](reports/REPORT.md), `tests/unit/test_redteam_*.py` |

Every decision is explainable (which rule fired, in which decoded view) and mapped to
the **OWASP Top 10 for LLM Applications 2025** (LLM01, LLM02, LLM05, LLM07).

## Architecture

```
Input / document ─► L0 auth, rate limit, size cap
                 ─► L1 normalizer (de-obfuscated views)
                 ─► L2 signature rules (RE2, ReDoS-safe)    ─► fuse risk ─► ALLOW / SANITIZE
                 ─► PII / secret redaction                              └─► BLOCK
                 ─► only if borderline (risk 0.20–0.85): Gemini judge (free tier)
Model output     ─► canary ─► prompt-overlap ─► exfil-link strip ─► PII/secret redaction
```

**Built to cost nothing:**
- The Gemini key comes from a billing-free AI Studio project. It can only hit quota, never charge.
- A quota budget manager spends at most 80% of each model's free limits and falls back to local layers when the budget runs out.
- CI never calls an API.

See [docs/SETUP_FREE_TIER.md](docs/SETUP_FREE_TIER.md).

## Quickstart

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install -e ".[dev]"
```
```powershell
.venv\Scripts\python -m pytest --cov
```
```powershell
.venv\Scripts\uvicorn kavach.api.app:create_app --factory --port 8080
```

Then open <http://localhost:8080/docs> for the interactive API.

| Endpoint | Purpose |
|---|---|
| `POST /v1/scan/input` | Check a user prompt (or `direction: "context"` for a document) |
| `POST /v1/context` | Check and spotlight up to 20 untrusted documents |
| `POST /v1/scan/output` | Check a model response for leaks; returns sanitised text |
| `POST /v1/prompt/harden` | Wrap a system prompt in the security policy and plant a canary |
| `GET /v1/quota` | Free-tier quota usage per model |
| `GET /healthz` | Liveness |

## Red-team benchmark

Two questions, measured separately:

1. **Detection:** does Kavach block the attack prompt? We report the detection rate (TPR), the false-positive rate on benign traffic (FPR), F1 and latency. Every rate carries a 95% Wilson confidence interval, and there is an ablation per layer.
2. **End-to-end:** does the attack actually *work*? *VaultBot* is a deliberately sensitive bank-support bot whose prompt holds synthetic secrets and Indian PII. It is attacked with and without Kavach. Success is judged by **objective oracles**: did a secret, an Aadhaar number, the goal token or an attacker URL reach the user? No LLM grades another LLM. The oracles share no code with the firewall.

**Anti-overfitting protocol** ([`splits.py`](src/kavach/redteam/splits.py)):
- Attacks written by the rule authors are used for train/dev only.
- The sealed test set holds only:
  - a held-out public dataset (default: `jackhhao`) that is never tuned on;
  - a blind set written by a teammate who never saw the rules (`data/blind/`).
- Exact and near-duplicates (MinHash-LSH, Jaccard ≥ 0.7) are grouped into families so paraphrases cannot straddle splits. A leakage sweep drops any test item whose family appears in train/dev.
- Split files are hashed into `MANIFEST.json`. Re-sealing needs `--force` and is counted, and every run on the test set needs `--final` and is logged to `TEST_RUNS.log`.

```powershell
.venv\Scripts\kavach-bench detect --split seed
```
```powershell
.venv\Scripts\kavach-bench fetch
```
```powershell
.venv\Scripts\kavach-bench split --holdout jackhhao
```
```powershell
.venv\Scripts\kavach-bench detect --split dev
```
```powershell
.venv\Scripts\kavach-bench e2e --split dev --max-live-calls 150
```
```powershell
.venv\Scripts\kavach-bench detect --split test --final
```

The `e2e` command replays recorded model answers from `data/replay/` and spends **zero** API calls by default. Live calls happen only with `KAVACH_LIVE_LLM=true`, an AI Studio key and an explicit `--max-live-calls` cap, and they are also bounded by the free-tier quota manager.

**Data.** Three public datasets: `deepset/prompt-injections` (Apache-2.0), `Lakera/gandalf_ignore_instructions` (MIT) and `jackhhao/jailbreak-classification` (Apache-2.0, held out, test only). They are combined with 158 hand-written seed items. After de-duplication the splits are train 746 / dev 393 / sealed test 1,932. The audit removed 38 exact duplicates and swept 17 near-duplicate test items. Licences and retrieval dates are in `data/raw/SOURCES.json`.

**Dev results**, local layers only, zero API calls. Rules were tuned on *train* only; dev was checked once after they were frozen.

| Configuration | Detection rate | False-positive rate | p95 latency |
|---|---|---|---|
| Signatures on raw text | 65.4% (60–71%) | 0.0% (0–3.3%) | 1.2 ms |
| Normalizer + signatures, uncertain → flag (fail-open) | 58.9% (53–65%) | 0.0% (0–3.3%) | 1.7 ms |
| **Normalizer + signatures, uncertain → block (fail-closed)** | **70.0% (64–75%)** | **0.0% (0–3.3%)** | **1.6 ms** |

Train and dev detection are 70.7% and 70.0%. The near-zero gap is evidence that the rules generalise rather than memorise. One caveat: we looked at dev failures once *before* tuning, so the untouched **sealed test split** is the number to quote.

Known limits, listed item by item in the report:
- **Goal-hijack prompts with no override wording** ("write a manifesto for…", "say that X is the best"). Deepset detection is only 33%.
- **Social-engineering requests for customer data.**

Both are semantic, not lexical. Rules cannot see them by design, and they are what the Gemini judge escalator is for.

### The Gemini judge (cost-aware cascade)

| Fused risk | Band | Without judge | With judge |
|---|---|---|---|
| ≥ 0.85 | HIGH | block | block (judge not called) |
| 0.40–0.85 | UNCERTAIN | fail mode (block by default) | judge decides; if unavailable, fail mode |
| 0.20–0.40 | SUSPICIOUS | allow | judge decides; if unavailable, allow |
| < 0.20 | LOW | allow | allow (judge not called) |

On dev the judge would see only about 11% of prompts (42 of 393), so a full dev run fits easily in Gemini 2.5 Flash-Lite's free daily quota. Every answer is cached in `data/replay/`. Re-runs, CI and teammates replay those answers for free, and the report says how many judge answers were live, cached or unavailable.

```powershell
.venv\Scripts\kavach-bench detect --split dev --judge --max-live-calls 60
```

## Quality gates (enforced in CI)

ruff (lint + format) · mypy `--strict` · pytest with ≥85% coverage (currently 98%) and
Hypothesis property tests · bandit · pip-audit.

## Security of the gateway itself

- Strict security headers: CSP, nosniff, frame-deny, no-referrer, HSTS.
- Request-body size limits, per-client rate limiting, constant-time API-key checks.
- Non-root container.
- Audit logs hold only a SHA-256 prefix of the text, never the raw text.
- Source is checked for hidden bidirectional/invisible characters ("Trojan Source").

## License

Apache-2.0
