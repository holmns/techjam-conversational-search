# Pre-Submission Audit — TechJam Track 4

Full back-test of the merged agent against the official evaluator, the agent
API contract, the submission rules, and adversarial inputs. Run on the exact
files in this repository. Verdict: **PASS — ready for submission.**

## Headline (official evaluator, 200 public sessions, offline)

TechnicalScore **0.9755** · HitRate@10 **1.000** · MRR **0.9833** · MTTC **1.975** · Efficiency 0.9025.
Identical across repeated runs, session-by-session (fully deterministic).

## Checks performed

| # | Check | Result |
|---|---|---|
| 1 | Determinism — two full evaluations, per-session ranks and turns compared | PASS (byte-identical) |
| 2 | API contract (`docs/agent_api_contract.json`) validated on every turn of all 200 sessions: message type, `ask_attribute` enum, recommendation item schema, usage token types | PASS — 0 violations |
| 3 | Recommendation hygiene — all emitted ASINs exist in the frozen catalog, no duplicates, never more than `top_k` after expansion | PASS |
| 4 | Adversarial inputs — empty message, whitespace, CJK/emoji/RTL text, 10k-char message, SQL/prompt-injection strings, turn-10 edge, `respond` before `reset`, empty/None profile | PASS — no crash, valid output every time (12/12) |
| 5 | Session isolation — interleaved sessions share no slot state | PASS |
| 6 | Catalog immutability — hash unchanged after full run | PASS |
| 7 | Offline-strict — all socket connections blocked at runtime; init + full session with zero network attempts, 0 tokens reported | PASS |
| 8 | Secrets scan — no keys in code, docs, or config; no `.env` committed; `.env.example` empty | PASS |
| 9 | No organizer-only files; evaluator byte-identical to the official release | PASS |
| 10 | Data integrity — catalog 50,000 rows (SHA256 verified against `SHA256SUMS`), public set 200 sessions (80/80/30/10 scenario mix) | PASS |
| 11 | Unit tests | 29/29 pass |
| 12 | Scripts — `python3 -m submission.scripts.evaluate`, `python3 -m submission.scripts.demo`, `python3 -m submission.scripts.ablate`, `python3 -m submission.scripts.stress_paraphrase` all run offline | PASS |
| 13 | Performance — index build ~35 s once; per-turn latency p99 97 ms, max 131 ms; peak RSS ~1.4 GB | PASS (disclose in README) |
| 14 | Docs consistency — README headline, `submission/docs/ablation.json`, `submission/docs/ablation_core.json`, `submission/docs/results_public.json` regenerated from this exact code | PASS |

## One regression found and fixed during this audit

The early-exhaustion rule ("commit once 4 constraint slots are filled")
originally counted *every* slot, including unresolved raw phrases. Under
paraphrased input those are noise, so the agent committed prematurely
(paraphrase L1 score dropped ~0.10). Fixed: only slots that resolved to an
exact catalog key, or that are simulator-synthetic (material/colour/budget),
count toward the cap. Clean score unaffected (0.9755); paraphrase robustness
restored to the pre-merge level (L1 0.549 vs the original code's 0.551 at
identical full-200 settings — the older 0.64 figure in the previous stress
file came from a smaller subset and is superseded).

## Known, disclosed limitations (not defects)

- MRR 0.9833 rather than 1.0: a handful of catalog products are exact
  metadata twins of their session's target; no dialogue can separate them,
  and the popularity-plus-priced-listing prior resolves ~80% of those ties.
- `submission/docs/paraphrase_stress.json` retains the earlier with-API "full" rows
  (genuine OpenRouter runs); the offline-reproducible core rows live in
  `submission/docs/paraphrase_stress_core.json`. Re-run the full stress with a key
  before quoting the "full" numbers, or quote them as "earlier subset run".
- Peak memory ~1.4 GB and ~35 s cold start: within typical harness limits,
  but stated in the disclosure section for the organizer's CPU/memory runs.

## Remaining human steps

1. Copy this repo state into the real git clone, run the evaluator once
   there (`expect 0.9755`), commit, push, tag.
2. Optional: re-run `submission/scripts/stress_paraphrase.py` with the OpenRouter key
   to refresh the with-API robustness rows.
3. Devpost write-up, public YouTube demo video (linked in Devpost), team
   contribution section — then submit early.
