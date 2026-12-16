# Model Factory V2 (Kaggle TPU v5e-8)

Build, evolve, polish, and weight-space-boost a stronger open-weight MoE model in **one 60-minute Kaggle TPU v5e-8 session**—using Kaggle's free **128 GB HBM** (8 chips × 16 GB) and Kaggle's built-in **\$10/day API proxy (`kbench.llms`)**.

No custom cluster setup, no manual gradient babysitting, and no silent regressions: every stage is gated by an immutable, SHA-256-locked Judge on freshly generated unseen exams.

---

## Quickstart: Run on Kaggle TPU v5e-8 (5 Steps)

1. **Upload the package**: Zip this `model_factory_v2/` folder and upload it as a private Kaggle Dataset (e.g., `model-factory-v2`).
2. **Import the notebook**: Open Kaggle Notebooks → *File → Import Notebook* → upload `notebooks/model_factory_v2_tpu_full.ipynb`.
3. **Attach hardware & secrets**:
   - **Accelerator**: Select **TPU VM v5e-8** (128 GB HBM).
   - **Input Data**: Add your `model-factory-v2` dataset.
   - **Secrets** (optional for gated HF checkpoints): Add `HF_TOKEN` under *Add-ons → Secrets*.
4. **Pick your base model in Cell 4**:
   - `gemma4_26b_a4b` (`google/gemma-4-26B-A4B-it`, Apache 2.0, ~50.4 GB in BF16 → ~77.6 GB HBM headroom) — fastest default.
   - `qwen4_35b_a3b_fp8` (`Qwen/Qwen4-35B-A3B-FP8`, 35B MoE / 3B active, ~35 GB in FP8 with the 20B layer-2 n-gram table offloaded to Kaggle CPU RAM).
5. **Click "Run All"**: Come back in 60 minutes and download `model_factory_v2_champion_bundle.zip` from the right-hand Kaggle Output panel.

### Local Dry-Run (No TPU Required)

Test the entire pipeline, telemetry logger, and bundle exporter in a few seconds on CPU:

```bash
python3 -m model_factory.cli_runner --dry-run --output-dir ./champion_dryrun
```

---

## How the 3 Stages Work

| Stage | Time Budget | What Happens | Safety Gate |
| :--- | :--- | :--- | :--- |
| **1. Zero-Training Tournament** | ~45 min | **Paper Scout** finds & smoke-tests plug-and-play papers into `plugins/`. **Builder** compiles TIES/DARE merges + zero-gradient Ridge/Woodbury layer alignment across 4 rounds × 16 candidates. Each round's winner is fed back into the Parts Bin so later rounds compound gains. | **Immutable 3-Stage Judge** (SHA-256 locked) scores every candidate on freshly generated unseen math/logic/code exams. |
| **2. JEPA-Assisted Champion Polish** | 5–10 min | Runs **only on the #1 Tournament winner**. Queries the frontier API teacher on the champion's exact missed problems (verified by execution), then runs a fast low-rank LoRA pass combining standard distillation loss + an auxiliary **JEPA hidden-state prediction loss** ($\alpha = 0.25$) to heal merged layer seams without overfitting. | Kept **only** if it passes sanity checks and beats or matches the unpolished champion on the sealed exam; otherwise rolled back automatically. |
| **3. WSP / MSP Boost** | ~2–3 min | Applies zero-gradient **Weight-Space Programming** (closed-form null-space projected edits that protect general activations while fixing remaining residual errors). | **Strict Disjoint Cold-Replay Gate** verifies zero overlap between calibration IDs and held-out exam IDs; rolls back on any regression. |

---

## How the \$10/Day Kaggle API Budget Is Spent

`KaggleAPIRouter` automatically inspects Kaggle's live `kaggle_benchmarks.llms` catalog at startup and splits work across two tiers with a hard dollar cap (`--budget-usd 10.0`):

- **Heavy Brain (~70% of spend)** — Picks the strongest available frontier coding/reasoning model (e.g., `deepseek-v4-pro`, `claude-opus`, `gemini-3-pro`, `gpt-5`). Used sparingly where high IQ matters:
  - Implementing & debugging Green-light Paper Scout plugins.
  - Critic/Upgrader proposals between tournament rounds.
  - Solving the #1 champion's exact missed exam problems for Stage 2 JEPA polish.
- **Fast Brain (~30% of spend)** — Picks the fastest cheap model (e.g., `deepseek-v4-flash`, `gemini-3-flash`, `claude-haiku`, `gpt-5-mini`). Used for bulk unseen exam generation and paper triage.
- **Hard Cutoff**: If any call would exceed `--budget-usd`, the router returns `None` cleanly and the pipeline continues using its local procedural/evolutionary fallbacks without crashing.

---

## CLI Runner Reference

Run directly from a terminal or Kaggle cell:

```bash
python3 -m model_factory.cli_runner \
  --primary-model gemma4_26b_a4b \
  --rounds 4 \
  --candidates 16 \
  --polish-minutes 8 \
  --jepa-weight 0.25 \
  --enable-wsp \
  --budget-usd 10.0 \
  --output-dir /kaggle/working/champion
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--primary-model` | `gemma4_26b_a4b` | Target model key (`gemma4_26b_a4b`, `qwen4_35b_a3b_fp8`, `qwen4_35b_a3b`) or HF repo ID. |
| `--rounds` | `4` | Number of zero-training tournament rounds. |
| `--candidates` | `16` | Candidate recipes evaluated per round. |
| `--polish-minutes` | `8` | Reserved wall-clock minutes for Stage 2 JEPA polish. |
| `--jepa-weight` | `0.25` | Auxiliary JEPA latent prediction loss weight ($\alpha$). |
| `--enable-wsp` / `--no-enable-wsp` | `--enable-wsp` | Toggle Stage 3 zero-gradient WSP/MSP boost. |
| `--budget-usd` | `10.0` | Hard daily API spend cap in USD. |
| `--output-dir` | `/kaggle/working/champion` | Destination directory for checkpoints and final bundle. |
| `--dry-run` | `False` | Fast CPU smoke test with synthetic Parts Bin + mock API catalog. |

---

## Champion Export Bundle

Every completed run writes a clean 4-file bundle inside `--output-dir` (plus per-round `.npz` checkpoints under `checkpoints/`):

- `champion_weights.npz` — Compressed final #1 champion weights.
- `champion_recipe.json` — Winning merge recipe, stage-by-stage lineage, target model spec, and Judge SHA-256 fingerprint.
- `scorecard.json` — Complete before/after scorecard across Base → Tournament → JEPA Polish → WSP Boost, plus API spend and wall-clock timing.
- `telemetry.jsonl` — Line-by-line structured event log recording every stage's wall-clock duration, remaining budget, API spend, best score, and `promoted` / `kept_incumbent` / `rolled_back` / `skipped` decisions.
