#!/bin/bash
# Full replication (all scripts in agents/noise/, originals untouched) of the real-weather results with a noisy moisture sensor (default σ = 0.002).
# Everything goes to separate folders, so the perfect-sensor models and results are never touched:
#   checkpoints/pipeline_openmeteo_noise0002/, checkpoints/aquacrop_experiment_noise0002/, results/noise0002/
# Restartable: finished models are loaded or skipped, so after a job ends just start it again.
#
# Run from the repo root:
#   nohup bash agents/noise/run_noise_chain.sh > results/noise_chain.log 2>&1 &

export SENSOR_NOISE=${SENSOR_NOISE:-0.002}
TAG=_noise$(python -c "print(f'{float(\"$SENSOR_NOISE\"):g}'.replace('.', ''))")
R=results/noise${TAG#_noise}
mkdir -p "$R"
step() { echo "[$(date '+%d/%m %H:%M')] $1"; }
fail() { step "FAILED: $1 (see $2)"; exit 1; }

step "sensor noise $SENSOR_NOISE, results in $R"

step "1/5 train + evaluate on real weather (FAO-56), ~2 h"
python -m agents.noise.train_openmeteo_noise > "$R/pipeline_openmeteo.txt" 2>&1 \
    || fail "training" "$R/pipeline_openmeteo.txt"

step "2/5 AquaCrop baselines, ~5 min"
python -m agents.noise.transfer_aquacrop baselines > "$R/aquacrop_baselines.txt" 2>&1 \
    || fail "baselines" "$R/aquacrop_baselines.txt"

step "3/5 fine-tune on AquaCrop (40 models), ~2.5 h"
for s in 0 1 2 3 4 5 6 7 8 9; do
  for v in blind informed start start_and_stress; do
    if [ -f "checkpoints/aquacrop_experiment${TAG}/ppo_${v}_finetune_seed${s}.zip" ]; then
      continue
    fi
    python -m agents.noise.transfer_aquacrop train --variant "$v" --mode finetune --seed "$s" --steps 100000 \
        > "$R/finetune_${v}_seed${s}.log" 2>&1 || fail "fine-tuning $v seed $s" "$R/finetune_${v}_seed${s}.log"
  done
  step "   fine-tuned seed $s"
done

step "4/5 AquaCrop evaluation, zero-shot + fine-tuned, ~1.5 h"
python -m agents.noise.transfer_aquacrop eval > "$R/aquacrop_finetune_eval.txt" 2>&1 \
    || fail "evaluation" "$R/aquacrop_finetune_eval.txt"

step "5/5 explainability: SHAP, triggers, caution, ~1.2 h"
python -m agents.noise.shap_analysis 0,1,2,3,4,5,6,7,8,9 > "$R/shap_analysis.txt" 2>&1 || fail "SHAP" "$R/shap_analysis.txt"
python -m agents.noise.soil_trigger > "$R/soil_trigger.txt" 2>&1 || fail "soil trigger" "$R/soil_trigger.txt"
python -m agents.noise.caution_transfer > "$R/caution_transfer.txt" 2>&1 || fail "caution transfer" "$R/caution_transfer.txt"
python -m agents.noise.caution_intervention > "$R/caution_intervention.txt" 2>&1 \
    || fail "caution intervention" "$R/caution_intervention.txt"

step "DONE"
