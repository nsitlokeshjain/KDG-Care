# Add free models to the KDG-Care ten-model pilot

Goal: run 10 more free models with the SAME protocol as the ten-model pilot, so the new and old results can be pooled
(20 models). Nothing paid is used.

## Files
- kdg_pilot_gpu.py : the pilot script with three small fixes (4-bit loading of 7B-14B models also for names like "8b";
  "1.7B" is no longer mistaken for 7B; Qwen3 and SmolLM3 run with thinking mode off). Replace the old file in My Drive/kdg/.
- colab_new_models_cell.py : paste into ONE Colab cell and run (GPU runtime).

## Before you run
1. Keep My Drive/kdg/pilot_v2_out/ exactly as it is (knowledge.csv, replies.csv, judge_partial.csv, rate_key_new.csv).
   Finished work is skipped, and the old judge scores in judge_partial.csv are reused, so only the new replies are judged.
2. Use the SAME judge (Qwen2.5-7B-Instruct), seed (2026), items, prompts and temperature. Do not change them.
3. Check each model page on Hugging Face for name and licence. All ten are ungated.

## Expected time and disk (free T4)
About 25 to 40 minutes per model for knowledge and replies, longer for the three 4-bit models. The cell deletes each download
after use. If Colab disconnects, run the same cell again.

## Human ratings
The cell writes rate_these_batch3.csv (30 new replies per new model, model names hidden, about 300 replies) and rate_key_batch3.csv.
Give the sheet to the SAME three raters with the same instructions and 1-5 scale. Do not tell them about the models or the judge.

## Then
Send me knowledge.csv, replies.csv, judge.csv, rate_key_batch3.csv and the three rated sheets. I will rerun the analyses on 20 models
(correlation, bootstrap, power, robustness) and update the paper. Report every model; do not drop any after seeing results.

## Caveats
- Models that load in 4-bit (Falcon3-7B, Granite-3.3-8B, OLMo-2-7B) may answer slightly differently from full precision. Say so in the paper.
- I could not run this here (no GPU, no Hugging Face access), so test the first model before leaving it running.
- With 20 models the power for a true correlation of 0.5 is about 50 to 60%, not 80%. The paper would call it a larger pilot.
