# KDG-Care pilot: ADD MORE FREE MODELS.  One Colab cell.  Runtime > Change runtime type > GPU (T4 is enough).
# Before the first run:
#   1. In My Drive/kdg/ replace kdg_pilot_gpu.py with the NEW one from this package (it fixes 4-bit loading and Qwen3/SmolLM3 thinking mode).
#   2. Keep your old results folder My Drive/kdg/pilot_v2_out (knowledge.csv, replies.csv, judge_partial.csv, rate_key_new.csv ...).
# If Colab disconnects, run this same cell again. Finished work is skipped.

NEW_MODELS = [      # all free and ungated on Hugging Face; check each model page before you run
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "microsoft/Phi-4-mini-instruct",
    "HuggingFaceTB/SmolLM3-3B",
    "ibm-granite/granite-3.3-2b-instruct",
    "tiiuae/Falcon3-3B-Instruct",
    "allenai/OLMo-2-0425-1B-Instruct",
    "tiiuae/Falcon3-7B-Instruct",          # 4-bit
    "ibm-granite/granite-3.3-8b-instruct", # 4-bit
    "allenai/OLMo-2-1124-7B-Instruct",     # 4-bit
]
OLD_MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct",
              "HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct",
              "microsoft/Phi-3.5-mini-instruct", "microsoft/Phi-3-mini-4k-instruct",
              "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "stabilityai/stablelm-2-zephyr-1_6b",
              "ibm-granite/granite-3.1-2b-instruct"]
JUDGE      = "Qwen/Qwen2.5-7B-Instruct"   # MUST be the same judge as the ten-model pilot, and not a tested model
OLD_KEY    = "/content/drive/MyDrive/kdg/pilot_v2_out/rate_key_new.csv"   # the key of the 300 replies already rated
PER_MODEL  = 30       # new replies per new model for the raters (same as before)
BATCH      = 32       # lower to 16 or 8 on an out-of-memory error

from google.colab import drive
drive.mount('/content/drive')
import os, subprocess, sys, shutil
BASE = '/content/drive/MyDrive/kdg'
assert os.path.exists(BASE + '/kdg_pilot_gpu.py'), "Put the new kdg_pilot_gpu.py in My Drive/kdg/ first"
assert os.path.exists(BASE + '/pilot_v2_out/knowledge.csv'), "Keep your old pilot_v2_out folder in My Drive/kdg/ (finished models are skipped)"
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers', 'accelerate', 'bitsandbytes', 'pandas', 'scikit-learn', 'scipy'], check=True)
for url, folder in [('https://github.com/Sahandfer/EmoBench', 'EmoBench'),
                    ('https://github.com/thu-coai/Emotional-Support-Conversation', 'esc_repo')]:
    if not os.path.exists(f'{BASE}/{folder}/.git'):
        subprocess.run(['git', 'clone', '-q', url, f'{BASE}/{folder}'], check=True)
HF = '/content/hf_cache'
env = dict(os.environ, EMOBENCH_DIR=BASE + '/EmoBench/data', ESCONV_JSON=BASE + '/esc_repo/ESConv.json',
           PILOT_OUT=BASE + '/pilot_v2_out', HF_HOME=HF)   # model downloads on Colab's local disk, results on Drive

def run(*args):
    r = subprocess.run([sys.executable, BASE + '/kdg_pilot_gpu.py', *args], env=env, cwd=BASE)
    if r.returncode: raise SystemExit('Stage failed - see the message above. Run the cell again to resume.')

# One new model at a time; its download is deleted afterwards so the free disk never fills up.
for m in NEW_MODELS:
    run('knowledge', '--batch-size', str(BATCH), '--models', m)
    run('replies',   '--batch-size', str(BATCH), '--models', m)
    shutil.rmtree(HF, ignore_errors=True)

# Judge ONLY the new replies (old judge scores are kept in judge_partial.csv), with the same judge as before.
run('judge', '--batch-size', str(BATCH), '--judge', JUDGE)
shutil.rmtree(HF, ignore_errors=True)
# Rating sheet: new models only, old replies never drawn again, rids continue after the old ones.
OUTD = BASE + '/pilot_v2_out'
SAFE_OLD = OUTD + '/rate_key_batch2_old.csv'          # protect the key of the replies already rated
if not os.path.exists(SAFE_OLD): shutil.copy(OLD_KEY, SAFE_OLD)
run('ratesheet', '--per-model', str(PER_MODEL), '--keep', SAFE_OLD)
# the script always writes rate_these_new.csv / rate_key_new.csv; rename them so nothing is overwritten next time
for a_, b_ in [('rate_these_new.csv', 'rate_these_batch3.csv'), ('rate_key_new.csv', 'rate_key_batch3.csv')]:
    if os.path.exists(f'{OUTD}/{a_}'): shutil.move(f'{OUTD}/{a_}', f'{OUTD}/{b_}')
run('status')
print('\nDONE. Give pilot_v2_out/rate_these_batch3.csv to the SAME three raters, with the SAME instructions and 1-5 scale.')
print('Keep rate_key_batch3.csv private. Then send me knowledge.csv, replies.csv, judge.csv, rate_key_batch3.csv and the three rated sheets.')
