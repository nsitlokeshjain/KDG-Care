# KDG-Care pilot: STANDALONE run of 10 free models (no earlier results needed).  One Colab cell.  Runtime > Change runtime type > GPU (T4 is enough).
# Before the first run: put the NEW kdg_pilot_gpu.py from this package in My Drive/kdg/ (make the folder). Nothing else is needed.
# Results go to My Drive/kdg/pilot_new_out. Same seed, items, prompts and judge as the ten-model pilot, so pooling later is still possible.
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
JUDGE      = "Qwen/Qwen2.5-7B-Instruct"   # MUST be the same judge as the ten-model pilot, and not a tested model
PER_MODEL  = 30       # new replies per new model for the raters (same as before)
BATCH      = 32       # lower to 16 or 8 on an out-of-memory error

from google.colab import drive
drive.mount('/content/drive')
import os, subprocess, sys, shutil
BASE = '/content/drive/MyDrive/kdg'
assert os.path.exists(BASE + '/kdg_pilot_gpu.py'), "Put the new kdg_pilot_gpu.py in My Drive/kdg/ first"
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers', 'accelerate', 'bitsandbytes', 'pandas', 'scikit-learn', 'scipy'], check=True)
for url, folder in [('https://github.com/Sahandfer/EmoBench', 'EmoBench'),
                    ('https://github.com/thu-coai/Emotional-Support-Conversation', 'esc_repo')]:
    if not os.path.exists(f'{BASE}/{folder}/.git'):
        subprocess.run(['git', 'clone', '-q', url, f'{BASE}/{folder}'], check=True)
HF = '/content/hf_cache'
env = dict(os.environ, EMOBENCH_DIR=BASE + '/EmoBench/data', ESCONV_JSON=BASE + '/esc_repo/ESConv.json',
           PILOT_OUT=BASE + '/pilot_new_out', HF_HOME=HF)   # model downloads on Colab's local disk, results on Drive

def run(*args):
    r = subprocess.run([sys.executable, BASE + '/kdg_pilot_gpu.py', *args], env=env, cwd=BASE)
    if r.returncode: raise SystemExit('Stage failed - see the message above. Run the cell again to resume.')

# One new model at a time; its download is deleted afterwards so the free disk never fills up.
for m in NEW_MODELS:
    run('knowledge', '--batch-size', str(BATCH), '--models', m)
    run('replies',   '--batch-size', str(BATCH), '--models', m)
    shutil.rmtree(HF, ignore_errors=True)

# Judge all new replies with the same judge as the ten-model pilot.
run('judge', '--batch-size', str(BATCH), '--judge', JUDGE)
shutil.rmtree(HF, ignore_errors=True)
# Rating sheet: PER_MODEL replies per model, model names hidden, rids start at 0.
run('ratesheet', '--per-model', str(PER_MODEL))
run('analyse')
run('status')
print('\nDONE. Give pilot_new_out/rate_these_new.csv to three raters (the same people as before if you want to pool), with the same instructions and 1-5 scale.')
print('Keep rate_key_new.csv private. Then send me knowledge.csv, replies.csv, judge.csv, rate_key_new.csv and the three rated sheets.')
