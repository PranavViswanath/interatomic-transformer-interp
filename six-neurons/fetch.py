"""Download the model and the two test sets from Hugging Face and check their hashes (about 85 MB)."""
import hashlib, os, time, urllib.request

HF = 'https://huggingface.co/'
FILES = [
    ('checkpoints/pet-omat-xs-v1.0.0.ckpt', HF + 'lab-cosmo/upet/resolve/main/models/pet-omat-xs-v1.0.0.ckpt', '64235c15f9351577db36068a833c36ba2bc0682f77121345926668c58c582299'),
    ('data/mad-test-mad-settings.xyz', HF + 'lab-cosmo/pet-mad/resolve/main/benchmarks/mad-test-mad-settings.xyz', 'dce3ac7a2104b8aef62aa39d46bf9e64dcb5bd1a9af14dac58139220e4e913dc'),
    ('data/matpes-pbe-validation.parquet', HF + 'datasets/materialyze/matpes/resolve/main/pbe/validation.parquet', 'b07ba9e0701a47b70398c9425b476b53bdd5bf1f76d76a83be8e904ffd20a436'),
    ('data/matpes-pbe-test.parquet', HF + 'datasets/materialyze/matpes/resolve/main/pbe/test.parquet', 'a9417b694f46bffce0d29c7f92332ad5d4db500b667d841e4451d1d5f6935d10')]

os.chdir(os.path.dirname(os.path.abspath(__file__)))
for path, url, sha in FILES:
    good = lambda: os.path.exists(path) and hashlib.sha256(open(path, 'rb').read()).hexdigest() == sha
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(30):
        if good(): break
        try: urllib.request.urlretrieve(url, path)
        except OSError: print(f'{path}: connection dropped, trying again'); time.sleep(min(30, 3 + 3 * attempt))
    if not good(): raise SystemExit(f'{path} is missing or its hash is wrong')
    print('ok', path)
