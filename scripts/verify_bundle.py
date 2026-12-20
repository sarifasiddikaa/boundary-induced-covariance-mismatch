import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
m=json.loads((root/'manifest.sha256.json').read_text())
for path,want in m.items():
    p=root/path
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=want:
        raise SystemExit(f"Missing or modified original artifact: {path}")
print(f"PASS: {len(m)} original research artifacts verified")
