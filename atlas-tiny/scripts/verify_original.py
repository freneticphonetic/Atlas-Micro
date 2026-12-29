"""Check every archived birth-revision file against its original SHA-256."""
import hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
for line in (root/'provenance/ORIGINAL-SHA256SUMS').read_text().splitlines():
    expect,name=line.split('  ',1)
    actual=hashlib.sha256((root/name).read_bytes()).hexdigest()
    if actual!=expect: raise SystemExit(f'FAIL {name}: {actual} != {expect}')
    print(f'PASS {name}')
