"""Build exact CSV inspection exports from the immutable fixture.

Run from any directory. Python standard library only; no retraining or network.
"""
import csv
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]


def main():
    models = ROOT / 'dist/models'
    manifest = json.loads((models / 'atlas-tiny.json').read_text())
    tensors = manifest["tensors"]
    inspection = ROOT / 'inspection'
    inspection.mkdir(exist_ok=True)
    with (inspection / 'vocabulary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['token_id', 'token'])
        writer.writerows(enumerate(manifest['vocab']))
    count = 0
    with (inspection / 'weights.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['tensor', 'row', 'column', 'float32_value'])
        for tensor in tensors:
            raw = (ROOT / 'dist' / tensor['shardUrl']).read_bytes()
            values = struct.unpack('<' + 'f' * (len(raw) // 4), raw)
            for index, value in enumerate(values):
                writer.writerow([tensor['name'], index // tensor['shape'][1], index % tensor['shape'][1], repr(value)])
            count += len(values)
    print(f'Exported {len(manifest["vocab"])} vocabulary rows, {count} scalar weights. Original model unchanged.')


if __name__ == '__main__':
    main()
