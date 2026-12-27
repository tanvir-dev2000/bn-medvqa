"""Export the reviewed aggregate plots from the executed EDA notebook."""
from pathlib import Path
import base64
import json

root = Path(__file__).resolve().parents[1]
book = json.loads((root / 'notebooks/01_eda.ipynb').read_text())
folder = root / 'reports/figures'
folder.mkdir(exist_ok=True)
plots = {'coverage': 'answer-coverage', 'eligibility': 'external-test', 'overlap': 'training-pairs'}
written = set()
for cell in book['cells']:
    source = ''.join(cell['source'])
    for output in cell.get('outputs', []):
        encoded = output.get('data', {}).get('image/png')
        if not encoded:
            continue
        name, = [name for marker,name in plots.items() if source.startswith(marker+' =') or '\n'+marker+' =' in source]
        if name in written:
            raise ValueError('Unexpected duplicate figure')
        (folder / (name + '.png')).write_bytes(base64.b64decode(encoded))
        written.add(name)
if written != set(plots.values()):
    raise ValueError('Run the entire notebook before exporting plots')
