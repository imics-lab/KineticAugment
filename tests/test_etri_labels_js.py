"""The labels file written by the ETRI viewer's labels.js is accepted by ``load_labels``."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from kinetic_augment.augmentations.contact import labels_filename, load_labels

LABELS_JS = Path(__file__).resolve().parents[1] / "demo" / "etri_viewer" / "labels.js"
NODE = shutil.which("node")

SCRIPT = """
const L = require(process.argv[1]);
let s = L.create('3', 120, 15);
s = L.mark(L.mark(s, 'right', 'body', 70), 'right', 'body', 55);
s = L.mark(L.mark(s, 'left', 'object', 10), 'left', 'object', 40);
process.stdout.write(JSON.stringify(L.toJSON(s)));
"""


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_viewer_labels_file_loads_in_python(tmp_path):
    out = subprocess.run(
        [NODE, "-e", SCRIPT, str(LABELS_JS)], capture_output=True, text=True, check=True
    ).stdout
    path = tmp_path / labels_filename("3")
    path.write_text(out)
    assert json.loads(out)["clip"] == "3"
    windows = load_labels(path)
    assert [(w.hand, w.kind, w.start, w.end) for w in windows] == [
        ("left", "object", 10, 40),
        ("right", "body", 55, 70),
    ]
