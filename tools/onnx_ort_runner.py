"""Run an ONNX model on saved inputs with WHATEVER onnxruntime this python has.

Used by tools/onnx_compliance.py --old_ort PY: it calls
  PY -I tools/onnx_ort_runner.py model.onnx inputs.npz outputs.npz
in another venv (e.g. onnxruntime 1.14 / 1.16) and compares the outputs with
the current onnxruntime. Self-contained on purpose: needs only numpy +
onnxruntime, no repo imports (works with `python -I`, any OS).
Prints one JSON line: {"ort": version, "ok": bool, "error": str}.
"""

import json
import sys

import numpy as np


def main(argv):
  model, inp, out = argv[1:4]
  info = {"ort": None, "ok": False, "error": ""}
  try:
    import onnxruntime as ort  # pylint: disable=g-import-not-at-top
    info["ort"] = ort.__version__
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    feeds = dict(np.load(inp))
    names = [o.name for o in sess.get_outputs()]
    res = sess.run(None, feeds)
    np.savez(out, **dict(zip(names, res)))
    info["ok"] = True
  except Exception as e:  # pylint: disable=broad-except
    info["error"] = f"{type(e).__name__}: {e}"[:500]
  print(json.dumps(info))
  return 0 if info["ok"] else 1


if __name__ == "__main__":
  sys.exit(main(sys.argv))
