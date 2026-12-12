"""Stateful inference for the exported PIE policy."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort


MODEL_SHA = "5533b6431109e7e1784cf8ba638a95150a83824b3337ebe2217d42ddd8c5691b"


def load_policy():
  path = Path(__file__).resolve().parents[1] / "policy.onnx"
  if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA:
    raise ValueError("Unexpected policy hash")
  policy = Policy(path)
  meta = policy.session.get_modelmeta().custom_metadata_map
  contract = SimpleNamespace(q0=np.fromstring(meta["default_joint_pos"], sep=",", dtype=np.float32))
  return policy, contract


class Policy:
  def __init__(self, path: str | Path, providers=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    self.session = ort.InferenceSession(
      str(path), sess_options=options,
      providers=providers or ["CPUExecutionProvider"],
    )
    self.hidden = np.zeros((1, 1, 128), dtype=np.float32)

  def reset(self):
    self.hidden.fill(0)

  def __call__(self, proprio, proprio_history, depth_history):
    action, self.hidden = self.session.run(
      ["actions", "memory_h_out"],
      {
        "proprio": np.asarray(proprio, dtype=np.float32).reshape(1, 45),
        "proprio_history": np.asarray(proprio_history, dtype=np.float32).reshape(1, 450),
        "depth_history": np.asarray(depth_history, dtype=np.float32).reshape(1, 2, 60, 86),
        "memory_h_in": self.hidden,
      },
    )
    return action
