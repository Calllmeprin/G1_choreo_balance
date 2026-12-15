"""Survival with 1x pushes at fixed action latencies (CPU MuJoCo, safety sim).

usage: latency_sweep.py <run dir> <scene.xml> [seeds]   (assumed80 / KIT_SPEC runs)
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from safety import config, sim  # noqa: E402

run, xml = Path(sys.argv[1]), sys.argv[2]
seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 20
onnx = str(run / "export" / "policy_train_layout.onnx")
prof = yaml.safe_load(open(ROOT / "robots/profiles/g1_23.yaml"))
cfg = config.load_config([], [], profile="ness")
s = sim.make_session(onnx)
assets = sim.Assets(profile=prof, train_xml=xml, official_xml=None, motion=sim.load_motion(str(run / "ref.npz"), 23),
                    onnx_path=onnx, obs_terms=sim.obs_terms_from_train_spec(str(run / "obs_spec_train.json"), 23),
                    train_body_names=sim.train_body_names(xml))
assert cfg["scenarios"]["push_1x"].get("push_scale"), "push_1x lost its push"
for ms in (0, 20, 35, 40, 50):
    sc = dict(cfg["scenarios"]["push_1x"], latency_steps=[ms / 20, ms / 20])
    ok = sum(not sim.rollout(assets, cfg, "push_1x", sc, i, s).fell for i in range(seeds))
    print(f"latency {ms} ms: survived {ok}/{seeds} (push 1x)", flush=True)
