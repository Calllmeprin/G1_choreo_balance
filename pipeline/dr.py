"""Opt-in sim-to-real domain randomization (DR) for the tracking env.

Why this file exists
--------------------
The Playground tracking task already randomizes torso COM, foot friction,
pushes and per-step observation noise. It does NOT model what bites first on a
real G1/R1: control latency, motor gain error, mass error and joint friction.
This module adds those on top of the env config, from OUR repo, so that

  * the Playground checkout (ness-w1 / ness-g23 / ...) stays untouched,
  * every robot (g1_29, g1_23, r1, r1_26) gets the same treatment,
  * nothing changes unless you ask: DR is OFF by default, so every old run,
    checkpoint and timing-log row stays reproducible.

How to use
----------
  DR=robust pipeline/new_clip.sh clip.csv 500 init.pt   # train + eval with DR
  DR=delay,gains pipeline/new_clip.sh ...                 # only some parts
  eval/benchmark.py ... --dr=robust                       # eval under DR

The DR spec is a comma list of component names or profile names:

  delay     action latency: the PD target reaches the motor 0-40 ms late
            (0-8 physics substeps of 5 ms = 0-2 control steps, per world).
            tools/safety_check.py tests 1-2 steps; old policies fail at 2.
  gains     kp and kd of every joint scaled by U(0.8, 1.2) per world/joint
            (= the safety gate's gains_low / gains_high)
  mass      every link mass x U(0.9, 1.1), torso +U(-1, +3) kg payload
            (inertia is rescaled with the mass by reaf)
  friction  foot friction U(0.2, 1.25) instead of the task's U(0.3, 1.2)
            (feet have contact priority, so this IS the foot-floor friction;
            nominal 0.6, the safety gate's x0.5 = 0.3 sat on the old edge),
            plus joint dry friction (frictionloss) +U(0, 0.2) Nm per joint
  obsnoise  per-step policy observation noise bounds x1.5

  robust    = delay,gains,mass,friction,obsnoise

  cliptargets  (NOT in robust: it changes the deploy contract) clamp the PD
            target to each joint's hard range during training, so the policy
            stops aiming ~1 rad past the ankle stops. Deploy must then clamp
            the same way (the safety gate's `clip_targets` scenario).

DR does not change the observation or action layout, so a DR run can
warm-start from any existing checkpoint of the same robot.

Only `parse_spec` / `describe` are pure (unit-tested without a simulator);
`apply` needs the Playground venv.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

# ---------------------------------------------------------------------------
# 1) Ranges. One place, so the report can print exactly what was trained on.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Ranges:
  """Numbers used by each component (seconds, scale factors, kg, Nm)."""
  delay_s: tuple[float, float] = (0.0, 0.040)
  kp_scale: tuple[float, float] = (0.8, 1.2)
  kd_scale: tuple[float, float] = (0.8, 1.2)
  link_mass_scale: tuple[float, float] = (0.9, 1.1)
  torso_added_mass_kg: tuple[float, float] = (-1.0, 3.0)
  joint_frictionloss_nm: tuple[float, float] = (0.0, 0.2)
  foot_friction: tuple[float, float] = (0.2, 1.25)
  obs_noise_mult: float = 1.5


RANGES = Ranges()

COMPONENTS = ("delay", "gains", "mass", "friction", "obsnoise", "cliptargets")
ROBUST = ("delay", "gains", "mass", "friction", "obsnoise")
PROFILES = {
    "robust": ROBUST,
    "none": (),
    "": (),
}

# ---------------------------------------------------------------------------
# 2) Spec parsing (pure).
# ---------------------------------------------------------------------------


def parse_spec(spec: str | None) -> tuple[str, ...]:
  """'robust' / 'delay,gains' / '' -> ordered, de-duplicated component tuple.

  Unknown names raise: a typo must not silently train without DR.
  """
  out: list[str] = []
  for raw in (spec or "").split(","):
    name = raw.strip().lower()
    if name in PROFILES:
      parts = PROFILES[name]
    elif name in COMPONENTS:
      parts = (name,)
    else:
      raise ValueError(
          f"Unknown DR component/profile {raw!r}. Valid: "
          f"{sorted(set(COMPONENTS) | {k for k in PROFILES if k})}")
    for p in parts:
      if p not in out:
        out.append(p)
  # Keep the canonical order so 'gains,delay' and 'delay,gains' are one label.
  return tuple(c for c in COMPONENTS if c in out)


def label(components: tuple[str, ...]) -> str:
  """Short label for logs/CSV: 'none', 'robust' or 'delay+gains'."""
  if not components:
    return "none"
  if components == ROBUST:
    return "robust"
  rest = [c for c in components if c not in ROBUST]
  if all(c in components for c in ROBUST):
    return "+".join(["robust"] + rest)
  return "+".join(components)


def describe(components: tuple[str, ...], r: Ranges = RANGES) -> dict[str, Any]:
  """JSON-able record of exactly what is randomized (saved per run)."""
  d: dict[str, Any] = {"label": label(components), "components": list(components)}
  if "delay" in components:
    d["action_delay_s"] = list(r.delay_s)
  if "gains" in components:
    d["kp_scale"], d["kd_scale"] = list(r.kp_scale), list(r.kd_scale)
  if "mass" in components:
    d["link_mass_scale"] = list(r.link_mass_scale)
    d["torso_added_mass_kg"] = list(r.torso_added_mass_kg)
  if "friction" in components:
    d["joint_frictionloss_nm"] = list(r.joint_frictionloss_nm)
    d["foot_friction"] = list(r.foot_friction)
  if "obsnoise" in components:
    d["obs_noise_mult"] = r.obs_noise_mult
  if "cliptargets" in components:
    d["clip_targets"] = "joint hard range"
  return d


# ---------------------------------------------------------------------------
# 3) Apply to a reaf flat_scene Environment config (needs the Playground venv).
# ---------------------------------------------------------------------------


def _scaled_noise(nz: Any, mult: float) -> Any:
  """Returns a copy of a reaf Noise with its uniform/gaussian width x mult."""
  from reaf.simulation.torch import noise as noise_lib  # pylint: disable=g-import-not-at-top
  dist = nz.dist
  if hasattr(dist, "low") and hasattr(dist, "high"):
    new = dataclasses.replace(dist, low=dist.low * mult, high=dist.high * mult)
  elif hasattr(dist, "std"):
    new = dataclasses.replace(dist, std=dist.std * mult)
  else:  # unknown distribution: leave it alone rather than guess.
    return nz
  return noise_lib.Noise(dist=new, op=nz.op)


def apply(cfg: Any, components: tuple[str, ...], r: Ranges = RANGES) -> Any:
  """Adds the requested DR terms to `cfg` in place and returns it.

  Must be called BEFORE `flat_scene.build_env(cfg)`. The robot's joint list
  and torso body come from the Playground device/task modules of the robot
  that is loaded ($ROBOT -> G1_VARIANT), so this works for every robot.
  """
  if not components:
    return cfg
  from mujoco_playground.robots.g1.sim import device as g1_device  # pylint: disable=g-import-not-at-top
  from mujoco_playground.tasks.whole_body.tracking import task as wb_task  # pylint: disable=g-import-not-at-top
  from reaf.simulation.torch import flat_scene  # pylint: disable=g-import-not-at-top
  from reaf.simulation.torch import model_randomization  # pylint: disable=g-import-not-at-top
  from reaf.simulation.torch import noise  # pylint: disable=g-import-not-at-top
  from reaf.simulation.torch import processors  # pylint: disable=g-import-not-at-top

  # Exact joint names, NOT '.*_joint' (that would also hit floating_base_joint).
  joint_pat = "|".join(g1_device.JOINT_NAMES)
  body_pat = r"pelvis|.*_link"   # robot links only (not world / terrain)
  torso = getattr(wb_task, "COM_BODY_NAME", "torso_link")

  # --- 3a) model randomization terms, appended to the existing DR resetter.
  #     trigger="startup": sampled once per world, like the existing COM and
  #     foot-friction terms (4096 worlds = 4096 different robots).
  terms: list[Any] = []
  if "gains" in components:
    terms.append(flat_scene.Term(
        model_randomization.randomize_actuator_gains,
        trigger="startup", pattern=joint_pat,
        kp_noise=noise.uniform(*r.kp_scale, op="scale"),
        kd_noise=noise.uniform(*r.kd_scale, op="scale")))
  if "mass" in components:
    # Scale first, then add the payload: both are on body_mass.
    terms.append(flat_scene.Term(
        model_randomization.randomize_field,
        trigger="startup", field="body_mass", pattern=body_pat,
        noise=noise.uniform(*r.link_mass_scale, op="scale")))
    terms.append(flat_scene.Term(
        model_randomization.randomize_field,
        trigger="startup", field="body_mass", pattern=torso,
        noise=noise.uniform(*r.torso_added_mass_kg, op="add")))
  if "friction" in components:
    # Runs after the task's own foot-friction term (startup terms are applied
    # in list order), so this wider range replaces it.
    terms.append(flat_scene.Term(
        model_randomization.randomize_field,
        trigger="startup", field="geom_friction",
        pattern=g1_device.FOOT_GEOM_REGEX,
        noise=noise.uniform_per_axis({0: r.foot_friction}, op="replace")))
    terms.append(flat_scene.Term(
        model_randomization.randomize_field,
        trigger="startup", field="dof_frictionloss", pattern=joint_pat,
        noise=noise.uniform(*r.joint_frictionloss_nm, op="add")))
  if terms:
    dr = cfg.resetters["domain_randomization"].runtime_params
    existing = dr["terms"]
    if isinstance(existing, dict):  # some tasks name their terms
      for i, t in enumerate(terms):
        existing[f"dr_extra_{i}"] = t
    else:
      dr["terms"] = list(existing) + terms

  # --- 3b) action latency: a substep command processor on the PD target.
  #     nworld / xpu_device / simulation_timestep are injected by build_env.
  if "delay" in components:
    cfg.device_layer.command_processors["dr_action_delay"] = flat_scene.Component(
        processors.StochasticSubstepCommands,
        keys="robot/ctrl", delay=tuple(r.delay_s))

  # --- 3c) stronger per-step obs noise (policy group only; the critic is
  #     noise-free by design, and play mode turns policy noise off anyway).
  if "obsnoise" in components:
    for term in cfg.observation_adapter["policy"].terms.values():
      if getattr(term, "noise", None) is not None:
        term.noise = _scaled_noise(term.noise, r.obs_noise_mult)
  # --- 3d) clamp PD targets to the joint hard range (opt-in, see docstring).
  if "cliptargets" in components:
    from mujoco_playground.robots.g1.sim import scene as g1_scene  # pylint: disable=g-import-not-at-top
    model = g1_scene.g1_robot_spec(None).compile()
    lo = [float(model.joint(n).range[0]) for n in g1_device.JOINT_NAMES]
    hi = [float(model.joint(n).range[1]) for n in g1_device.JOINT_NAMES]
    cfg.task_layer.command_processors["action_scale"].runtime_params["clip"] = (
        lo, hi)
  return cfg


def install_build_hook(components: tuple[str, ...]) -> None:
  """Makes every later `flat_scene.build_env(cfg)` apply DR first.

  Used by train_hooks.py: Playground's train.py builds the env through the
  registry, which looks `build_env` up on the module at call time, so a module
  attribute patch is enough (no Playground edit).
  """
  if not components:
    return
  from reaf.simulation.torch import flat_scene  # pylint: disable=g-import-not-at-top
  orig = flat_scene.build_env

  def _build_env_with_dr(cfg, *a, **k):
    apply(cfg, components)
    print(f"[dr] applied {json.dumps(describe(components))}", flush=True)
    return orig(cfg, *a, **k)

  flat_scene.build_env = _build_env_with_dr
