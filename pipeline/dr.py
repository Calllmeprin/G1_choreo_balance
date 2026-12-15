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
  obsdelay  sensor latency 0-20 ms (0-1 control step) on joint pos/vel and IMU
            base lin/ang vel, lag per world, resampled at every reset
  rate2     action_rate_l2 weight x2 (-0.1 -> -0.2), training only
  obsnoise  per-step policy observation noise bounds x1.5

  robust    = delay,gains,mass,friction,obsnoise

Smoothness (safety gate + Prince's check: ankle/knee targets jump 0.8-1.4
rad per 20 ms step, ankle roll presses its stop). Meant for a warm-start
fine-tune of an existing policy:

  smooth    reward weights: action_rate_l2 x5 (-0.1 -> -0.5), joint_limit x3
            (-10 -> -30). Training-only, nothing changes at deploy.
  lpf       first-order low-pass on the action, a_f = alpha*a + (1-alpha)*a_f_prev
            (alpha 0.5 at 50 Hz ~ 5.5 Hz cutoff). The "last action" observation
            becomes a_f_prev, so the filter is stateless for the policy file:
            export_policy.py bakes it INTO policy.onnx (out = alpha*net(obs) +
            (1-alpha)*obs[last_action]); a runtime that feeds the ONNX output
            back as last action (as every deploy loop does) is then exact.
  cliptargets  clamp the action so the PD target stays in each joint's hard
            range (policy stops aiming ~1 rad past the ankle stops). Also baked
            into the ONNX output, so the deploy contract does not change.

lpf and cliptargets are POLICY CONTRACT components: every eval/render/export of
such a policy must apply them too. new_clip.sh does this via $DR_CONTRACT.
Neither is in `robust`.

DR does not change the observation or action layout, so a DR run can
warm-start from any existing checkpoint of the same robot.

Only `parse_spec` / `describe` are pure (unit-tested without a simulator);
`apply` needs the Playground venv.
"""

from __future__ import annotations

import dataclasses
import json
import os
from typing import Any

# ---------------------------------------------------------------------------
# 1) Ranges. One place, so the report can print exactly what was trained on.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Ranges:
  """Numbers used by each component (seconds, scale factors, kg, Nm)."""
  # Max overridable per run (DR_DELAY_MAX_S, DR_OBS_DELAY_MAX_S) so the
  # value lands in dr.json via describe(); defaults keep old runs identical.
  delay_s: tuple[float, float] = (0.0, float(os.environ.get("DR_DELAY_MAX_S", "0.040")))
  obs_delay_s: tuple[float, float] = (0.0, float(os.environ.get("DR_OBS_DELAY_MAX_S", "0.020")))
  kp_scale: tuple[float, float] = (0.8, 1.2)
  kd_scale: tuple[float, float] = (0.8, 1.2)
  link_mass_scale: tuple[float, float] = (0.9, 1.1)
  torso_added_mass_kg: tuple[float, float] = (-1.0, 3.0)
  joint_frictionloss_nm: tuple[float, float] = (0.0, 0.2)
  # DR_FOOT_FRICTION="0.2,0.7" weights a run toward slippery floors (nominal 0.6).
  foot_friction: tuple[float, float] = tuple(
      float(x) for x in os.environ.get("DR_FOOT_FRICTION", "0.2,1.25").split(","))
  obs_noise_mult: float = 1.5
  lpf_alpha: float = 0.5
  action_rate_weight_mult: float = 5.0
  rate2_weight_mult: float = 2.0
  joint_limit_weight_mult: float = 3.0


RANGES = Ranges()

COMPONENTS = ("delay", "obsdelay", "gains", "mass", "friction", "obsnoise",
              "smooth", "rate2", "lpf", "cliptargets")
CONTRACT = ("lpf", "cliptargets")   # must also be applied at eval/export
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
  if "obsdelay" in components:
    d["obs_delay_s"] = list(r.obs_delay_s)
    d["obs_delay_keys"] = list(OBS_DELAY_KEYS)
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
  if "smooth" in components:
    d["action_rate_weight_mult"] = r.action_rate_weight_mult
    d["joint_limit_weight_mult"] = r.joint_limit_weight_mult
  if "rate2" in components:
    d["action_rate_weight_mult"] = r.rate2_weight_mult
  if "lpf" in components:
    d["lpf_alpha"] = r.lpf_alpha
  if "cliptargets" in components:
    d["clip_targets"] = "joint hard range"
  contract = [c for c in components if c in CONTRACT]
  if contract:
    d["policy_contract"] = contract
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

  # --- 3b') sensor latency on the proprioceptive readings (joint pos/vel,
  #     IMU base vel), lag sampled per world at every reset, 5 ms substep
  #     resolution. Not the body poses: the tracking rewards read those.
  if "obsdelay" in components:
    cfg.device_layer.substep_measurement_processors["dr_obs_delay"] = flat_scene.Component(
        processors.StochasticSubstepMeasurements,
        keys=OBS_DELAY_KEYS, delay=tuple(r.obs_delay_s))

  # --- 3c) stronger per-step obs noise (policy group only; the critic is
  #     noise-free by design, and play mode turns policy noise off anyway).
  if "obsnoise" in components:
    for term in cfg.observation_adapter["policy"].terms.values():
      if getattr(term, "noise", None) is not None:
        term.noise = _scaled_noise(term.noise, r.obs_noise_mult)
  # --- 3d) reward weights for smoother actions (training only).
  if "smooth" in components:
    rw = cfg.task_layer.rewards
    rw["action_rate_l2"].weight *= r.action_rate_weight_mult
    rw["joint_limit"].weight *= r.joint_limit_weight_mult
  if "rate2" in components:
    cfg.task_layer.rewards["action_rate_l2"].weight *= r.rate2_weight_mult

  # --- 3e) policy-contract components: low-pass and/or target clamp, done by
  #     one action processor; the "actions" observation shows its output.
  if "lpf" in components or "cliptargets" in components:
    lo, hi = action_bounds() if "cliptargets" in components else (None, None)
    key = f"dr_actions_{len(_STATE)}"
    comp = cfg.task_layer.command_processors["action_scale"]
    params = dict(comp.runtime_params)
    cfg.task_layer.command_processors["action_scale"] = flat_scene.Component(
        _filtered_actions_cls(),
        alpha=r.lpf_alpha if "lpf" in components else 1.0,
        action_lo=lo, action_hi=hi, state_key=key, **params)
    for group in ("policy", "critic"):
      terms = cfg.observation_adapter[group].terms
      # Default task: "actions". OBS_SPEC actor group (ness-obsspec patch):
      # "last_action". Exactly one must exist, or the filter would be silent.
      names = [n for n in LAST_ACTION_TERM_KEYS if n in terms]
      if len(names) != 1:
        raise KeyError(f"dr: {group} obs group needs exactly one of"
                       f" {LAST_ACTION_TERM_KEYS}, has {sorted(terms)}")
      terms[names[0]] = filtered_action_obs(flat_scene, terms[names[0]], key)
  return cfg


OBS_DELAY_KEYS = ("robot/joint_pos", "robot/joint_vel",
                  "body_tracking/base_ang_vel", "body_tracking/base_lin_vel")

# Names of the "last action" observation term: default task / OBS_SPEC group.
LAST_ACTION_TERM_KEYS = ("actions", "last_action")
_OBS_MODIFIERS = ("bias", "noise", "scale", "offset", "clip", "history_length",
                  "dtype", "output_shape")


def filtered_action_obs(flat_scene: Any, old: Any, state_key: str) -> Any:
  """The filtered-action Obs, keeping every modifier of the term it replaces.

  An OBS_SPEC term can carry history_length / clip; dropping them would
  change the observation width or values versus the kit layout.
  """
  new = flat_scene.Obs(obs_filtered_action, state_key=state_key)
  for k in _OBS_MODIFIERS:
    v = getattr(old, k, None)
    if v is not None:
      setattr(new, k, v)
  return new


# ---------------------------------------------------------------------------
# 4) Policy-contract pieces (low-pass + clamp), shared with export_policy.py.
# ---------------------------------------------------------------------------

_STATE: dict[str, Any] = {}   # state_key -> live FilteredActions instance


def action_bounds() -> tuple[list[float], list[float]]:
  """Per-joint ACTION bounds that keep q_target inside the hard joint range.

  q_target = default + scale * a  ->  a in [(lo - default)/scale, (hi - default)/scale]
  """
  from mujoco_playground.robots.g1.sim import device as g1_device  # pylint: disable=g-import-not-at-top
  from mujoco_playground.robots.g1.sim import scene as g1_scene  # pylint: disable=g-import-not-at-top
  model = g1_scene.g1_robot_spec(None).compile()
  lo, hi = [], []
  for n, d, sc in zip(g1_device.JOINT_NAMES, g1_device.KNEES_BENT_JOINT_POS,
                      g1_device.ACTION_SCALE_VECTOR):
    jlo, jhi = (float(x) for x in model.joint(n).range)
    lo.append((jlo - d) / sc)
    hi.append((jhi - d) / sc)
  return lo, hi


def contract_of(components: tuple[str, ...]) -> tuple[str, ...]:
  return tuple(c for c in components if c in CONTRACT)


def _filtered_actions_cls():
  """Defined lazily: the base class lives in the Playground venv only."""
  from reaf.simulation.torch import processors  # pylint: disable=g-import-not-at-top
  import torch  # pylint: disable=g-import-not-at-top

  class _FilteredActions(processors.TransformActions):
    """a_f = clamp(alpha*a + (1-alpha)*a_f_prev, lo, hi); then scale/offset.

    Keeps a_f per world (zeroed on reset, like the raw action history) and
    publishes it for the "actions" observation via _STATE[state_key].
    """

    # Explicit signature (no **kw): the reaf builder injects nworld etc. into
    # any constructor that accepts arbitrary keywords.
    def __init__(self, name: str = "FilteredActions", *, alpha: float,
                 state_key: str, output_key: str, input_key: str = "action",
                 scale=1.0, offset=None, clip=None, action_lo=None,
                 action_hi=None, xpu_device: str = "cuda:0"):
      super().__init__(name, input_key=input_key, output_key=output_key,
                       scale=scale, offset=offset, clip=clip,
                       xpu_device=xpu_device)
      self._alpha = float(alpha)
      self._lo = (torch.as_tensor(action_lo, dtype=torch.float32, device=xpu_device)
                  if action_lo is not None else None)
      self._hi = (torch.as_tensor(action_hi, dtype=torch.float32, device=xpu_device)
                  if action_hi is not None else None)
      self.state = None   # (nworld, nj) filtered action, lazily allocated
      _STATE[state_key] = self

    def process_commands(self, consumed_commands):  # pylint: disable=arguments-renamed
      a = consumed_commands[self._input_key]
      if self.state is None or self.state.shape != a.shape:
        self.state = torch.zeros_like(a)
      y = self._alpha * a + (1.0 - self._alpha) * self.state.to(a.dtype)
      if self._lo is not None:
        y = torch.maximum(torch.minimum(y, self._hi.to(y.dtype)), self._lo.to(y.dtype))
      self.state = y.detach()
      return super().process_commands({self._input_key: y})

    def reset(self, env_mask=None) -> None:
      if self.state is None:
        return
      if env_mask is None:
        self.state.zero_()
      else:
        m = env_mask.to(self.state.device).view(-1, 1)
        self.state = torch.where(m, torch.zeros_like(self.state), self.state)

  return _FilteredActions


def obs_filtered_action(f: Any, state_key: str) -> Any:
  """Observation term: the filtered/clamped action applied last step."""
  import torch  # pylint: disable=g-import-not-at-top
  st = _STATE[state_key]
  ref = f["action"]
  if st.state is None or st.state.shape != ref.shape:
    return torch.zeros_like(ref)
  return st.state.to(ref.dtype)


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
