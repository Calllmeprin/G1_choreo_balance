"""MuJoCo (CPU) rollout of a policy.onnx with perturbations, for the safety check.

One `rollout()` = one run of the reference clip, logging what the checks need
(joint state, PD torque before clipping, PD targets, contacts, posture) until
the end of the clip or a fall. Perturbations come from a scenario dict (see
default.yaml): pushes, action latency, obs noise, kp/kd, friction, mass, the
starting pose, and the model (training MJCF or Unitree's official one).
Opt-in extras: state-estimator errors per obs term (bias / drift / scale /
delay / gaussian noise, see extra_estimator.yaml) and control timing (policy
rate != 50 Hz, tick jitter, dropped ticks, finer physics; extra_timing.yaml).

Observation = the training env's actor terms (MuJoCo Playground
G1WholeBodyTracking), in the order listed in the robot profile
(robots/profiles/<robot>.yaml `observations`). To support another layout
(e.g. the organizers' spec on 15 Dec), register a term in OBS_TERMS and pass
the term list; nothing else changes.

Plain mujoco + onnxruntime + numpy, CPU only, runs on Windows.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Callable

import mujoco
import numpy as np


# ============================================================================
# Small quaternion helpers (wxyz, MuJoCo convention).
# ============================================================================
def quat_conj(q: np.ndarray) -> np.ndarray:
  return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  out = np.zeros(4)
  mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
  return out


def quat_to_mat(q: np.ndarray) -> np.ndarray:
  m = np.zeros(9)
  mujoco.mju_quat2Mat(m, np.asarray(q, float))
  return m.reshape(3, 3)


def gravity_z_in_frame(q: np.ndarray) -> float:
  """z component of world gravity (0,0,-1) seen in the frame of quat q."""
  return float(-(quat_to_mat(q).T @ np.array([0.0, 0.0, 1.0]))[2])


def yaw_quat(q: np.ndarray) -> np.ndarray:
  """Heading-only part of quat q."""
  w, x, y, z = q
  yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


# ============================================================================
# Inputs that do not change between rollouts.
# ============================================================================
@dataclasses.dataclass
class Assets:
  profile: dict            # robots/profiles/<robot>.yaml
  train_xml: str           # exact training MJCF (tools/sim2sim/export_mjcf.py)
  official_xml: str | None # unitree_mujoco scene, or None
  motion: dict             # ref.npz arrays
  onnx_path: str
  obs_terms: list          # [[name, dim(, history, clip_min, clip_max)], ...]
                           # matching the ONNX input width
  train_body_names: list   # body names of the training model (npz indexing)


def load_motion(path: str, nj: int) -> dict:
  """Reads a ref.npz; pads missing trailing joints (r1 clip on r1_26) with 0."""
  m = dict(np.load(path))
  for k in ("joint_pos", "joint_vel"):
    if m[k].shape[1] < nj:
      m[k] = np.pad(m[k], ((0, 0), (0, nj - m[k].shape[1])))
  return m


def pick_obs_terms(profile: dict, width: int) -> list:
  """Chooses the profile's obs layout whose total size equals the ONNX input."""
  obs = profile["observations"]
  for key in ("with_state_estimation", "without_state_estimation_NO_SE"):
    terms = obs.get(key) or []
    if sum(int(d) for _, d in terms) == width:
      return [[n, int(d)] for n, d in terms]
  raise ValueError(f"no observation layout in the profile has width {width}; "
                   f"profile dims {obs.get('dims')}")


def obs_terms_from_train_spec(path: str, nj: int) -> list:
  """Terms of an OBS_SPEC training layout (obs_spec_train.json or obs_plan.json).

  That is the layout policy_train_layout.onnx takes (robots/obs_spec.py,
  pipeline/export_policy.py --kit_spec): per-term history (oldest..newest,
  term by term) and raw-unit clipping, exactly what the Playground env built.
  """
  import json  # pylint: disable=g-import-not-at-top
  with open(path, encoding="utf-8") as f:
    d = json.load(f)
  d = d.get("train", d)          # obs_plan.json wraps it in {"train": ...}
  if d.get("num_joints") not in (None, nj):
    raise ValueError(f"{path}: compiled for {d['num_joints']} joints, profile has {nj}")
  sizes = {"command": 2 * nj, "motion_anchor_pos_b": 3, "motion_anchor_ori_b": 6,
           "base_lin_vel": 3, "base_ang_vel": 3, "joint_pos_rel": nj,
           "joint_vel": nj, "last_action": nj, "projected_gravity": 3,
           "base_quat": 4, "ref_joint_pos": nj, "ref_joint_vel": nj,
           "joint_pos_abs": nj}
  out = []
  for t in d["actor_terms"]:
    if t["name"] not in OBS_TERMS:
      raise ValueError(f"{path}: obs term {t['name']!r} not implemented in"
                       " tools/safety/sim.py OBS_TERMS")
    out.append([t["name"], sizes[t["name"]], int(t.get("history") or 0),
                t.get("clip_min"), t.get("clip_max")])
  return out


# ============================================================================
# Model building: training or official MJCF, plus physical perturbations.
# ============================================================================
@dataclasses.dataclass
class SimModel:
  model: mujoco.MjModel
  data: mujoco.MjData
  official: bool
  qadr: np.ndarray         # qpos address per policy joint
  vadr: np.ndarray         # qvel address per policy joint
  act: np.ndarray          # actuator id per policy joint
  root_q: int              # free joint qpos address
  root_v: int              # free joint qvel address
  kp: np.ndarray           # effective PD gains (after kp_scale/kd_scale)
  kd: np.ndarray
  effort: np.ndarray
  lo: np.ndarray           # hard joint range
  hi: np.ndarray
  pelvis: int
  anchor: int
  ee: list                 # end-effector body ids (termination)
  ref_idx: dict            # body name -> index into the npz body arrays
  s_lin: int               # sensordata address of imu_lin_vel
  s_ang: int               # sensordata address of imu_ang_vel
  floor_geoms: set
  foot_body: np.ndarray    # bool per body: allowed to touch the floor


def _add_training_imu(spec: "mujoco.MjSpec", train_model: mujoco.MjModel) -> None:
  """Adds the training IMU (site + gyro + velocimeter) to an official model.

  The official files have their own IMU names/positions; the policy was trained
  on the site that the training model's `imu_ang_vel` sensor uses, so we put a
  site at the same place in the same parent body.
  """
  sid = train_model.sensor("imu_ang_vel").objid[0]
  parent = train_model.body(train_model.site_bodyid[sid]).name
  pos = train_model.site_pos[sid].copy()
  quat = train_model.site_quat[sid].copy()
  site = spec.body(parent).add_site(name="safety_imu", pos=pos, quat=quat)
  del site
  spec.add_sensor(name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO,
                  objtype=mujoco.mjtObj.mjOBJ_SITE, objname="safety_imu")
  spec.add_sensor(name="imu_lin_vel", type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
                  objtype=mujoco.mjtObj.mjOBJ_SITE, objname="safety_imu")


def _add_missing_joints(spec: "mujoco.MjSpec", train_model: mujoco.MjModel,
                        joints: list, effort: dict) -> list:
  """Gives the official model the policy joints it welds (R1 head for r1_26).

  Unitree's R1 file fixes the head to the torso: its head meshes hang off
  torso_link and their mass is lumped into it. For every policy joint the
  official file lacks, this recreates the training model's body chain
  (pose, mass, inertia, hinge axis/range/armature/damping/friction), moves
  the official geoms whose mesh has the body's name onto the new body, takes
  the moved mass off the old parent, and adds a torque motor. Returns the
  joint names added.
  """
  have = {j.name for j in spec.joints}
  missing = [j for j in joints if j not in have]
  added = []
  for jn in missing:
    tj = train_model.joint(jn)
    tb = train_model.body(tj.bodyid[0])
    parent_name = train_model.body(tb.parentid[0]).name
    try:
      parent = spec.body(parent_name)
    except Exception:  # pylint: disable=broad-except
      parent = None
    if parent is None:
      raise ValueError(f"official model has no body {parent_name} for {jn}")
    body = parent.add_body(name=tb.name, pos=tb.pos.copy(), quat=tb.quat.copy())
    body.mass = float(tb.mass[0])
    body.ipos = tb.ipos.copy()
    body.iquat = tb.iquat.copy()
    body.inertia = tb.inertia.copy()
    body.explicitinertial = True
    dof = tj.dofadr[0]
    body.add_joint(name=jn, type=mujoco.mjtJoint.mjJNT_HINGE, axis=tj.axis.copy(),
                   range=tj.range.copy(), limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                   armature=float(train_model.dof_armature[dof]),
                   damping=float(train_model.dof_damping[dof]),
                   frictionloss=float(train_model.dof_frictionloss[dof]))
    # Move the official geoms of this link (mesh named like the body).
    off = None
    anc = spec.body(parent_name)
    for g in list(spec.geoms):
      if g.meshname == tb.name and g.parent is not None:
        if off is None:
          off = g.parent
        body.add_geom(type=g.type, meshname=g.meshname, rgba=g.rgba.copy(),
                      contype=g.contype, conaffinity=g.conaffinity, group=g.group,
                      density=0.0,
                      pos=_rel_pos(train_model, tb.id, off.name, g.pos))
        spec.delete(g)
    # The official file lumps the head mass into the link that held the meshes.
    holder = off or anc
    if holder.mass > body.mass:
      holder.mass = holder.mass - body.mass
    spec.add_actuator(name=jn.replace("_joint", ""), target=jn,
                      trntype=mujoco.mjtTrn.mjTRN_JOINT,
                      ctrlrange=[-effort[jn], effort[jn]],
                      ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE)
    added.append(jn)
  return added


def _rel_pos(train_model, body_id: int, holder_name: str, pos) -> np.ndarray:
  """Geom position given in `holder`'s frame -> in body `body_id`'s frame.

  Uses the training model's zero pose; all bodies on these chains have
  identity rotations in the R1 files.
  """
  d = mujoco.MjData(train_model)
  mujoco.mj_kinematics(train_model, d)
  h = train_model.body(holder_name).id
  return (d.xpos[h] + quat_to_mat(d.xquat[h]) @ np.asarray(pos)) - d.xpos[body_id]


def build_model(assets: Assets, sc: dict, foot_patterns: list) -> SimModel:
  prof = assets.profile
  joints = prof["joints"]
  official = sc.get("model", "train") == "official"
  train_model = mujoco.MjModel.from_xml_path(assets.train_xml)

  # --- load: the training MJCF as is, or the official one + training IMU ----
  if official:
    if not assets.official_xml:
      raise FileNotFoundError("scenario wants model: official but no "
                              "--official_xml was given / found")
    spec = mujoco.MjSpec.from_file(assets.official_xml)
    # Official sensors (dozens of jointpos/actuatorfrc) are not needed.
    for s in list(spec.sensors):
      spec.delete(s)
    _add_training_imu(spec, train_model)
    _add_missing_joints(spec, train_model, joints,
                        dict(zip(joints, prof["effort_limit_Nm"])))
    model = spec.compile()
  else:
    model = mujoco.MjModel.from_xml_path(assets.train_xml)
  # sim_dt_s: finer physics for the timing scenarios (sub-5 ms jitter).
  model.opt.timestep = float(sc.get("sim_dt_s", prof["sim_dt_s"]))

  # --- index policy joints / actuators by name -------------------------------
  qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in joints])
  vadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in joints])
  jid = [model.joint(j).id for j in joints]
  act = np.full(len(joints), -1)
  for a in range(model.nu):
    if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
      j = model.actuator_trnid[a, 0]
      if j in jid:
        act[jid.index(j)] = a
  if (act < 0).any():
    missing = [joints[i] for i in np.where(act < 0)[0]]
    raise ValueError(f"no actuator for joints {missing} in {model.nu} actuators")
  free = [j for j in range(model.njnt)
          if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]

  # --- PD gains: the training actuators' values (profile for official) -------
  kp = np.array(prof["kp"], float) * sc.get("kp_scale", 1.0)
  kd = np.array(prof["kd"], float) * sc.get("kd_scale", 1.0)
  effort = np.array(prof["effort_limit_Nm"], float)
  if not official:
    # Training model: position actuators, force = kp*ctrl - kp*q - kd*qd.
    model.actuator_gainprm[act, 0] = kp
    model.actuator_biasprm[act, 1] = -kp
    model.actuator_biasprm[act, 2] = -kd
  else:
    # Official model: torque motors; PD runs in Python, clip at the motor's range.
    model.actuator_ctrlrange[act, 0] = -effort
    model.actuator_ctrlrange[act, 1] = effort
    model.actuator_ctrllimited[act] = 1

  # --- physical perturbations ------------------------------------------------
  fs = sc.get("friction_scale", 1.0)
  model.geom_friction[:, 0] *= fs
  ms = sc.get("mass_scale", 1.0)
  model.body_mass[1:] *= ms
  model.body_inertia[1:] *= ms
  anchor = model.body(prof["bodies"]["anchor"]).id
  model.body_mass[anchor] += sc.get("torso_payload_kg", 0.0)
  data = mujoco.MjData(model)
  mujoco.mj_setConst(model, data)

  # --- body bookkeeping --------------------------------------------------------
  names = [model.body(b).name for b in range(model.nbody)]
  ref_idx = {n: i - 1 for i, n in enumerate(assets.train_body_names) if i > 0}
  foot = np.array([any(p in n for p in foot_patterns) for n in names])
  # Ground = geoms on static bodies (world or welded to it, e.g. 'terrain').
  floor = {g for g in range(model.ngeom)
           if model.body_weldid[model.geom_bodyid[g]] == 0}
  # End effectors for the fall rule; the official G1-23 has no *_wrist_yaw_link
  # (hand = *_wrist_roll_rubber_hand), so missing ones are skipped there.
  ee = [model.body(n).id for n in prof["bodies"]["end_effectors"] if n in names]
  lim = np.array(prof["limits"], float)

  return SimModel(
      model=model, data=data, official=official, qadr=qadr, vadr=vadr, act=act,
      root_q=int(model.jnt_qposadr[free]), root_v=int(model.jnt_dofadr[free]),
      kp=kp, kd=kd, effort=effort, lo=lim[:, 0], hi=lim[:, 1],
      pelvis=model.body(prof["bodies"]["root"]).id, anchor=anchor, ee=ee,
      ref_idx=ref_idx,
      s_lin=int(model.sensor("imu_lin_vel").adr[0]),
      s_ang=int(model.sensor("imu_ang_vel").adr[0]),
      floor_geoms=floor, foot_body=foot)


# ============================================================================
# Observation terms. Each takes the rollout context and returns a 1-D array.
# Add a term here (same name as in the spec YAML) to support a new layout.
# ============================================================================
def _ref(ctx, key, body):
  return ctx.motion[key][ctx.t, ctx.sm.ref_idx[body]]


def _obs_command(ctx):
  return np.concatenate([ctx.motion["joint_pos"][ctx.t], ctx.motion["joint_vel"][ctx.t]])


def _obs_anchor_pos_b(ctx):
  d, a = ctx.sm.data, ctx.sm.anchor
  r = _ref(ctx, "body_pos_w", ctx.anchor_name)
  return quat_to_mat(d.xquat[a]).T @ (r - d.xpos[a])


def _obs_anchor_ori_b(ctx):
  d, a = ctx.sm.data, ctx.sm.anchor
  r = _ref(ctx, "body_quat_w", ctx.anchor_name)
  rot = quat_to_mat(quat_mul(quat_conj(d.xquat[a]), r))
  return rot[:, :2].reshape(-1)


OBS_TERMS: dict[str, Callable] = {
    "command": _obs_command,
    "motion_anchor_pos_b": _obs_anchor_pos_b,
    "motion_anchor_ori_b": _obs_anchor_ori_b,
    "base_lin_vel": lambda c: c.sm.data.sensordata[c.sm.s_lin:c.sm.s_lin + 3],
    "base_ang_vel": lambda c: c.sm.data.sensordata[c.sm.s_ang:c.sm.s_ang + 3],
    "joint_pos_rel": lambda c: c.sm.data.qpos[c.sm.qadr] - c.default,
    "joint_vel": lambda c: c.sm.data.qvel[c.sm.vadr],
    "last_action": lambda c: c.last_action,
    # extra terms of an organizer spec (Playground ness-obsspec mdp.py)
    "projected_gravity": lambda c: quat_to_mat(c.sm.data.xquat[c.sm.pelvis]).T
                                   @ np.array([0.0, 0.0, -1.0]),
    "base_quat": lambda c: (lambda q: -q if q[0] < 0 else q)(
        np.array(c.sm.data.xquat[c.sm.pelvis], float)),
    "ref_joint_pos": lambda c: c.motion["joint_pos"][c.t],
    "ref_joint_vel": lambda c: c.motion["joint_vel"][c.t],
    "joint_pos_abs": lambda c: c.sm.data.qpos[c.sm.qadr],
}


@dataclasses.dataclass
class _Ctx:
  sm: SimModel
  motion: dict
  default: np.ndarray
  anchor_name: str
  t: int = 0
  last_action: np.ndarray | None = None


# ============================================================================
# Rollout log: everything the checks read.
# ============================================================================
@dataclasses.dataclass
class RolloutLog:
  scenario: str
  seed: int
  ctrl_dt: float
  sim_dt: float
  steps_planned: int
  steps_done: int = 0
  fell: bool = False
  fall_reason: str = ""
  nonfinite: int = 0
  nonfinite_where: str = ""
  # per physics step (rows) x joint (cols)
  q: list = dataclasses.field(default_factory=list)
  qd: list = dataclasses.field(default_factory=list)
  tau: list = dataclasses.field(default_factory=list)       # PD before clip
  self_contacts: list = dataclasses.field(default_factory=list)
  nonfoot_ground: list = dataclasses.field(default_factory=list)
  nonfoot_bodies: set = dataclasses.field(default_factory=set)
  self_pairs: set = dataclasses.field(default_factory=set)
  # per control step
  action: list = dataclasses.field(default_factory=list)    # raw network output
  target: list = dataclasses.field(default_factory=list)    # q_target sent
  tilt_deg: list = dataclasses.field(default_factory=list)
  base_z: list = dataclasses.field(default_factory=list)
  torso_err: list = dataclasses.field(default_factory=list)
  xy_err: list = dataclasses.field(default_factory=list)    # pelvis xy vs ref, m
  travel: list = dataclasses.field(default_factory=list)    # pelvis xy from start, m
  pushes: int = 0
  # values drawn for this seed when the scenario gives [lo, hi] ranges
  params: dict = dataclasses.field(default_factory=dict)
  fall_phase: str = ""   # stage phase (hold_in/ramp_in/clip/ramp_out/hold) at a fall
  fall_time_s: float | None = None
  q0: np.ndarray | None = None     # joint pos at t=0 (startup jump check)
  ticks_dropped: int = 0           # control ticks skipped (ctrl_drop_prob)

  def arrays(self) -> dict:
    """numpy views of the per-step lists (empty arrays if nothing logged)."""
    return {k: np.asarray(getattr(self, k), float)
            for k in ("q", "qd", "tau", "self_contacts", "nonfoot_ground",
                      "action", "target", "tilt_deg", "base_z", "torso_err",
                      "xy_err", "travel")}


# ============================================================================
# Per-seed sampling of perturbations given as ranges.
# ============================================================================
SAMPLED_SCALARS = ("friction_scale", "mass_scale", "torso_payload_kg",
                   "push_scale", "obs_noise_scale")
SAMPLED_PER_JOINT = ("kp_scale", "kd_scale")


def _is_range(v) -> bool:
  return isinstance(v, (list, tuple)) and len(v) == 2


def resolve_scenario(sc: dict, seed: int, nj: int, decim: int) -> tuple[dict, dict]:
  """Draws this seed's values for fields given as [lo, hi] ranges.

  friction_scale, mass_scale, torso_payload_kg, push_scale, obs_noise_scale:
  one uniform value per rollout. kp_scale, kd_scale: one uniform value per
  joint (motors differ). latency_steps_episode [lo, hi] (control steps): one
  fixed delay per rollout, in physics-step resolution (unlike latency_steps,
  which is re-drawn every control step). Fixed (scalar) fields pass through.
  Returns (resolved scenario, {param: value drawn}) for the sensitivity table.
  """
  rng = np.random.default_rng([seed, 7919])   # independent of the rollout rng
  out, params = dict(sc), {}
  for k in SAMPLED_SCALARS:
    if _is_range(sc.get(k)):
      out[k] = float(rng.uniform(*sc[k]))
      params[k] = out[k]
  for k in SAMPLED_PER_JOINT:
    if _is_range(sc.get(k)):
      v = rng.uniform(sc[k][0], sc[k][1], size=nj)
      out[k] = v
      params[k + "_mean"] = float(v.mean())
  if _is_range(sc.get("latency_steps_episode")):
    lo, hi = sc["latency_steps_episode"]
    n = int(rng.integers(int(round(lo * decim)), int(round(hi * decim)) + 1))
    out["latency_steps"] = [n / decim, n / decim]
    params["latency_steps"] = n / decim   # caller converts to ms
  return out, params


def _per_term(value, dim: int) -> np.ndarray:
  """Scalar or per-element list -> (dim,) array."""
  return np.broadcast_to(np.asarray(value, float), (dim,)).astype(float)


class _EstimatorError:
  """State-estimator error model applied to obs terms (opt-in, per scenario).

  Scenario keys, each a mapping {obs term: value}; value = scalar or per-element
  list. Order: true value -> delay -> scale -> + bias + drift -> + noise.
    obs_delay_steps   term seen N control ticks late (estimator lag)
    obs_scale_err     multiplied (1.1 = 10 % over-estimate)
    obs_bias          constant offset of this size, random sign per element
                      and per seed (e.g. base_lin_vel 0.2 m/s; motion_anchor_pos_b
                      0.1 m = odometry / mocap position error seen in the body frame)
    obs_drift         random walk, std per sqrt(second) (bias grows ~ sqrt(t))
    obs_noise_terms   extra white noise amplitude, on top of obs_noise_scale
    obs_noise_dist    uniform (+-amp, like training) or gaussian (std = amp)
  Uses its own random stream, so scenarios without these keys are unchanged.
  """

  KEYS = ("obs_delay_steps", "obs_scale_err", "obs_bias", "obs_drift",
          "obs_noise_terms")

  def __init__(self, sc: dict, seed: int, dt: float):
    self.sc = {k: dict(sc.get(k) or {}) for k in self.KEYS}
    self.active = any(self.sc.values())
    self.dist = sc.get("obs_noise_dist", "uniform")
    if self.dist not in ("uniform", "gaussian"):
      raise ValueError(f"obs_noise_dist {self.dist}: use uniform or gaussian")
    self.rng = np.random.default_rng([seed, 101])
    self.dt = dt
    self.bias: dict = {}
    self.drift: dict = {}
    self.past: dict = {}

  def known_terms(self) -> set:
    return set().union(*[set(v) for v in self.sc.values()])

  def __call__(self, term: str, v: np.ndarray) -> np.ndarray:
    if not self.active or term not in self.known_terms():
      return v
    dim = v.shape[0]
    n = int(self.sc["obs_delay_steps"].get(term, 0))
    if n > 0:
      buf = self.past.setdefault(term, [v.copy()] * (n + 1))
      buf.append(v.copy())
      del buf[0]
      v = buf[0].copy()
    if term in self.sc["obs_scale_err"]:
      v = v * _per_term(self.sc["obs_scale_err"][term], dim)
    if term in self.sc["obs_bias"]:
      if term not in self.bias:
        sign = self.rng.choice([-1.0, 1.0], size=dim)
        self.bias[term] = sign * _per_term(self.sc["obs_bias"][term], dim)
      v = v + self.bias[term]
    if term in self.sc["obs_drift"]:
      sig = _per_term(self.sc["obs_drift"][term], dim) * np.sqrt(self.dt)
      self.drift[term] = self.drift.get(term, np.zeros(dim)) + self.rng.normal(0, 1, dim) * sig
      v = v + self.drift[term]
    if term in self.sc["obs_noise_terms"]:
      amp = _per_term(self.sc["obs_noise_terms"][term], dim)
      v = v + (self.rng.normal(0, 1, dim) * amp if self.dist == "gaussian"
               else self.rng.uniform(-1, 1, dim) * amp)
    return v


def control_schedule(sc: dict, seed: int, duration_s: float, sim_dt: float,
                     ctrl_dt: float) -> tuple[np.ndarray, np.ndarray, int]:
  """Physics-step index of every control tick, which ticks are dropped, total steps.

  Scenario keys (opt-in):
    control_hz      policy rate (default 1/ctrl_dt = 50 Hz, the training rate)
    ctrl_jitter_ms  each tick happens U(-x, +x) ms off its nominal time (no
                    accumulation; resolution = sim_dt, so use sim_dt_s 0.001)
    ctrl_drop_prob  probability a tick is missed: no policy call, the old
                    target is held (a missed real-time deadline)
  Default (none set) = exactly ticks k = t * ctrl_dt / sim_dt, as before.
  """
  rng = np.random.default_rng([seed, 202])
  hz = float(sc.get("control_hz", 1.0 / ctrl_dt))
  period = 1.0 / hz
  total = int(round(duration_s / sim_dt))
  n = max(1, int(round(duration_s / period)))
  nominal = np.arange(n) * period
  jit = float(sc.get("ctrl_jitter_ms", 0.0)) / 1000.0
  if jit > 0:
    nominal = nominal + rng.uniform(-jit, jit, size=n)
    nominal[0] = 0.0
  ticks = np.round(nominal / sim_dt).astype(int)
  for i in range(1, n):                       # keep ticks strictly increasing
    ticks[i] = max(ticks[i], ticks[i - 1] + 1)
  keep = ticks < total
  ticks = ticks[keep]
  p = float(sc.get("ctrl_drop_prob", 0.0))
  dropped = (rng.uniform(size=len(ticks)) < p) if p > 0 else np.zeros(len(ticks), bool)
  dropped[0] = False                          # the first tick always runs
  return ticks, dropped, total


# ============================================================================
# The rollout.
# ============================================================================
def rollout(assets: Assets, cfg: dict, name: str, sc: dict, seed: int,
            session, seconds: float | None = None) -> RolloutLog:
  rng = np.random.default_rng(seed)
  prof = assets.profile
  ctrl_dt = prof["control_dt_s"]                # training control step = 1 ref frame
  sc, params = resolve_scenario(sc, seed, len(prof["joints"]),
                                int(round(ctrl_dt / prof["sim_dt_s"])))
  if "latency_steps" in params:
    params["latency_ms"] = params.pop("latency_steps") * ctrl_dt * 1000.0
  sm = build_model(assets, sc, cfg.get("foot_bodies", ["ankle_roll"]))
  model, data = sm.model, sm.data
  sim_dt = float(model.opt.timestep)            # sim_dt_s override is in build_model
  decim = ctrl_dt / sim_dt                      # physics steps per nominal control step
  default = np.array(prof["default_pose"]["joint_pos"], float)
  scale = np.array(prof["action_scale"], float)
  nj = len(prof["joints"])
  mo = assets.motion
  T = mo["joint_pos"].shape[0]
  steps = T - 1 if seconds is None else min(T - 1, int(seconds / ctrl_dt))
  ticks, dropped, total_k = control_schedule(sc, seed, steps * ctrl_dt, sim_dt, ctrl_dt)
  tick_dt = 1.0 / float(sc.get("control_hz", 1.0 / ctrl_dt))
  anchor_name = prof["bodies"]["anchor"]
  ctx = _Ctx(sm=sm, motion=mo, default=default, anchor_name=anchor_name,
             last_action=np.zeros(nj))
  log = RolloutLog(scenario=name, seed=seed, ctrl_dt=tick_dt, sim_dt=sim_dt,
                   steps_planned=len(ticks), params=params)
  term_cfg = cfg["termination"]
  est = _EstimatorError(sc, seed, tick_dt)
  for t in est.known_terms():
    if t not in OBS_TERMS:
      raise ValueError(f"estimator error on unknown obs term {t!r}")

  def frame_at(k: int) -> int:
    """Reference frame at physics step k (the reference runs in real time)."""
    return min(int(round(k * sim_dt / ctrl_dt)), T - 1)

  # --- initial state: reference frame 0, or default stance at its xy/heading ---
  pel = prof["bodies"]["root"]
  r_pos = mo["body_pos_w"][0, sm.ref_idx[pel]].copy()
  r_quat = mo["body_quat_w"][0, sm.ref_idx[pel]].copy()
  if sc.get("start", "ref") == "default":
    data.qpos[sm.root_q:sm.root_q + 3] = [r_pos[0], r_pos[1],
                                         prof["default_pose"]["root_pos"][2]]
    data.qpos[sm.root_q + 3:sm.root_q + 7] = yaw_quat(r_quat)
    data.qpos[sm.qadr] = default
  else:
    data.qpos[sm.root_q:sm.root_q + 3] = r_pos
    data.qpos[sm.root_q + 3:sm.root_q + 7] = r_quat
    data.qpos[sm.qadr] = mo["joint_pos"][0]
    data.qvel[sm.vadr] = mo["joint_vel"][0]
    # Root velocity of frame 0 too, as the training reset does
    # (tracking/reset.py _teleport_to_reference): linear in world, angular in
    # the body frame. Without it base_ang_vel/base_lin_vel start at 0.
    if "body_lin_vel_w" in mo and "body_ang_vel_w" in mo:
      ri = sm.ref_idx[pel]
      data.qvel[sm.root_v:sm.root_v + 3] = mo["body_lin_vel_w"][0, ri]
      data.qvel[sm.root_v + 3:sm.root_v + 6] = (
          quat_to_mat(r_quat).T @ mo["body_ang_vel_w"][0, ri])
  mujoco.mj_forward(model, data)
  start_xy = data.xpos[sm.pelvis][:2].copy()
  log.q0 = data.qpos[sm.qadr].copy()

  # --- policy I/O ---------------------------------------------------------------
  in_name = session.get_inputs()[0].name
  noise_scale = float(sc.get("obs_noise_scale", 0.0))
  noise_cfg = cfg.get("obs_noise", {})

  hist_buf: dict = {}   # term -> list of past frames (oldest first)

  def build_obs() -> np.ndarray:
    parts = []
    for spec_t in assets.obs_terms:
      term, dim = spec_t[0], int(spec_t[1])
      hist = int(spec_t[2]) if len(spec_t) > 2 else 0
      v = np.asarray(OBS_TERMS[term](ctx), float).reshape(-1)
      if v.shape[0] != dim:
        raise ValueError(f"obs term {term}: got {v.shape[0]} values, spec says {dim}")
      v = est(term, v)
      amp = noise_scale * float(noise_cfg.get(term, 0.0))
      if amp > 0:
        v = v + rng.uniform(-amp, amp, size=dim)
      if len(spec_t) > 3 and (spec_t[3] is not None or spec_t[4] is not None):
        lo = -np.inf if spec_t[3] is None else np.asarray(spec_t[3], float)
        hi = np.inf if spec_t[4] is None else np.asarray(spec_t[4], float)
        v = np.clip(v, lo, hi)
      if hist:
        # reaf history: [t-H .. t]; at episode start every slot = first frame.
        buf = hist_buf.setdefault(term, [v] * (hist + 1))
        buf.append(v)
        del buf[0]
        v = np.concatenate(buf)
      parts.append(v)
    return np.concatenate(parts).astype(np.float32)[None]

  # --- latency: queue of (apply_at_physics_step, policy_step, target) ----------
  # latency_steps are NOMINAL control steps (20 ms), whatever control_hz is.
  lat_lo, lat_hi = sc.get("latency_steps", [0, 0])
  queue: list = []
  applied_from = -1
  # Before the first action arrives (latency), hold the initial pose on PD.
  target = data.qpos[sm.qadr].copy()

  # --- pushes (training PushRobotResetter, scaled) ------------------------------
  push_scale = float(sc.get("push_scale", 0.0))
  pcfg = cfg["push"]
  ranges = np.array([pcfg["velocity_range"][k] for k in
                     ("x", "y", "z", "roll", "pitch", "yaw")], float) * push_scale
  next_push = rng.uniform(*pcfg["interval_s"]) if push_scale > 0 else np.inf
  t_now = 0.0
  # Opt-in scripted pushes (test-motion set, "balance" category):
  #   push_schedule: [[t_s, vx, vy, vz, wroll, wpitch, wyaw], ...]
  # world-frame root velocity deltas (m/s, rad/s) applied once at t_s, on top
  # of (or instead of, with push_scale 0) the random training-style pushes.
  sched = sorted([list(map(float, e)) for e in sc.get("push_schedule", [])])
  for e in sched:
    if len(e) != 7:
      raise ValueError(f"push_schedule entry needs 7 numbers, got {e}")

  def apply_push(dv: np.ndarray) -> None:
    rq = data.qpos[sm.root_q + 3:sm.root_q + 7]
    v = sm.root_v
    data.qvel[v:v + 3] += dv[:3]
    ang_w = quat_to_mat(rq) @ data.qvel[v + 3:v + 6] + dv[3:]
    data.qvel[v + 3:v + 6] = quat_to_mat(rq).T @ ang_w
    log.pushes += 1

  # --- contact bookkeeping -------------------------------------------------------
  bid = model.geom_bodyid

  def record_contacts() -> None:
    n_self, n_ground = 0, 0
    for i in range(data.ncon):
      c = data.contact[i]
      g1, g2 = c.geom1, c.geom2
      f1, f2 = g1 in sm.floor_geoms, g2 in sm.floor_geoms
      if f1 and f2:
        continue
      if f1 or f2:
        b = bid[g2] if f1 else bid[g1]
        if not sm.foot_body[b]:
          n_ground += 1
          log.nonfoot_bodies.add(model.body(b).name)
      elif model.body_weldid[bid[g1]] != 0 and model.body_weldid[bid[g2]] != 0:
        n_self += 1
        log.self_pairs.add(tuple(sorted((model.body(bid[g1]).name,
                                         model.body(bid[g2]).name))))
    log.self_contacts.append(n_self)
    log.nonfoot_ground.append(n_ground)

  # ============================== main loop =====================================
  k = 0  # physics step counter
  for t in range(len(ticks)):
    k_next = int(ticks[t + 1]) if t + 1 < len(ticks) else total_k
    ctx.t = frame_at(k)
    # 1) observation -> action (skipped on a dropped tick: old target held)
    if not dropped[t]:
      o = build_obs()
      if not np.all(np.isfinite(o)):
        log.nonfinite += 1
        log.nonfinite_where = log.nonfinite_where or f"obs at step {t}"
        log.fell, log.fall_reason = True, "non-finite observation"
        break
      a = session.run(None, {in_name: o})[0].reshape(-1).astype(float)
      if a.shape[0] != nj or not np.all(np.isfinite(a)):
        log.nonfinite += 1
        log.nonfinite_where = log.nonfinite_where or f"action at step {t}"
        log.fell, log.fall_reason = True, "non-finite or wrong-size action"
        break
      ctx.last_action = a.copy()
      new_target = default + scale * a
      if sc.get("clip_targets", False):
        # What a deploy wrapper / robot firmware may do: clamp targets to range.
        new_target = np.clip(new_target, sm.lo, sm.hi)
      delay = rng.uniform(lat_lo, lat_hi) if lat_hi > lat_lo else lat_lo
      queue.append((k + int(round(delay * decim)), t, new_target))
      log.action.append(a)
    else:
      log.ticks_dropped += 1

    # 2) physics substeps with PD (actuator or Python), latency and contacts
    for _ in range(k_next - k):
      # newest action whose time has come wins (out-of-order ones are dropped)
      ready = [e for e in queue if e[0] <= k]
      if ready:
        best = max(ready, key=lambda e: e[1])
        if best[1] > applied_from:
          applied_from, target = best[1], best[2]
        queue = [e for e in queue if e[0] > k]
      q, qd = data.qpos[sm.qadr].copy(), data.qvel[sm.vadr].copy()
      tau = sm.kp * (target - q) - sm.kd * qd
      if sm.official:
        data.ctrl[sm.act] = np.clip(tau, -sm.effort, sm.effort)
      else:
        data.ctrl[sm.act] = target
      mujoco.mj_step(model, data)
      k += 1
      log.q.append(q)
      log.qd.append(qd)
      log.tau.append(tau)
      record_contacts()
    log.target.append(target.copy())

    # 3) pushes: add a random root velocity every U(interval) s
    t_now += tick_dt
    if t_now >= next_push:
      apply_push(rng.uniform(ranges[:, 0], ranges[:, 1]))
      next_push = t_now + rng.uniform(*pcfg["interval_s"])
    while sched and t_now >= sched[0][0]:
      apply_push(np.asarray(sched.pop(0)[1:], float))

    # 4) state checks and the training terminations (vs the reference frame now)
    tn = frame_at(k)
    if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
      log.nonfinite += 1
      log.nonfinite_where = log.nonfinite_where or f"sim state at step {t}"
      log.fell, log.fall_reason = True, "non-finite simulation state"
      break
    pq = data.xquat[sm.pelvis]
    log.tilt_deg.append(float(np.degrees(np.arccos(
        np.clip(-gravity_z_in_frame(pq), -1, 1)))))
    log.base_z.append(float(data.xpos[sm.pelvis][2]))
    ra = mo["body_pos_w"][tn, sm.ref_idx[anchor_name]]
    log.torso_err.append(float(np.linalg.norm(data.xpos[sm.anchor] - ra)))
    rp = mo["body_pos_w"][tn, sm.ref_idx[pel]]
    log.xy_err.append(float(np.linalg.norm(data.xpos[sm.pelvis][:2] - rp[:2])))
    log.travel.append(float(np.linalg.norm(data.xpos[sm.pelvis][:2] - start_xy)))
    log.steps_done = t + 1

    reason = ""
    in_grace = k * sim_dt < float(sc.get("grace_s", 0.0))
    if in_grace:
      # Start from default stance: the reference rules would fire at once.
      if data.xpos[sm.pelvis][2] < term_cfg["base_height_min_m"]:
        reason = "pelvis on the floor"
    elif abs(data.xpos[sm.anchor][2] - ra[2]) > term_cfg["anchor_z_err_m"]:
      reason = "torso height off reference"
    elif abs(gravity_z_in_frame(data.xquat[sm.anchor]) - gravity_z_in_frame(
        mo["body_quat_w"][tn, sm.ref_idx[anchor_name]])) > term_cfg["anchor_gravity_z_err"]:
      reason = "torso orientation off reference"
    elif data.xpos[sm.pelvis][2] < term_cfg["base_height_min_m"]:
      reason = "pelvis on the floor"
    else:
      for b in sm.ee:
        rb = mo["body_pos_w"][tn, sm.ref_idx[model.body(b).name]]
        if abs(data.xpos[b][2] - rb[2]) > term_cfg["ee_z_err_m"]:
          reason = f"{model.body(b).name} height off reference"
          break
    if reason:
      log.fell, log.fall_reason = True, f"{reason} at {k * sim_dt:.2f} s"
      log.fall_time_s = k * sim_dt
      if "phase" in mo:
        from tools.safety import stage  # pylint: disable=g-import-not-at-top
        log.fall_phase = stage.phase_at(mo, tn)
        log.fall_reason += f" ({log.fall_phase})"
      break
  return log


def make_session(onnx_path: str):
  """Single-thread CPU onnxruntime session (deterministic, like the robot PC)."""
  import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  so = ort.SessionOptions()
  so.intra_op_num_threads = 1
  so.inter_op_num_threads = 1
  return ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])


def train_body_names(train_xml: str) -> list:
  m = mujoco.MjModel.from_xml_path(train_xml)
  return [m.body(b).name for b in range(m.nbody)]


def default_official_xml(profile: dict, root: str | None) -> str | None:
  """Guesses the unitree_mujoco scene for a profile under `root`."""
  if not root:
    return None
  name = profile["name"]
  cands = {"g1_23": ["unitree_robots/g1/scene_23dof.xml"],
           "g1_29": ["unitree_robots/g1/scene_29dof.xml"],
           "r1": ["unitree_robots/r1/scene.xml"],
           "r1_26": ["unitree_robots/r1/scene.xml"]}.get(name, [])
  for c in cands:
    p = os.path.join(root, *c.split("/"))
    if os.path.exists(p):
      return p
  return None
