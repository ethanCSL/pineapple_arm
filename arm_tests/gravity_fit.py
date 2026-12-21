"""Static-hold identification of link gravity parameters, friction and torque scales.

Each hold gives, per joint, the torque the motor delivers once the arm is still:

    s_pd * (kp (q_des - q) - kd dq) + s_ff * tau_ff = Y(q) theta + v f + b

``theta`` = [m, m*cx, m*cy, m*cz] per body, ``v`` = +1/-1 for an approach from
below/above, ``s_pd``/``s_ff`` = per-joint scale of the PD path and of the
``motor_cmd.tau`` path. A run with a known payload (the phone) fixes the absolute
scale. Everything is linear in the unknowns, so the MAP fit is one least squares.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np
import pinocchio

NJ = 6
GRAVITY_COLS = 4
PAYLOAD_LINK = "phone_link"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_URDF = os.path.join(HERE, "arm", "model", "robot_iphumi17.urdf")
CALIBRATED_URDF = os.path.join(HERE, "arm", "model", "robot_iphumi17_calibrated.urdf")
TAU_CMD_PATH = os.path.join(HERE, "arm", "model", "tau_cmd_scale.json")
JOINT_NAMES = ["arm_joint", "arm_base_joint", "upper_arm_joint",
               "fore_arm_joint", "5dof_joint", "gripper_case_joint"]

# Plausibility limits: a fit outside them is rejected, never clipped.
SCALE_RANGE = (0.8, 1.25)
MASS_RATIO = (0.5, 2.0)
MAX_COM_SHIFT = 0.05      # m
MIN_FRICTION = -0.05      # Nm; clearly negative friction means a bad hold set
OBS_SPAN_NM = 0.3         # gravity span a joint needs before its scales are trusted


def load_model(urdf=BASE_URDF):
    return pinocchio.buildModelFromUrdf(urdf)


def full_q(model, q6):
    q = pinocchio.neutral(model)
    q[:NJ] = np.asarray(q6, float)
    return q


def regressor(model, data, q6):
    """(6, 10*nbodies) rows of the joint torque regressor at rest."""
    z = np.zeros(model.nv)
    Y = pinocchio.computeJointTorqueRegressor(model, data, full_q(model, q6), z, z)
    return np.asarray(Y[:NJ])


def body_params(model):
    """(nbodies, 10) standard inertial parameters, body k = model joint k+1."""
    return np.array([model.inertias[i].toDynamicParameters()
                     for i in range(1, model.njoints)])


def payload_params(model, urdf, link=PAYLOAD_LINK):
    """(body index, 10 params) of a fixed payload link, in its parent joint frame.

    buildModelFromUrdf merges fixed links into the parent body, so the payload is
    read back from the URDF and placed with the frame pinocchio kept for it.
    """
    root = ET.parse(urdf).getroot()
    node = next(l for l in root.iter("link") if l.get("name") == link)
    inertial = node.find("inertial")
    mass = float(inertial.find("mass").get("value"))
    org = inertial.find("origin")
    com = np.fromstring(org.get("xyz", "0 0 0"), sep=" ") if org is not None else np.zeros(3)
    I = inertial.find("inertia").attrib
    Ic = np.array([[float(I["ixx"]), float(I["ixy"]), float(I["ixz"])],
                   [float(I["ixy"]), float(I["iyy"]), float(I["iyz"])],
                   [float(I["ixz"]), float(I["iyz"]), float(I["izz"])]])
    frame = model.frames[model.getFrameId(link)]
    local = pinocchio.Inertia(mass, com, Ic)
    phi = frame.placement.act(local).toDynamicParameters()
    return frame.parentJoint - 1, np.asarray(phi, float)


@dataclass
class Holds:
    """One row per static hold (arrays are (H, 6) unless noted)."""
    q: np.ndarray
    dq: np.ndarray
    q_des: np.ndarray
    tau_ff: np.ndarray
    kp: np.ndarray          # (H, 6)
    kd: np.ndarray          # (H, 6)
    side: np.ndarray        # (H,) +1 approached from below, -1 from above
    payload: np.ndarray     # (H,) bool, known payload mounted
    ok: np.ndarray          # (H,) bool, passed the static checks
    tau_est: np.ndarray | None = None
    run: np.ndarray | None = None  # (H,) label per hold

    @staticmethod
    def concat(items):
        keys = [k for k in Holds.__dataclass_fields__]
        out = {}
        for k in keys:
            vals = [getattr(h, k) for h in items]
            out[k] = None if any(v is None for v in vals) else np.concatenate(vals)
        return Holds(**out)

    def __len__(self):
        return len(self.q)


def holds_from_log(log):
    """Holds from a verify_gravity --record log (schema 2)."""
    H = len(log["h_q"])
    payload = str(np.asarray(log["payload"]).item()) != "none"
    return Holds(
        q=np.asarray(log["h_q"], float), dq=np.asarray(log["h_dq"], float),
        q_des=np.asarray(log["h_q_des"], float), tau_ff=np.asarray(log["h_tau_ff"], float),
        kp=np.tile(np.asarray(log["kp"], float), (H, 1)),
        kd=np.tile(np.asarray(log["kd"], float), (H, 1)),
        side=np.asarray(log["h_side"], float), payload=np.full(H, payload),
        ok=np.asarray(log["h_ok"], bool), tau_est=np.asarray(log["h_tau_est"], float),
        run=np.full(H, str(np.asarray(log["label"]).item())),
    )


@dataclass
class Prior:
    mass_rel: float = 0.3
    com_m: float = 0.03
    gripper_mass_rel: float = 0.5   # gripper body holds the guessed wrist parts
    scale_sigma: float = 0.15
    friction_sigma: float = 0.5
    bias_sigma: float = 1e-3        # effectively off unless fit_bias
    meas_sigma: float = 0.05        # Nm per hold row


@dataclass
class FitResult:
    theta: np.ndarray        # (nb, 4) fitted, payload excluded
    theta0: np.ndarray       # (nb, 4) prior, payload excluded
    f: np.ndarray
    b: np.ndarray
    s_pd: np.ndarray
    s_ff: np.ndarray
    observable: np.ndarray   # (6,) bool
    resid_before: np.ndarray  # (H_ok, 6) Nm, prior model with s = 1
    resid_after: np.ndarray
    used: np.ndarray         # (H,) bool
    payload_seen: bool
    problems: list = field(default_factory=list)

    @property
    def accepted(self):
        return not self.problems


def _u_pd(h):
    return h.kp * (h.q_des - h.q) - h.kd * h.dq


def fit(model, holds, payload, *, prior=Prior(), fit_bias=False, frozen_bodies=(6, 7)):
    """MAP fit. ``payload`` = (body, phi) from :func:`payload_params`.

    Bodies in ``frozen_bodies`` (the two fingers by default) stay at the prior:
    rigidly carried by the gripper, they are not separable from it.
    """
    data = model.createData()
    nb = model.njoints - 1
    pb, pphi = payload
    phi_all = body_params(model)
    theta0 = phi_all[:, :GRAVITY_COLS].copy()
    theta0[pb] -= pphi[:GRAVITY_COLS]

    used = np.asarray(holds.ok, bool)
    h_idx = np.flatnonzero(used)
    nth = nb * GRAVITY_COLS
    i_f, i_b, i_spd, i_sff = nth, nth + NJ, nth + 2 * NJ, nth + 3 * NJ
    nx = nth + 4 * NJ

    upd, uff = _u_pd(holds), holds.tau_ff
    rows, rhs = [], []
    Ys, gpay = [], []
    for h in h_idx:
        Yf = regressor(model, data, holds.q[h])
        Yg = np.concatenate([Yf[:, 10 * k:10 * k + GRAVITY_COLS] for k in range(nb)], axis=1)
        Ys.append(Yg)
        g_pay = Yf[:, 10 * pb:10 * pb + 10] @ pphi if holds.payload[h] else np.zeros(NJ)
        gpay.append(g_pay)
        for j in range(NJ):
            a = np.zeros(nx)
            a[:nth] = Yg[j]
            a[i_f + j] = holds.side[h]
            a[i_b + j] = 1.0
            a[i_spd + j] = -upd[h, j]
            a[i_sff + j] = -uff[h, j]
            rows.append(a / prior.meas_sigma)
            rhs.append(-g_pay[j] / prior.meas_sigma)
    Ys = np.array(Ys)

    x0 = np.zeros(nx)
    sig = np.zeros(nx)
    x0[:nth] = theta0.ravel()
    for k in range(nb):
        m0 = abs(theta0[k, 0])
        rel = prior.gripper_mass_rel if k == pb else prior.mass_rel
        s_m = max(rel * m0, 0.02)
        s_c = np.sqrt((rel * np.abs(theta0[k, 1:])) ** 2 + (max(m0, 0.05) * prior.com_m) ** 2)
        if k in frozen_bodies:
            s_m, s_c = 1e-5, np.full(3, 1e-6)
        sig[GRAVITY_COLS * k] = s_m
        sig[GRAVITY_COLS * k + 1:GRAVITY_COLS * (k + 1)] = s_c
    sig[i_f:i_f + NJ] = prior.friction_sigma
    sig[i_b:i_b + NJ] = 1.0 if fit_bias else prior.bias_sigma
    x0[i_spd:i_spd + NJ] = 1.0
    x0[i_sff:i_sff + NJ] = 1.0
    sig[i_spd:] = prior.scale_sigma

    # Joints without gravity span keep their scales at 1.
    g0 = np.einsum("hjc,c->hj", Ys, theta0.ravel()) if len(Ys) else np.zeros((0, NJ))
    span = np.ptp(g0, axis=0) if len(g0) else np.zeros(NJ)
    observable = span > OBS_SPAN_NM
    for j in np.flatnonzero(~observable):
        sig[i_spd + j] = sig[i_sff + j] = 1e-6

    A = np.vstack(rows + [np.eye(nx) / sig[:, None]])
    y = np.concatenate([rhs, x0 / sig])
    x, *_ = np.linalg.lstsq(A, y, rcond=None)

    theta = x[:nth].reshape(nb, GRAVITY_COLS)
    f, b = x[i_f:i_f + NJ], x[i_b:i_b + NJ]
    s_pd, s_ff = x[i_spd:i_spd + NJ], x[i_sff:i_sff + NJ]

    def resid(th, f_, b_, spd, sff):
        out = [spd * upd[h] + sff * uff[h]
               - (Ys[n] @ th.ravel() + gpay[n] + holds.side[h] * f_ + b_)
               for n, h in enumerate(h_idx)]
        return np.array(out).reshape(-1, NJ)

    one, zero = np.ones(NJ), np.zeros(NJ)
    res = FitResult(
        theta=theta, theta0=theta0, f=f, b=b, s_pd=s_pd, s_ff=s_ff,
        observable=observable,
        resid_before=resid(theta0, zero, zero, one, one),
        resid_after=resid(theta, f, b, s_pd, s_ff),
        used=used, payload_seen=bool(np.any(holds.payload[used])),
    )
    res.problems = _check(res, nb, frozen_bodies)
    return res


def _check(r, nb, frozen):
    bad = []
    if not np.all(np.isfinite(np.r_[r.theta.ravel(), r.f, r.b, r.s_pd, r.s_ff])):
        return ["non-finite fit"]
    for j in np.flatnonzero(r.observable):
        for name, s in (("s_pd", r.s_pd[j]), ("s_ff", r.s_ff[j])):
            if not SCALE_RANGE[0] <= s <= SCALE_RANGE[1]:
                bad.append(f"{JOINT_NAMES[j]} {name}={s:.3f} outside {SCALE_RANGE}")
    for j in range(NJ):
        if r.f[j] < MIN_FRICTION:
            bad.append(f"{JOINT_NAMES[j]} friction {r.f[j]:.3f} Nm < {MIN_FRICTION}")
    for k in range(nb):
        if k in frozen:
            continue
        m0, m = r.theta0[k, 0], r.theta[k, 0]
        if m0 > 1e-3 and not MASS_RATIO[0] <= m / m0 <= MASS_RATIO[1]:
            bad.append(f"body {k} mass {m:.3f} vs prior {m0:.3f} kg")
        if m > 1e-3 and m0 > 1e-3:
            shift = np.linalg.norm(r.theta[k, 1:] / m - r.theta0[k, 1:] / m0)
            if shift > MAX_COM_SHIFT:
                bad.append(f"body {k} CoM moved {1000 * shift:.0f} mm")
    if not r.payload_seen:
        bad.append("no hold with the known payload: torque scales are only the prior")
    return bad


def report(model, r):
    names = [model.names[i] for i in range(1, model.njoints)]
    rms = lambda e: np.sqrt(np.mean(e ** 2, axis=0)) if len(e) else np.full(NJ, np.nan)
    lines = [f"holds used: {int(r.used.sum())}/{len(r.used)}"
             f"   payload run seen: {r.payload_seen}",
             f"{'joint':20s} {'obs':>4s} {'s_pd':>7s} {'s_ff':>7s} {'cmd':>7s} "
             f"{'f':>7s} {'b':>7s} {'rms0':>7s} {'rms1':>7s}"]
    r0, r1 = rms(r.resid_before), rms(r.resid_after)
    for j in range(NJ):
        lines.append(f"{JOINT_NAMES[j]:20s} {'yes' if r.observable[j] else 'no':>4s} "
                     f"{r.s_pd[j]:7.3f} {r.s_ff[j]:7.3f} {1 / r.s_ff[j]:7.3f} {r.f[j]:7.3f} "
                     f"{r.b[j]:7.3f} {r0[j]:7.3f} {r1[j]:7.3f}")
    lines.append("bodies (mass kg, CoM mm, prior -> fit):")
    for k in range(len(r.theta)):
        m0, m = r.theta0[k, 0], r.theta[k, 0]
        c0 = 1000 * r.theta0[k, 1:] / max(m0, 1e-9)
        c1 = 1000 * r.theta[k, 1:] / max(m, 1e-9)
        lines.append(f"  {names[k]:20s} {m0:6.3f} -> {m:6.3f}   "
                     f"{np.array2string(c0, precision=1)} -> {np.array2string(c1, precision=1)}")
    lines.append("ACCEPTED" if r.accepted else "REJECTED:\n  " + "\n  ".join(r.problems))
    return "\n".join(lines)


def write_urdf(model, r, src=BASE_URDF, out=CALIBRATED_URDF):
    """Copy ``src`` with each arm link's mass and CoM replaced by the fit.

    The gripper body's fit excludes the payload and includes phone_mount_link, so
    that link is subtracted before writing gripper_case_link. Rotational inertia
    keeps the CAD shape, scaled by the mass ratio.
    """
    tree = ET.parse(src)
    root = tree.getroot()
    links = {l.get("name"): l for l in root.iter("link")}
    for k in range(NJ):
        jname = model.names[k + 1]
        child = next(j.find("child").get("link") for j in root.iter("joint")
                     if j.get("name") == jname)
        th = r.theta[k].copy()
        if child == "gripper_case_link":
            _, mphi = payload_params(model, src, "phone_mount_link")
            th -= mphi[:GRAVITY_COLS]
        m = th[0]
        if m <= 1e-4:
            continue
        inertial = links[child].find("inertial")
        m_old = float(inertial.find("mass").get("value"))
        inertial.find("mass").set("value", f"{m:.6f}")
        inertial.find("origin").set("xyz", " ".join(f"{c:.6f}" for c in th[1:] / m))
        I = inertial.find("inertia")
        for key in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
            I.set(key, f"{float(I.get(key)) * m / m_old:.8g}")
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def write_tau_cmd_scale(r, sources, path=TAU_CMD_PATH):
    """Write 1/s_ff for observable joints (1.0 elsewhere), keeping the old values."""
    prev = None
    if os.path.isfile(path):
        with open(path) as fh:
            prev = json.load(fh)
    scale = np.where(r.observable, 1.0 / r.s_ff, 1.0)
    data = {
        "joint_names": JOINT_NAMES,
        "tau_cmd_scale": [round(float(s), 4) for s in scale],
        "basis": "verify_gravity.py --fit: 1/s_ff per joint from static holds with and "
                 "without the phone; 1.0 where the joint carries no gravity.",
        "s_pd": [round(float(s), 4) for s in r.s_pd],
        "friction_nm": [round(float(v), 4) for v in r.f],
        "sources": list(sources),
        "previous": None if prev is None else prev.get("tau_cmd_scale"),
    }
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2)
    return path


# ---------------------------------------------------------------- simulation


def perturbed_truth(model, urdf, rng, mass=0.3, com=0.02, scale=0.1,
                    friction=(0.05, 0.4)):
    """A model with wrong masses/CoMs, plus true scales and friction.

    The gripper body is perturbed without its payload, so the phone stays exact.
    """
    true = model.copy()
    pb, pphi = payload_params(model, urdf)
    for i in range(2, NJ + 1):  # arm_base carries no gravity; skip it
        phi = true.inertias[i].toDynamicParameters() - (pphi if i == pb + 1 else 0.0)
        I = pinocchio.Inertia.FromDynamicParameters(np.asarray(phi, float))
        I = pinocchio.Inertia(I.mass * rng.uniform(1 - mass, 1 + mass),
                              I.lever + rng.uniform(-com, com, 3), I.inertia)
        phi = I.toDynamicParameters() + (pphi if i == pb + 1 else 0.0)
        true.inertias[i] = pinocchio.Inertia.FromDynamicParameters(np.asarray(phi, float))
    s_pd = rng.uniform(1 - scale, 1 + scale, NJ)
    s_ff = rng.uniform(1 - scale, 1 + scale, NJ)
    f = rng.uniform(*friction, NJ)
    return true, s_pd, s_ff, f


def gravity(model, data, q6):
    g = pinocchio.computeGeneralizedGravity(model, data, full_q(model, q6))
    return np.asarray(g[:NJ], float).copy()


def settle(model, data, q_des, tau_ff, kp, side, s_pd, s_ff, f, payload_off=None):
    """Static pose where PD + ff balances gravity at the friction slip limit.

    ``payload_off`` = (body, phi) to remove from the gravity of ``model``.
    """
    q = np.asarray(q_des, float).copy()
    for _ in range(50):
        g = gravity(model, data, q)
        if payload_off is not None:
            Yf = regressor(model, data, q)
            g -= Yf[:, 10 * payload_off[0]:10 * payload_off[0] + 10] @ payload_off[1]
        # s_pd kp (q_des - q) + s_ff ff = g + side f
        q_new = q_des - (g + side * f - s_ff * tau_ff) / (s_pd * kp)
        if np.max(np.abs(q_new - q)) < 1e-9:
            break
        q = 0.5 * q + 0.5 * q_new
    return q


def simulate_holds(nominal, true, payload, poses, kp, kd, s_pd, s_ff, f, *,
                   with_payload, ff_modes=(False, True), delta=0.1, rng=None,
                   q_noise=4e-4, label="sim"):
    """Holds the record sweep would log on ``true`` (same order as on hardware)."""
    dn, dt_ = nominal.createData(), true.createData()
    pb, pphi = payload
    off = None if with_payload else payload
    rows = {k: [] for k in ("q", "dq", "q_des", "tau_ff", "side")}
    for pose in poses:
        for ff_on in ff_modes:
            ff = np.zeros(NJ)
            if ff_on:
                ff = gravity(nominal, dn, pose)
                if not with_payload:
                    ff -= regressor(nominal, dn, pose)[:, 10 * pb:10 * pb + 10] @ pphi
            for side in (+1.0, -1.0):  # below first, then above
                q = settle(true, dt_, pose, ff, kp, side, s_pd, s_ff, f, payload_off=off)
                if rng is not None:
                    q = q + rng.normal(0, q_noise, NJ)
                rows["q"].append(q); rows["dq"].append(np.zeros(NJ))
                rows["q_des"].append(pose); rows["tau_ff"].append(ff); rows["side"].append(side)
    H = len(rows["q"])
    return Holds(q=np.array(rows["q"]), dq=np.array(rows["dq"]),
                 q_des=np.array(rows["q_des"]), tau_ff=np.array(rows["tau_ff"]),
                 kp=np.tile(kp, (H, 1)), kd=np.tile(kd, (H, 1)),
                 side=np.array(rows["side"]), payload=np.full(H, with_payload),
                 ok=np.ones(H, bool), run=np.full(H, label))


def fitted_model(model, r, payload):
    """``model`` with the fitted gravity params (payload added back)."""
    out = model.copy()
    pb, pphi = payload
    for k in range(len(r.theta)):
        phi = out.inertias[k + 1].toDynamicParameters().copy()
        phi[:GRAVITY_COLS] = r.theta[k] + (pphi[:GRAVITY_COLS] if k == pb else 0.0)
        I = out.inertias[k + 1]
        m = phi[0]
        if m > 1e-6:
            out.inertias[k + 1] = pinocchio.Inertia(m, phi[1:4] / m, I.inertia * m / max(I.mass, 1e-9))
    return out


def comp_error(true, fit_model, s_ff_true, cmd_scale, poses):
    """Per-pose physical torque error of the deployed law ``cmd_scale * g_fit``."""
    dt_, df = true.createData(), fit_model.createData()
    return np.array([s_ff_true * cmd_scale * gravity(fit_model, df, q) - gravity(true, dt_, q)
                     for q in poses])


def selftest(poses, kp, kd, lo, hi, seed=7, urdf=BASE_URDF, verbose=True):
    """Fit a simulated arm with random errors; PASS if it recovers the truth."""
    rng = np.random.default_rng(seed)
    nominal = load_model(urdf)
    payload = payload_params(nominal, urdf)
    true, s_pd, s_ff, f = perturbed_truth(nominal, urdf, rng)
    runs = [simulate_holds(nominal, true, payload, poses, kp, kd, s_pd, s_ff, f,
                           with_payload=w, rng=rng, label=l)
            for w, l in ((False, "nophone"), (True, "phone"))]
    r = fit(nominal, Holds.concat(runs), payload)
    test = rng.uniform(lo + 0.1, hi - 0.1, (300, NJ))
    obs = r.observable
    before = comp_error(true, nominal, s_ff, np.ones(NJ), test)
    after = comp_error(true, fitted_model(nominal, r, payload), s_ff,
                       np.where(obs, 1.0 / r.s_ff, 1.0), test)
    # Scales only need to be exact where gravity is large; elsewhere the error is tiny.
    dn = nominal.createData()
    strong = np.ptp([gravity(nominal, dn, q) for q in poses], axis=0) > 2.0
    ok_s = (np.all(np.abs(r.s_ff - s_ff)[strong] < 0.03)
            and np.all(np.abs(r.s_pd - s_pd)[strong] < 0.03))
    ok_f = np.all(np.abs(r.f - f)[obs] < 0.05)
    worst = np.abs(after[:, obs]).max()
    ok = bool(r.accepted and ok_s and ok_f and worst < 0.1)
    if verbose:
        print(report(nominal, r))
        print("true s_pd ", np.round(s_pd, 3), "\ntrue s_ff ", np.round(s_ff, 3),
              "\ntrue f    ", np.round(f, 3))
        print(f"compensation error over {len(test)} random poses, max |Nm| per joint:")
        print("  before", np.round(np.abs(before).max(0), 3))
        print("  after ", np.round(np.abs(after).max(0), 3))
        print(f"[selftest] seed {seed}: {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------- collision


class Clearance:
    """The URDF collision boxes, built once.

    Boxes on joints up to two apart overlap by design and are skipped, except the
    phone and its mount, which are checked against every other link. The base
    boxes only enter the wrist-to-base distance.
    """

    WRIST = ("5dof", "6dof", "gripper", "phone")

    def __init__(self, urdf=BASE_URDF, base="base_link", payload_prefix="phone"):
        import coal
        self._coal = coal
        self.model = load_model(urdf)
        self.gm = pinocchio.buildGeomFromUrdf(self.model, urdf, pinocchio.GeometryType.COLLISION)
        objs = self.gm.geometryObjects
        self.base = [i for i, g in enumerate(objs) if g.name.startswith(base)]
        self.arm = [i for i in range(len(objs)) if i not in self.base]
        self.wrist = [i for i in self.arm if objs[i].name.startswith(self.WRIST)]
        par = self.model.parents
        for a in self.arm:
            for b in self.arm:
                if b <= a:
                    continue
                ja, jb = objs[a].parentJoint, objs[b].parentJoint
                near = (ja == jb or par[ja] == jb or par[jb] == ja
                        or par[par[ja]] == jb or par[par[jb]] == ja)
                phone = (objs[a].name.startswith(payload_prefix)
                         or objs[b].name.startswith(payload_prefix))
                if ja == jb or (near and not phone):
                    continue
                self.gm.addCollisionPair(pinocchio.CollisionPair(a, b))
        self.data, self.gd = self.model.createData(), pinocchio.GeometryData(self.gm)
        self._corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                                  for z in (-1, 1)], float)

    def check(self, q6):
        """(link pairs in contact, lowest arm box point z, wrist-to-base distance) [m]."""
        coal, objs = self._coal, self.gm.geometryObjects
        pinocchio.computeCollisions(self.model, self.data, self.gm, self.gd,
                                    full_q(self.model, q6), False)
        bad = [f"{objs[cp.first].name} x {objs[cp.second].name}"
               for k, cp in enumerate(self.gm.collisionPairs)
               if self.gd.collisionResults[k].isCollision()]
        zmin = np.inf
        for i in self.arm:
            half = getattr(objs[i].geometry, "halfSide", None)
            if half is not None:
                M = self.gd.oMg[i]
                zmin = min(zmin, ((self._corners * half) @ M.rotation.T
                                  + M.translation)[:, 2].min())
        tf = {i: coal.Transform3s(self.gd.oMg[i].rotation, self.gd.oMg[i].translation)
              for i in self.wrist + self.base}
        dist = min(coal.distance(objs[a].geometry, tf[a], objs[b].geometry, tf[b],
                                 coal.DistanceRequest(), coal.DistanceResult())
                   for a in self.wrist for b in self.base)
        return bad, float(zmin), float(dist)


def collision_check(poses, urdf=BASE_URDF):
    """Per pose: (link pairs in contact, lowest collision-box point z in the base frame)."""
    c = Clearance(urdf)
    return [c.check(q)[:2] for q in poses]
