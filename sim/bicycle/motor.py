"""BAM-only excerpt adapted from Pollen Robotics microduck_rl/scripts/infer_policy.py."""
import numpy as np
import mujoco
import bam_servos

BAM_MOTOR_NAME = "xl330"
BAM_MODEL = "m6"
BAM_KP_FW = 200.0                 # microduck's preserved firmware stiffness
BAM_VIN_RANGE = (6.5, 8.2)        # per-env battery voltage DR in training
BAM_VIN_DROP_GAIN_RANGE = (0.0, 0.2)  # load-dependent sag V_drop = gain * sum|tau|
BAM_VIN_MIN = 6.0                 # floor on effective voltage after sag
BAM_MAX_CURRENT = None            # no extra (phase-current) limiter on top of the servo models
# Command delay of the BAM actuator in training (mjlab ActuatorCfg delay_min_lag /
# delay_max_lag), in PHYSICS steps (5 ms): each step the position target reaching
# the firmware law is 3-6 steps old, the lag redrawn every step. The policies
# depend on it: run without it, velstand stands still instead of walking.
BAM_DELAY_MIN_LAG = 3
BAM_DELAY_MAX_LAG = 6
# Metal-gear XL330-M288-T on these joints (bam "xl330m288t-MG", which carries the
# 1 A supply current limit of the V4 firmware), plastic-gear "xl330" elsewhere.
BAM_PER_JOINT_MOTORS = (
    (r"(left|right)_hip_pitch|(left|right)_knee|neck_pitch", "xl330m288t-MG"),
)
# Stiff joint-friction constraint, copied from bam.mjlab.BamActuator
# (stiff_frictionloss=True in training): warp has no noslip solver, so BAM
# stiffens frictionloss so a statically-held joint does not creep. Mirrored
# here so CPU and warp apply the same friction budget the same way.
BAM_STIFF_SOLREF_FRICTION = (-5.0e4, -2.0e2)
BAM_STIFF_SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)


def load_bam_model(kp_fw: float, vin: float, max_current):
    """Build the BAM M6 model + XL330 voltage-controlled actuator."""
    from bam.model import load_model
    bam_model = load_model(motor_name=BAM_MOTOR_NAME, model=BAM_MODEL)
    bam_model.actuator.kp = kp_fw
    bam_model.actuator.vin = vin
    bam_model.actuator.max_current = max_current if (max_current and max_current > 0) else None
    return bam_model


class BamCommandDelay:
    """Physics-step command delay in front of the BAM controller, as mjlab's
    actuator delay does in training: each physics step the commanded target is
    queued and the controller gets the one from ``lag`` steps earlier, ``lag``
    drawn uniformly in [min_lag, max_lag] every step."""

    def __init__(self, min_lag: int, max_lag: int, seed: int | None = None):
        self.min_lag, self.max_lag = min_lag, max_lag
        self.rng = np.random.default_rng(seed)
        self.command = None
        self.history = []

    def reset(self, target):
        self.command = np.array(target, dtype=float)
        self.history = [self.command.copy()] * (self.max_lag + 1)

    def apply(self, bam_ctrl):
        """Queue the current command and give bam_ctrl its delayed target."""
        self.history = self.history[1:] + [self.command.copy()]
        lag = int(self.rng.integers(self.min_lag, self.max_lag + 1))
        bam_ctrl.q_target[:] = self.history[-1 - lag]


def load_mujoco_with_bam(xml_path: str, bam_model, timestep: float, vin_drop_gain, vin_min,
                         per_joint_motors=BAM_PER_JOINT_MOTORS):
    """Load the scene and hand every non-passive actuator to bam.mujoco.MujocoController.

    Mirrors bam.mjlab.BamActuator.edit_spec (what warp does at training time):
    position actuators -> torque motors with the voltage-bounded forcerange,
    joint damping/frictionloss zeroed (BAM rewrites them every step), stiff
    friction constraint. Armature is set on the dofs by MujocoController.
    Joints matching BAM_PER_JOINT_MOTORS get their own servo model, as
    FrictionDRBamActuator does in warp (mjlab_microduck.bam_servos): the
    controller's model then holds per-joint parameter arrays.
    Returns (model, data, bam_ctrl, actuator_names); bam_ctrl.model is the
    (possibly per-joint) BAM model actually driving the joints.
    """
    from bam.mujoco import MujocoController


    spec = mujoco.MjSpec.from_file(xml_path)
    targets = []
    for act in spec.actuators:
        tgt = act.target
        tgt_name = tgt.name if hasattr(tgt, "name") else str(tgt)
        if not tgt_name.startswith("passive_"):
            targets.append((act, tgt_name))
    joint_names = [j for _, j in targets]

    carrier, joint_models, motor_names = bam_servos.resolve_joint_models(
        joint_names, BAM_MOTOR_NAME, BAM_MODEL, per_joint_motors,
        default_model=bam_model,
    )
    vin = bam_model.actuator.vin
    force_limit = max(vin * m.kt.value / m.R.value for m in joint_models)
    carrier.actuator.kp = bam_model.actuator.kp
    carrier.actuator.vin = vin
    carrier.actuator.max_current = bam_model.actuator.max_current

    names = []
    for act, tgt_name in targets:
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-force_limit, force_limit)
        act.ctrllimited = False
        act.gear = [1.0, 0, 0, 0, 0, 0]
        names.append(act.name)
        for joint in spec.joints:
            if joint.name == tgt_name:
                joint.damping = np.zeros((3, 1))  # MjsJoint expects a (3,1) array
                joint.frictionloss = 0.0
                joint.solref_friction = BAM_STIFF_SOLREF_FRICTION
                joint.solimp_friction = BAM_STIFF_SOLIMP_FRICTION
                break

    bam_servos.vectorize_parameters(carrier, joint_models)
    model = spec.compile()
    model.opt.timestep = timestep
    data = mujoco.MjData(model)
    bam_ctrl = MujocoController(carrier, names, model, data,
                                vin_drop_gain=vin_drop_gain, vin_min=vin_min)
    print(f"BAM {BAM_MODEL} actuators on {len(names)} joints: "
          f"{bam_servos.describe(joint_names, motor_names)} | "
          f"vin={vin:.2f}V kp_fw={carrier.actuator.kp:.0f} "
          f"vin_drop_gain={vin_drop_gain} vin_min={vin_min} "
          f"max_current={carrier.actuator.max_current} forcerange=+/-{force_limit:.3f}Nm")
    return model, data, bam_ctrl, names


