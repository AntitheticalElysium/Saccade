"""JPL's Open Source Rover as a MuJoCo body (Apache-2.0: github.com/nasa-jpl/osr-rover-code, ROS/osr_gazebo/urdf/osr.urdf.xacro).

The frame's geometry is the URDF's. Changed, because the URDF simplifies or misstates it:
- the wheels are the ones JPL's parts list orders, 144 x 52 mm (the URDF's are 164 x 101 mm); at the motors' no-load speed they give
  1.68 m/s, the README's "about 1.6 m/s" (Codex, 20261222_launch_review);
- the rockers pivot and are tied by a differential (one goes up as the other goes down), as on the real rover; the URDF fixes them;
- masses: the URDF's links weigh 42 kg, with inertias far too large for their size. Here each part's density gives its inertia and
  the total is `MASS`, the build's nominal weight (config);
- drive motors have a stall torque and a no-load speed (the bring-up parameters' 223 rpm).
Hull, frame, mast and wheels all touch the ground, never each other. The ground alone sets the grip: every ground geom carries `ground(friction)`, whose contacts override the tyre's.
Senses: a mast camera (colour and depth, 126 x 126), wheel speeds, motor current, an inertial unit (gravity's direction in the body's
axes, turn rates: no absolute heading), battery. Commands: forward speed and turn rate (a spin when the speed is zero), lights.
"""
import math
from pathlib import Path

import mujoco
import numpy as np

SRC = Path.home() / ".cache/sims/osr/osr-rover-code/ROS/osr_gazebo/meshes"
MESH = Path.home() / ".cache/sims/osr/simplified"
MASS = 12.0                                                              # kg, nominal: weigh the build and correct
RADIUS, WIDTH = 0.072, 0.052                                             # goBILDA Wasteland wheel, 144 x 52 mm (JPL parts list)
MESH_RADIUS, MESH_WIDTH = 0.0818, 0.1010                                 # the URDF's wheel mesh, scaled to it
NEAR, FAR = 0.05, 60.0                                                   # metres: the camera's clipping planes
NO_LOAD = 223 * 2 * math.pi / 60                                         # rad / s (osr_bringup, drive_no_load_rpm)
STALL, STALL_AMPS, IDLE_AMPS = 3.7, 9.2, 0.25                            # N m, A at 12 V: goBILDA 5203, 26.9 : 1 (38 kgf cm, 9.2 A, 0.25 A)
BATTERY_WH, COMPUTE_W, LIGHT_W = 77.0, 8.0, 5.0                          # 14.8 V x 5.2 Ah pack; board and sensors; headlights
STEER = 1.15                                                             # rad (URDF)
CAMERA = dict(height=0.90, forward=0.10, down=18.0, fovy=70.0, pixels=126)
PIVOT = np.array([0.016287, 0.18111, -0.003709])                         # rocker pivot from the body's centre (URDF, summed), left side
MESHES = {"body": 20000, "rockerbogie_middle_1": 8000, "rockerbogie_front_1": 8000, "wheel_link_left_2": 4000, "wheel": 4000, "wheel_middle_left": 3000}


def ground(friction):
    """The attributes of a ground geom. MuJoCo takes the contact of the higher priority, else the larger friction of the two: without
    this, no ground is ever more slippery than the tyre."""
    return f'priority="2" condim="6" friction="{friction} 0.01 0.001" solref="0.01 1"'


def meshes():
    import trimesh
    MESH.mkdir(exist_ok=True)
    for name, faces in MESHES.items():
        out = MESH / f"{name}.stl"
        if not out.exists():
            m = trimesh.load(SRC / f"{name}.stl", force="mesh")
            (m.simplify_quadric_decimation(face_count=faces) if len(m.faces) > faces else m).export(out, file_type="stl")


def side(s):
    """One side's rocker, bogie and wheels: s = +1 left, -1 right. Joint ranges in degrees here."""
    n, q = "left" if s > 0 else "right", 0 if s > 0 else 180
    look = lambda mesh, euler, color: f'<geom type="mesh" mesh="{mesh}" euler="{euler}" rgba="{color}" class="visual"/>'

    def wheel(name, pos):
        return f'''<body name="{name}_wheel_{n}" pos="{pos}"><joint name="{name}_drive_{n}" axis="0 1 0" damping="0.01" armature="0.01"/>
          <geom name="{name}_tyre_{n}" type="cylinder" size="{RADIUS} {WIDTH / 2}" pos="0 {-0.0075 * s} 0" euler="90 0 0" class="tyre"/>
          {look("wheel", f"-90 0 {q}", ".12 .12 .12 1")}</body>'''

    def corner(name, pos, down):
        return f'''<body name="{name}_corner_{n}" pos="{pos}"><joint name="{name}_steer_{n}" axis="0 0 1" range="{-math.degrees(STEER)} {math.degrees(STEER)}" damping="0.5" armature="0.02"/>
          <geom type="capsule" fromto="0 0 0 0 0 {down[2] * 0.6}" size="0.015" class="frame"/>{look("wheel_link_left_2", f"0 0 {-90 * s}", ".75 .75 .75 1")}
          {wheel(name, " ".join(map(str, down)))}</body>'''
    p = PIVOT * (1, s, 1)
    return f'''<body name="rocker_{n}" pos="{p[0]} {p[1]} {p[2]}"><joint name="rocker_{n}" axis="0 1 0" range="-26 26" damping="0.3" armature="0.01"/>
      <geom type="capsule" fromto="0.0996 0 -0.0913 -0.3118 0 -0.0304" size="0.014" class="frame"/>{look("rockerbogie_middle_1", "0 0 0", ".75 .75 .75 1")}
      {corner("rear", "-0.311763 0 -0.030379", (-0.000203, 0.008131 * s, -0.160678))}
      <body name="bogie_{n}" pos="0.099618 0 -0.091275"><joint name="bogie_{n}" axis="0 1 0" range="-28.6 28.6" damping="0.3" armature="0.01"/>
        <geom type="capsule" fromto="0.1701 0 0.0767 -0.1015 0 -0.05" size="0.014" class="frame"/>{look("rockerbogie_front_1", "0 0 0", ".75 .75 .75 1")}
        {wheel("middle", f"-0.094765 {0.100435 * s} -0.094851")}
        {corner("front", "0.170113 -0.000335 0.076721", (0.006231, 0.019544 * s, -0.169991))}
      </body></body>'''


def xml(ground, assets=""):
    """ground: the world's geoms. The body starts with its wheels just above z = 0."""
    c, drive, steer = CAMERA, [], []
    for s in ("left", "right"):
        for w in ("front", "middle", "rear"):
            drive.append(f'<velocity name="{w}_drive_{s}" joint="{w}_drive_{s}" kv="3" forcerange="{-STALL} {STALL}" ctrlrange="{-NO_LOAD} {NO_LOAD}"/>')
        steer += [f'<position name="{w}_steer_{s}" joint="{w}_steer_{s}" kp="25" kv="1.5" forcerange="-2.5 2.5" ctrlrange="{-STEER} {STEER}"/>' for w in ("front", "rear")]
    mast = c["height"] - 0.2737
    return f'''<mujoco model="open_source_rover"><compiler angle="degree" meshdir="{MESH}" settotalmass="0"/>
  <option timestep="0.004" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/><map znear="0.01" zfar="50"/></visual>
  <default><default class="visual"><geom contype="0" conaffinity="0" group="2" mass="0"/></default>
    <default class="frame"><geom contype="2" conaffinity="1" group="3" density="2700"/></default>
    <default class="tyre"><geom friction="0.7 0.01 0.001" group="3" mass="0.45" condim="6" solref="0.01 1" contype="2" conaffinity="1"/></default></default>
  <asset>{"".join(f'<mesh name="{m}" file="{m}.stl"' + (f' scale="{RADIUS / MESH_RADIUS} {RADIUS / MESH_RADIUS} {WIDTH / MESH_WIDTH}"' if m == "wheel" else "") + "/>" for m in MESHES)}
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".78 .62 .48" rgb2=".45 .36 .32" width="64" height="256"/>{assets}</asset>
  <worldbody><light name="sun" directional="true" pos="0 0 8" dir="-0.5 -0.3 -1" diffuse=".9 .85 .8" castshadow="true"/>{ground}
    <body name="rover" pos="0 0 0.283"><freejoint name="root"/>
      <geom name="hull" type="box" size="0.178 0.127 0.0705" pos="0 0 0.0115" mass="6.5" group="3" contype="2" conaffinity="1"/><geom type="mesh" mesh="body" class="visual" rgba=".72 .45 .2 1"/>
      <geom name="mast" type="capsule" fromto="0.05 0 0.08 {c['forward']} 0 {mast}" size="0.012" mass="0.35" rgba=".8 .8 .8 1" contype="2" conaffinity="1"/>
      <geom name="head" type="box" size="0.03 0.06 0.025" pos="{c['forward'] - 0.03} 0 {mast + 0.03}" mass="0.3" rgba=".9 .9 .9 1" contype="2" conaffinity="1"/>
      <camera name="mast" pos="{c['forward'] + 0.01} 0 {mast + 0.03}" xyaxes="0 -1 0 {math.sin(math.radians(c['down']))} 0 {math.cos(math.radians(c['down']))}" fovy="{c['fovy']}"/>
      <light name="headlight" pos="{c['forward'] + 0.02} 0 {mast}" dir="1 0 -0.45" diffuse="0 0 0" cutoff="40" exponent="8" castshadow="false"/>
      <site name="imu"/>{side(1)}{side(-1)}</body>
    <camera name="chase" mode="trackcom" pos="-1.9 -1.7 1.3" xyaxes="0.66 -0.75 0 0.36 0.32 0.88" fovy="45"/></worldbody>
  <equality><joint joint1="rocker_left" joint2="rocker_right" polycoef="0 -1 0 0 0" solref="0.01 1"/></equality>
  <actuator>{"".join(drive)}{"".join(steer)}</actuator>
  <sensor><gyro name="gyro" site="imu"/><accelerometer name="accelerometer" site="imu"/></sensor></mujoco>'''


class Rover:
    RATE = 5                                                             # commands per second

    def __init__(self, ground, assets=""):
        self.m = mujoco.MjModel.from_xml_string(xml(ground, assets))
        body = self.m.body("rover").id
        self.m.body_mass[:] *= MASS / self.m.body_subtreemass[body] if MASS else 1
        self.m.body_inertia[:] *= MASS / self.m.body_subtreemass[body]
        mujoco.mj_setConst(self.m, mujoco.MjData(self.m))
        self.m.vis.map.znear, self.m.vis.map.zfar = NEAR / self.m.stat.extent, FAR / self.m.stat.extent   # MuJoCo scales them by
        self.d, self.wh, self.lights = mujoco.MjData(self.m), BATTERY_WH, 0.0                              # the scene's size
        self.wheels = [(w, s) for s in ("left", "right") for w in ("front", "middle", "rear")]
        mujoco.mj_forward(self.m, self.d)
        root = self.d.body("rover").xpos
        self.at = {k: (self.d.body(f"{k[0]}_wheel_{k[1]}").xpos - root)[:2].copy() for k in self.wheels}
        self.drive = {k: self.m.actuator(f"{k[0]}_drive_{k[1]}").id for k in self.wheels}
        self.wheel_dof = {k: self.m.joint(f"{k[0]}_drive_{k[1]}").dofadr[0] for k in self.wheels}

    def command(self, v, w, lights=0.0):
        """Every wheel rolls about one centre: the turning circle's, level with the middle axle (Ackermann on six wheels; the
        spin's at zero speed)."""
        x0 = (self.at["middle", "left"][0] + self.at["middle", "right"][0]) / 2
        for k in self.wheels:
            x, y = self.at[k][0] - x0, self.at[k][1]
            u = np.array([v - w * y, w * x if k[0] != "middle" else 0.0])
            speed, angle = np.linalg.norm(u), math.atan2(u[1], u[0]) if np.linalg.norm(u) > 1e-6 else 0.0
            if abs(angle) > math.pi / 2:                                 # the same line, rolled backwards
                angle, speed = angle - math.copysign(math.pi, angle), -speed
            self.d.ctrl[self.drive[k]] = np.clip(speed / RADIUS, -NO_LOAD, NO_LOAD)
            if k[0] != "middle":
                self.d.ctrl[self.m.actuator(f"{k[0]}_steer_{k[1]}").id] = np.clip(angle, -STEER, STEER)
        self.lights = lights
        self.m.light("headlight").diffuse[:] = lights

    def step(self):
        """One command period; returns the body's senses, all at its end. An empty battery stops the motors and the lights."""
        if self.wh <= 0:
            self.d.ctrl[list(self.drive.values())], self.m.light("headlight").diffuse[:], self.lights = 0, 0, 0.0
        n, amps, watts = round(1 / self.RATE / self.m.opt.timestep), np.zeros(6), 0.0
        for _ in range(n):
            for k, a in self.drive.items():                              # a DC motor: less torque the faster it turns
                left = 1 - self.d.qvel[self.wheel_dof[k]] / NO_LOAD
                back = 1 + self.d.qvel[self.wheel_dof[k]] / NO_LOAD
                self.m.actuator_forcerange[a] = (-STALL * max(min(back, 1.0), 0.0), STALL * max(min(left, 1.0), 0.0)) if self.wh > 0 else (0, 0)
            mujoco.mj_step(self.m, self.d)
            torque = np.array([self.d.actuator_force[a] for a in self.drive.values()])
            now = (IDLE_AMPS + (STALL_AMPS - IDLE_AMPS) * np.abs(torque) / STALL) * (self.wh > 0)
            amps += now / n
            watts += (12 * now.sum() + COMPUTE_W + LIGHT_W * self.lights) / n
        self.wh = max(self.wh - watts / self.RATE / 3600, 0.0)
        mujoco.mj_forward(self.m, self.d)                                # positions, camera and sensors at this same instant
        return dict(wheels=np.array([self.d.qvel[j] for j in self.wheel_dof.values()]), amps=amps, gyro=self.d.sensor("gyro").data.copy(),
                    gravity=-self.d.site("imu").xmat.reshape(3, 3)[2].copy(), battery=self.wh / BATTERY_WH)

    def grip(self):
        """The friction in force under the wheels now."""
        tyre = {self.m.geom(f"{a}_tyre_{b}").id for a, b in self.wheels}
        return sorted({round(float(c.friction[0]), 3) for c in self.d.contact if tyre & set(map(int, c.geom))})

    def pose(self):
        R = self.d.body("rover").xmat.reshape(3, 3)
        return self.d.body("rover").xpos.copy(), math.atan2(R[1, 0], R[0, 0]), math.degrees(math.asin(np.clip(-R[2, 0], -1, 1))), math.degrees(math.atan2(R[2, 1], R[2, 2]))
