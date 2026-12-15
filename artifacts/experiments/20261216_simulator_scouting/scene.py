"""A test world for choosing a simulator: a skid-steer rover with a pan-tilt eye on procedural terrain.

The same MJCF runs in MuJoCo (CPU), MuJoCo Warp (GPU) and Newton (Isaac Lab 3.0's kit-less backend), so every
simulator is timed on one scene. Nothing here is part of the agent.

Contents:
- 60 m x 60 m heightfield (129 x 129), smooth hills from a seeded sum of random sinusoids;
- 40 rocks and 12 trees (static), 10 pick-up items (free bodies), one charging pad;
- a sun (directional, shadows) and a rover headlamp (spot), so day and night are a runtime change;
- the rover: a 0.6 m chassis, four driven wheels, and a mast with pan and tilt joints carrying a narrow
  "eye" camera (fovy 40); a wide fixed camera (fovy 110) is the periphery.
"""

import numpy as np

SIZE = 30.0          # half extent of the terrain [m]
NROW = 129           # heightfield samples per side
ELEV = 2.0           # top elevation [m]
TIMESTEP = 0.005     # physics step [s]; 20 steps = one 10 Hz agent frame


def heights(seed=0, n=NROW):
    """Normalized heights in [0, 1]: a sum of random plane waves, flattened near the start pad."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    h = np.zeros((n, n))
    for k in range(24):
        f = rng.uniform(1.0, 6.0)
        a = rng.uniform(0, 2 * np.pi)
        h += rng.normal() / f * np.sin(f * np.pi * (np.cos(a) * x + np.sin(a) * y) + rng.uniform(0, 2 * np.pi))
    h = (h - h.min()) / (h.max() - h.min())
    flat = np.exp(-((x**2 + y**2) / 0.01))       # a flat start area at the centre
    h = (1 - flat) * h + flat * h[n // 2, n // 2]
    return (h - h.min()) / (h.max() - h.min())   # MuJoCo rescales elevation to [0, 1]; keep ground() exact


def ground(h, px, py):
    """Terrain height [m] at world (px, py), bilinear."""
    n = h.shape[0]
    u = (px + SIZE) / (2 * SIZE) * (n - 1)
    v = (py + SIZE) / (2 * SIZE) * (n - 1)
    i0, j0 = int(np.clip(np.floor(v), 0, n - 2)), int(np.clip(np.floor(u), 0, n - 2))
    fv, fu = v - i0, u - j0
    z = (h[i0, j0] * (1 - fu) * (1 - fv) + h[i0, j0 + 1] * fu * (1 - fv)
         + h[i0 + 1, j0] * (1 - fu) * fv + h[i0 + 1, j0 + 1] * fu * fv)
    return z * ELEV


ROVER = """
    <body name="rover" pos="0 0 {z0}">
      <freejoint name="rover"/>
      <geom name="chassis" type="box" size="0.3 0.2 0.08" mass="8" rgba=".85 .75 .2 1"/>
      {wheels}
      <body name="mast" pos="0.15 0 0.08">
        <geom type="cylinder" size="0.02 0.2" pos="0 0 0.2" mass="0.2" rgba=".3 .3 .3 1"/>
        <body name="pan" pos="0 0 0.42">
          <joint name="pan" type="hinge" axis="0 0 1" range="-170 170" damping="0.2"/>
          <geom type="box" size="0.03 0.05 0.03" mass="0.1" rgba=".2 .2 .2 1"/>
          <body name="tilt" pos="0 0 0.04">
            <joint name="tilt" type="hinge" axis="0 1 0" range="-60 45" damping="0.2"/>
            <geom type="box" size="0.04 0.03 0.03" mass="0.1" rgba=".1 .1 .1 1"/>
            <camera name="eye" pos="0.05 0 0" xyaxes="0 -1 0 0 0 1" fovy="40"/>
          </body>
        </body>
      </body>
      <camera name="wide" pos="0.31 0 0.06" xyaxes="0 -1 0 0 0 1" fovy="110"/>
      <light name="headlamp" pos="0.31 0 0.1" dir="1 0 -0.25" directional="false" cutoff="50" exponent="5"
             diffuse="0 0 0" specular="0 0 0" castshadow="false"/>
    </body>"""

WHEEL = """
      <body name="wheel_{n}" pos="{x} {y} -0.05" euler="90 0 0">
        <joint name="{n}" type="hinge" axis="0 0 1" damping="0.05"/>
        <geom type="cylinder" size="0.1 0.04" mass="0.5" friction="1.2 0.02 0.001" rgba=".08 .08 .08 1"/>
      </body>"""


def mjcf(seed=0, n_rocks=40, n_trees=12, n_items=10, terrain=True):
    """terrain=False leaves the heightfield out, for simulators that build terrain natively (Genesis)."""
    rng = np.random.default_rng(seed + 1)
    h = heights(seed)
    wheels = "".join(WHEEL.format(n=n, x=x, y=y) for n, x, y in
                     (("fl", 0.22, 0.25), ("fr", 0.22, -0.25), ("bl", -0.22, 0.25), ("br", -0.22, -0.25)))
    statics, bodies = [], []

    def spot(margin=3.0):
        while True:
            px, py = rng.uniform(-SIZE + margin, SIZE - margin, 2)
            if px * px + py * py > 9:                # keep the start area clear
                return px, py

    for i in range(n_rocks):
        px, py = spot()
        s = rng.uniform(0.15, 0.6, 3)
        statics.append(f'<geom name="rock{i}" type="ellipsoid" size="{s[0]:.2f} {s[1]:.2f} {s[2]:.2f}" '
                       f'pos="{px:.2f} {py:.2f} {ground(h, px, py):.2f}" euler="0 0 {rng.uniform(0, 180):.0f}" '
                       f'rgba=".45 .43 .4 1"/>')
    for i in range(n_trees):
        px, py = spot()
        z = ground(h, px, py)
        statics.append(f'<geom name="trunk{i}" type="cylinder" size="0.12 1.0" pos="{px:.2f} {py:.2f} {z + 1.0:.2f}" '
                       f'rgba=".4 .26 .13 1"/>')
        statics.append(f'<geom name="crown{i}" type="sphere" size="0.9" pos="{px:.2f} {py:.2f} {z + 2.4:.2f}" '
                       f'rgba=".15 .45 .15 1"/>')
    px, py = 4.0, 0.0
    statics.append(f'<geom name="pad" type="cylinder" size="0.6 0.02" pos="{px} {py} {ground(h, px, py) + 0.02:.2f}" '
                   f'rgba=".1 .4 .9 1" contype="0" conaffinity="0"/>')
    colors = [".9 .1 .1 1", ".1 .8 .2 1", ".95 .55 .05 1", ".7 .1 .8 1", ".9 .9 .9 1"]
    for i in range(n_items):
        px, py = spot()
        bodies.append(f'<body name="item{i}" pos="{px:.2f} {py:.2f} {ground(h, px, py) + 0.3:.2f}">'
                      f'<freejoint/><geom type="box" size="0.1 0.1 0.1" mass="0.3" rgba="{colors[i % 5]}"/></body>')
    hfield = (f'<hfield name="terrain" nrow="{NROW}" ncol="{NROW}" size="{SIZE} {SIZE} {ELEV} 0.5" '
              f'elevation="{" ".join(f"{v:.4f}" for v in h[::-1].ravel())}"/>') if terrain else ""   # +y row first
    ground_geom = ('<geom name="terrain" type="hfield" hfield="terrain" material="soil" friction="1.0 0.02 0.001"/>'
                   if terrain else "")
    xml = f"""
<mujoco model="scouting_rover">
  <compiler angle="degree"/>
  <option timestep="{TIMESTEP}"/>
  <visual><headlight ambient=".25 .25 .25" diffuse="0 0 0" specular="0 0 0"/><quality shadowsize="2048"/>
          <global offwidth="512" offheight="512"/>
          <map znear="0.0005" zfar="1.5"/></visual>  <!-- relative to the 85 m extent: 4 cm .. 127 m -->
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".45 .65 .9" rgb2=".1 .15 .3" width="256" height="256"/>
    <texture name="soil" type="2d" builtin="checker" rgb1=".55 .45 .33" rgb2=".5 .41 .3" mark="random"
             random="0.08" markrgb=".35 .3 .22" width="512" height="512"/>
    <material name="soil" texture="soil" texrepeat="40 40"/>
    {hfield}
  </asset>
  <worldbody>
    <light name="sun" directional="true" pos="0 0 20" dir="-0.4 -0.3 -1" diffuse=".85 .85 .8" specular=".2 .2 .2"
           castshadow="true"/>
    {ground_geom}
    {"".join(statics)}
    {"".join(bodies)}
    {ROVER.format(z0=ground(h, 0, 0) + 0.25, wheels=wheels)}
  </worldbody>
  <actuator>
    <velocity name="fl" joint="fl" kv="3" ctrlrange="-15 15" forcerange="-8 8"/>
    <velocity name="bl" joint="bl" kv="3" ctrlrange="-15 15" forcerange="-8 8"/>
    <velocity name="fr" joint="fr" kv="3" ctrlrange="-15 15" forcerange="-8 8"/>
    <velocity name="br" joint="br" kv="3" ctrlrange="-15 15" forcerange="-8 8"/>
    <position name="pan" joint="pan" kp="3" ctrlrange="-170 170"/>
    <position name="tilt" joint="tilt" kp="3" ctrlrange="-60 45"/>
  </actuator>
</mujoco>"""
    return xml, h


def build(seed=0):
    """Compiled MjModel with the heightfield filled in."""
    import mujoco
    xml, h = mjcf(seed)
    m = mujoco.MjModel.from_xml_string(xml)
    assert np.abs(m.hfield_data - h.ravel()).max() < 1e-3          # row 0 is y = -SIZE, as ground() assumes
    return m, xml, h


def drive(speed, turn):
    """Skid steer: left wheels (fl, bl) and right wheels (fr, br) in rad/s;
    the hinge axes point to -y, so forward motion is a negative joint velocity."""
    left, right = -(speed - turn), -(speed + turn)
    return np.array([left, left, right, right])
