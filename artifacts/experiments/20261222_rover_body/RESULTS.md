# The rover's body

JPL's [Open Source Rover](https://github.com/nasa-jpl/open-source-rover) in MuJoCo: six driven wheels, four steered corners,
rocker-bogie suspension. Built from JPL's own frame geometry (`rover.py`), driven through fixed tests (`drive.py`, `drive.txt`).
No learning, no memory, no mission yet.

## What it does

| Test | Reading |
|---|---|
| Straight, 0.2 to 1.5 m/s | 97–99% of the commanded distance, no drift aside |
| Turns and spins in place | 98–99% of the commanded turn |
| Slopes, friction 0.7 | climbs 30°, not 35° (friction alone allows 35°) |
| A 20° slope by friction, 12 s | 0.7: 4.2 m along; 0.4: 3.9 m; 0.2: 0.7 m, it slides |
| Steps | climbs 4 to 20 cm, its frame now touching what it climbs |
| Empty battery | stops |
| Camera | sees from 5 cm to 60 m whatever the size of the world |

## Corrected after Codex's review (`20261222_launch_review`)

The first version had five faults. All were in the simulation, before any data was collected from it.

- **No ground was ever slippery.** The tyre's friction won every contact, so a nominal 0.2 behaved as 0.7. The ground now sets the
  grip, and the tests check the friction actually in force.
- **The camera was blind up close.** MuJoCo scales its clipping distance with the world: 1.7 m on 60 m of terrain. It is now fixed in metres.
- **Wrong wheels.** JPL's simulation has 164 × 101 mm wheels; its parts list orders 144 × 52 mm. With those, the motors' 223 rpm
  give 1.68 m/s, which matches JPL's stated top speed.
- **The battery could go below zero** and the rover kept driving.
- **Too much sensing, slightly late.** It reported its exact heading in the world, and positions could lag 4 ms. It now has what an
  inertial unit gives: the direction of gravity and the turn rates, all at the same instant.

## What I changed from JPL's simulation

- **The suspension works.** JPL's model fixes the rockers to the body and leaves out the differential. Here the rockers pivot, and one
  goes up as the other goes down.
- **Weight.** JPL's model adds up to about 42 kg. I set 12 kg, a nominal figure.
- **Motors have limits:** 223 rpm without load and 3.7 N m stalled, as the manufacturer states.

## Still assumed

The 12 kg and where they sit (JPL's README gives no weight); the 77 Wh battery, about 1.5 h at 0.5 m/s, where JPL recommends 7.2 Ah (about 107 Wh) and expects 3 h or more on rough ground; one friction number for soil, with no sinking; current estimated from torque, without the
steering servos.

**The fixed interface, as agreed:** colour and depth from the mast camera at 0.9 m, wheel speeds, motor current, gravity's
direction and turn rates, battery; commands for speed, turn rate and lights. Sampling waits for the mission.
