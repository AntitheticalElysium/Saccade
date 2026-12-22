# The rover's body

JPL's [Open Source Rover](https://github.com/nasa-jpl/open-source-rover) in MuJoCo: six driven wheels, four steered corners,
rocker-bogie suspension. Built from JPL's own geometry (`rover.py`), driven through fixed tests (`drive.py`, `drive.txt`). No
learning, no memory, no mission yet.

## What it does

| Test | Reading |
|---|---|
| Straight, 0.2 to 1.5 m/s | 97–99% of the commanded distance, no drift aside |
| Turns and spins in place | 97–98% of the commanded turn |
| Slopes, friction 0.7 | climbs 30°, not 35° (friction alone allows 35°) |
| Steps | climbs 4 to 20 cm; an upper bound, since only its wheels touch things here, not its frame |
| Simulation | about 37 times real time on one core; colour and depth at 126 × 126 in 0.7 ms |

## What I changed from JPL's simulation

- **The suspension works.** JPL's model fixes the rockers to the body and leaves out the differential, which is enough on flat
  ground. Here the rockers pivot and one goes up as the other goes down.
- **Weight.** JPL's model adds up to about 42 kg, with inertias far too large for the parts. I set 12 kg, a nominal figure.
- **Motors have limits:** 223 rpm without load (JPL's own setting) and a stall torque.

## To check against the real parts before relying on it

- total weight and where it sits, once built;
- motor stall torque and current (3.7 N m, 9.2 A), typed from memory of the part's data sheet;
- the battery's capacity (77 Wh), and tyre grip on real soil: here one friction number, no sinking.

**The fixed interface, as agreed:** colour and depth from the mast camera at 0.9 m, wheel speeds, motor current, tilt and turn,
battery; commands for speed, turn rate and lights. Sampling waits for the mission.
