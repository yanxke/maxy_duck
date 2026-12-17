# MicroDuck split saddle

Print [saddle-pair.stl](saddle-pair.stl) once or [saddle-cap.stl](saddle-cap.stl) twice. Dimensions are in millimeters. The pair contains two separate shells, already oriented with the flat faces against the bed. Keep the 100% scale. The sockets face up for printing.

## Frame interface

- Each cap is 23 × 8 mm with a 2.4 mm plate and a 9 mm deep blind socket. The socket has a 5.25 mm bore for a nominal 5 mm straight post. The clearance allows a slip fit, so secure the caps to the posts separately. They do not attach to the robot.
- Mount the caps with the long edges pointing forward, the sockets down and the posts 35 mm apart center to center. The rods must end with 9 mm of straight vertical post to enter the sockets. The posts, fork, axle and clips are separate parts and are not in the STLs.
- Add 0.6 mm of high-friction sheet including adhesive to each flat face to match the simulated 3 mm pad stack. The simulation assumes a sliding friction coefficient of 1.1. Real material friction and grip have not been measured.
- The nominal contact plane is 52 mm above the crank axis. The pad centers are 1 mm ahead of the unicycle axle, or 9 mm behind the bicycle/tricycle crank. In the robot coordinate frame they are 7 mm forward, 17.5 mm either side of center and 42 mm below the trunk origin.
- The flat undersides of the two hip servo housings rest on the pads. The center remains open. The model has about 0.18 mm of clearance to the adjacent hip bracket at nominal alignment. Check the actual fit, yaw clearance and full pedal sweep on your hardware before loading the seat. Print one cap first to check the bore and your printer's tolerances.

## Simulation scope

The two pedal pins constrain foot position and allow rotation. The controller commands a slightly shorter leg reach against those clips. The frame has its own floating joint. Gravity and friction keep the hip housings on the pads, which can slide or separate. The simulation approximates the contact faces as rectangles and the mounting sockets as solid cylinders with assigned masses. It does not check every internal frame collision, clip strength, servo housing load capacity or print strength. The parts have been checked digitally and have not been built or load-tested.

To regenerate, edit the dimensions in [make_saddle.py](make_saddle.py) and run `uv run --python 3.12 sim/saddle/make_saddle.py` from the project root. It checks both exported meshes for volume, closed surfaces, component count, dimensions and bore diameter.
