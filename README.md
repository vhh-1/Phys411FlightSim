# PHYS 411 Flight Sim
This is the flight simulator I wrote for my final project in PHYS 411.
It uses linear aerodynamics approximations to alleviate the heavy load of CFD.
I also *attempt* to simulate the ground for semi-realistic landing and collisions.

The constants' values are dependent on the type of plane you want to simulate. 
Here were are simulating an A4-D Fighter Jet.

## Running the Code

This uses python with numpy and pygame packages. If not already installed, you can create a simple conda enviroment to run them.

```conda create -n [name] numpy pygame```

```conda activate [name]```

## Controls
Left and Right Arrows (or A and D) control the elevator.

Up and Down Arrows (or W and S) control throttle.

Spacebar toggles landing gear.

## Sources
Duke, E. L., Antoniewicz, R. F., & Krambeer, K. D. (1988). *Derivation and definition of a linear aircraft model* (NASA Reference Publication 1207). National Aeronautics and Space Administration, Ames Research Center, Dryden Flight Research Facility.

Garza, F. R., & Morelli, E. A. (2003). *A collection of nonlinear aircraft simulations in MATLAB* (NASA/TM-2003-212145). National Aeronautics and Space Administration, Langley Research Center.

Nelson, R. C. (1998). *Flight stability and automatic control* (2nd ed.). McGraw-Hill

### Image Credits
Images of A4-D was from Avistar.org (and mirrored by Gemini).

Front landing gear image is from Wikimedia Commons.

Rear landing gear image is from borneogeek on Instagram.

Cloud is from istock.
