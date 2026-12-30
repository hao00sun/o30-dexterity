# Simulation fitting / 仿真拟合

| Item | Source used for this release | Physical data reserved for future work |
| --- | --- | --- |
| Joint kinematics | Official O30i 0803 axes, limits and geometry | Encoder sign, zero offset and raw range for the actual unit |
| Home | MuJoCo contact fit of the official fingertip collision meshes against the synthetic cube | Measured neutral angles and tolerances for the actual unit |
| Actuation | Position gains, effort limit and input slew rate from the simulation config | Per-joint response, current limits, dead band and delay measured on the unit |
| Wrist | Fixed palm-up transform and optional public Wuji docking mesh preview | Revision-specific bolt drawing and measured O30-to-fixture rigid transform |
| Object state | Simulator pose and velocity | Camera calibration, timestamped estimator and observation timing |
| Contact | MuJoCo collision and friction | Unit-specific contact sensing or tactile option, if present |

The name table and the fit parameters live in [the robot configs](../src/o30_dexterity/configs/robot). The units are metres and radians. The interface sign and offset fields are deliberately left empty. The supplied evaluation consumes simulated observations and reports task success and drops. ONNX contains the deterministic policy map from observations to normalized actions. A hardware runtime would require calibrated observations, conversion to the connected SDK, and a separately validated supervised safety path.
