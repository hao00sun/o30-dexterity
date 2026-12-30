# Third-party assets and provenance

- O30i 0803 robot geometry is downloaded from a pinned public revision. The vendor files and original license are kept together under the ignored `assets/vendor/` directory. [LinkerHand URDF](https://github.com/linker-bot/linkerhand-urdf/tree/49f26021b0a91ff5c33150df22970c07bb548672)
- The optional Wuji docking link is downloaded with its upstream MIT license. [Pinned Wuji docking model](https://github.com/wuji-technology/wuji-hand-description/tree/bbc2f64eec834aae616eacc2db1f69016f860c2d/docking)
- The O30 SDK joint-name table references public SDK semantics. [LinkerBot ROS 2 O30 guide](https://github.com/linker-bot/linkerbot-hand-ros2-sdk/blob/main/linkerbot_hand_ros/docs/o30.md)
- The task objects are synthetic MuJoCo primitives. Their dimensions and reference sites are specified in [the task configs](src/o30_dexterity/configs/tasks).
