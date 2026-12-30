# Wrist docking preview / 腕部支架预览

The preview reuses the Wuji docking mesh at a pinned public revision. Run from the repository root.

```sh
python scripts/fetch_wuji_wrist.py
python scripts/view_home.py --wrist-mesh assets/vendor/wuji-wrist/hand_docking_link.STL
```

The fixed pose is specified in O30 base axes by `wrist_visual` in [o30_sim.yaml](../../src/o30_dexterity/configs/robot/o30_sim.yaml). The position is in metres and the quaternion is in wxyz order. The mesh is visualization-only so the fit has no effect on the training contact dynamics. Hole compatibility, cable clearance and bolt dimensions remain unverified. The [measurement template](mount_spec.template.yaml) has empty fields for physical measurements.

The fetcher preserves the upstream license alongside the downloaded mesh. [Wuji docking source](https://github.com/wuji-technology/wuji-hand-description/tree/bbc2f64eec834aae616eacc2db1f69016f860c2d/docking)
