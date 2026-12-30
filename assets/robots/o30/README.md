# O30 robot model assets

This folder intentionally contains instructions rather than vendor URDF/STL files. Run from the repository root:

```bash
python scripts/fetch_o30_assets.py
python scripts/check_assets.py --side right
```

The fetch script performs a sparse checkout of only `O30/` plus the upstream `LICENSE` from:

- Repository: https://github.com/linker-bot/linkerhand-urdf
- Revision: `49f26021b0a91ff5c33150df22970c07bb548672`
- Model revision: O30i 0803, left and right

The downloaded files remain under `assets/vendor/` and are ignored by this repository's `.gitignore`. Do not remove the upstream license file or relicense vendor model assets.
