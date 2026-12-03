# 4f3 | Property-oriented 3D viewer

Open or download **5_latent_4f3_property_oriented_3d.html** and double-click it in a browser. It works offline. Drag to rotate, use the view buttons, or focus the plot and use the arrow keys and +/-.

This viewer uses **three anonymous matched triplets** from the Fine FTIR aligned-3D test in Round 17. The representative positive and negative examples are chosen from the tighter geometric matches near the median magnitude of their respective sign groups. The closest-to-equidistant case is chosen solely by its geometric mismatch from the remaining eligible cases. None is an independent validation set.

The 3D metric, supervised training-only axis, and matching criteria come from Round 17. The shell is geometric, not a fitted response surface. Individual spectra, identifiers, full embeddings, and absolute permeability values are not embedded. For inference, use the independently reported aggregate statistics in the parent study, not the examples.

To rebuild from the repository root with the original source snapshot:
```sh
python round17_angle_matched/viewer/build_viewer.py --source ../source_latent
```
