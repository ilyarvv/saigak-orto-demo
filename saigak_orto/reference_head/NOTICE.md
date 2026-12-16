# CraniumPy reference head and relief matching

Tareq Abdel-Alim, *CraniumPy*, Apache License 2.0. This directory includes the original template mesh, learned relief patches and license from commit `671e70f96965108a0c1af5843f68f13e9c293710`. [Upstream sources](https://github.com/T-AbdelAlim/CraniumPy/tree/671e70f96965108a0c1af5843f68f13e9c293710/src/craniumpy_core)

`matching.py` adapts the upstream pose-fitting, sampling and local matching routines. The application uses its own mesh adapter, bounded CPU parallelism, native coordinate transforms, facial context verification and output rules. The reference coordinates refer to the upstream template and do not supply patient ground truth.

For scan registration the application now samples each triangle using a symmetric barycentric lattice. The ICP point cloud uses one sample per occupied voxel. This keeps sampling independent of the order of facet records and their starting corners in an STL export. The static public template retains its original seeded sampling.
