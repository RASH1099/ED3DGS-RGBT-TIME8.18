# Third-party components

This directory contains the external native components required by the training pipeline:

- `diff-gaussian-rasterization/`: the pose-aware Gaussian rasterizer used by this release;
- `simple-knn/`: the CUDA K-nearest-neighbour extension used by the Gaussian model;
- `diff-gaussian-rasterization/third_party/glm/`: vendored GLM 0.9.9.8 headers required at extension build time.

The large number of files in this directory comes primarily from the header-only GLM distribution. GeoFlowSync-GS method code is kept separately under `geoflowsync/`. Third-party code retains its original license and attribution requirements.
