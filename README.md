# Video-codebase

Internal AI video studio powered by **MiniMax H3** (HyperFlow H3 Flash) on RunPod Serverless.

## runpod-worker/
Serverless worker for HyperFlow H3 Flash (text-to-video, image-to-video, reference-to-video, with audio).
It runs on the stock `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel` image, so no custom Docker build is needed:
the endpoint's start command downloads `start.sh` from this repo. On the first start that script installs the
dependencies and weights onto the network volume; later starts reuse them.

License: model weights are under the MiniMax H3 Community License. Use is not permitted in the US, EU, UK or
South Korea without MiniMax authorization; the UI must display "MiniMax H3".
