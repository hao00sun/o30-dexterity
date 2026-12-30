# Build status

## Verified on Windows, Python 3.12

- Both pinned O30i 0803 URDFs load with 20 revolute joints and 21 unique mesh assets.
- Both hands pass the five-finger Home check. On a 34 mm cube, the thumb, index and middle fingers provide the primary grip and the ring and little fingertips contact the near side and side edge throughout the 5 s hold. The smoke check also measures clearance between the five distal collision meshes.
- The cube, pen and plate tasks complete 300 control steps per hand with finite observations, joint motion and object contact.
- Two CPU workers complete short PPO runs for all tasks. The cube workflow was exercised through checkpoint save, resume, evaluation and ONNX Runtime output comparison.
- Two Warp worlds on the Warp CPU device complete batched stepping and automatic episode resets.

## Pending measurement

- GPU execution and throughput on the target CUDA workstation. The Windows test workstation exposed only the Warp CPU device.
- PPO convergence across independent training seeds.
- Unit-specific O30 electrical, joint and mounting measurements.
