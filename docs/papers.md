# Papers behind this work

What was read, what it claims, and what came out when it was tried here. Full references are in [references.bib](references.bib). The papers themselves are linked, not copied.

## Notes

For every paper that was read: its claim in our own words, what is used or tested here, what came out, and in which file. The newest note comes first.

*No notes yet.*

## To read, and why

- [Dense reinforcement learning for safety validation of autonomous vehicles](https://doi.org/10.1038/s41586-023-05732-2) (`feng2023`). Learning only from critical moments: the opponent of H11.
- [Adaptive Stress Testing: Finding Likely Failure Events with Reinforcement Learning](https://arxiv.org/abs/1811.02188) (`lee2020ast`). Search for the most likely failure as a decision problem (H11).
- [Adaptive Stress Testing for Autonomous Vehicles](https://arxiv.org/abs/1902.01909) (`koren2018`). The same for cars (H11).
- [Argoverse 2: Next Generation Datasets for Self-Driving Perception and Forecasting](https://arxiv.org/abs/2301.00493) (`wilson2023av2`). The recordings: how scenarios were chosen, which is not at random and matters for H9.
- [Automatic Perturbation Analysis for Scalable Certified Robustness and Beyond](https://arxiv.org/abs/2002.12920) (`xu2020lirpa`). Bounds for the output of a network over a whole box of inputs (H12).
- [Beta-CROWN: Efficient Bound Propagation with Per-neuron Split Constraints for Complete and Incomplete Neural Network Robustness Verification](https://arxiv.org/abs/2103.06624) (`wang2021crown`). Tighter bounds by splitting the units of the network (H12).
- [Verifying Learning-Based Robotic Navigation Systems](https://arxiv.org/abs/2205.13536) (`amir2023`). Proofs for policies of a real robot, and what the counterexamples look like (H12).
- [Safe Reinforcement Learning with Nonlinear Dynamics via Model Predictive Shielding](https://arxiv.org/abs/1905.10691) (`bastani2021`). A shield that looks ahead with a model, close to ours.
- [Reachability Constrained Reinforcement Learning](https://arxiv.org/abs/2205.07536) (`yu2022`). Training with the set of states from which safety is still possible (H13).
- [Learning Responsibility-Attributed Adversarial Scenarios for Testing Autonomous Vehicles](https://arxiv.org/abs/2605.13751) (`xiao2026`). Separates failures of the driver from conflicts nobody could avoid. Useful when crashes are taken apart (H11).
- [Control Barrier Functions: Theory and Applications](https://arxiv.org/abs/1903.11199) (`ames2019`). Safety as a condition on every action, the control view of the shield.
- [TrafficSim: Learning to Simulate Realistic Multi-Agent Behaviors](https://arxiv.org/abs/2101.06557) (`suo2021`). Learned traffic instead of formulas. What would change for H10?
- [On the assessment of vehicle trajectory data accuracy and application to the Next Generation SIMulation (NGSIM) program data](https://doi.org/10.1016/j.trc.2010.12.007) (`punzo2011`). How wrong speeds and accelerations from recorded positions can be (H9).
