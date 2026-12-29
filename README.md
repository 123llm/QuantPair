# QuantPair

Research code for measuring how weight quantization affects image-level outcomes in vision-language models. The study compares released checkpoints with deployment builds on the same images and reports both net changes and paired disagreements.

## Method overview

[![QuantPair compares each build with the released checkpoint tensor by tensor, then evaluates the same images across builds.](figures/method-overview.png)](figures/method-overview.png)

*Figure 3 from the paper.* The left panel shows which model components each build quantizes. The right panel shows how paired tests distinguish changes in transfer from changes in robustness. The lorikeet images are adapted from the NIPS 2017 development set.

## Repository layout

| Path | Contents |
| --- | --- |
| code/builds | Tensor inventories, quantization variants and weight-space controls |
| code/attacks | Image perturbation routines for the offline evaluation |
| code/eval | Output scoring and comparisons |
| code/runtime | CPU runtime measurement and image preprocessing checks |
| code/stats | Paired statistics, tests, tables and plots |
| code/scripts | Experiment orchestration and data preparation |
| code/configs | Example machine paths |
| figures/src | Figure generators |

## Check the statistics

From the repository root, run the synthetic tests in a Python environment with NumPy and SciPy installed.

    python -I code/stats/test_metrics.py

## Environment

The full experiments use PyTorch, Transformers, bitsandbytes and hardware-specific runtimes. The launch scripts reflect several machines and stages of the study. Review paths, scheduler settings and hardware requirements before running them. The paths in code/configs/paths.yaml are examples. Some scripts also use environment variables or explicit paths under /opt/quantpair or /srv/quantpair.

This source snapshot excludes model weights, datasets, raw run records, figure input images, manuscript files and internal notes. Generating the paper plots and tables requires the corresponding local inputs.
