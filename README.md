# CSND

<div align="center">

<h2>No One-Size-Fits-All: Context-Shaped Neuronal Differentiation<br>
for Fully Spike-Driven LLM Conversion</h2>

<p>
Sihang Guo · Chenlin Zhou · Jiaqi Wang · Qingyan Meng · Zhengyu Ma
</p>

<h3>AAAI 2027</h3>

[![AAAI](https://img.shields.io/badge/AAAI-2027-3466a5)](https://aaai.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<p><em>Context-specific neuronal differentiation for few-step ANN-to-SNN conversion.</em></p>

<img src="assets/framework.png" width="100%" alt="CSND conversion framework">

<p><em>Overview of the CSND conversion framework.</em></p>

</div>

## Overview

This repository provides the official reference implementation of
**Context-Shaped Neuronal Differentiation (CSND)**, an offline
ANN-to-SNN conversion framework that specializes spiking neurons
according to their computational contexts.

CSND consists of four complementary components:

- **Context-wise Grouping:** Groups compatible primitive instances
  by input distribution and downstream sensitivity.
- **Spatial Differentiation:** CAGN allocates finite branch capacity
  according to context-dependent approximation demands.
- **Temporal Differentiation:** BitWeave enriches spike decoding
  through bounded-order temporal co-occurrences.
- **Circuit-aware Coordination:** Joint refinement calibrates
  interacting populations within composed nonlinear modules.

## Highlights

- **Few-step conversion:** Operates with only 8 simulation time steps.
- **High fidelity:** Within 0.12 percentage points of the ANN mean
  accuracy across four Qwen3.5 scales.
- **Context-aware efficiency:** Outperforms Global-FS at 16 time
  steps by 0.98 percentage points on average.
- **Scalability:** Evaluated on models ranging from 2B to 27B parameters.

## Quick Start

Use Python 3.10 or later with PyTorch 2.1 or later. Run these commands from the repository root.

~~~sh
python -m pip install -e .
python examples/group_contexts.py
python examples/convert_softmax.py
~~~

Both examples run on CPU with generated tensors. The first measures two
Matched-SSE slopes per Exp instance, then clusters the instances into
functional populations. The second profiles and converts a finite, unmasked
Softmax circuit. It fits eight CAGN branches per primitive with
eight time steps and order-two BitWeave, then uses four CATN ranges to
encode the output representation. It reports held-out loss for checkpoint
selection and evaluates the result on a separate synthetic test set.

Run the unit tests with `python -m unittest discover -s tests -v`.

## Core Components

| Component | Entry point |
| --- | --- |
| Matched-SSE downstream sensitivity | `csnd.matched_sse` |
| Histogram and sensitivity distances, complete-link grouping | `csnd.compare_contexts`, `csnd.group_contexts` |
| CATN representation grouping, range fitting, and reconstruction | `csnd.group_encoder_contexts`, `csnd.fit_catn_boundaries`, `csnd.CATN` |
| CAGN allocation and hard interval routing | `csnd.allocate_intervals`, `csnd.CAGN` |
| BitWeave spikes, co-occurrences, and independent fitting | `csnd.BitWeave`, `csnd.temporal_features`, `csnd.fit_independent` |
| Circuit-aware joint refinement | `csnd.forward_preserving_proxy`, `csnd.joint_refine` |
| Representative conversion | `csnd.ConvertedSoftmax` |

The method guide describes the inputs, equations, and handoffs between components. [Method guide](docs/algorithms.md)

## Citation

~~~bibtex
@inproceedings{guo2027csnd,
  title     = {No One-Size-Fits-All: Context-Shaped Neuronal Differentiation
               for Fully Spike-Driven LLM Conversion},
  author    = {Guo, Sihang and Zhou, Chenlin and Wang, Jiaqi and
               Meng, Qingyan and Ma, Zhengyu},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
~~~
