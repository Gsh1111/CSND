# CSND

**No One-Size-Fits-All: Context-Shaped Neuronal Differentiation for Fully Spike-Driven LLM Conversion**

Sihang Guo, Chenlin Zhou, Jiaqi Wang, Qingyan Meng, Zhengyu Ma

**AAAI 2027**

**arXiv** · [**PyTorch**](https://pytorch.org/) · [**MIT License**](LICENSE)

Official reference implementation of Context-Shaped Neuronal Differentiation (CSND).

CSND groups compatible instances of a nonlinear primitive using their input
distributions and downstream sensitivity. CAGN distributes a limited branch
budget across the input domain, and BitWeave decodes bounded-order spike
co-occurrences at a fixed time horizon. CATN supports intermediate
representations. Circuit-aware joint refinement tunes the participating
populations against ANN module outputs.

![CSND conversion framework from Figure 2](assets/framework.png)

*Figure 2 from the paper. The CSND conversion framework.*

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
