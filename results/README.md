# Reported results

The CSND paper and its supplementary analysis report the following evaluations.

| Paper table | Coverage |
| --- | --- |
| Table 1 | Four Qwen3.5 scales, ten task accuracies and their unweighted mean, plus perplexity on WikiText-2, C4, and PG-19 |
| Table 2 | Qwen3.5-2B matched checkpoint and evaluator with Global-FS, FAS, SpikeLLM, and CSND |
| Table S6 in the arXiv supplement | Four OPT scales with ANN, reproduced LAS at T=16, and CSND at T=8 under the same evaluation protocol within each scale |

The Qwen3.5 task examples are scored by raw conditional likelihood. Table 2
uses FAS with L=8 and SpikeLLM with W4A4 at both horizons. The OPT scores
average PIQA, ARC-Easy, OpenBookQA, WinoGrande, COPA, WSC273, and RTE. Its
final row is the unweighted mean of the displayed scale scores.
