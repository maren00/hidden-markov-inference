# Hidden Markov Inference

Exact inference in hidden Markov models as belief propagation on factor graphs, used to locate a robot from a noisy colour sensor and to correct typos without a dictionary.

![Belief over the robot's position through time, with filtering and with smoothing](assets/robot_belief.png)

*The circle is the true position. The first two sensor readings are wrong, and filtering still favours the wrong side of the grid at step 4. Smoothing also uses later readings and finds the right square at steps 3 and 4.*

## Overview

A hidden Markov model (HMM) has a hidden state $h_t$ that evolves as a Markov chain and a symbol $v_t$ observed at each step. The hidden states must be inferred from all the symbols together, but with $S$ states there are $S^T$ possible sequences of length $T$. Summing over them one by one is impossible even for short sequences.

The structure of the model makes the sums cheap. This repository writes the HMM as a factor graph with [pgmpy](https://pgmpy.org) and answers every query by passing messages along the chain:

| Query | Quantity | Function |
|---|---|---|
| Filtering: where is it now? | $p(h_t \mid v_{1:t})$ | `filtering` |
| Prediction: where will it be? | $p(h_{t+k} \mid v_{1:t})$ | `prediction` |
| Smoothing: where was it? | $p(h_t \mid v_{1:T})$ | `smoothing` |
| Evidence: how likely is this sequence? | $p(v_{1:T})$ | `log_evidence` |
| MAP: what is the best complete path? | $\arg\max p(h_{1:T}, v_{1:T})$ | `map_sequence` |

## Approach

### The model as a factor graph

```math
p(h_{1:T}, v_{1:T}) = p(h_1)\,p(v_1 \mid h_1) \prod_{t=2}^{T} p(h_t \mid h_{t-1})\, p(v_t \mid h_t)
```

Each term is a factor connected to the variables it contains. The result is a tree, so message passing is exact.

```mermaid
graph LR
  f1["p(h1)"] --- h1((h1)) --- f2["p(h2 | h1)"] --- h2((h2)) --- f3["p(h3 | h2)"] --- h3((h3))
  h1 --- g1["p(v1 | h1)"] --- v1((v1))
  h2 --- g2["p(v2 | h2)"] --- v2((v2))
  h3 --- g3["p(v3 | h3)"] --- v3((v3))
```

### Sum-product

A sum over all sequences can be reordered, because each factor involves only a few variables: $ab + ac = a(b + c)$. Every partial sum becomes a message. With $\mathrm{ne}(\cdot)$ for the neighbours in the graph, a variable multiplies what it receives, and a factor multiplies and sums out its other variables:

```math
\mu_{x \to f}(x) = \prod_{g \in \mathrm{ne}(x) \setminus f} \mu_{g \to x}(x)
\qquad
\mu_{f \to x}(x) = \sum_{\mathbf{y}} f(x, \mathbf{y}) \prod_{y \in \mathrm{ne}(f) \setminus x} \mu_{y \to f}(y)
```

An observation is an extra factor that is 1 for the observed symbol and 0 otherwise. One pass from the leaves to a root and one pass back give all the marginals:

```math
p(x \mid \text{evidence}) \propto \prod_{f \in \mathrm{ne}(x)} \mu_{f \to x}(x)
```

On the chain, the messages from the left and from the right are the classic forward-backward recursions:

```math
\alpha_t(h_t) = p(v_t \mid h_t) \sum_{h_{t-1}} p(h_t \mid h_{t-1})\, \alpha_{t-1}(h_{t-1})
\qquad
\beta_t(h_t) = \sum_{h_{t+1}} p(h_{t+1} \mid h_t)\, p(v_{t+1} \mid h_{t+1})\, \beta_{t+1}(h_{t+1})
```

Here $\alpha_t(h_t) = p(h_t, v_{1:t})$ and $\beta_t(h_t) = p(v_{t+1:T} \mid h_t)$. Therefore $\alpha_t$ gives filtering, $\alpha_t \beta_t$ gives smoothing, and $\sum_{h_T} \alpha_T(h_T)$ is the evidence. The cost falls from $O(S^T)$ to $O(T S^2)$.

These products shrink exponentially with $T$, so each message is rescaled to sum to one. The scales of the first pass are not lost: their product with the mass at the root is exactly $p(v_{1:T})$.

### Max-product

Maximisation distributes over products too: $\max(ab, ac) = a \max(b, c)$ for $a \ge 0$. Replacing sums by maxima gives the Viterbi algorithm. Messages run from right to left, starting with $\mu_T = 1$:

```math
\mu_{t-1}(h_{t-1}) = \max_{h_t}\; p(v_t \mid h_t)\, p(h_t \mid h_{t-1})\, \mu_t(h_t)
```

The best path is then read from left to right:

```math
h_1^* = \arg\max_{h_1}\, p(h_1)\, p(v_1 \mid h_1)\, \mu_1(h_1)
\qquad
h_t^* = \arg\max_{h_t}\, p(v_t \mid h_t)\, p(h_t \mid h_{t-1}^*)\, \mu_t(h_t)
```

### Verification

The [tests](tests/test_inference.py) enumerate every hidden sequence of small random models and compare each query with the exact sum or maximum. They also check the code against pgmpy's own inference, with different root nodes, and on a chain of 1,500 steps whose evidence is too small for double precision. A separate NumPy version of forward-backward and Viterbi ([`reference.py`](hmmfg/reference.py)) agrees with the factor-graph code to within $10^{-12}$ in the experiments below, and runs the larger ones.

## Results

**All results are measured on synthetic data** produced by the generators in this repository. Parameters are estimated by counting on training sequences. The metrics are in [`results/metrics.json`](results/metrics.json).

### Robot localisation

The robot tries a random direction at every step over 12 free squares of a 4 x 4 grid. It senses only the colour of its square, correctly 90% of the time, and several squares share each colour. The table uses 200 training walks and 200 test walks of 200 steps.

| Estimate | Correct positions | Moves that are impossible |
|---|---:|---:|
| Current colour only | 29.1% | 47.4% |
| Filtering | 71.2% | 12.0% |
| Smoothing | **80.4%** | 1.7% |
| MAP sequence (Viterbi) | 79.1% | **0.0%** |

Smoothing and MAP answer different questions. Smoothing picks the most probable square at each step, which maximises the expected number of correct positions, but the picks can form a path that goes through a wall. The MAP sequence is the most probable complete path, so it is always possible.

![Correct positions at each step for smoothing, filtering and colour only](assets/robot_accuracy.png)

### Typo correction

The hidden state is the intended letter and the symbol is the typed one. No word list is used, only which letters follow each other and which keys get confused. The text is the prose of Python's built-in help (144,578 characters for training and 19,999 for testing). Each letter is replaced by a neighbouring key with a fixed probability. Values are means over five random draws of the typos.

| Typo probability | Wrong letters as typed | After correction | Typos fixed | Correct letters broken |
|---:|---:|---:|---:|---:|
| 5% | 5.1% | 3.5% | 40% | 0.5% |
| 10% | 10.3% | 6.8% | 43% | 1.0% |
| 20% | 20.2% | 13.6% | 43% | 2.6% |
| 30% | 30.0% | 19.3% | 46% | 4.3% |

![Wrong letters before and after correction for growing typo probabilities](assets/typo_correction.png)

Choosing each letter on its own, from the typed key and letter frequencies, hardly helps (10.1% wrong letters at a typo probability of 10%). Almost all of the gain comes from the transitions.

### Limitations

- Training and test data come from the same simulators, so the models match the data better than they would match a real sensor or a real typist.
- The help text is technical and repetitive, and 83% of the distinct test words also occur in the training text. Other text would give different numbers.
- A first-order chain sees only adjacent letters. It turns *thr* into *the*, but *introduxtion* becomes *introdustion*.
- Typos are substitutions only. Missing or extra letters would need a different model.

## Repository structure

```
hmmfg/        package
  model.py                HMM, estimation by counting, conversion to a factor graph
  belief_propagation.py   sum-product on any tree-structured factor graph
  queries.py              filtering, prediction, smoothing, evidence
  max_product.py          MAP sequence
  reference.py            NumPy forward-backward and Viterbi
  robot.py, typos.py      synthetic data
  experiments.py, plots.py
notebooks/    walk-through with outputs
scripts/      experiments that write results/metrics.json
results/      metrics
tests/        comparison with brute-force enumeration
assets/       figures used in this README
```

## Getting started

```bash
pip install -r requirements.txt
pip install -e .
pytest
python scripts/run_experiments.py
```

No downloads are needed. The help text depends on the Python version, so the typo results can change slightly; the ones above use Python 3.12.

```python
import numpy as np
from hmmfg import HMM, filtering, map_sequence

weather = HMM(
    states=["sun", "rain"], symbols=["dry", "umbrella"],
    prior=np.array([0.6, 0.4]),
    transition=np.array([[0.8, 0.2], [0.4, 0.6]]),
    emission=np.array([[0.9, 0.1], [0.2, 0.8]]),
)
filtering(weather, ["dry", "umbrella", "umbrella"])     # p(h_3 | v_1, v_2, v_3)
map_sequence(weather, ["dry", "umbrella", "umbrella"])  # best path and its log-probability
```

## Tech stack

Python, NumPy, pgmpy, Matplotlib, pytest, Jupyter.

## Acknowledgements

Built in a team of two. The factor-graph construction, the parameter estimation and the outlines of the message-passing classes derive from supplied template code, and the two applications are adapted from a public Viterbi problem by Princeton.

## References

- L. R. Rabiner. *A tutorial on hidden Markov models and selected applications in speech recognition.* Proceedings of the IEEE, 1989.
- F. R. Kschischang, B. J. Frey, H.-A. Loeliger. *Factor graphs and the sum-product algorithm.* IEEE Transactions on Information Theory, 2001.
- A. J. Viterbi. *Error bounds for convolutional codes and an asymptotically optimum decoding algorithm.* IEEE Transactions on Information Theory, 1967.
- A. Ankan, A. Panda. *pgmpy: Probabilistic Graphical Models using Python.* SciPy, 2015.
