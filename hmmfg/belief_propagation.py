"""Sum-product belief propagation on a tree-structured pgmpy factor graph."""

from collections import defaultdict

import numpy as np
from pgmpy.factors.discrete import DiscreteFactor


class BeliefPropagation:
    """Exact marginals and evidence by one inward and one outward pass of messages.

    Every message is rescaled to sum to one so that long chains do not underflow. The
    scales of the inward pass are kept, because their product with the mass of the root
    belief is the probability of the evidence.
    """

    def __init__(self, factor_graph):
        factor_graph.check_model()
        self.model_factors = list(factor_graph.factors)
        self.state_names = {}
        for factor in self.model_factors:
            self.state_names.update(factor.state_names)

    def run(self, evidence=None, root=None):
        """Clamp ``evidence`` (variable -> state) and pass all messages."""
        self._factors = self.model_factors + self._evidence_factors(evidence or {})
        self._factors_of = defaultdict(list)
        for i, factor in enumerate(self._factors):
            for variable in factor.variables:
                self._factors_of[variable].append(i)

        root = root or next(iter(self.state_names))
        schedule = self._edges_from(root)
        self._messages = {}  # (sender, receiver) -> factor over one variable
        log_scale = 0.0
        for parent, child in reversed(schedule):  # collect: leaves to root
            log_scale += self._send(child, parent)
        for parent, child in schedule:  # distribute: root to leaves
            self._send(parent, child)

        mass = self._incoming_product(root).values.sum()
        self.log_evidence = log_scale + _log(mass)
        return self

    def marginal(self, variable):
        """p(variable | evidence) as an array, in the order of the variable's states."""
        if self.log_evidence == -np.inf:
            raise ValueError("the evidence has probability zero under the model")
        belief = self._incoming_product(variable).values
        return belief / belief.sum()

    def _evidence_factors(self, evidence):
        """One indicator factor per observed variable."""
        factors = []
        for variable, state in evidence.items():
            names = self.state_names[variable]
            values = np.zeros(len(names))
            values[list(names).index(state)] = 1.0
            factors.append(DiscreteFactor([variable], [len(names)], values,
                                          state_names={variable: names}))
        return factors

    def _edges_from(self, root):
        """(parent, child) edges in breadth-first order. Variables are str, factors int."""
        edges, queue, seen = [], [root], {root}
        for node in queue:
            is_variable = isinstance(node, str)
            for child in self._factors_of[node] if is_variable else self._factors[node].variables:
                if child not in seen:
                    seen.add(child)
                    edges.append((node, child))
                    queue.append(child)
        if len(seen) != len(self._factors) + len(self._factors_of):
            raise ValueError("the factor graph is not connected")
        if len(edges) != sum(len(f.variables) for f in self._factors):
            raise ValueError("the factor graph has a loop")
        return edges

    def _incoming_product(self, variable, skip=None):
        """Product of the messages into a variable, except the one from factor ``skip``."""
        names = self.state_names[variable]
        product = DiscreteFactor([variable], [len(names)], np.ones(len(names)),
                                 state_names={variable: names})
        for i in self._factors_of[variable]:
            if i != skip:
                product = product * self._messages[i, variable]
        return product

    def _factor_to_variable(self, i, variable):
        message = self._factors[i].copy()
        others = [v for v in message.variables if v != variable]
        for other in others:
            message = message * self._messages[other, i]
        return message.marginalize(others, inplace=False) if others else message

    def _send(self, sender, receiver):
        """Compute and store one normalised message; return the log of its scale."""
        if isinstance(sender, str):
            message = self._incoming_product(sender, skip=receiver)
        else:
            message = self._factor_to_variable(sender, receiver)
        total = message.values.sum()
        if total > 0:
            message.values = message.values / total
        self._messages[sender, receiver] = message
        return _log(total)


def _log(x):
    return float(np.log(x)) if x > 0 else -np.inf
