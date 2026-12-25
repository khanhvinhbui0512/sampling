"""Online completion verifier for MDM-VGB.

The exact GSM8K answer is available to this verifier at inference time. This
is an oracle-feedback experiment and must be reported separately from methods
that do not query the answer during sampling.
"""

from . import task


class RolloutVerifier:
    def __init__(self, rollouts=1, steps=16, temperature=0.7):
        self.rollouts = int(rollouts)
        self.steps = int(steps)
        self.temperature = float(temperature)
        if self.rollouts <= 0 or self.steps <= 0:
            raise ValueError("verifier rollouts and steps must be positive")
        self.num_state_evaluations = 0
        self.num_rollouts = 0
        self.num_model_nfe = 0
        self.cache = {}

    def values(self, examples, states, harness):
        values = []
        for example, state in zip(examples, states):
            key = (example["id"], tuple(int(x) for x in state))
            if key not in self.cache:
                successes = 0
                self.num_state_evaluations += 1
                for _ in range(self.rollouts):
                    completed, calls = harness.complete_from_state(
                        task.make_prompt(example), state, self.steps, self.temperature
                    )
                    self.num_model_nfe += calls
                    successes += int(task.reward(example, harness.decode_state(completed)))
                    self.num_rollouts += 1
                # A nonzero floor allows exploration after failed noisy rollouts.
                self.cache[key] = (successes + 0.5) / (self.rollouts + 1)
            values.append(self.cache[key])
        return values
