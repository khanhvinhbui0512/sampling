"""Timing and cost accounting shared by sampling, training and reporting."""

import math
import time

import torch


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def clock(device):
    synchronize(device)
    return time.perf_counter()


class RewardCost:
    def __init__(self):
        self.calls = 0
        self.states = 0
        self.extra_rows = 0
        self.reused_rows = 0
        self.shared_rows = 0
        self.wall_seconds = 0.0
        self.call_log = []

    def record(self, scores, extra, reused, seconds, move, children):
        self.calls += 1
        self.states += len(scores)
        self.extra_rows += extra
        self.reused_rows += reused
        self.wall_seconds += seconds
        self.call_log.append(dict(states=len(scores), extra=extra, reused=reused, seconds=round(seconds, 6),
                                  scores=scores, move=move, children=children))

    def report(self, reference):
        shared_seconds = self.shared_rows * reference["shared_seconds_per_row"]
        seconds = self.wall_seconds + shared_seconds
        return dict(rm_calls=self.calls, rm_states=self.states, rm_extra_forward_rows=self.extra_rows,
                    rm_reused_forward_rows=self.reused_rows, rm_shared_forward_rows=self.shared_rows,
                    rm_call_wall_seconds=self.wall_seconds, rm_shared_forward_seconds=shared_seconds,
                    rm_wall_seconds=seconds, rm_nfe_equivalents=seconds / reference["seconds_per_nfe"],
                    rm_call_log=self.call_log)


def total_cost(model_nfe, rm_nfe_equivalents, training_nfe_equivalents, questions):
    if (questions < 1 or any(not math.isfinite(value) or value < 0 for value in
                            (model_nfe, rm_nfe_equivalents, training_nfe_equivalents))):
        raise ValueError("Invalid measured compute or cohort size.")
    return model_nfe + rm_nfe_equivalents + training_nfe_equivalents / questions
