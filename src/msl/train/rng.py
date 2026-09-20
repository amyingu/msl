"""Audit-local RNG preservation avoiding unnecessary CUDA-generator resets."""
from contextlib import contextmanager
import random
import numpy as np
import torch


@contextmanager
def preserve_rng_state():
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


@contextmanager
def preserve_rng_if_changed():
    py_state = random.getstate()
    numpy_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(numpy_state)
        if not torch.equal(cpu_state, torch.get_rng_state()):
            torch.set_rng_state(cpu_state)
        for index, state in enumerate(cuda_states):
            if not torch.equal(state, torch.cuda.get_rng_state(index)):
                torch.cuda.set_rng_state(state, index)
