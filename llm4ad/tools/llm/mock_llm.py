from __future__ import annotations
import json
from typing import Any
from ...base import LLM

class MockDeepSeekLLM(LLM):
    def __init__(self, *args, **kwargs):
        super().__init__(**kwargs)
        self.count = 0

    def draw_sample(self, prompt: str | Any, *args, **kwargs) -> str:
        self.count += 1
        return f'''{{
This is a mock heuristic description for iteration {self.count}.
}}
```python
import numpy as np
from typing import List, Tuple

def select_neighbor(archive, coordinates, time_windows, service_times, distance_matrix, travel_time_matrix):
    # A simple mock heuristic that returns a random permitted tour
    N = len(coordinates)
    if not archive:
        tour = np.arange(N)
        np.random.shuffle(tour[1:])
        return tour
    
    # Just return a slightly shuffled version of the first archive solution
    parent_tour = archive[0][0].copy()
    if N > 3:
        i, j = np.random.choice(range(1, N-1), 2, replace=False)
        parent_tour[i], parent_tour[j] = parent_tour[j], parent_tour[i]
    return parent_tour
```
'''

class MockDeepSeekClusterLLM(LLM):
    def __init__(self, *args, **kwargs):
        super().__init__(**kwargs)

    def draw_sample(self, prompt: str | Any, *args, **kwargs) -> list:
        # Mock clustering: put all indices in one cluster or pairs
        # The prompt usually contains something like "indivs: [0, 1, 2]"
        # We'll just return a simple cluster
        return [[0, 1], [2]]
