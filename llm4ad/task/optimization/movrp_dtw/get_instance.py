"""
get_instance.py
===============
Load problem instances from VRPR dataset CSV files.

CSV format (same as vrpr/datasets/100/):
    x, y, demand, open, close, servicetime, drone_serve, time

Row 0 = Depot, rows 1..N = customers.

Problem constants (from vrpr/src/main.rs: Problem::load(..., 1.0, 1300.0, 10)):
    truck_speed    = 1.0
    truck_capacity = 1300.0
    num_trucks     = 10
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import List, Tuple

__all__ = ["ProblemInstance", "GetData"]

# ── Problem constants (matching vrpr/src/main.rs) ───────────────────────────
TRUCK_SPEED: float = 1.0
TRUCK_CAPACITY: float = 1300.0
NUM_TRUCKS: int = 10


@dataclass
class Customer:
    idx: int       # 0-indexed among customers only (depot excluded)
    x: float
    y: float
    demand: float
    open: float    # earliest service time
    close: float   # latest service time (hard deadline)
    service_time: float
    arrival_time: float  # time when the order dynamically arrives


@dataclass
class Depot:
    x: float
    y: float
    open: float
    close: float   # planning horizon


@dataclass
class ProblemInstance:
    """A single VRP problem instance loaded from one CSV file."""
    name: str
    depot: Depot
    customers: List[Customer]
    truck_speed: float
    truck_capacity: float
    num_trucks: int

    @property
    def num_customers(self) -> int:
        return len(self.customers)

    @property
    def total_demand(self) -> float:
        return sum(c.demand for c in self.customers)

    def max_possible_distance(self) -> float:
        """Upper bound on total distance: all trucks driving at full speed for the entire horizon.

        Mirrors VRPR normalization: total_dist = truck_speed * depot.close * num_trucks
        """
        return self.truck_speed * self.depot.close * self.num_trucks

    def to_dict(self) -> dict:
        """Convert to a plain dict for passing into LLM-generated functions."""
        return {
            "name": self.name,
            "num_customers": self.num_customers,
            "num_vehicles": self.num_trucks,
            "capacity": self.truck_capacity,
            "speed": self.truck_speed,
            "depot_close": self.depot.close,
            "depot": (self.depot.x, self.depot.y),
            # Per-customer lists (0-indexed, depot excluded)
            "coords": [(c.x, c.y) for c in self.customers],
            "demands": [c.demand for c in self.customers],
            "time_windows": [(c.open, c.close) for c in self.customers],
            "arrival_times": [c.arrival_time for c in self.customers],
            "service_times": [c.service_time for c in self.customers],
            "max_distance": self.max_possible_distance(),
        }


def _load_csv(path: str) -> ProblemInstance:
    """Parse a single VRPR-format CSV file into a ProblemInstance."""
    name = os.path.splitext(os.path.basename(path))[0]
    rows: List[List[float]] = []

    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # skip header: x,y,demand,open,close,servicetime,drone_serve,time
        for line in reader:
            if not any(line):
                continue
            rows.append([float(v) for v in line])

    if not rows:
        raise ValueError(f"Empty CSV file: {path}")

    # Row 0 = depot
    d = rows[0]
    depot = Depot(x=d[0], y=d[1], open=d[3], close=d[4])

    customers: List[Customer] = []
    for idx, r in enumerate(rows[1:]):
        customers.append(
            Customer(
                idx=idx,
                x=r[0],
                y=r[1],
                demand=r[2],
                open=r[3],
                close=r[4],
                service_time=r[5],
                arrival_time=r[7],
            )
        )

    return ProblemInstance(
        name=name,
        depot=depot,
        customers=customers,
        truck_speed=TRUCK_SPEED,
        truck_capacity=TRUCK_CAPACITY,
        num_trucks=NUM_TRUCKS,
    )


class GetData:
    """Load VRPR dataset CSV files and return ProblemInstance objects.

    Parameters
    ----------
    data_dir : str
        Directory containing the CSV files (e.g. vrpr/datasets/100/).
    max_instances : int | None
        If set, load at most this many files (useful for quick debugging).
    file_filter : str | None
        If set, only load files whose names start with this prefix
        (e.g. 'h100r' to load only random-type instances).
    """

    def __init__(
        self,
        data_dir: str,
        max_instances: int | None = None,
        file_filter: str | None = None,
    ):
        self.data_dir = data_dir
        self.max_instances = max_instances
        self.file_filter = file_filter

    def generate_instances(self) -> List[ProblemInstance]:
        """Return a list of ProblemInstance loaded from CSV files."""
        csv_files = sorted(
            f for f in os.listdir(self.data_dir) if f.endswith(".csv")
        )
        if self.file_filter:
            csv_files = [f for f in csv_files if f.startswith(self.file_filter)]
        if self.max_instances is not None:
            csv_files = csv_files[: self.max_instances]

        instances: List[ProblemInstance] = []
        for fname in csv_files:
            path = os.path.join(self.data_dir, fname)
            try:
                instances.append(_load_csv(path))
            except Exception as e:
                import logging
                logging.getLogger("MPaGE.GetData").warning(
                    f"Skipping {fname}: {e}"
                )

        if not instances:
            raise RuntimeError(f"No CSV files loaded from {self.data_dir}")

        return instances
