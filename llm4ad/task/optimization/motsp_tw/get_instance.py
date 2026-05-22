import numpy as np


class GetData:
    def __init__(self, n_instance: int, n_cities: int):
        self.n_instance = n_instance
        self.n_cities = n_cities

    def generate_instances(self):
        """Generate MOTSP-TW instances with *tight* time windows.

        Tight windows create a genuine conflict between the two objectives:
          e1 = total travel distance + late-arrival penalty
          e2 = total waiting time (time spent waiting for a window to open)

        With tight windows:
          - A tour that follows the "seed" route closely arrives on time
            (neither waiting nor late), but may be long.
          - A shorter tour arrives at nodes early → accumulates waiting time
            (bad for e2) or late → incurs penalty (bad for e1).
          - No single tour can simultaneously minimise both objectives.

        Returns a list of tuples:
            (coords, time_windows, service_times, distance_matrix, travel_time_matrix)
        where:
            coords              – (N, 2) node coordinates in [0, 1]
            time_windows        – (N, 2) [earliest, latest] for each node
            service_times       – (N,) service duration at each node
            distance_matrix     – (N, N) Euclidean distances
            travel_time_matrix  – (N, N) travel times (= distances / speed, speed=1)
        """
        np.random.seed(2025)
        instance_data = []

        for _ in range(self.n_instance):
            coords = np.random.rand(self.n_cities, 2)   # coordinates in [0, 1]

            distance_matrix = np.linalg.norm(
                coords[:, np.newaxis] - coords[np.newaxis, :], axis=2
            )
            travel_time_matrix = distance_matrix.copy()  # speed = 1

            # Build a reference arrival schedule along a random feasible tour
            # so that at least one tour exists with zero lateness.
            perm    = np.random.permutation(self.n_cities)
            arrival = np.zeros(self.n_cities)
            for idx in range(len(perm)):
                if idx == 0:
                    arrival[perm[0]] = 0.0
                else:
                    arrival[perm[idx]] = (
                        arrival[perm[idx - 1]]
                        + travel_time_matrix[perm[idx - 1], perm[idx]]
                    )

            service_times = np.random.uniform(0.01, 0.05, self.n_cities)

            # Tight time windows: slack in [0.2, 0.6]
            # With typical inter-node distances ~0.3–0.5 for 25 nodes in [0,1]²,
            # a slack of 0.2–0.6 means any tour that deviates from the seed
            # order will either arrive early (wait) or late (penalty on e1).
            slack = np.random.uniform(0.2, 0.6, self.n_cities)
            early = np.maximum(0.0, arrival - slack)
            late  = arrival + slack
            time_windows = np.stack([early, late], axis=1)

            instance_data.append(
                (coords, time_windows, service_times,
                 distance_matrix, travel_time_matrix)
            )

        return instance_data