/**
 * semo_core.cpp
 * =============
 * C++ hot-path kernel for the MOTSP-TW SEMO inner loop.
 *
 * Exposes a flat C API consumed by semo_bridge.py via ctypes.
 *
 * Objectives (both minimised):
 *   e1 = total_travel_distance + penalty_weight * late_penalty
 *   e2 = total_waiting_time   (sum of time spent waiting for windows to open)
 *
 * Conflict: arriving early increases e2; arriving late (or taking long
 * detours) increases e1. This creates a genuine Pareto trade-off.
 *
 * Build:
 *   g++ -O3 -march=native -shared -fPIC -o libsemo.so semo_core.cpp
 */

#include <cmath>
#include <cstdlib>
#include <algorithm>

extern "C" {

/**
 * tour_cost
 * ---------
 * Compute the two objectives for a given tour.
 *
 * Parameters (all arrays in row-major / C order):
 *   tour            : [n]     int32  — node visit order (permutation 0..n-1)
 *   n               :         int    — number of nodes
 *   dist_matrix     : [n*n]   double — Euclidean distances
 *   travel_matrix   : [n*n]   double — travel times (= distances here, speed=1)
 *   time_windows    : [n*2]   double — [earliest, latest] per node
 *   service_times   : [n]     double — service duration per node
 *   penalty_weight  :         double — multiplier for late-arrival penalty on e1
 *   out_distance    :         double* — OUTPUT: e1 = distance + penalty
 *   out_waiting_time:         double* — OUTPUT: e2 = total waiting time
 */
void tour_cost(
    const int*    tour,
    int           n,
    const double* dist_matrix,
    const double* travel_matrix,
    const double* time_windows,
    const double* service_times,
    double        penalty_weight,
    double*       out_distance,
    double*       out_waiting_time)
{
    double total_distance    = 0.0;
    double total_late_penalty = 0.0;
    double total_waiting_time = 0.0;
    double current_time      = 0.0;

    for (int step = 0; step < n; ++step) {
        int node = tour[step];

        if (step > 0) {
            int prev = tour[step - 1];
            total_distance += dist_matrix[prev * n + node];
            current_time   += travel_matrix[prev * n + node];
        }

        double earliest = time_windows[node * 2];
        double latest   = time_windows[node * 2 + 1];

        /* Arrive early → accumulate waiting time, advance clock */
        if (current_time < earliest) {
            total_waiting_time += earliest - current_time;
            current_time        = earliest;
        }

        /* Arrive late → soft penalty charged to distance objective */
        if (current_time > latest) {
            total_late_penalty += current_time - latest;
        }

        current_time += service_times[node];
    }

    /* Close the tour: return to depot (first node) */
    int last  = tour[n - 1];
    int first = tour[0];
    total_distance += dist_matrix[last * n + first];

    *out_distance     = total_distance + penalty_weight * total_late_penalty;
    *out_waiting_time = total_waiting_time;
}


/**
 * dominates
 * ---------
 * Returns 1 if objective vector `a` Pareto-dominates `b` (minimisation).
 * Returns 0 otherwise.
 *
 * Pareto dominance: a dominates b iff
 *   ∀i: a[i] <= b[i]   AND   ∃i: a[i] < b[i]
 */
int dominates(const double* a, const double* b, int n_obj)
{
    int has_strict = 0;
    for (int i = 0; i < n_obj; ++i) {
        if (a[i] > b[i]) return 0;   /* a is worse on dimension i → no dominance */
        if (a[i] < b[i]) has_strict = 1;
    }
    return has_strict;
}


/**
 * equal_objectives
 * ----------------
 * Returns 1 if two objective vectors are identical within a small epsilon.
 * Used to avoid adding duplicate entries to the archive.
 */
int equal_objectives(const double* a, const double* b, int n_obj)
{
    static const double EPS = 1e-10;
    for (int i = 0; i < n_obj; ++i) {
        if (std::abs(a[i] - b[i]) > EPS) return 0;
    }
    return 1;
}

} /* extern "C" */
