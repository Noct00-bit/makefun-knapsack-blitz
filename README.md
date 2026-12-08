# 0/1 Knapsack Blitz solver

Exact Python 3.13 solver for the make.fun bounty
`u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313`.

`main.py` reads the batch from the only file in `/input` (`<id>.in`) and
writes one answer per case to `/output/<id>.out`. Per case it picks the
cheapest exact method under the case's bound: all items fit, a DP over
capacities, a DP over values (both grouped, with divide-and-conquer
optimization for repeated weights/values), a Pareto frontier with a
fallback guard, or meet-in-the-middle for small item counts.
