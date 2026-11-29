"""Intrinsic dimension of a set of points. YOUR job: fill in twonn().

twonn(points) takes an array of shape (N, D): N points, each with D numbers.
It returns one number: the estimated intrinsic dimension.

The idea (we go through it together):
  - For every point find its nearest neighbor (distance r1) and second nearest neighbor (distance r2).
  - The ratio mu = r2 / r1 has a distribution that depends ONLY on the intrinsic dimension d,
    not on how densely the points are packed:  P(mu <= x) = 1 - x**(-d).
  - Use that to get d from the N ratios.
Things to think about: identical points (what is r1 then?), how to find the two nearest neighbors
of every point, and what to do with the N ratios to get a single d.
"""
import numpy as np


def twonn(points):
    raise NotImplementedError("write this one yourself")
