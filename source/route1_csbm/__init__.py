"""Route 1: distributional CSBM membership-inference experiments.

The package deliberately separates the graph world, membership sampling,
training representation, query representation, and attacker observation.
"""

from .types import GraphData, MembershipDesign, RidgeFit

__all__ = ["GraphData", "MembershipDesign", "RidgeFit"]

