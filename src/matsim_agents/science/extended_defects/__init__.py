"""Extended defects: surfaces, stacking faults, prismatic dislocation loops, grain boundaries.

Structure builders and energy definitions are backend-free; energies and relaxations are
injected callables, as in :mod:`matsim_agents.science.properties.elasticity`. ``sinks`` turns
microstructure (dislocation density, loops, cavities, grain size, foil thickness) into
mean-field sink strengths for :mod:`matsim_agents.science.kinetics.cluster_dynamics`.
"""
