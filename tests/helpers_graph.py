"""Test adapters for the calculator graph-builder boundary."""

from types import SimpleNamespace


def fake_graph_builder(graph_factory):
    class FakeGraphBuilder(SimpleNamespace):
        def __init__(self, radius, max_neighbours, device, skin):
            super().__init__(
                radius=radius,
                max_neighbours=max_neighbours,
                device=device,
                skin=skin,
            )

        def __call__(self, atoms, graph_attr, *, magmom=None):
            return graph_factory(atoms, graph_attr, self.radius, self.max_neighbours, magmom=magmom)

    return FakeGraphBuilder
