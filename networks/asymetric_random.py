from flow.networks import Network


class AsymmetricRandomNetwork(Network):
    """
    Intersection network with uniform turn intentions.

    Each vehicle picks left, straight, or right with probability 1/3 on every
    incoming edge.

    E#R-X means Edge # starting from Right side edge to intersection X.
    E#X-R means Edge # starting from intersection X to Right side edge.
    L=Left side edge, T=Top side edge, D=Down side edge.
    """

    def specify_routes(self, net_params):
        p = 1.0 / 3.0
        return {
            "E#T-X": [
                (["E#T-X", "E#X-D"], p),
                (["E#T-X", "E#X-L"], p),
                (["E#T-X", "E#X-R"], p),
            ],
            "E#D-X": [
                (["E#D-X", "E#X-T"], p),
                (["E#D-X", "E#X-R"], p),
                (["E#D-X", "E#X-L"], p),
            ],
            "E#L-X": [
                (["E#L-X", "E#X-R"], p),
                (["E#L-X", "E#X-D"], p),
                (["E#L-X", "E#X-T"], p),
            ],
            "E#R-X": [
                (["E#R-X", "E#X-L"], p),
                (["E#R-X", "E#X-T"], p),
                (["E#R-X", "E#X-D"], p),
            ],
        }
