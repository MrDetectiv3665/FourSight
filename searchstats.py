from dataclasses import dataclass


@dataclass
class SearchStats:

    nodes: int = 0

    evaluations: int = 0

    tt_hits: int = 0

    tt_stores: int = 0

    max_depth: int = 0
    search_rounds: int = 0

    pruned: int = 0       # moves left out as obvious blunders
