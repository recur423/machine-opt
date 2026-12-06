"""Order costly material-layout checks by accumulated differences from a frozen ranker."""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count


@dataclass
class RouteResult:
    route: tuple | None
    queries: list
    expanded: int
    largest_frontier: int
    budget_exhausted: bool = False


def discrepancy_search(start, end, ordered, admissible, *, strengths="ordinal", budget=None):
    """Search a layered state graph with cached layout labels and nonnegative rank costs."""
    if strengths not in ("ordinal", "binary"):
        raise ValueError(f"Unknown treatment of ranked alternatives: {strengths}.")
    if budget is not None and budget < 0:
        raise ValueError("The layout budget cannot be negative.")
    entry = count()
    frontier = [(0, 0, next(entry), start)]
    cost = {start: 0}
    predecessors = {start: None}
    tested = {start: True, end: True}
    queries = []
    expanded = 0
    largest = 1
    while frontier:
        charge, depth, _, node = heappop(frontier)
        if charge != cost[node]:
            continue
        if node not in tested:
            if budget is not None and len(queries) == budget:
                return RouteResult(None, queries, expanded, largest, budget_exhausted=True)
            tested[node] = bool(admissible(node))
            queries.append(node)
        if not tested[node]:
            continue
        if node == end:
            route = [end]
            while predecessors[route[-1]] is not None:
                route.append(predecessors[route[-1]])
            return RouteResult(tuple(reversed(route)), queries, expanded, largest)
        expanded += 1
        for rank, successor in enumerate(ordered(node)):
            extra = rank if strengths == "ordinal" else int(rank != 0)
            price = charge + extra
            if price < cost.get(successor, float("inf")):
                cost[successor] = price
                predecessors[successor] = node
                heappush(frontier, (price, depth - 1, next(entry), successor))
        largest = max(largest, len(frontier))
    return RouteResult(None, queries, expanded, largest)
