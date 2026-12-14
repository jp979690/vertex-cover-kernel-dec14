#!/usr/bin/env python3
"""Exact minimum vertex cover for batches of small undirected graphs.

Revised after brute-force cross-checks on random small graphs.

Branch and bound on bitmask adjacency: pick the highest-degree
vertex v; either v is in the cover, or every neighbour of v is.
A greedy maximal matching gives a lower bound (each matched edge
needs its own cover vertex), and a greedy cover gives the first
upper bound, so most branches die immediately. Degree-1 vertices
are folded away first: some minimum cover always contains the
neighbour of a leaf, never the leaf itself.

Reads the batch from the only file in /input and writes answers to
/output/<id>.out; with no /input file it reads stdin and prints,
which is how the public sample is checked.
"""

import glob
import os
import sys

sys.setrecursionlimit(10000)  # branching depth stays far below this


def matching_bound(adj, alive):
    """Size of a greedy maximal matching among alive vertices."""
    used = 0
    count = 0
    rest = alive
    while rest:
        low = rest & -rest
        v = low.bit_length() - 1
        rest ^= low
        partners = adj[v] & alive & ~used & ~low
        if partners:
            u_low = partners & -partners
            used |= low | u_low
            count += 1
    return count


def greedy_cover(adj, alive):
    """A quick maximal-matching cover: both ends of each matched edge."""
    used = 0
    cover = 0
    rest = alive
    while rest:
        low = rest & -rest
        v = low.bit_length() - 1
        rest ^= low
        partners = adj[v] & alive & ~used & ~low
        if partners:
            u_low = partners & -partners
            used |= low | u_low
            cover |= low | u_low
    return bin(cover).count("1")


def solve_one(adj, n):
    alive = (1 << n) - 1
    best = [greedy_cover(adj, alive)]

    def search(alive, taken):
        # Fold leaves and drop isolated vertices until stable.
        while True:
            rest = alive
            changed = False
            while rest:
                low = rest & -rest
                v = low.bit_length() - 1
                rest ^= low
                if not low & alive:
                    continue  # already folded away in this pass
                neighbours = adj[v] & alive
                degree = bin(neighbours).count("1")
                if degree == 0:
                    alive ^= low
                    changed = True
                elif degree == 1:
                    # Take the leaf's only neighbour, drop both.
                    taken += 1
                    alive &= ~low & ~neighbours
                    changed = True
            if not changed:
                break
        if not alive:
            if taken < best[0]:
                best[0] = taken
            return
        if taken + matching_bound(adj, alive) >= best[0]:
            return
        # Branch on the highest-degree vertex.
        pick, pick_degree, pick_neighbours = -1, -1, 0
        rest = alive
        while rest:
            low = rest & -rest
            v = low.bit_length() - 1
            rest ^= low
            neighbours = adj[v] & alive
            degree = bin(neighbours).count("1")
            if degree > pick_degree:
                pick, pick_degree, pick_neighbours = v, degree, neighbours
        # Branch 1: pick is in the cover.
        search(alive & ~(1 << pick), taken + 1)
        # Branch 2: pick is out, so all its neighbours are in.
        search(alive & ~(1 << pick) & ~pick_neighbours,
               taken + pick_degree)

    search(alive, 0)
    return best[0]


def solve_batch(text):
    numbers = list(map(int, text.split()))
    if not numbers:
        return []
    pos = 1
    answers = []
    for _ in range(numbers[0]):
        n, m = numbers[pos], numbers[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u, v = numbers[pos], numbers[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        answers.append(str(solve_one(adj, n)))
    return answers


def main():
    inputs = sorted(glob.glob("/input/*.in"))
    if inputs:
        with open(inputs[0], encoding="utf-8") as handle:
            answers = solve_batch(handle.read())
        os.makedirs("/output", exist_ok=True)
        stem = os.path.splitext(os.path.basename(inputs[0]))[0]
        with open(f"/output/{stem}.out", "w", encoding="utf-8") as handle:
            handle.write("\n".join(answers) + "\n")
    else:
        sys.stdout.write("\n".join(solve_batch(sys.stdin.read())) + "\n")


if __name__ == "__main__":
    main()
