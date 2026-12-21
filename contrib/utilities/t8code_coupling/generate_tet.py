"""Child tables between t8code tetrahedron trees and deal.II master's
refinement of tetrahedra (the child tables of
ReferenceCell::new_isotropic_child_cell_vertices()).

A state (t, p) is a t8code tetrahedron type t together with a vertex
permutation p: vertex i of the deal.II cell lies on vertex p[i] of the t8code
element. The trees are left-handed as t8code expects (deal.II vertices 1 and 3
swapped, see tree_vertex_to_dealii in t8code_wrappers.cc), so the root state
is (0, (0, 3, 2, 1)).

t8code (Bey) cuts the inner octahedron along the line between the midpoints
of its edges (0,2) and (1,3). deal.II offers the three lines (6,8), (5,7) and
(4,9) (IsotropicRefinementChoice::cut_tet_68, cut_tet_57, cut_tet_49), so
every state has exactly one choice whose line is t8code's. Starting from the
root state, the states reachable by refinement are numbered in the order in
which they are found (breadth first).
"""
from fractions import Fraction as Q
from itertools import permutations
from collections import deque

EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))

# deal.II master, reference_cell.h, new_isotropic_child_cell_vertices()
# key: IsotropicRefinementChoice value
SCHEMES = {
    1: (  # cut_tet_68
        (0, 4, 6, 7), (4, 1, 5, 8), (6, 5, 2, 9), (7, 8, 9, 3),
        (5, 6, 4, 8), (7, 8, 4, 6), (9, 7, 6, 8), (8, 9, 5, 6)),
    2: (  # cut_tet_57
        (0, 4, 6, 7), (4, 1, 5, 8), (6, 5, 2, 9), (7, 8, 9, 3),
        (5, 6, 4, 7), (7, 8, 4, 5), (9, 7, 6, 5), (8, 9, 5, 7)),
    3: (  # cut_tet_49
        (0, 4, 6, 7), (4, 1, 5, 8), (6, 5, 2, 9), (7, 8, 9, 3),
        (5, 6, 4, 9), (7, 8, 4, 9), (9, 7, 6, 4), (8, 9, 5, 4)),
}
CHOICE_NAME = {1: "cut_tet_68", 2: "cut_tet_57", 3: "cut_tet_49"}
# the deal.II edges (as vertex pairs) whose midpoints the choice connects
CHOICE_EDGES = {1: ({0, 2}, {1, 3}), 2: ({1, 2}, {0, 3}), 3: ({0, 1}, {2, 3})}

ILOC_TO_CHILDTYPE = (
    (0, 0, 1, 5, 0, 2, 6, 0),
    (1, 0, 1, 2, 1, 5, 7, 1),
    (2, 2, 6, 7, 0, 1, 2, 2),
    (-1,) * 8,
    (-1,) * 8,
    (5, 5, 6, 7, 0, 1, 5, 5),
    (6, 0, 2, 6, 5, 6, 7, 6),
    (7, 1, 5, 7, 2, 6, 7, 7),
)
ILOC_TO_CHILDCUBEID = (
    (0, 1, 1, 1, 3, 3, 3, 7),
    (0, 2, 2, 2, 3, 3, 3, 7),
    (0, 1, 1, 1, 5, 5, 5, 7),
    (-1,) * 8,
    (-1,) * 8,
    (0, 2, 2, 2, 6, 6, 6, 7),
    (0, 4, 4, 4, 5, 5, 5, 7),
    (0, 4, 4, 4, 6, 6, 6, 7),
)
TYPE_VERTICES = {
    0: ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
    1: ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
    2: ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
    5: ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
    6: ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
    7: ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
}


def det6(v):
    a, b, c, d = v
    u = tuple(b[i] - a[i] for i in range(3))
    x = tuple(c[i] - a[i] for i in range(3))
    y = tuple(d[i] - a[i] for i in range(3))
    return (u[0] * (x[1] * y[2] - x[2] * y[1])
            - u[1] * (x[0] * y[2] - x[2] * y[0])
            + u[2] * (x[0] * y[1] - x[1] * y[0]))


def positive(t, p):
    return det6(tuple(TYPE_VERTICES[t][p[i]] for i in range(4))) < 0


def choice(state):
    t, p = state
    pair = {i for i in range(4) if p[i] in (0, 2)}
    for c, edges in CHOICE_EDGES.items():
        if pair in edges:
            return c
    raise AssertionError(state)


def midpoint(a, b):
    return tuple((x + y) / 2 for x, y in zip(a, b))


def origin(cid):
    return (cid & 1, (cid >> 1) & 1, (cid >> 2) & 1)


def t8_child(t, i):
    ct = ILOC_TO_CHILDTYPE[t][i]
    o = origin(ILOC_TO_CHILDCUBEID[t][i])
    return tuple(tuple(Q(o[d] + v[d], 2) for d in range(3))
                 for v in TYPE_VERTICES[ct])


def deal_nodes(t, p):
    pv = [tuple(map(Q, TYPE_VERTICES[t][p[i]])) for i in range(4)]
    return tuple(pv + [midpoint(pv[a], pv[b]) for a, b in EDGES])


def transition(state):
    t, p = state
    nodes = deal_nodes(t, p)
    tc = tuple(t8_child(t, i) for i in range(8))
    order, children = [], []
    for child in SCHEMES[choice(state)]:
        dv = tuple(nodes[j] for j in child)
        matches = [i for i, tv in enumerate(tc) if frozenset(dv) == frozenset(tv)]
        assert len(matches) == 1
        i = matches[0]
        ct = ILOC_TO_CHILDTYPE[t][i]
        cp = tuple(tc[i].index(v) for v in dv)
        assert positive(ct, cp), (state, child)
        order.append(i)
        children.append((ct, cp))
    return order, children


def invert(p):
    q = [0] * len(p)
    for i, j in enumerate(p):
        q[j] = i
    return tuple(q)


def generate():
    root = (0, (0, 3, 2, 1))
    states, ids = [root], {root: 0}
    queue = deque([root])
    trans = {}
    while queue:
        s = queue.popleft()
        order, children = transition(s)
        for c in children:
            if c not in ids:
                ids[c] = len(states)
                states.append(c)
                queue.append(c)
        trans[s] = (order, children)
    orders = [invert(trans[s][0]) for s in states]
    types = [tuple(ids[c] for c in trans[s][1]) for s in states]
    choices = [choice(s) for s in states]
    return states, orders, types, choices


def cpp2(name, a):
    return (f"const ::dealii::ndarray<unsigned int, {len(a)}, 8> {name} = {{{{\n"
            + ",\n".join("  {{" + ", ".join(map(str, r)) + "}}" for r in a)
            + "\n}};")


def main():
    states, orders, types, choices = generate()
    print(f"// {len(states)} states (t8 type, deal.II vertex i on t8 vertex p[i]):")
    for i, (s, c) in enumerate(zip(states, choices)):
        print(f"//   {i}: {s}, {CHOICE_NAME[c]}")
    print(cpp2("tet_perms_t8_to_dealii", orders))
    print(cpp2("tet_child_types", types))
    print("const std::array<IsotropicRefinementChoice, %d> tet_refine_choices = {{" % len(states))
    print(",\n".join("  IsotropicRefinementChoice::" + CHOICE_NAME[c] for c in choices))
    print("}};")


if __name__ == "__main__":
    main()
