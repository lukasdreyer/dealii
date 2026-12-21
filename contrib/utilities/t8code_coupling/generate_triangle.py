"""Child order and child types between t8code triangles and deal.II triangles.

Like generate_prism.py: a state (t, p) is a t8code triangle type t together
with a vertex permutation p, where vertex i of the deal.II cell lies on vertex
p[i] of the t8code element. The trees are created with the deal.II vertices in
deal.II order, so the root state is (0, identity). The states reachable from
the root are numbered in the order in which they are found (breadth first).

The deal.II children are given by the nodes of the parent (vertices 0, 1, 2 and
the midpoints 3, 4, 5 of the lines 0, 1, 2) in the vertex order of
Triangulation::execute_refinement_isotropic() ("master"; "fork" is the order
with the rotated middle child of the fork of deal.II this coupling was
developed in).
"""
import sys
from fractions import Fraction as Q
from itertools import permutations
from collections import deque

# deal.II children by parent nodes: 0,1,2 vertices, 3 = mid(0,1), 4 = mid(1,2), 5 = mid(2,0)
CHILDREN = {
    "fork": ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)),
    "master": ((0, 3, 5), (3, 1, 4), (5, 4, 2), (4, 5, 3)),
}
EDGES = ((0, 1), (1, 2), (2, 0))
ILOC_TO_CHILDTYPE = ((0, 0, 1, 0), (1, 0, 1, 1))
ILOC_TO_CHILDCUBEID = ((0, 1, 1, 3), (0, 2, 2, 3))
TYPE_VERTICES = {0: ((0, 0), (1, 0), (1, 1)), 1: ((0, 0), (0, 1), (1, 1))}


def area(v):
    a, b, c = v
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def positive(t, p):
    return area(tuple(TYPE_VERTICES[t][p[i]] for i in range(3))) > 0


def t8_child(t, i):
    ct = ILOC_TO_CHILDTYPE[t][i]
    cid = ILOC_TO_CHILDCUBEID[t][i]
    o = (cid & 1, (cid >> 1) & 1)
    return tuple(tuple(Q(o[d] + v[d], 2) for d in range(2)) for v in TYPE_VERTICES[ct])


def nodes(t, p):
    pv = [tuple(map(Q, TYPE_VERTICES[t][p[i]])) for i in range(3)]
    return pv + [tuple((pv[a][d] + pv[b][d]) / 2 for d in range(2)) for a, b in EDGES]


def transition(s, scheme):
    t, p = s
    n = nodes(t, p)
    tc = [t8_child(t, i) for i in range(4)]
    order, children = [], []
    for ch in scheme:
        dv = tuple(n[j] for j in ch)
        m = [i for i, tv in enumerate(tc) if frozenset(tv) == frozenset(dv)]
        assert len(m) == 1
        i = m[0]
        ct = ILOC_TO_CHILDTYPE[t][i]
        cp = tuple(tc[i].index(v) for v in dv)
        assert positive(ct, cp)
        order.append(i)
        children.append((ct, cp))
    return order, children


def main(which):
    scheme = CHILDREN[which]
    root = (0, (0, 1, 2))
    states, ids, q, tr = [root], {root: 0}, deque([root]), {}
    while q:
        s = q.popleft()
        o, c = transition(s, scheme)
        for x in c:
            if x not in ids:
                ids[x] = len(states); states.append(x); q.append(x)
        tr[s] = (o, c)
    perms, types = [], []
    print(f"// {len(states)} states (t8 type, deal.II vertex i on t8 vertex p[i]):")
    for i, s in enumerate(states):
        o, c = tr[s]
        inv = [0] * 4
        for d, t8 in enumerate(o):
            inv[t8] = d
        perms.append(inv)
        types.append([ids[x] for x in c])
        print(f"//   {i}: {s}")
    for name, a in (("triangle_perms_t8_to_dealii", perms), ("triangle_child_types", types)):
        print(f"const ::dealii::ndarray<unsigned int, {len(a)}, 4> {name} = {{{{")
        print(",\n".join("  {{" + ", ".join(map(str, r)) + "}}" for r in a))
        print("}};")


main(sys.argv[1] if len(sys.argv) > 1 else "master")
