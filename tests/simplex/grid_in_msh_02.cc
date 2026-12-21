// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------


// Read a pyramid and a wedge from gmsh files in the formats 2.2 and 4.1 with
// GridIn::read_msh(). The base of a pyramid is numbered counterclockwise in
// gmsh and lexicographically in deal.II.

#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/tria.h>

#include <sstream>

#include "../tests.h"


// a pyramid with the base [0,1]^2 x {0} and the apex (0.5, 0.5, 1), and a
// wedge on the triangle (2,0), (3,0), (2,1) with height 1
const std::string msh_22 = R"($MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
11
1 0 0 0
2 1 0 0
3 1 1 0
4 0 1 0
5 0.5 0.5 1
6 2 0 0
7 3 0 0
8 2 1 0
9 2 0 1
10 3 0 1
11 2 1 1
$EndNodes
$Elements
2
1 7 2 3 1 1 2 3 4 5
2 6 2 4 2 6 7 8 9 10 11
$EndElements
)";

const std::string msh_41 = R"($MeshFormat
4.1 0 8
$EndMeshFormat
$Entities
0 0 0 2
1 0 0 0 1 1 1 1 3 0
2 2 0 0 3 1 1 1 4 0
$EndEntities
$Nodes
1 11 1 11
3 1 0 11
1
2
3
4
5
6
7
8
9
10
11
0 0 0
1 0 0
1 1 0
0 1 0
0.5 0.5 1
2 0 0
3 0 0
2 1 0
2 0 1
3 0 1
2 1 1
$EndNodes
$Elements
2 2 1 2
3 1 7 1
1 1 2 3 4 5
3 2 6 1
2 6 7 8 9 10 11
$EndElements
)";


void
check(const std::string &name, const std::string &msh)
{
  Triangulation<3>   tria;
  GridIn<3>          grid_in(tria);
  std::istringstream in(msh);
  grid_in.read_msh(in);

  deallog << name << ": " << tria.n_active_cells() << " cells" << std::endl;
  for (const auto &cell : tria.active_cell_iterators())
    {
      deallog << cell->reference_cell().to_string() << ", material id "
              << cell->material_id() << ", vertices";
      for (const unsigned int v : cell->vertex_indices())
        deallog << " (" << cell->vertex(v) << ')';
      deallog << std::endl;
    }
}



int
main()
{
  initlog();

  check("msh 2.2", msh_22);
  check("msh 4.1", msh_41);
}
