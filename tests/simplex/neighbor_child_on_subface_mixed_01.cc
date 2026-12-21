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


// Check CellAccessor::neighbor_child_on_subface() on adaptively refined
// meshes of tetrahedra, wedges, pyramids, and hexahedra with faces in many
// orientations: the returned child of the neighbor must have the subface as
// one of its faces.

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <map>
#include <string>

#include "../tests.h"

#include "pyramid_meshes.h"
#include "wedge_meshes.h"


void
check(const std::string &name, Triangulation<3> &tria)
{
  unsigned int i = 0;
  for (const auto &cell : tria.active_cell_iterators())
    if (i++ % 3 == 0)
      cell->set_refine_flag();
  tria.execute_coarsening_and_refinement();

  // per pair of reference cells: the number of subfaces and of wrong
  // children
  std::map<std::string, std::pair<unsigned int, unsigned int>> stats;
  for (const auto &cell : tria.active_cell_iterators())
    for (const unsigned int f : cell->face_indices())
      if (!cell->at_boundary(f) && cell->neighbor(f)->has_children())
        for (unsigned int s = 0; s < cell->face(f)->n_children(); ++s)
          {
            const auto neighbor_child = cell->neighbor_child_on_subface(f, s);
            bool       found          = false;
            for (const unsigned int j : neighbor_child->face_indices())
              if (neighbor_child->face(j) == cell->face(f)->child(s))
                found = true;
            auto &st = stats[cell->reference_cell().to_string() + " -> " +
                             cell->neighbor(f)->reference_cell().to_string()];
            ++st.first;
            st.second += !found;
          }

  deallog.push(name);
  for (const auto &[kind, st] : stats)
    deallog << kind << ": " << st.second << " errors of " << st.first
            << std::endl;
  deallog.pop();
}



int
main()
{
  initlog();

  {
    Triangulation<3> hypercubes, tria;
    GridGenerator::non_standard_orientation_mesh(
      hypercubes, false, true, true, false);
    GridGenerator::convert_hypercube_to_simplex_mesh(hypercubes, tria);
    check("tetrahedra", tria);
  }
  {
    Triangulation<3> tria;
    make_wedge_mesh(tria, 3, false);
    check("wedges", tria);
  }
  {
    Triangulation<3> tria;
    make_wedge_mesh(tria, 3, true);
    check("hexahedra and wedges", tria);
  }
  {
    Triangulation<3> tria;
    make_wedge_tetrahedron_mesh(tria, 3);
    check("wedges below tetrahedra", tria);
  }
  for (unsigned int mesh = 0; mesh < 3; ++mesh)
    {
      Triangulation<3> tria;
      make_pyramid_mesh(tria, 2, mesh);
      check("pyramid mesh " + std::to_string(mesh), tria);
    }
}
