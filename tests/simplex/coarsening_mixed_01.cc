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


// Adaptive refinement and coarsening of meshes of tetrahedra, wedges,
// pyramids, and hexahedra with faces in many orientations. After coarsening
// back to the coarse mesh, the numbers of used vertices, lines, and faces
// must be the ones of the coarse mesh. Refining the coarsened mesh again
// reuses the deleted objects: check that the children are not twisted (all
// vertices of every face are distinct and all cells have positive volume)
// and that child_cell_on_face() and neighbor_child_on_subface() still work.

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <set>
#include <string>

#include "../tests.h"

#include "pyramid_meshes.h"
#include "wedge_meshes.h"


std::string
counts(const Triangulation<3> &tria)
{
  return std::to_string(tria.n_active_cells()) + " cells, " +
         std::to_string(tria.n_used_vertices()) + " vertices, " +
         std::to_string(tria.n_lines()) + " lines, " +
         std::to_string(tria.n_quads()) + " faces, " +
         std::to_string(tria.n_levels()) + " levels";
}



void
check_mesh(Triangulation<3> &tria)
{
  double       volume           = 0;
  unsigned int n_bad_cells      = 0;
  unsigned int n_twisted_faces  = 0;
  unsigned int n_wrong_children = 0;
  for (const auto &cell : tria.active_cell_iterators())
    {
      const double measure = cell->measure();
      volume += measure;
      if (!(measure > 0))
        ++n_bad_cells;
    }
  for (const auto &cell : tria.cell_iterators())
    for (const unsigned int f : cell->face_indices())
      {
        std::set<unsigned int> vertices;
        for (const unsigned int v : cell->face(f)->vertex_indices())
          vertices.insert(cell->face(f)->vertex_index(v));
        if (vertices.size() != cell->face(f)->n_vertices())
          ++n_twisted_faces;

        if (cell->has_children())
          for (unsigned int s = 0; s < cell->face(f)->n_children(); ++s)
            {
              const auto child =
                cell->child(cell->reference_cell().child_cell_on_face(
                  f, s, cell->combined_face_orientation(f)));
              bool found = false;
              for (const unsigned int j : child->face_indices())
                if (child->face(j) == cell->face(f)->child(s))
                  found = true;
              n_wrong_children += !found;
            }
        else if (!cell->at_boundary(f) && cell->neighbor(f)->has_children())
          for (unsigned int s = 0; s < cell->face(f)->n_children(); ++s)
            {
              const auto child = cell->neighbor_child_on_subface(f, s);
              bool       found = false;
              for (const unsigned int j : child->face_indices())
                if (child->face(j) == cell->face(f)->child(s))
                  found = true;
              n_wrong_children += !found;
            }
      }
  deallog << counts(tria) << ", volume " << volume << ", bad cells "
          << n_bad_cells << ", twisted faces " << n_twisted_faces
          << ", wrong children " << n_wrong_children << std::endl;
}



void
test(const std::string &name, Triangulation<3> &tria)
{
  deallog.push(name);

  const std::string coarse = counts(tria);
  deallog << "coarse mesh: " << coarse << std::endl;

  for (unsigned int cycle = 0; cycle < 3; ++cycle)
    {
      unsigned int c = 0;
      for (const auto &cell : tria.active_cell_iterators())
        if (c++ % 3 == 0)
          cell->set_refine_flag();
      tria.execute_coarsening_and_refinement();
      check_mesh(tria);
    }

  while (tria.n_levels() > 1)
    {
      for (const auto &cell : tria.active_cell_iterators())
        cell->set_coarsen_flag();
      tria.execute_coarsening_and_refinement();
      check_mesh(tria);
    }
  deallog << "back at the coarse mesh: "
          << (counts(tria) == coarse ? "yes" : "no") << std::endl;

  // refine again: this reuses the objects deleted by the coarsening
  for (unsigned int cycle = 0; cycle < 2; ++cycle)
    {
      tria.refine_global(1);
      check_mesh(tria);
    }

  deallog.pop();
}



int
main()
{
  initlog();

  {
    Triangulation<3> hypercubes;
    GridGenerator::non_standard_orientation_mesh(
      hypercubes, false, true, true, false);
    Triangulation<3> tria(Triangulation<3>::limit_level_difference_at_vertices);
    GridGenerator::convert_hypercube_to_simplex_mesh(hypercubes, tria);
    test("tetrahedra", tria);
  }
  {
    Triangulation<3> tria(Triangulation<3>::limit_level_difference_at_vertices);
    make_wedge_mesh(tria, 2, false);
    test("wedges", tria);
  }
  {
    Triangulation<3> tria(Triangulation<3>::limit_level_difference_at_vertices);
    make_wedge_mesh(tria, 2, true);
    test("hexahedra and wedges", tria);
  }
  {
    Triangulation<3> tria(Triangulation<3>::limit_level_difference_at_vertices);
    make_wedge_tetrahedron_mesh(tria, 2);
    test("wedges below tetrahedra", tria);
  }
  for (unsigned int mesh = 0; mesh < 3; ++mesh)
    {
      Triangulation<3> tria(
        Triangulation<3>::limit_level_difference_at_vertices);
      make_pyramid_mesh(tria, 2, mesh);
      test("pyramid mesh " + std::to_string(mesh), tria);
    }
}
