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


// Adaptive refinement and coarsening of 2d meshes of triangles and of
// triangles and quadrilaterals: after coarsening back to the coarse mesh, the
// numbers of used vertices and lines must be the ones of the coarse mesh.

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <string>

#include "../tests.h"


std::string
counts(const Triangulation<2> &tria)
{
  return std::to_string(tria.n_active_cells()) + " cells, " +
         std::to_string(tria.n_used_vertices()) + " vertices, " +
         std::to_string(tria.n_lines()) + " lines, " +
         std::to_string(tria.n_levels()) + " levels";
}



void
test(const std::string &name, Triangulation<2> &tria)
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

      double volume = 0;
      for (const auto &cell : tria.active_cell_iterators())
        volume += cell->measure();
      deallog << counts(tria) << ", area " << volume << std::endl;
    }

  while (tria.n_levels() > 1)
    {
      for (const auto &cell : tria.active_cell_iterators())
        cell->set_coarsen_flag();
      tria.execute_coarsening_and_refinement();
      deallog << counts(tria) << std::endl;
    }
  deallog << "back at the coarse mesh: "
          << (counts(tria) == coarse ? "yes" : "no") << std::endl;

  tria.refine_global(2);
  deallog << counts(tria) << std::endl;

  deallog.pop();
}



int
main()
{
  initlog();

  {
    Triangulation<2> tria(Triangulation<2>::limit_level_difference_at_vertices);
    GridGenerator::subdivided_hyper_cube_with_simplices(tria, 3);
    test("triangles", tria);
  }
  {
    // the left half of [0,2]x[0,1] as two triangles, the right half as a
    // quadrilateral
    const std::vector<Point<2>> vertices = {
      {0, 0}, {1, 0}, {2, 0}, {0, 1}, {1, 1}, {2, 1}};
    std::vector<CellData<2>> cells(3);
    cells[0].vertices = {0, 1, 4};
    cells[1].vertices = {0, 4, 3};
    cells[2].vertices = {1, 2, 4, 5};
    Triangulation<2> tria(Triangulation<2>::limit_level_difference_at_vertices);
    tria.create_triangulation(vertices, cells, SubCellData());
    test("triangles and quadrilaterals", tria);
  }
}
