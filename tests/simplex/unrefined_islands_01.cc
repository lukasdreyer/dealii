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


// Check the mesh smoothing do_not_produce_unrefined_islands on a triangle
// mesh: a refined triangle all of whose neighbors will be refined further
// must not be coarsened. The smoothing must only look at the three faces of a
// triangle.

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include "../tests.h"


void
test()
{
  const unsigned int dim = 2;

  Triangulation<dim> tria(Triangulation<dim>::do_not_produce_unrefined_islands);
  GridGenerator::subdivided_hyper_cube_with_simplices(tria, 1);
  tria.refine_global(2);

  // a refined cell on level 1 in the interior of the domain: coarsen its
  // children and refine all other cells
  Triangulation<dim>::cell_iterator parent = tria.end();
  for (const auto &cell : tria.cell_iterators_on_level(1))
    {
      bool interior = true;
      for (const unsigned int f : cell->face_indices())
        if (cell->at_boundary(f))
          interior = false;
      if (interior)
        {
          parent = cell;
          break;
        }
    }
  Assert(parent != tria.end(), ExcInternalError());

  for (const auto &cell : tria.active_cell_iterators())
    if (cell->parent() == parent)
      cell->set_coarsen_flag();
    else
      cell->set_refine_flag();

  tria.prepare_coarsening_and_refinement();

  unsigned int n_refine = 0, n_coarsen = 0;
  for (const auto &cell : tria.active_cell_iterators())
    {
      n_refine += cell->refine_flag_set() ? 1 : 0;
      n_coarsen += cell->coarsen_flag_set() ? 1 : 0;
    }
  deallog << tria.n_active_cells() << " cells, " << n_refine
          << " flagged for refinement, " << n_coarsen
          << " flagged for coarsening" << std::endl;

  tria.execute_coarsening_and_refinement();
  deallog << tria.n_active_cells() << " cells after refinement" << std::endl;
}



int
main()
{
  initlog();

  test();
}
