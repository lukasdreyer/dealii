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


// Check DoFTools::extract_hanging_node_dofs() against the rows of the hanging
// node constraints on locally refined meshes with triangles and
// quadrilaterals, with one element per cell type (hp).

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/hp/fe_collection.h>

#include <deal.II/lac/affine_constraints.h>

#include "../tests.h"

#include "simplex_grids.h"


template <int dim>
void
test(const unsigned int degree, const unsigned int refine_every)
{
  Triangulation<dim> tria;
  GridGenerator::subdivided_hyper_cube_with_simplices_mix(tria, 4);
  for (const auto &cell : tria.active_cell_iterators())
    if (cell->active_cell_index() % refine_every == 0)
      cell->set_refine_flag();
  tria.execute_coarsening_and_refinement();

  const hp::FECollection<dim> fe{FE_SimplexP<dim>(degree), FE_Q<dim>(degree)};
  DoFHandler<dim>             dof_handler(tria);
  for (const auto &cell : dof_handler.active_cell_iterators())
    cell->set_active_fe_index(
      cell->reference_cell() == ReferenceCells::Triangle ? 0 : 1);
  dof_handler.distribute_dofs(fe);

  AffineConstraints<double> constraints;
  DoFTools::make_hanging_node_constraints(dof_handler, constraints);
  constraints.close();

  IndexSet constrained_dofs(dof_handler.n_dofs());
  for (const auto &line : constraints.get_lines())
    constrained_dofs.add_index(line.index);

  const IndexSet hanging_node_dofs =
    DoFTools::extract_hanging_node_dofs(dof_handler);

  deallog << "degree " << degree << ", " << tria.n_active_cells() << " cells, "
          << dof_handler.n_dofs() << " DoFs, " << hanging_node_dofs.n_elements()
          << " hanging node DoFs: ";
  hanging_node_dofs.print(deallog);
  deallog << "same as constrained DoFs: "
          << (hanging_node_dofs == constrained_dofs ? "yes" : "no")
          << std::endl;
}



int
main()
{
  initlog();

  for (unsigned int degree = 1; degree <= 3; ++degree)
    {
      test<2>(degree, 3);
      test<2>(degree, 4);
    }
}
