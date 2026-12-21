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


// SolutionTransfer on meshes with pyramids, whose children are pyramids and
// tetrahedra and get the corresponding element of the hp::FECollection:
// a polynomial of the degree of the elements is transferred exactly when
// cells are refined and coarsened. (Discontinuous elements need the
// domination between FE_PyramidDGP and FE_SimplexDGP, which is not
// implemented here.)

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_pyramid_p.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping.h>

#include <deal.II/grid/tria.h>

#include <deal.II/hp/fe_collection.h>

#include <deal.II/lac/vector.h>

#include <deal.II/numerics/solution_transfer.h>

#include "../tests.h"

#include "pyramid_meshes.h"


double
f(const Point<3> &x, const unsigned int degree)
{
  // no zeros on the mesh: set_dof_values_by_interpolation() checks that the
  // values of shared DoFs agree relative to their size
  double value = 5 + x[0] - 2 * x[1] + 0.5 * x[2];
  if (degree >= 2)
    value += x[0] * x[1] - x[2] * x[2] + 0.3 * x[1] * x[2];
  return value;
}



void
set_active_fe_indices(DoFHandler<3> &dof_handler)
{
  for (const auto &cell : dof_handler.active_cell_iterators())
    cell->set_active_fe_index(
      cell->reference_cell() == ReferenceCells::Hexahedron  ? 0 :
      cell->reference_cell() == ReferenceCells::Tetrahedron ? 1 :
                                                              2);
}



Vector<double>
interpolate(const DoFHandler<3> &dof_handler, const unsigned int degree)
{
  Vector<double>                       values(dof_handler.n_dofs());
  std::vector<types::global_dof_index> dofs;
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      const auto &fe = cell->get_fe();
      dofs.resize(fe.n_dofs_per_cell());
      cell->get_dof_indices(dofs);
      const auto &mapping = cell->reference_cell().get_default_linear_mapping();
      for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
        values[dofs[i]] = f(mapping.transform_unit_to_real_cell(
                              cell, fe.get_unit_support_points()[i]),
                            degree);
    }
  return values;
}



void
test(const hp::FECollection<3> &fe,
     const unsigned int         mesh,
     const unsigned int         degree)
{
  Triangulation<3> tria;
  make_pyramid_mesh(tria, 2, mesh);

  DoFHandler<3> dof_handler(tria);
  set_active_fe_indices(dof_handler);
  dof_handler.distribute_dofs(fe);

  Vector<double> solution = interpolate(dof_handler, degree);

  // refine every third cell
  for (const auto &cell : tria.active_cell_iterators())
    if (cell->active_cell_index() % 3 == 0)
      cell->set_refine_flag();
  {
    SolutionTransfer<3, Vector<double>> transfer(dof_handler);
    tria.prepare_coarsening_and_refinement();
    transfer.prepare_for_coarsening_and_refinement(solution);
    tria.execute_coarsening_and_refinement();
    dof_handler.distribute_dofs(fe);
    solution.reinit(dof_handler.n_dofs());
    transfer.interpolate(solution);
  }

  Vector<double> difference = interpolate(dof_handler, degree);
  difference -= solution;
  deallog << fe[2].get_name() << ", mesh " << mesh << ": refined to "
          << tria.n_active_cells() << " cells, error "
          << (difference.linfty_norm() < 1e-10 ? 0. : difference.linfty_norm())
          << std::endl;

  // coarsen them again
  for (const auto &cell : tria.active_cell_iterators())
    if (cell->level() == 1)
      cell->set_coarsen_flag();

  SolutionTransfer<3, Vector<double>> transfer(dof_handler);
  tria.prepare_coarsening_and_refinement();
  transfer.prepare_for_coarsening_and_refinement(solution);
  tria.execute_coarsening_and_refinement();
  dof_handler.distribute_dofs(fe);
  solution.reinit(dof_handler.n_dofs());
  transfer.interpolate(solution);

  difference = interpolate(dof_handler, degree);
  difference -= solution;
  deallog << fe[2].get_name() << ", mesh " << mesh << ": coarsened to "
          << tria.n_active_cells() << " cells, error "
          << (difference.linfty_norm() < 1e-10 ? 0. : difference.linfty_norm())
          << std::endl;
}



int
main()
{
  initlog();

  for (unsigned int degree = 1; degree <= 2; ++degree)
    for (unsigned int mesh = 0; mesh < 3; ++mesh)
      test(hp::FECollection<3>(FE_Q<3>(degree),
                               FE_SimplexP<3>(degree),
                               FE_PyramidP<3>(degree)),
           mesh,
           degree);
}
