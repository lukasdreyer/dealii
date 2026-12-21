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


// Check VectorTools::interpolate_boundary_values() on a line at a reentrant
// edge of the domain that does not lie on a boundary face of the cell it
// belongs to: [-1,1]^3 without the octant (0,1)^3. The cell (-,-,+) has the
// edge x=y=0, but both of its faces through this edge are interior faces. The
// neighbors through these faces are refined, so their DoFs on the edge are
// hanging nodes constrained by the DoFs of the edge of the coarse cell. These
// need to get boundary values, too.

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/vector_tools.h>

#include "../tests.h"


class Linear : public Function<3>
{
public:
  double
  value(const Point<3> &p, const unsigned int = 0) const override
  {
    return p[0] + 2 * p[1] + 3 * p[2];
  }
};



bool
on_boundary(const Point<3> &p)
{
  const double tol       = 1e-10;
  bool         in_octant = true, on_octant_face = false;
  for (unsigned int d = 0; d < 3; ++d)
    {
      if (std::abs(std::abs(p[d]) - 1) < tol)
        return true;
      if (p[d] < -tol)
        in_octant = false;
      if (std::abs(p[d]) < tol)
        on_octant_face = true;
    }
  return in_octant && on_octant_face;
}



void
test(const unsigned int degree)
{
  const unsigned int dim = 3;

  Triangulation<dim> tria;
  {
    Triangulation<dim> cube;
    GridGenerator::subdivided_hyper_cube(cube, 2, -1, 1);
    std::set<Triangulation<dim>::active_cell_iterator> octant;
    for (const auto &cell : cube.active_cell_iterators())
      if (cell->center()[0] > 0 && cell->center()[1] > 0 &&
          cell->center()[2] > 0)
        octant.insert(cell);
    GridGenerator::create_triangulation_with_removed_cells(cube, octant, tria);
  }

  // refine the two neighbors of the cell (-,-,+) that share its faces through
  // the edge x=y=0, z>0
  for (const auto &cell : tria.active_cell_iterators())
    if (cell->center()[2] > 0 && cell->center()[0] * cell->center()[1] < 0)
      cell->set_refine_flag();
  tria.execute_coarsening_and_refinement();

  const FE_Q<dim> fe(degree);
  DoFHandler<dim> dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  // a linear function, exactly represented by the elements
  const Linear function;

  AffineConstraints<double> constraints;
  DoFTools::make_hanging_node_constraints(dof_handler, constraints);
  VectorTools::interpolate_boundary_values(dof_handler,
                                           0,
                                           function,
                                           constraints);
  constraints.close();

  const MappingQ<dim>                                 mapping(1);
  const std::map<types::global_dof_index, Point<dim>> support_points =
    DoFTools::map_dofs_to_support_points(mapping, dof_handler);

  Vector<double> solution(dof_handler.n_dofs());
  constraints.distribute(solution);

  unsigned int n_boundary_dofs = 0, n_free_boundary_dofs = 0;
  double       max_error = 0;
  for (const auto &[i, p] : support_points)
    if (on_boundary(p))
      {
        ++n_boundary_dofs;
        if (!constraints.is_constrained(i))
          {
            ++n_free_boundary_dofs;
            deallog << "free DoF on the boundary at " << p << std::endl;
          }
        max_error =
          std::max(max_error, std::abs(solution(i) - function.value(p)));
      }

  deallog << "degree " << degree << ": " << n_boundary_dofs
          << " DoFs on the boundary, " << n_free_boundary_dofs
          << " of them not constrained, max error of the boundary values "
          << max_error << std::endl;
}



int
main()
{
  initlog();

  for (unsigned int degree = 1; degree <= 3; ++degree)
    test(degree);
}
