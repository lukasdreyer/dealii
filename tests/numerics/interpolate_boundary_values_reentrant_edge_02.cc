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


// Like interpolate_boundary_values_reentrant_edge_01, but with different
// boundary indicators on the two faces at the reentrant edge: the boundary
// faces get the indicator 2*d+s, where d is the direction of the normal
// vector and s=1 if it points in positive direction, as with colorizing. The
// faces through the edge x=y=0, z>0 then have the indicators 1 and 3. The
// DoFs of the coarse line on this edge must get the values of the function of
// one of these indicators if it is in the function map, and remain free
// otherwise.

#include <deal.II/base/function.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>

#include <deal.II/numerics/vector_tools.h>

#include "../tests.h"


class Linear : public Function<3>
{
public:
  Linear(const types::boundary_id boundary_id)
    : boundary_id(boundary_id)
  {}

  double
  value(const Point<3> &p, const unsigned int = 0) const override
  {
    return p[0] + 2 * p[1] + 3 * p[2] + 10 * boundary_id;
  }

  const types::boundary_id boundary_id;
};



void
test(const unsigned int degree, const std::vector<types::boundary_id> &ids)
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

  for (const auto &cell : tria.active_cell_iterators())
    for (const unsigned int f : cell->face_indices())
      if (cell->face(f)->at_boundary())
        {
          const Tensor<1, dim> d = cell->face(f)->center() - cell->center();
          for (unsigned int c = 0; c < dim; ++c)
            if (std::abs(d[c]) > 0.25)
              cell->face(f)->set_boundary_id(2 * c + (d[c] > 0 ? 1 : 0));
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

  std::vector<std::unique_ptr<Linear>>                functions;
  std::map<types::boundary_id, const Function<dim> *> function_map;
  for (const types::boundary_id id : ids)
    {
      functions.push_back(std::make_unique<Linear>(id));
      function_map[id] = functions.back().get();
    }

  AffineConstraints<double> constraints;
  DoFTools::make_hanging_node_constraints(dof_handler, constraints);
  VectorTools::interpolate_boundary_values(dof_handler,
                                           function_map,
                                           constraints);
  constraints.close();

  deallog << "degree " << degree << ", boundary ids";
  for (const types::boundary_id id : ids)
    deallog << ' ' << id;
  deallog << ':' << std::endl;

  // the DoFs of the line at the edge x=y=0 of the coarse cell (-,-,+)
  const MappingQ<dim>                  mapping(1);
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->level() == 0 && cell->center()[0] < 0 && cell->center()[1] < 0 &&
        cell->center()[2] > 0)
      {
        cell->get_dof_indices(dof_indices);
        for (const unsigned int l : cell->line_indices())
          if (std::abs(cell->line(l)->center()[0]) < 1e-10 &&
              std::abs(cell->line(l)->center()[1]) < 1e-10)
            for (unsigned int k = 0; k < fe.n_dofs_per_line(); ++k)
              {
                const unsigned int i =
                  fe.get_first_line_index() + l * fe.n_dofs_per_line() + k;
                const Point<dim> p =
                  mapping.transform_unit_to_real_cell(cell,
                                                      fe.unit_support_point(i));
                const types::global_dof_index dof = dof_indices[i];
                deallog << "  DoF at " << p << ": ";
                if (!constraints.is_constrained(dof))
                  deallog << "not constrained";
                else
                  {
                    const double value = constraints.get_inhomogeneity(dof);
                    bool         found = false;
                    for (const types::boundary_id id : {1, 3})
                      if (std::abs(value - Linear(id).value(p)) < 1e-12)
                        {
                          deallog << "value of the function for id " << id;
                          found = true;
                        }
                    if (!found)
                      deallog << "wrong value " << value;
                  }
                deallog << std::endl;
              }
      }
}



int
main()
{
  initlog();

  for (unsigned int degree = 2; degree <= 3; ++degree)
    {
      test(degree, {0, 1, 2, 3, 4, 5});
      test(degree, {3});
      test(degree, {0, 2});
    }
}
