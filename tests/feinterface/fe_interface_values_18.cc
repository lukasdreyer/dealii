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


// Check that FEInterfaceValues::reinit() for a boundary face sets
// n_quadrature_points to the number of points of the face rule in use, also
// after an interior face with another number of points.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/q_collection.h>

#include "../tests.h"


template <int dim>
void
test()
{
  Triangulation<dim> tria;
  GridGenerator::subdivided_hyper_cube(tria, 2);

  const hp::FECollection<dim> fe(FE_Q<dim>(1));
  DoFHandler<dim>             dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  const hp::QCollection<dim - 1> quadrature(QGauss<dim - 1>(2),
                                            QGauss<dim - 1>(3));

  FEInterfaceValues<dim> fiv(fe,
                             quadrature,
                             update_values | update_quadrature_points |
                               update_JxW_values);

  for (const auto &cell : dof_handler.active_cell_iterators())
    for (const unsigned int f : cell->face_indices())
      {
        // interior faces with the first rule, boundary faces with the second
        if (cell->at_boundary(f))
          fiv.reinit(cell, f, /*q_index=*/1);
        else
          fiv.reinit(cell,
                     f,
                     numbers::invalid_unsigned_int,
                     cell->neighbor(f),
                     cell->neighbor_of_neighbor(f),
                     numbers::invalid_unsigned_int,
                     /*q_index=*/0);

        deallog << "cell " << cell->active_cell_index() << " face " << f
                << (cell->at_boundary(f) ? " (boundary)" : " (interior)")
                << ": n_quadrature_points = " << fiv.n_quadrature_points
                << ", points of the face rule = "
                << fiv.get_fe_face_values(0).n_quadrature_points
                << ", sum of JxW = ";
        double area = 0;
        for (const unsigned int q : fiv.quadrature_point_indices())
          area += fiv.JxW(q);
        deallog << area << std::endl;
      }
}



int
main()
{
  initlog();

  test<2>();
  test<3>();
}
