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


// The second derivatives of the shape functions of FE_PyramidP (and the
// third derivatives for degree 1) agree with difference quotients of the
// first (second) derivatives, and the Hessians of FEValues reproduce the
// Hessian of a quadratic function.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_pyramid_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include "../tests.h"


void
test_derivatives(const unsigned int degree)
{
  const FE_PyramidP<3>        fe(degree);
  const std::vector<Point<3>> points = {Point<3>(0.1, -0.2, 0.3),
                                        Point<3>(-0.3, 0.25, 0.5),
                                        Point<3>(0.05, 0.1, 0.8),
                                        Point<3>(0.4, 0.3, 0.1)};
  const double                h      = 1e-6;

  double error_2nd = 0, norm_2nd = 0, error_3rd = 0, norm_3rd = 0;
  for (const Point<3> &p : points)
    for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
      {
        const Tensor<2, 3> hessian = fe.shape_grad_grad(i, p);
        for (unsigned int d = 0; d < 3; ++d)
          {
            const Tensor<1, 3> e = Point<3>::unit_vector(d);
            const Tensor<1, 3> difference =
              (fe.shape_grad(i, p + h * e) - fe.shape_grad(i, p - h * e)) /
              (2 * h);
            error_2nd = std::max(error_2nd, (difference - hessian[d]).norm());
            norm_2nd  = std::max(norm_2nd, hessian[d].norm());
          }

        if (degree == 1)
          {
            const Tensor<3, 3> third = fe.shape_3rd_derivative(i, p);
            for (unsigned int d = 0; d < 3; ++d)
              {
                const Tensor<1, 3> e = Point<3>::unit_vector(d);
                const Tensor<2, 3> difference =
                  (fe.shape_grad_grad(i, p + h * e) -
                   fe.shape_grad_grad(i, p - h * e)) /
                  (2 * h);
                error_3rd = std::max(error_3rd, (difference - third[d]).norm());
                norm_3rd  = std::max(norm_3rd, third[d].norm());
              }
          }
      }

  deallog << fe.get_name() << ": second derivatives "
          << (error_2nd < 1e-6 * std::max(1., norm_2nd) ? "OK" : "wrong");
  if (degree == 1)
    deallog << ", third derivatives "
            << (error_3rd < 1e-6 * std::max(1., norm_3rd) ? "OK" : "wrong");
  deallog << std::endl;
}



void
test_fe_values(const unsigned int degree)
{
  const FE_PyramidP<3> fe(degree);
  const MappingFE<3>   mapping(FE_PyramidP<3>(1));
  Triangulation<3>     tria;
  GridGenerator::reference_cell(tria, ReferenceCells::Pyramid);

  FEValues<3> fe_values(mapping,
                        fe,
                        QGaussPyramid<3>(3),
                        update_hessians | update_quadrature_points);
  fe_values.reinit(tria.begin_active());

  // interpolate f = x^2 + 3 x y - z^2 + y
  std::vector<double> dof_values(fe.n_dofs_per_cell());
  for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
    {
      const Point<3> &p = fe.get_unit_support_points()[i];
      dof_values[i]     = p[0] * p[0] + 3 * p[0] * p[1] - p[2] * p[2] + p[1];
    }
  Tensor<2, 3> exact;
  exact[0][0] = 2;
  exact[0][1] = exact[1][0] = 3;
  exact[2][2]               = -2;

  double error = 0;
  for (const unsigned int q : fe_values.quadrature_point_indices())
    {
      Tensor<2, 3> hessian;
      for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
        hessian += dof_values[i] * fe_values.shape_hessian(i, q);
      error = std::max(error, (hessian - exact).norm());
    }
  deallog << fe.get_name() << ": Hessian of a quadratic function "
          << (error < 1e-10 ? "exact" : "wrong") << std::endl;
}



int
main()
{
  initlog();

  for (unsigned int degree = 1; degree <= 3; ++degree)
    test_derivatives(degree);

  for (unsigned int degree = 2; degree <= 3; ++degree)
    test_fe_values(degree);
}
