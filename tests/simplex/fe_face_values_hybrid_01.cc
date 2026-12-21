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


// FEFaceValues on wedges and pyramids with a quadrature rule per face, whose
// triangular and quadrilateral faces have rules of different sizes: the
// values, gradients and (on pyramids) Hessians of the interpolant of a
// quadratic function are exact on all faces.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_pyramid_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/fe_wedge_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>

#include <deal.II/hp/q_collection.h>

#include "../tests.h"


// f(x) = x0^2 + 2 x0 x1 + 3 x2 + x1
double
f(const Point<3> &x)
{
  return x[0] * x[0] + 2 * x[0] * x[1] + 3 * x[2] + x[1];
}

Tensor<1, 3>
grad_f(const Point<3> &x)
{
  Tensor<1, 3> g;
  g[0] = 2 * x[0] + 2 * x[1];
  g[1] = 2 * x[0] + 1;
  g[2] = 3;
  return g;
}


void
test(const FiniteElement<3> &fe,
     const FiniteElement<3> &fe_mapping,
     const bool              with_hessians)
{
  Triangulation<3> tria;
  GridGenerator::reference_cell(tria, fe.reference_cell());
  // an affine distortion
  GridTools::transform(
    [](const Point<3> &p) {
      return Point<3>(1.5 * p[0] + 0.2 * p[1], 0.8 * p[1] + 0.1 * p[2], p[2]);
    },
    tria);

  const MappingFE<3> mapping(fe_mapping);

  hp::QCollection<2> face_quadrature;
  for (const unsigned int face : fe.reference_cell().face_indices())
    face_quadrature.push_back(fe.reference_cell().face_reference_cell(face) ==
                                  ReferenceCells::Triangle ?
                                Quadrature<2>(QGaussSimplex<2>(2)) :
                                Quadrature<2>(QGauss<2>(3)));

  FEFaceValues<3> fe_face_values(mapping,
                                 fe,
                                 face_quadrature,
                                 update_values | update_gradients |
                                   (with_hessians ? update_hessians :
                                                    update_default) |
                                   update_quadrature_points);

  const auto cell = tria.begin_active();

  std::vector<double> dof_values(fe.n_dofs_per_cell());
  for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
    dof_values[i] =
      f(mapping.transform_unit_to_real_cell(cell,
                                            fe.get_unit_support_points()[i]));

  for (const unsigned int face : cell->face_indices())
    {
      fe_face_values.reinit(cell, face);
      double error_value = 0, error_gradient = 0, error_hessian = 0;
      for (const unsigned int q : fe_face_values.quadrature_point_indices())
        {
          const Point<3> &x     = fe_face_values.quadrature_point(q);
          double          value = 0;
          Tensor<1, 3>    gradient;
          Tensor<2, 3>    hessian;
          for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
            {
              value += dof_values[i] * fe_face_values.shape_value(i, q);
              gradient += dof_values[i] * fe_face_values.shape_grad(i, q);
              if (with_hessians)
                hessian += dof_values[i] * fe_face_values.shape_hessian(i, q);
            }
          Tensor<2, 3> exact_hessian;
          exact_hessian[0][0] = 2;
          exact_hessian[0][1] = exact_hessian[1][0] = 2;
          error_value = std::max(error_value, std::abs(value - f(x)));
          error_gradient =
            std::max(error_gradient, (gradient - grad_f(x)).norm());
          if (with_hessians)
            error_hessian =
              std::max(error_hessian, (hessian - exact_hessian).norm());
        }
      deallog << fe.get_name() << " face " << face << ": "
              << fe_face_values.n_quadrature_points << " points, errors "
              << (error_value < 1e-10 ? 0. : error_value) << ' '
              << (error_gradient < 1e-10 ? 0. : error_gradient) << ' '
              << (error_hessian < 1e-10 ? 0. : error_hessian) << std::endl;
    }
}



int
main()
{
  initlog();

  test(FE_PyramidP<3>(2), FE_PyramidP<3>(1), true);
  // the second derivatives of the wedge polynomials are not implemented
  test(FE_WedgeP<3>(2), FE_WedgeP<3>(1), false);
}
