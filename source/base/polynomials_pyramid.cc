// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2020 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------


#include <deal.II/base/config.h>

#include <deal.II/base/exception_macros.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/point.h>
#include <deal.II/base/polynomial.h>
#include <deal.II/base/polynomials_barycentric.h>
#include <deal.II/base/polynomials_pyramid.h>
#include <deal.II/base/scalar_polynomials_vandermonde_base.h>
#include <deal.II/base/table.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/utilities.h>

#include <deal.II/grid/reference_cell.h>

#include <Kokkos_Macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

DEAL_II_NAMESPACE_OPEN


namespace
{
  /**
   * Return the vertices of a pyramid in a way that can also be compiled
   * for dim==1 and dim==2.
   */
  template <int dim>
  std::vector<Point<dim>>
  get_pyramid_vertices()
  {
    if constexpr (dim == 3)
      return {ReferenceCells::Pyramid.vertex(0),
              ReferenceCells::Pyramid.vertex(1),
              ReferenceCells::Pyramid.vertex(2),
              ReferenceCells::Pyramid.vertex(3),
              ReferenceCells::Pyramid.vertex(4)};
    else
      {
        DEAL_II_ASSERT_UNREACHABLE();
        return {};
      }
  }
} // namespace



template <int dim>
ScalarLagrangePolynomialPyramid<dim>::ScalarLagrangePolynomialPyramid(
  const unsigned int degree)
  : ScalarLagrangePolynomialPyramid<dim>(1, 5, get_pyramid_vertices<dim>())
{
  AssertThrow(degree == 1,
              ExcNotImplemented(
                "This constructor only works for linear elements."));
}



template <int dim>
ScalarLagrangePolynomialPyramid<dim>::ScalarLagrangePolynomialPyramid(
  const unsigned int             degree,
  const unsigned int             n_dofs,
  const std::vector<Point<dim>> &support_points)
  : ScalarPolynomialsVandermondeBase<dim>(degree, n_dofs)
{
  AssertThrow(dim == 3,
              ExcNotImplemented("Pyramid elements only make sense in 3D."));

  this->reinit(support_points);
}



template <int dim>
double
ScalarLagrangePolynomialPyramid<
  dim>::evaluate_orthogonal_basis_function_by_degree(const unsigned int i,
                                                     const unsigned int j,
                                                     const unsigned int k,
                                                     const Point<dim>  &p) const
{
  AssertIndexRange(i, this->degree() + 1);
  AssertIndexRange(j, this->degree() + 1);
  AssertIndexRange(k, this->degree() + 1 - std::max(i, j));

  const double x = p[0];
  const double y = p[1];
  const double z = p[2];

  const unsigned int max_ij = std::max(i, j);

  // handle the special cases
  // assume (1-z)^0 = 1 even when z = 1
  if (max_ij == 0)
    return Polynomials::jacobi_polynomial_value<double>(k, 2, 0, z, true);

  // at the tip the basis looks like (x/(1-z))^i * (y/(1-z))^j * (1-z)^max(i,j)
  // when going to the tip of the cone the relation is roughly x = 1 - z, so
  // (x/(1-z)) = const and the (1-z)^max(i,j) term then pushes to 0
  if (std::fabs(z - 1.0) < 1e-14)
    return 0.0;

  const double ratio = 1.0 / (1.0 - z);

  const double phi =
    Polynomials::jacobi_polynomial_value<double>(i, 0, 0, x * ratio, false) *
    Polynomials::jacobi_polynomial_value<double>(j, 0, 0, y * ratio, false) *
    std::pow((1.0 - z), max_ij) *
    Polynomials::jacobi_polynomial_value<double>(k, 2 * max_ij + 2, 0, z, true);

  if (std::fabs(phi) < 1e-14)
    return 0.0;

  return phi;
}



template <int dim>
double
ScalarLagrangePolynomialPyramid<dim>::evaluate_orthogonal_basis_function(
  const unsigned int i,
  const Point<dim>  &p) const
{
  AssertIndexRange(i, this->n());

  // find corresponding entry to i
  // it holds 0 <= j, k <= degree,
  // 0 <= l <= degree - max(j, k)
  for (unsigned int j = 0, counter = 0; j <= this->degree(); ++j)
    for (unsigned int k = 0; k <= this->degree(); ++k)
      for (unsigned int l = 0; l <= this->degree() - std::max(j, k);
           ++l, ++counter)
        if (counter == i)
          return evaluate_orthogonal_basis_function_by_degree(j, k, l, p);

  DEAL_II_ASSERT_UNREACHABLE();
  return 0;
}



template <int dim>
Tensor<1, dim>
ScalarLagrangePolynomialPyramid<dim>::
  evaluate_orthogonal_basis_derivative_by_degree(const unsigned int i,
                                                 const unsigned int j,
                                                 const unsigned int k,
                                                 const Point<dim>  &p) const
{
  AssertIndexRange(i, this->degree() + 1);
  AssertIndexRange(j, this->degree() + 1);
  AssertIndexRange(k, this->degree() + 1 - std::max(i, j));

  Tensor<1, dim> grad;

  const double x = p[0];
  const double y = p[1];
  const double z = p[2];

  // handle the special cases where 1/(1-z) cancels and the tip
  if (i == 0 && j == 0)
    {
      // assume (1-z)^0 = 1 even when z = 1
      grad[0] = 0.;
      if constexpr (dim > 1)
        grad[1] = 0.;
      if constexpr (dim > 2)
        grad[2] =
          Polynomials::jacobi_polynomial_derivative<double>(k, 2, 0, z, true);

      return grad;
    }
  else if (i == 0 && j == 1)
    {
      grad[0] = 0.;
      if constexpr (dim > 1)
        grad[1] =
          Polynomials::jacobi_polynomial_value<double>(k, 4, 0, z, true);
      if constexpr (dim > 2)
        grad[2] =
          y *
          Polynomials::jacobi_polynomial_derivative<double>(k, 4, 0, z, true);

      return grad;
    }
  else if (i == 1 && j == 0)
    {
      grad[0] = Polynomials::jacobi_polynomial_value<double>(k, 4, 0, z, true);
      if constexpr (dim > 1)
        grad[1] = 0.0;
      if constexpr (dim > 2)
        grad[2] =
          x *
          Polynomials::jacobi_polynomial_derivative<double>(k, 4, 0, z, true);

      return grad;
    }
  else if (std::abs(p[2] - 1.0) < 1e-14)
    {
      grad = 0.;
      if (i == 1 && j == 1)
        // assume x/(1-z)-> 1 and y/(1-z)-> 1 at the tip
        for (unsigned int d = 0; d < dim; ++d)
          grad[d] =
            Polynomials::jacobi_polynomial_value<double>(k, 4, 0, z, true);

      return grad;
    }

  const unsigned int max_ij = std::max(i, j);
  const double       ratio  = 1.0 / (1.0 - z);

  grad[0] =
    Polynomials::jacobi_polynomial_derivative<double>(
      i, 0, 0, x * ratio, false) *
    ratio *
    Polynomials::jacobi_polynomial_value<double>(j, 0, 0, y * ratio, false) *
    std::pow((1.0 - z), max_ij) *
    Polynomials::jacobi_polynomial_value<double>(k, 2 * max_ij + 2, 0, z, true);
  if constexpr (dim > 1)
    grad[1] =
      Polynomials::jacobi_polynomial_value<double>(i, 0, 0, x * ratio, false) *
      Polynomials::jacobi_polynomial_derivative<double>(
        j, 0, 0, y * ratio, false) *
      ratio * std::pow((1.0 - z), max_ij) *
      Polynomials::jacobi_polynomial_value<double>(
        k, 2 * max_ij + 2, 0, z, true);
  if constexpr (dim > 2)
    grad[2] =
      Polynomials::jacobi_polynomial_derivative<double>(
        i, 0, 0, x * ratio, false) *
        x * ratio * ratio *
        Polynomials::jacobi_polynomial_value<double>(
          j, 0, 0, y * ratio, false) *
        std::pow((1.0 - z), max_ij) *
        Polynomials::jacobi_polynomial_value<double>(
          k, 2 * max_ij + 2, 0, z, true) +
      Polynomials::jacobi_polynomial_value<double>(i, 0, 0, x * ratio, false) *
        Polynomials::jacobi_polynomial_derivative<double>(
          j, 0, 0, y * ratio, false) *
        y * ratio * ratio * std::pow((1.0 - z), max_ij) *
        Polynomials::jacobi_polynomial_value<double>(
          k, 2 * max_ij + 2, 0, z, true) +
      Polynomials::jacobi_polynomial_value<double>(i, 0, 0, x * ratio, false) *
        Polynomials::jacobi_polynomial_value<double>(
          j, 0, 0, y * ratio, false) *
        (-1.0) * max_ij * std::pow((1.0 - z), max_ij - 1) *
        Polynomials::jacobi_polynomial_value<double>(
          k, 2 * max_ij + 2, 0, z, true) +
      Polynomials::jacobi_polynomial_value<double>(i, 0, 0, x * ratio, false) *
        Polynomials::jacobi_polynomial_value<double>(
          j, 0, 0, y * ratio, false) *
        std::pow((1.0 - z), max_ij) *
        Polynomials::jacobi_polynomial_derivative<double>(
          k, 2 * max_ij + 2, 0, 2.0 * z - 1.0, false) *
        2.0;

  for (unsigned int d = 0; d < dim; ++d)
    if (std::fabs(grad[d]) < 1e-14)
      grad[d] = 0.0;

  return grad;
}



template <int dim>
Tensor<1, dim>
ScalarLagrangePolynomialPyramid<dim>::evaluate_orthogonal_basis_derivative(
  const unsigned int i,
  const Point<dim>  &p) const
{
  AssertIndexRange(i, this->n());

  // find corresponding entrance to i
  for (unsigned int j = 0, counter = 0; j <= this->degree(); ++j)
    for (unsigned int k = 0; k <= this->degree(); ++k)
      for (unsigned int l = 0; l <= this->degree() - std::max(j, k);
           ++l, ++counter)
        if (counter == i)
          return evaluate_orthogonal_basis_derivative_by_degree(j, k, l, p);

  DEAL_II_ASSERT_UNREACHABLE();
  return Tensor<1, dim>();
}


template <int dim>
Tensor<2, dim>
ScalarLagrangePolynomialPyramid<dim>::
  evaluate_orthogonal_basis_2nd_derivative_by_degree(const unsigned int i,
                                                     const unsigned int j,
                                                     const unsigned int k,
                                                     const Point<dim>  &p) const
{
  AssertIndexRange(i, this->degree() + 1);
  AssertIndexRange(j, this->degree() + 1);
  AssertIndexRange(k, this->degree() + 1 - std::max(i, j));

  Tensor<2, dim> hessian;
  if constexpr (dim == 3)
    {
      // The basis function is A(xi) B(eta) C(z) with xi = x/(1-z),
      // eta = y/(1-z), the Legendre polynomials A = P_i and B = P_j on
      // [-1,1], and C = (1-z)^m Q(z) with m = max(i,j) and the Jacobi
      // polynomial Q = P_k^{2m+2,0} on [0,1].
      const double       x     = p[0];
      const double       y     = p[1];
      const double       z     = p[2];
      const unsigned int m     = std::max(i, j);
      const int          alpha = 2 * m + 2;

      const double Q =
        Polynomials::jacobi_polynomial_value<double>(k, alpha, 0, z, true);
      const double Q1 =
        Polynomials::jacobi_polynomial_derivative<double>(k, alpha, 0, z, true);
      const double Q2 = Polynomials::jacobi_polynomial_kth_derivative<double>(
        2, k, alpha, 0, z, true);

      // the special cases where 1/(1-z) cancels: Q(z), y Q(z) and x Q(z)
      if (i == 0 && j == 0)
        {
          hessian[2][2] = Q2;
          return hessian;
        }
      else if (i == 0 && j == 1)
        {
          hessian[1][2] = hessian[2][1] = Q1;
          hessian[2][2]                 = y * Q2;
          return hessian;
        }
      else if (i == 1 && j == 0)
        {
          hessian[0][2] = hessian[2][0] = Q1;
          hessian[2][2]                 = x * Q2;
          return hessian;
        }
      else if (std::abs(z - 1.0) < 1e-14)
        // the rational functions are not smooth at the tip
        return hessian;

      const double r   = 1.0 / (1.0 - z);
      const double r2  = r * r;
      const double xi  = x * r;
      const double eta = y * r;

      const double A =
        Polynomials::jacobi_polynomial_value<double>(i, 0, 0, xi, false);
      const double A1 =
        Polynomials::jacobi_polynomial_derivative<double>(i, 0, 0, xi, false);
      const double A2 = Polynomials::jacobi_polynomial_kth_derivative<double>(
        2, i, 0, 0, xi, false);
      const double B =
        Polynomials::jacobi_polynomial_value<double>(j, 0, 0, eta, false);
      const double B1 =
        Polynomials::jacobi_polynomial_derivative<double>(j, 0, 0, eta, false);
      const double B2 = Polynomials::jacobi_polynomial_kth_derivative<double>(
        2, j, 0, 0, eta, false);

      // C and its derivatives, here m >= 1
      const double s  = 1.0 - z;
      const double C  = std::pow(s, m) * Q;
      const double C1 = -1.0 * m * std::pow(s, m - 1) * Q + std::pow(s, m) * Q1;
      const double C2 = (m >= 2 ? m * (m - 1.0) * std::pow(s, m - 2) * Q : 0.) -
                        2.0 * m * std::pow(s, m - 1) * Q1 + std::pow(s, m) * Q2;

      // with d xi/dx = r, d xi/dz = xi r, d eta/dy = r, d eta/dz = eta r and
      // dr/dz = r^2
      hessian[0][0] = A2 * r2 * B * C;
      hessian[1][1] = A * B2 * r2 * C;
      hessian[0][1] = hessian[1][0] = A1 * B1 * r2 * C;
      hessian[0][2] = hessian[2][0] = A2 * xi * r2 * B * C + A1 * r2 * B * C +
                                      A1 * B1 * eta * r2 * C + A1 * r * B * C1;
      hessian[1][2] = hessian[2][1] = A * B2 * eta * r2 * C + A * B1 * r2 * C +
                                      A1 * xi * r2 * B1 * C + A * B1 * r * C1;
      hessian[2][2] = (A2 * xi * xi * r2 + 2 * A1 * xi * r2) * B * C +
                      2 * A1 * xi * B1 * eta * r2 * C +
                      2 * A1 * xi * r * B * C1 +
                      A * (B2 * eta * eta * r2 + 2 * B1 * eta * r2) * C +
                      2 * A * B1 * eta * r * C1 + A * B * C2;
    }
  else
    {
      (void)i;
      (void)j;
      (void)k;
      (void)p;
      DEAL_II_NOT_IMPLEMENTED();
    }

  return hessian;
}



template <int dim>
Tensor<2, dim>
ScalarLagrangePolynomialPyramid<dim>::evaluate_orthogonal_basis_2nd_derivative(
  const unsigned int i,
  const Point<dim>  &p) const
{
  AssertIndexRange(i, this->n());

  // find corresponding entry to i, in the order of
  // evaluate_orthogonal_basis_function()
  for (unsigned int j = 0, counter = 0; j <= this->degree(); ++j)
    for (unsigned int k = 0; k <= this->degree(); ++k)
      for (unsigned int l = 0; l <= this->degree() - std::max(j, k);
           ++l, ++counter)
        if (counter == i)
          return evaluate_orthogonal_basis_2nd_derivative_by_degree(j, k, l, p);

  DEAL_II_ASSERT_UNREACHABLE();
  return Tensor<2, dim>();
}



template <int dim>
Tensor<3, dim>
ScalarLagrangePolynomialPyramid<dim>::compute_3rd_derivative(
  const unsigned int i,
  const Point<dim>  &p) const
{
  // For degree 1, the space is span{1, x, y, z, xy/(1-z)}: a function is a
  // polynomial of degree 1 plus kappa xy/(1-z), and only the rational term
  // has third derivatives. kappa follows from the second derivative
  // d^2/dxdy = kappa/(1-z).
  AssertThrow(this->degree() == 1,
              ExcNotImplemented(
                "Third derivatives are only implemented for degree 1."));
  Tensor<3, dim> result;
  if constexpr (dim == 3)
    {
      // kappa is constant: evaluate it at a point inside the pyramid
      Point<dim> center;
      center[2]          = 0.5;
      const double kappa = this->compute_grad_grad(i, center)[0][1] * 0.5;
      // at the tip, the limit along the axis
      const double s = std::max(1. - p[2], 1e-12);
      const double x = p[0];
      const double y = p[1];

      // the third derivatives of xy/s, symmetric in all indices
      const double d_xyz = 1. / (s * s);
      const double d_xzz = 2. * y / (s * s * s);
      const double d_yzz = 2. * x / (s * s * s);
      const double d_zzz = 6. * x * y / (s * s * s * s);
      for (unsigned int a = 0; a < 3; ++a)
        for (unsigned int b = 0; b < 3; ++b)
          for (unsigned int c = 0; c < 3; ++c)
            {
              const unsigned int n_x = (a == 0) + (b == 0) + (c == 0);
              const unsigned int n_y = (a == 1) + (b == 1) + (c == 1);
              const unsigned int n_z = (a == 2) + (b == 2) + (c == 2);
              double             t   = 0;
              if (n_x == 1 && n_y == 1 && n_z == 1)
                t = d_xyz;
              else if (n_x == 1 && n_z == 2)
                t = d_xzz;
              else if (n_y == 1 && n_z == 2)
                t = d_yzz;
              else if (n_z == 3)
                t = d_zzz;
              result[a][b][c] = kappa * t;
            }
    }
  else
    {
      (void)i;
      (void)p;
      DEAL_II_NOT_IMPLEMENTED();
    }
  return result;
}



template <int dim>
std::string
ScalarLagrangePolynomialPyramid<dim>::name() const
{
  return "ScalarLagrangePolynomialPyramid";
}



template <int dim>
std::unique_ptr<ScalarPolynomialsBase<dim>>
ScalarLagrangePolynomialPyramid<dim>::clone() const
{
  return std::make_unique<ScalarLagrangePolynomialPyramid<dim>>(*this);
}



template class ScalarLagrangePolynomialPyramid<1>;
template class ScalarLagrangePolynomialPyramid<2>;
template class ScalarLagrangePolynomialPyramid<3>;

DEAL_II_NAMESPACE_CLOSE
