// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2021 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#ifndef dealii_fe_fe_p_wedge_h
#define dealii_fe_fe_p_wedge_h

#include <deal.II/base/config.h>

#include <deal.II/base/mutex.h>
#include <deal.II/base/polynomials_wedge.h>

#include <deal.II/fe/fe_poly.h>

DEAL_II_NAMESPACE_OPEN

/**
 * Base class of FE_WedgeP and FE_WedgeDGP.
 *
 * @note Only implemented for 3d.
 *
 * Also see
 * @ref simplex "Simplex support".
 */
template <int dim, int spacedim = dim>
class FE_WedgePoly : public dealii::FE_Poly<dim, spacedim>
{
public:
  /**
   * Constructor.
   */
  FE_WedgePoly(const unsigned int                    degree,
               const internal::GenericDoFsPerObject &dpos,
               const bool                            prolongation_is_additive,
               const typename FiniteElementData<dim>::Conformity conformity);

  /**
   * @copydoc dealii::FiniteElement::convert_generalized_support_point_values_to_dof_values()
   */
  virtual void
  convert_generalized_support_point_values_to_dof_values(
    const std::vector<Vector<double>> &support_point_values,
    std::vector<double>               &nodal_values) const override;

  /**
   * @copydoc dealii::FiniteElement::face_to_cell_index()
   */
  virtual unsigned int
  face_to_cell_index(const unsigned int                 face_dof_index,
                     const unsigned int                 face,
                     const types::geometric_orientation combined_orientation =
                       numbers::default_geometric_orientation) const override;

  /**
   * @copydoc dealii::FiniteElement::get_face_interpolation_matrix()
   *
   * The source element may be defined on another reference cell: its DoFs
   * are taken from its face of the same shape as face @p face_no of this
   * element, see FETools::face_with_same_shape(). The source element needs
   * face support points.
   */
  virtual void
  get_face_interpolation_matrix(const FiniteElement<dim, spacedim> &source_fe,
                                FullMatrix<double> &interpolation_matrix,
                                const unsigned int  face_no) const override;

  /**
   * @copydoc dealii::FiniteElement::get_subface_interpolation_matrix()
   *
   * As get_face_interpolation_matrix(), the source element may be defined on
   * another reference cell.
   */
  virtual void
  get_subface_interpolation_matrix(
    const FiniteElement<dim, spacedim> &source_fe,
    const unsigned int                  subface,
    FullMatrix<double>                 &interpolation_matrix,
    const unsigned int                  face_no) const override;

  /**
   * @copydoc dealii::FiniteElement::hp_constraints_are_implemented()
   */
  virtual bool
  hp_constraints_are_implemented() const override;

  /**
   * @copydoc dealii::FiniteElement::get_prolongation_matrix()
   *
   * Only isotropic refinement into eight wedges is implemented. The matrices
   * interpolate in the support points of the child, and are computed upon
   * the first request.
   */
  virtual const FullMatrix<double> &
  get_prolongation_matrix(
    const unsigned int         child,
    const RefinementCase<dim> &refinement_case =
      RefinementCase<dim>::isotropic_refinement) const override;

  /**
   * @copydoc dealii::FiniteElement::get_restriction_matrix()
   *
   * Only isotropic refinement into eight wedges is implemented. Every
   * support point of the parent takes its value from the first child that
   * contains it.
   */
  virtual const FullMatrix<double> &
  get_restriction_matrix(
    const unsigned int         child,
    const RefinementCase<dim> &refinement_case =
      RefinementCase<dim>::isotropic_refinement) const override;

private:
  /**
   * Compute the prolongation and restriction matrices for isotropic
   * refinement, if not done yet.
   */
  void
  initialize_transfer_matrices() const;

  /**
   * Mutex protecting the initialization of the transfer matrices.
   */
  mutable Threads::Mutex transfer_matrix_mutex;

  /**
   * Whether initialize_transfer_matrices() has computed the matrices.
   */
  mutable bool transfer_matrices_initialized = false;
};

/**
 * Implementation of a scalar Lagrange finite element on a wedge that yields
 * the finite element space of continuous, piecewise polynomials of
 * degree $k$. The corresponding element on simplex (triangular or tetrahedral)
 * cells is FE_SimplexP, on hypercube cells it is FE_Q, and
 * on pyramids it is FE_PyramidP.
 *
 * @note Currently, only linear (degree=1) and quadratic polynomials
 *   (degree=2) are implemented. See also the documentation of
 *   ScalarLagrangePolynomialWedge.
 *
 * Also see
 * @ref simplex "Simplex support".
 */
template <int dim, int spacedim = dim>
class FE_WedgeP : public FE_WedgePoly<dim, spacedim>
{
public:
  /**
   * Constructor.
   */
  FE_WedgeP(const unsigned int degree);

  /**
   * @copydoc dealii::FiniteElement::clone()
   */
  std::unique_ptr<FiniteElement<dim, spacedim>>
  clone() const override;

  /**
   * Return a string that uniquely identifies a finite element. This class
   * returns <tt>FE_WedgeP<dim>(degree)</tt>, with @p dim and @p degree
   * replaced by appropriate values.
   */
  std::string
  get_name() const override;

  /**
   * @copydoc dealii::FiniteElement::compare_for_domination()
   */
  FiniteElementDomination::Domination
  compare_for_domination(const FiniteElement<dim, spacedim> &fe_other,
                         const unsigned int codim) const override;

  /**
   * @copydoc dealii::FiniteElement::hp_vertex_dof_identities()
   */
  std::vector<std::pair<unsigned int, unsigned int>>
  hp_vertex_dof_identities(
    const FiniteElement<dim, spacedim> &fe_other) const override;

  /**
   * @copydoc dealii::FiniteElement::hp_line_dof_identities()
   */
  std::vector<std::pair<unsigned int, unsigned int>>
  hp_line_dof_identities(
    const FiniteElement<dim, spacedim> &fe_other) const override;

  /**
   * @copydoc dealii::FiniteElement::hp_quad_dof_identities()
   */
  std::vector<std::pair<unsigned int, unsigned int>>
  hp_quad_dof_identities(const FiniteElement<dim, spacedim> &fe_other,
                         const unsigned int face_no = 0) const override;
};

/**
 * Implementation of a scalar Lagrange finite element on a wedge that yields
 * the finite element space of discontinuous, piecewise polynomials of
 * degree $k$.
 *
 * @note Currently, only linear (degree=1) and quadratic polynomials
 *   (degree=2) are implemented. See also the documentation of
 *   ScalarLagrangePolynomialWedge.
 *
 * Also see
 * @ref simplex "Simplex support".
 */
template <int dim, int spacedim = dim>
class FE_WedgeDGP : public FE_WedgePoly<dim, spacedim>
{
public:
  /**
   * Constructor.
   */
  FE_WedgeDGP(const unsigned int degree);

  /**
   * @copydoc dealii::FiniteElement::clone()
   */
  std::unique_ptr<FiniteElement<dim, spacedim>>
  clone() const override;

  /**
   * Return a string that uniquely identifies a finite element. This class
   * returns <tt>FE_WedgeDGP<dim>(degree)</tt>, with @p dim and @p degree
   * replaced by appropriate values.
   */
  std::string
  get_name() const override;
};

DEAL_II_NAMESPACE_CLOSE

#endif
