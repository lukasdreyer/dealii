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

#include <deal.II/base/config.h>

#include <deal.II/base/polynomials_barycentric.h>
#include <deal.II/base/qprojector.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_pyramid_p.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_simplex_p_bubbles.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/fe/fe_wedge_p.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <algorithm>

DEAL_II_NAMESPACE_OPEN

namespace
{
  /**
   * Helper function to set up the dpo vector of FE_WedgeP for a given @p degree.
   */
  internal::GenericDoFsPerObject
  get_dpo_vector_fe_wedge_p(const unsigned int degree)
  {
    Assert(degree > 0, ExcNotImplemented());

    internal::GenericDoFsPerObject dpo;

    const unsigned int n_dofs_total =
      (degree + 1) * (degree + 1) * (degree + 2) / 2;

    const unsigned int n_dofs_per_line = degree - 1;

    const unsigned int n_dofs_per_tri =
      degree > 1 ? (degree - 2) * (degree - 1) / 2 : 0;

    const unsigned int n_dofs_per_quad = (degree - 1) * (degree - 1);

    const unsigned int n_dof_per_volume =
      n_dofs_total - 6 - 9 * n_dofs_per_line - 2 * n_dofs_per_tri -
      3 * n_dofs_per_quad;

    const unsigned int n_dof_per_tri_inclusive =
      (degree + 1) * (degree + 2) / 2;

    const unsigned int n_dofs_per_quad_inclusive = (degree + 1) * (degree + 1);

    dpo.dofs_per_object_exclusive = {{1},
                                     {n_dofs_per_line},
                                     {n_dofs_per_tri,
                                      n_dofs_per_tri,
                                      n_dofs_per_quad,
                                      n_dofs_per_quad,
                                      n_dofs_per_quad},
                                     {n_dof_per_volume}};

    dpo.dofs_per_object_inclusive = {{1},
                                     {n_dofs_per_line + 2},
                                     {n_dof_per_tri_inclusive,
                                      n_dof_per_tri_inclusive,
                                      n_dofs_per_quad_inclusive,
                                      n_dofs_per_quad_inclusive,
                                      n_dofs_per_quad_inclusive},
                                     {n_dofs_total}};

    dpo.object_index = {
      {},
      {6},
      {6 + 9 * n_dofs_per_line,
       6 + 9 * n_dofs_per_line + n_dofs_per_tri,
       6 + 9 * n_dofs_per_line + 2 * n_dofs_per_tri,
       6 + 9 * n_dofs_per_line + 2 * n_dofs_per_tri + n_dofs_per_quad,
       6 + 9 * n_dofs_per_line + 2 * n_dofs_per_tri + 2 * n_dofs_per_quad},
      {6 + 9 * n_dofs_per_line + 2 * n_dofs_per_tri + 3 * n_dofs_per_quad}};

    dpo.first_object_index_on_face = {{},
                                      {3, 3, 4, 4, 4},
                                      {3 + 3 * n_dofs_per_line,
                                       3 + 3 * n_dofs_per_line,
                                       4 + 4 * n_dofs_per_line,
                                       4 + 4 * n_dofs_per_line,
                                       4 + 4 * n_dofs_per_line}};

    return dpo;
  }

  /**
   * Helper function to set up the dpo vector of FE_WedgeDGP for a given @p degree.
   */
  internal::GenericDoFsPerObject
  get_dpo_vector_fe_wedge_dgp(const unsigned int degree)
  {
    Assert(degree > 0, ExcNotImplemented());

    const unsigned int n_dofs = (degree + 1) * (degree + 1) * (degree + 2) / 2;

    return internal::expand<3>({{0, 0, 0, n_dofs}}, ReferenceCells::Wedge);
  }
} // namespace



template <int dim, int spacedim>
FE_WedgePoly<dim, spacedim>::FE_WedgePoly(
  const unsigned int                                degree,
  const internal::GenericDoFsPerObject             &dpos,
  const bool                                        prolongation_is_additive,
  const typename FiniteElementData<dim>::Conformity conformity)
  : dealii::FE_Poly<dim, spacedim>(
      ScalarLagrangePolynomialWedge<dim>(degree),
      FiniteElementData<dim>(dpos,
                             reinterpret_cast<const ReferenceCell<dim> &>(
                               ReferenceCells::Wedge),
                             1,
                             degree,
                             conformity),
      std::vector<bool>(
        FiniteElementData<dim>(dpos,
                               reinterpret_cast<const ReferenceCell<dim> &>(
                                 ReferenceCells::Wedge),
                               1,
                               degree)
          .dofs_per_cell,
        prolongation_is_additive),
      std::vector<ComponentMask>(
        FiniteElementData<dim>(dpos,
                               reinterpret_cast<const ReferenceCell<dim> &>(
                                 ReferenceCells::Wedge),
                               1,
                               degree)
          .dofs_per_cell,
        ComponentMask(std::vector<bool>(1, true))))
{
  AssertDimension(dim, 3);

  Assert(1 <= degree && degree <= 2, ExcNotImplemented());

  const FE_SimplexP<2> fe_triangle(degree);
  const FE_Q<1>        fe_line(degree);
  const FE_Q<2>        fe_quad(degree);

  this->unit_support_points = internal::get_wedge_support_points<dim>(degree);

  this->unit_face_support_points.resize(this->reference_cell().n_faces());

  for (const auto f : this->reference_cell().face_indices())
    if (this->reference_cell().face_reference_cell(f) ==
        ReferenceCells::Triangle)
      for (const auto &p : fe_triangle.get_unit_support_points())
        this->unit_face_support_points[f].emplace_back(p[0], p[1]);
    else if (this->reference_cell().face_reference_cell(f) ==
             ReferenceCells::Quadrilateral)
      for (const auto &p : fe_quad.get_unit_support_points())
        this->unit_face_support_points[f].emplace_back(p[0], p[1]);
    else
      DEAL_II_ASSERT_UNREACHABLE();
}



template <int dim, int spacedim>
void
FE_WedgePoly<dim, spacedim>::
  convert_generalized_support_point_values_to_dof_values(
    const std::vector<Vector<double>> &support_point_values,
    std::vector<double>               &nodal_values) const
{
  AssertDimension(support_point_values.size(),
                  this->get_unit_support_points().size());
  AssertDimension(support_point_values.size(), nodal_values.size());
  AssertDimension(this->dofs_per_cell, nodal_values.size());

  for (unsigned int i = 0; i < this->dofs_per_cell; ++i)
    {
      AssertDimension(support_point_values[i].size(), 1);

      nodal_values[i] = support_point_values[i](0);
    }
}



template <int dim, int spacedim>
unsigned int
FE_WedgePoly<dim, spacedim>::face_to_cell_index(
  const unsigned int                 face_dof_index,
  const unsigned int                 face,
  const types::geometric_orientation combined_orientation) const
{
  return FETools::face_to_cell_index(*this,
                                     face_dof_index,
                                     face,
                                     combined_orientation);
}


namespace
{
  /**
   * Evaluate the shape functions of @p fe that belong to its face @p face_no
   * at the @p points, which are the support points of the DoFs of another
   * element on that face (or a child of it), mapped to the reference cell of
   * @p fe.
   */
  template <int dim, int spacedim>
  void
  interpolate_wedge_face_shape_functions(
    const FiniteElement<dim, spacedim> &fe,
    const unsigned int                  face_no,
    const std::vector<Point<dim>>      &points,
    FullMatrix<double>                 &interpolation_matrix)
  {
    AssertDimension(interpolation_matrix.m(), points.size());
    AssertDimension(interpolation_matrix.n(), fe.n_dofs_per_face(face_no));

    const double eps = 2e-13 * fe.degree * (dim - 1);

    for (unsigned int i = 0; i < points.size(); ++i)
      for (unsigned int j = 0; j < fe.n_dofs_per_face(face_no); ++j)
        {
          double matrix_entry =
            fe.shape_value(fe.face_to_cell_index(j, face_no), points[i]);

          // Correct the interpolated value. I.e. if it is close to 1 or
          // 0, make it exactly 1 or 0. Unfortunately, this is required to
          // avoid problems with higher order elements.
          if (std::fabs(matrix_entry - 1.0) < eps)
            matrix_entry = 1.0;
          if (std::fabs(matrix_entry) < eps)
            matrix_entry = 0.0;

          interpolation_matrix(i, j) = matrix_entry;
        }

    if constexpr (running_in_debug_mode())
      {
        // the shape functions of the face add up to one on the face
        for (unsigned int i = 0; i < points.size(); ++i)
          {
            double sum = 0.;
            for (unsigned int j = 0; j < fe.n_dofs_per_face(face_no); ++j)
              sum += interpolation_matrix(i, j);

            Assert(std::fabs(sum - 1) < eps, ExcInternalError());
          }
      }
  }
} // namespace



template <int dim, int spacedim>
void
FE_WedgePoly<dim, spacedim>::get_face_interpolation_matrix(
  const FiniteElement<dim, spacedim> &source_fe,
  FullMatrix<double>                 &interpolation_matrix,
  const unsigned int                  face_no) const
{
  if (dynamic_cast<const FE_Nothing<dim, spacedim> *>(&source_fe) != nullptr)
    // nothing to do here, the FE_Nothing has no degrees of freedom anyway
    return;

  const unsigned int source_face_no =
    FETools::face_with_same_shape(source_fe, this->reference_cell(), face_no);

  AssertDimension(interpolation_matrix.m(),
                  source_fe.n_dofs_per_face(source_face_no));
  AssertDimension(interpolation_matrix.n(), this->n_dofs_per_face(face_no));
  AssertThrow(
    source_fe.n_components() == 1 &&
      source_fe.has_face_support_points(source_face_no),
    (typename FiniteElement<dim, spacedim>::ExcInterpolationNotImplemented()));

  const Quadrature<dim - 1> source_face_support_points(
    source_fe.get_unit_face_support_points(source_face_no));
  interpolate_wedge_face_shape_functions(
    *this,
    face_no,
    QProjector<dim>::project_to_face(this->reference_cell(),
                                     source_face_support_points,
                                     face_no,
                                     numbers::default_geometric_orientation)
      .get_points(),
    interpolation_matrix);
}



template <int dim, int spacedim>
void
FE_WedgePoly<dim, spacedim>::get_subface_interpolation_matrix(
  const FiniteElement<dim, spacedim> &source_fe,
  const unsigned int                  subface,
  FullMatrix<double>                 &interpolation_matrix,
  const unsigned int                  face_no) const
{
  if (dynamic_cast<const FE_Nothing<dim, spacedim> *>(&source_fe) != nullptr)
    // nothing to do here, the FE_Nothing has no degrees of freedom anyway
    return;

  const unsigned int source_face_no =
    FETools::face_with_same_shape(source_fe, this->reference_cell(), face_no);

  AssertDimension(interpolation_matrix.m(),
                  source_fe.n_dofs_per_face(source_face_no));
  AssertDimension(interpolation_matrix.n(), this->n_dofs_per_face(face_no));
  AssertThrow(
    source_fe.n_components() == 1 &&
      source_fe.has_face_support_points(source_face_no),
    (typename FiniteElement<dim, spacedim>::ExcInterpolationNotImplemented()));

  const Quadrature<dim - 1> source_face_support_points(
    source_fe.get_unit_face_support_points(source_face_no));
  interpolate_wedge_face_shape_functions(
    *this,
    face_no,
    QProjector<dim>::project_to_subface(
      this->reference_cell(),
      source_face_support_points,
      face_no,
      subface,
      numbers::default_geometric_orientation,
      RefinementCase<dim - 1>::isotropic_refinement)
      .get_points(),
    interpolation_matrix);
}



template <int dim, int spacedim>
bool
FE_WedgePoly<dim, spacedim>::hp_constraints_are_implemented() const
{
  return true;
}



template <int dim, int spacedim>
void
FE_WedgePoly<dim, spacedim>::initialize_transfer_matrices() const
{
  if constexpr (dim != 3)
    {
      DEAL_II_NOT_IMPLEMENTED();
    }
  else
    {
      const unsigned int ref_case = RefinementCase<dim>::isotropic_refinement;
      const unsigned int n_dofs   = this->n_dofs_per_cell();

      std::lock_guard<std::mutex> lock(transfer_matrix_mutex);
      if (transfer_matrices_initialized)
        return;

      AssertDimension(this->unit_support_points.size(), n_dofs);
      const ReferenceCell<dim> reference_cell = this->reference_cell();

      // The children of the isotropic refinement of the reference wedge are
      // affine images of it, x = v_0 + A xi, with the vertices v_k of the
      // child.
      Triangulation<dim> tria;
      GridGenerator::reference_cell(tria, reference_cell);
      tria.refine_global(1);
      const auto parent = tria.begin(0);
      AssertDimension(parent->n_children(),
                      reference_cell.n_isotropic_children());

      std::vector<FullMatrix<double>> prolongation(parent->n_children(),
                                                   FullMatrix<double>(n_dofs,
                                                                      n_dofs));
      std::vector<FullMatrix<double>> restriction(parent->n_children(),
                                                  FullMatrix<double>(n_dofs,
                                                                     n_dofs));
      std::vector<bool>               parent_point_done(n_dofs, false);
      const double                    eps = 1e-12;

      for (unsigned int c = 0; c < parent->n_children(); ++c)
        {
          const auto   child = parent->child(c);
          Tensor<2, 3> A;
          for (unsigned int d = 0; d < 3; ++d)
            for (unsigned int e = 0; e < 3; ++e)
              A[e][d] = child->vertex(d + 1)[e] - child->vertex(0)[e];
          const Tensor<2, 3> A_inverse = invert(A);
          const auto         to_parent = [&](const Point<dim> &xi) {
            return Point<dim>(child->vertex(0) + A * xi);
          };
          for (const unsigned int v : reference_cell.vertex_indices())
            Assert(to_parent(reference_cell.vertex(v))
                       .distance(child->vertex(v)) < eps,
                   ExcInternalError());

          // a child DoF is the value of the parent function at its support
          // point
          for (unsigned int i = 0; i < n_dofs; ++i)
            {
              const Point<dim> x = to_parent(this->unit_support_points[i]);
              for (unsigned int j = 0; j < n_dofs; ++j)
                {
                  const double value    = this->shape_value(j, x);
                  prolongation[c](i, j) = std::abs(value) < eps ? 0. : value;
                }
            }

          // a parent DoF is the value of the function on the first child that
          // contains its support point
          for (unsigned int i = 0; i < n_dofs; ++i)
            if (!parent_point_done[i])
              {
                const Point<dim> xi(A_inverse * (this->unit_support_points[i] -
                                                 child->vertex(0)));
                if (reference_cell.contains_point(xi, eps))
                  {
                    parent_point_done[i] = true;
                    for (unsigned int j = 0; j < n_dofs; ++j)
                      {
                        const double value = this->shape_value(j, xi);
                        restriction[c](i, j) =
                          std::abs(value) < eps ? 0. : value;
                      }
                  }
              }
        }
      Assert(std::all_of(parent_point_done.begin(),
                         parent_point_done.end(),
                         [](const bool done) { return done; }),
             ExcInternalError());

      auto &this_nonconst = const_cast<FE_WedgePoly<dim, spacedim> &>(*this);
      for (unsigned int c = 0; c < parent->n_children(); ++c)
        {
          this_nonconst.restriction[ref_case - 1][c] =
            std::move(restriction[c]);
          this_nonconst.prolongation[ref_case - 1][c] =
            std::move(prolongation[c]);
        }
      transfer_matrices_initialized = true;
    }
}



template <int dim, int spacedim>
const FullMatrix<double> &
FE_WedgePoly<dim, spacedim>::get_prolongation_matrix(
  const unsigned int         child,
  const RefinementCase<dim> &refinement_case) const
{
  Assert(refinement_case == RefinementCase<dim>::isotropic_refinement,
         ExcNotImplemented());
  AssertIndexRange(child, this->reference_cell().n_isotropic_children());
  initialize_transfer_matrices();
  return this->prolongation[refinement_case - 1][child];
}



template <int dim, int spacedim>
const FullMatrix<double> &
FE_WedgePoly<dim, spacedim>::get_restriction_matrix(
  const unsigned int         child,
  const RefinementCase<dim> &refinement_case) const
{
  Assert(refinement_case == RefinementCase<dim>::isotropic_refinement,
         ExcNotImplemented());
  AssertIndexRange(child, this->reference_cell().n_isotropic_children());
  initialize_transfer_matrices();
  return this->restriction[refinement_case - 1][child];
}


template <int dim, int spacedim>
FE_WedgeP<dim, spacedim>::FE_WedgeP(const unsigned int degree)
  : FE_WedgePoly<dim, spacedim>(degree,
                                get_dpo_vector_fe_wedge_p(degree),
                                false,
                                FiniteElementData<dim>::H1)
{}



template <int dim, int spacedim>
std::unique_ptr<FiniteElement<dim, spacedim>>
FE_WedgeP<dim, spacedim>::clone() const
{
  return std::make_unique<FE_WedgeP<dim, spacedim>>(*this);
}



template <int dim, int spacedim>
std::string
FE_WedgeP<dim, spacedim>::get_name() const
{
  std::ostringstream namebuf;
  namebuf << "FE_WedgeP<" << Utilities::dim_string(dim, spacedim) << ">("
          << this->degree << ")";

  return namebuf.str();
}



template <int dim, int spacedim>
FiniteElementDomination::Domination
FE_WedgeP<dim, spacedim>::compare_for_domination(
  const FiniteElement<dim, spacedim> &fe_other,
  const unsigned int                  codim) const
{
  Assert(codim <= dim, ExcImpossibleInDim(dim));

  // vertex/line/face domination
  // (if fe_other is derived from FE_SimplexDGP)
  // ------------------------------------
  if (codim > 0)
    if (dynamic_cast<const FE_SimplexDGP<dim, spacedim> *>(&fe_other) !=
        nullptr)
      // there are no requirements between continuous and discontinuous
      // elements
      return FiniteElementDomination::no_requirements;


  // vertex/line/face domination
  // (if fe_other is not derived from FE_SimplexDGP)
  // & cell domination
  // ----------------------------------------
  if (const FE_WedgeP<dim, spacedim> *fe_wp_other =
        dynamic_cast<const FE_WedgeP<dim, spacedim> *>(&fe_other))
    {
      if (this->degree < fe_wp_other->degree)
        return FiniteElementDomination::this_element_dominates;
      else if (this->degree == fe_wp_other->degree)
        return FiniteElementDomination::either_element_can_dominate;
      else
        return FiniteElementDomination::other_element_dominates;
    }
  else if (const FE_SimplexP<dim, spacedim> *fe_p_other =
             dynamic_cast<const FE_SimplexP<dim, spacedim> *>(&fe_other))
    {
      if (this->degree < fe_p_other->degree)
        return FiniteElementDomination::this_element_dominates;
      else if (this->degree == fe_p_other->degree)
        return FiniteElementDomination::either_element_can_dominate;
      else
        return FiniteElementDomination::other_element_dominates;
    }
  else if (const FE_Q<dim, spacedim> *fe_q_other =
             dynamic_cast<const FE_Q<dim, spacedim> *>(&fe_other))
    {
      if (this->degree < fe_q_other->degree)
        return FiniteElementDomination::this_element_dominates;
      else if (this->degree == fe_q_other->degree)
        return FiniteElementDomination::either_element_can_dominate;
      else
        return FiniteElementDomination::other_element_dominates;
    }
  else if (const FE_PyramidP<dim, spacedim> *fe_p_other =
             dynamic_cast<const FE_PyramidP<dim, spacedim> *>(&fe_other))
    {
      if (this->degree < fe_p_other->degree)
        return FiniteElementDomination::this_element_dominates;
      else if (this->degree == fe_p_other->degree)
        return FiniteElementDomination::either_element_can_dominate;
      else
        return FiniteElementDomination::other_element_dominates;
    }
  else if (const FE_Nothing<dim> *fe_nothing =
             dynamic_cast<const FE_Nothing<dim> *>(&fe_other))
    {
      if (fe_nothing->is_dominating())
        return FiniteElementDomination::other_element_dominates;
      else
        // the FE_Nothing has no degrees of freedom and it is typically used
        // in a context where we don't require any continuity along the
        // interface
        return FiniteElementDomination::no_requirements;
    }

  DEAL_II_NOT_IMPLEMENTED();
  return FiniteElementDomination::neither_element_dominates;
}



template <int dim, int spacedim>
std::vector<std::pair<unsigned int, unsigned int>>
FE_WedgeP<dim, spacedim>::hp_vertex_dof_identities(
  const FiniteElement<dim, spacedim> &fe_other) const
{
  (void)fe_other;

  Assert((dynamic_cast<const FE_SimplexP<dim, spacedim> *>(&fe_other)) ||
           (dynamic_cast<const FE_Q<dim, spacedim> *>(&fe_other)) ||
           (dynamic_cast<const FE_PyramidP<dim, spacedim> *>(&fe_other)) ||
           (dynamic_cast<const FE_WedgeP<dim, spacedim> *>(&fe_other)),
         ExcNotImplemented());

  return {{0, 0}};
}



template <int dim, int spacedim>
std::vector<std::pair<unsigned int, unsigned int>>
FE_WedgeP<dim, spacedim>::hp_line_dof_identities(
  const FiniteElement<dim, spacedim> &fe_other) const
{
  Assert((dynamic_cast<const FE_SimplexP<dim, spacedim> *>(&fe_other)) ||
           (dynamic_cast<const FE_Q<dim, spacedim> *>(&fe_other)) ||
           (dynamic_cast<const FE_PyramidP<dim, spacedim> *>(&fe_other)) ||
           (dynamic_cast<const FE_WedgeP<dim, spacedim> *>(&fe_other)),
         ExcNotImplemented());

  std::vector<std::pair<unsigned int, unsigned int>> identities;
  // check if the support points are the same location on the line
  // to avoid rescaling for pyramids use the support points on the faces
  const auto &face_support_points = this->get_unit_face_support_points(0);
  const auto &face_support_points_other =
    fe_other.get_unit_face_support_points(0);

  // now just compare the DoFs on the line going from [0,0] to [1,0]
  // for a triangular face that is the first line
  // for a quad face that is the third line
  // adjust the offsets accordingly
  // face number 0 of the wedge is a triangle
  const unsigned int offset =
    this->reference_cell().face_reference_cell(0).n_vertices();

  const unsigned int offset_other =
    fe_other.reference_cell().face_reference_cell(0).is_hyper_cube() ?
      fe_other.reference_cell().face_reference_cell(0).n_vertices() +
        2 * fe_other.n_dofs_per_line() :
      fe_other.reference_cell().face_reference_cell(0).n_vertices();

  // now get the identities
  for (unsigned int i = 0; i < this->n_dofs_per_line(); ++i)
    for (unsigned int j = 0; j < fe_other.n_dofs_per_line(); ++j)
      if (face_support_points[i + offset].distance(
            face_support_points_other[j + offset_other]) < 1e-14)
        identities.emplace_back(i, j);

  return identities;
}



template <int dim, int spacedim>
std::vector<std::pair<unsigned int, unsigned int>>
FE_WedgeP<dim, spacedim>::hp_quad_dof_identities(
  const FiniteElement<dim, spacedim> &fe_other,
  const unsigned int                  face_no) const
{
  AssertIndexRange(face_no, 5);

  std::vector<std::pair<unsigned int, unsigned int>> result;
  unsigned int                                       face_no_neighbor;

  if (face_no < 2)
    {
      // triangular face
      Assert((dynamic_cast<const FE_SimplexP<dim, spacedim> *>(&fe_other)) ||
               (dynamic_cast<const FE_PyramidP<dim, spacedim> *>(&fe_other)) ||
               (dynamic_cast<const FE_WedgeP<dim, spacedim> *>(&fe_other)),
             ExcNotImplemented());
      if ((dynamic_cast<const FE_PyramidP<dim, spacedim> *>(&fe_other)))
        face_no_neighbor = 1;
      else
        face_no_neighbor = 0;
    }
  else
    {
      // quad face
      Assert((dynamic_cast<const FE_Q<dim, spacedim> *>(&fe_other)) ||
               (dynamic_cast<const FE_PyramidP<dim, spacedim> *>(&fe_other)) ||
               (dynamic_cast<const FE_WedgeP<dim, spacedim> *>(&fe_other)),
             ExcNotImplemented());
      if ((dynamic_cast<const FE_WedgeP<dim, spacedim> *>(&fe_other)))
        face_no_neighbor = 2;
      else
        face_no_neighbor = 0;
    }

  // compare the face support points
  const auto &face_support_points = this->get_unit_face_support_points(face_no);
  const auto &face_support_points_other =
    fe_other.get_unit_face_support_points(face_no_neighbor);

  // get the offsets to skip vertices and lines
  const auto face_reference_cell =
    this->reference_cell().face_reference_cell(face_no);
  Assert(face_reference_cell ==
           fe_other.reference_cell().face_reference_cell(face_no_neighbor),
         ExcInternalError());

  const auto offset = face_reference_cell.n_vertices() +
                      face_reference_cell.n_lines() * this->n_dofs_per_line();

  const auto offset_other =
    face_reference_cell.n_vertices() +
    face_reference_cell.n_lines() * fe_other.n_dofs_per_line();

  // now compare the points
  for (unsigned int i = 0; i < this->n_dofs_per_quad(face_no); ++i)
    for (unsigned int j = 0; j < fe_other.n_dofs_per_quad(face_no_neighbor);
         ++j)
      if (face_support_points[i + offset].distance(
            face_support_points_other[j + offset_other]) < 1e-14)
        result.emplace_back(i, j);
  return result;
}



template <int dim, int spacedim>
FE_WedgeDGP<dim, spacedim>::FE_WedgeDGP(const unsigned int degree)
  : FE_WedgePoly<dim, spacedim>(degree,
                                get_dpo_vector_fe_wedge_dgp(degree),
                                true,
                                FiniteElementData<dim>::L2)
{}



template <int dim, int spacedim>
std::unique_ptr<FiniteElement<dim, spacedim>>
FE_WedgeDGP<dim, spacedim>::clone() const
{
  return std::make_unique<FE_WedgeDGP<dim, spacedim>>(*this);
}



template <int dim, int spacedim>
std::string
FE_WedgeDGP<dim, spacedim>::get_name() const
{
  std::ostringstream namebuf;
  namebuf << "FE_WedgeDGP<" << Utilities::dim_string(dim, spacedim) << ">("
          << this->degree << ")";

  return namebuf.str();
}

// explicit instantiations
#include "fe/fe_wedge_p.inst"

DEAL_II_NAMESPACE_CLOSE
