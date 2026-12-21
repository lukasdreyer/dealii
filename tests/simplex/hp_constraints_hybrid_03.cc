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


// Like hp_constraints_hybrid_01, but also on locally refined meshes (subface
// interpolation matrices). Needs CellAccessor::neighbor_child_on_subface() for
// tetrahedra, wedges and pyramids.
//
// Hanging node and hp constraints between FE_Q, FE_SimplexP, FE_WedgeP and
// FE_PyramidP on meshes of hexahedra, tetrahedra, wedges and pyramids whose
// faces have all orientations, with different degrees on neighboring cells
// (face interpolation matrices between elements on different reference cells)
// and with locally refined cells (subface interpolation matrices): a function
// with arbitrary DoF values is continuous after the constraints are applied.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_pyramid_p.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_wedge_p.h>

#include <deal.II/grid/tria.h>

#include <deal.II/hp/fe_collection.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>

#include "../tests.h"

#include "pyramid_meshes.h"
#include "wedge_meshes.h"


unsigned int
shape_index(const ReferenceCell<3> &reference_cell)
{
  if (reference_cell == ReferenceCells::Hexahedron)
    return 0;
  else if (reference_cell == ReferenceCells::Tetrahedron)
    return 1;
  else if (reference_cell == ReferenceCells::Wedge)
    return 2;
  else
    return 3;
}



// All cells of the meshes here are affine images of their reference cells:
// map a point back with the vertices 0, 1, 2 and the last one.
Point<3>
real_to_unit(const DoFHandler<3>::active_cell_iterator &cell, const Point<3> &x)
{
  const auto         reference_cell = cell->reference_cell();
  const unsigned int v[4] = {0, 1, 2, reference_cell.n_vertices() - 1};
  Tensor<2, 3>       A, B;
  for (unsigned int d = 0; d < 3; ++d)
    for (unsigned int e = 0; e < 3; ++e)
      {
        A[e][d] =
          reference_cell.vertex(v[d + 1])[e] - reference_cell.vertex(v[0])[e];
        B[e][d] = cell->vertex(v[d + 1])[e] - cell->vertex(v[0])[e];
      }
  return reference_cell.vertex(v[0]) +
         A * (invert(B) * (x - cell->vertex(v[0])));
}



double
value_at(const DoFHandler<3>::active_cell_iterator &cell,
         const Point<3>                            &x,
         const Vector<double>                      &solution)
{
  const Point<3> p = real_to_unit(cell, x);
  AssertThrow(cell->reference_cell().contains_point(p, 1e-10),
              ExcInternalError());
  std::vector<types::global_dof_index> dofs(cell->get_fe().n_dofs_per_cell());
  cell->get_dof_indices(dofs);
  double value = 0;
  for (unsigned int i = 0; i < dofs.size(); ++i)
    value += solution[dofs[i]] * cell->get_fe().shape_value(i, p);
  return value;
}



void
test(Triangulation<3>  &tria,
     const unsigned int degree,
     const bool         p_adaptive,
     const bool         refine)
{
  if (refine)
    {
      for (const auto &cell : tria.active_cell_iterators())
        if (cell->active_cell_index() % 3 == 0)
          cell->set_refine_flag();
      tria.execute_coarsening_and_refinement();
    }

  // the elements of degree `degree` and `degree + 1` with equidistant support
  // points; index 4 * (degree - degree) + shape_index(reference cell)
  hp::FECollection<3> fe;
  for (unsigned int p = degree; p <= degree + 1; ++p)
    {
      fe.push_back(FE_Q<3>(QIterated<1>(QTrapezoid<1>(), p)));
      fe.push_back(FE_SimplexP<3>(p));
      // the wedges are only implemented up to degree 2, and the pyramids up
      // to degree 3
      if (p <= 2)
        fe.push_back(FE_WedgeP<3>(p));
      else
        fe.push_back(FE_SimplexP<3>(p));
      fe.push_back(FE_PyramidP<3>(p));
    }

  DoFHandler<3> dof_handler(tria);
  for (const auto &cell : dof_handler.active_cell_iterators())
    cell->set_active_fe_index(
      shape_index(cell->reference_cell()) +
      ((p_adaptive && cell->active_cell_index() % 2 == 1) ? 4 : 0));
  dof_handler.distribute_dofs(fe);

  AffineConstraints<double> constraints;
  DoFTools::make_hanging_node_constraints(dof_handler, constraints);
  constraints.close();

  Vector<double> solution(dof_handler.n_dofs());
  for (unsigned int i = 0; i < solution.size(); ++i)
    solution[i] = std::sin(1. + 3. * i);
  constraints.distribute(solution);

  // compare the values of the two cells at points of each face
  double       max_jump = 0;
  unsigned int n_faces  = 0;
  for (const auto &cell : dof_handler.active_cell_iterators())
    for (const unsigned int f : cell->face_indices())
      if (!cell->at_boundary(f) && cell->neighbor(f)->is_active())
        {
          ++n_faces;
          const auto            neighbor = cell->neighbor(f);
          std::vector<Point<3>> face_vertices;
          const auto            face = cell->face(f);
          for (const unsigned int v : face->vertex_indices())
            face_vertices.push_back(face->vertex(v));
          const unsigned int n = face_vertices.size();
          for (unsigned int k = 0; k < n; ++k)
            {
              const Point<3> x = 0.55 * face_vertices[k] +
                                 0.3 * face_vertices[(k + 1) % n] +
                                 0.15 * face_vertices[(k + 2) % n];
              max_jump = std::max(max_jump,
                                  std::abs(value_at(cell, x, solution) -
                                           value_at(neighbor, x, solution)));
            }
        }

  deallog << "degree " << degree << (p_adaptive ? " and " : "")
          << (p_adaptive ? std::to_string(degree + 1) : std::string())
          << (refine ? ", refined" : "") << ": " << tria.n_active_cells()
          << " cells, " << dof_handler.n_dofs() << " DoFs, "
          << constraints.n_constraints() << " constraints, " << n_faces
          << " faces, continuous: " << (max_jump < 1e-10 ? "yes" : "no")
          << std::endl;
}



int
main()
{
  initlog();

  // all cells have the same degree: with different degrees on the children
  // of a refined face, make_hanging_node_constraints() assumes that all faces
  // of the elements have the same number of DoFs
  const bool p_adaptive = false, refine = true;

  // the wedges are only implemented up to degree 2
  for (unsigned int degree = 1; degree <= 2; ++degree)
    {
      {
        deallog.push("hex+wedge");
        Triangulation<3> tria;
        make_wedge_mesh(tria, 2, true);
        test(tria, degree, p_adaptive, refine);
        deallog.pop();
      }
      {
        deallog.push("wedge+tet");
        Triangulation<3> tria;
        make_wedge_tetrahedron_mesh(tria, 2);
        test(tria, degree, p_adaptive, refine);
        deallog.pop();
      }
    }

  // the collection also has the elements of degree + 1, and the pyramids are
  // only implemented up to degree 3
  for (unsigned int degree = 1; degree + 1 <= 3; ++degree)
    for (unsigned int mesh = 0; mesh < 3; ++mesh)
      {
        deallog.push("pyramid mesh " + std::to_string(mesh));
        Triangulation<3> tria;
        make_pyramid_mesh(tria, 2, mesh);
        test(tria, degree, p_adaptive, refine);
        deallog.pop();
      }
}
