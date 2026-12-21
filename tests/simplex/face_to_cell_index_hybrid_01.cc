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


// FiniteElement::face_to_cell_index() for FE_WedgeP and FE_PyramidP on meshes
// of hexahedra, tetrahedra, wedges and pyramids whose faces have all
// orientations: the cell DoF face_to_cell_index(i, f, o) of a wedge or pyramid
// is the DoF i of its face f, and every DoF has the same support point on all
// cells that share it.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_pyramid_p.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_wedge_p.h>
#include <deal.II/fe/mapping.h>

#include <deal.II/grid/tria.h>

#include <deal.II/hp/fe_collection.h>

#include <map>

#include "../tests.h"

#include "pyramid_meshes.h"
#include "wedge_meshes.h"


unsigned int
fe_index(const ReferenceCell<3> &reference_cell)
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



// The orientation to give to face_to_cell_index() for the DoF i of the face f
// in the face's own numbering: as ReferenceCell::face_to_cell_vertices(), it
// takes the vertex of the face as the cell sees it for the faces of
// tetrahedra, wedges and pyramids, i.e., the inverse of the orientation of the
// face in the cell. (For hexahedra, GeometryInfo<3>::face_to_cell_vertices()
// takes the vertex in the face's own numbering instead.)
types::geometric_orientation
face_orientation(const ReferenceCell<3>            &reference_cell,
                 const unsigned int                 f,
                 const types::geometric_orientation combined_orientation)
{
  return reference_cell.face_reference_cell(f).get_inverse_combined_orientation(
    combined_orientation);
}



void
test(Triangulation<3> &tria, const unsigned int degree)
{
  // all elements with equidistant support points
  hp::FECollection<3> fe(FE_Q<3>(QIterated<1>(QTrapezoid<1>(), degree)),
                         FE_SimplexP<3>(degree));
  bool                has_wedges = false, has_pyramids = false;
  for (const auto &cell : tria.active_cell_iterators())
    {
      has_wedges |= (cell->reference_cell() == ReferenceCells::Wedge);
      has_pyramids |= (cell->reference_cell() == ReferenceCells::Pyramid);
    }
  // the elements of the collection must be in the order of fe_index()
  fe.push_back(has_wedges ?
                 static_cast<const FiniteElement<3> &>(FE_WedgeP<3>(degree)) :
                 static_cast<const FiniteElement<3> &>(FE_SimplexP<3>(degree)));
  if (has_pyramids)
    fe.push_back(FE_PyramidP<3>(degree));

  DoFHandler<3> dof_handler(tria);
  for (const auto &cell : dof_handler.active_cell_iterators())
    cell->set_active_fe_index(fe_index(cell->reference_cell()));
  dof_handler.distribute_dofs(fe);

  std::map<types::global_dof_index, Point<3>> support_points;
  unsigned int n_checked = 0, n_wrong_index = 0, n_wrong_point = 0;
  unsigned int n_non_default_orientations = 0;

  std::vector<types::global_dof_index> cell_dofs, face_dofs;
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      const FiniteElement<3> &cell_fe = cell->get_fe();
      const auto &mapping = cell->reference_cell().get_default_linear_mapping();
      cell_dofs.resize(cell_fe.n_dofs_per_cell());
      cell->get_dof_indices(cell_dofs);

      // every DoF has the same support point on all cells
      for (unsigned int i = 0; i < cell_fe.n_dofs_per_cell(); ++i)
        {
          const Point<3> p = mapping.transform_unit_to_real_cell(
            cell, cell_fe.get_unit_support_points()[i]);
          const auto it = support_points.find(cell_dofs[i]);
          if (it == support_points.end())
            support_points[cell_dofs[i]] = p;
          else if (it->second.distance(p) > 1e-10)
            ++n_wrong_point;
        }

      // the cell DoF face_to_cell_index(i, f, o) is the DoF i of the face f
      // (in the face's own numbering) of wedges and pyramids
      if (cell->reference_cell() != ReferenceCells::Wedge &&
          cell->reference_cell() != ReferenceCells::Pyramid)
        continue;
      for (const unsigned int f : cell->face_indices())
        {
          const auto orientation =
            face_orientation(cell->reference_cell(),
                             f,
                             cell->combined_face_orientation(f));
          if (orientation != numbers::default_geometric_orientation)
            ++n_non_default_orientations;

          face_dofs.resize(cell_fe.n_dofs_per_face(f));
          cell->face(f)->get_dof_indices(face_dofs, cell->active_fe_index());
          for (unsigned int i = 0; i < cell_fe.n_dofs_per_face(f); ++i)
            {
              ++n_checked;
              if (cell_dofs[cell_fe.face_to_cell_index(i, f, orientation)] !=
                  face_dofs[i])
                ++n_wrong_index;
            }
        }
    }

  deallog << "degree " << degree << ": " << tria.n_active_cells() << " cells, "
          << dof_handler.n_dofs() << " DoFs, "
          << (n_non_default_orientations > 0 ? "with" : "without")
          << " non-standard face orientations, " << n_checked
          << " face DoFs checked, wrong indices: " << n_wrong_index
          << ", wrong support points: " << n_wrong_point << std::endl;
}



int
main()
{
  initlog();

  for (unsigned int degree = 1; degree <= 2; ++degree)
    {
      {
        deallog.push("hex+wedge");
        Triangulation<3> tria;
        make_wedge_mesh(tria, 2, true);
        test(tria, degree);
        deallog.pop();
      }
      {
        deallog.push("wedge+tet");
        Triangulation<3> tria;
        make_wedge_tetrahedron_mesh(tria, 2);
        test(tria, degree);
        deallog.pop();
      }
    }

  for (unsigned int degree = 1; degree <= 3; ++degree)
    for (unsigned int mesh = 0; mesh < 3; ++mesh)
      {
        deallog.push("pyramid mesh " + std::to_string(mesh));
        Triangulation<3> tria;
        make_pyramid_mesh(tria, 2, mesh);
        test(tria, degree);
        deallog.pop();
      }
}
