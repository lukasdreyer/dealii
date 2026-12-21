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


// FESubfaceValues on tetrahedra whose refined neighbors share faces in all
// orientations (ReferenceCell::equivalent_refinement_choice() for triangular
// faces): with a one-point quadrature at the center of the reference
// triangle, the quadrature point of subface s must be the center of child s
// of the face. The orientations 2 and 4 (rotations) occur where tetrahedra
// meet refined wedges.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <map>
#include <string>

#include "../tests.h"

#include "wedge_meshes.h"


void
check(const std::string &name, Triangulation<3> &tria)
{
  const FE_SimplexP<3>   fe(1);
  const MappingFE<3>     mapping(fe);
  const QGaussSimplex<2> quadrature(1);
  FESubfaceValues<3>     fe_values(mapping,
                                   fe,
                                   quadrature,
                                   update_quadrature_points);

  std::map<unsigned int, unsigned int> orientations;
  unsigned int                         n_errors = 0;
  for (const auto &cell : tria.active_cell_iterators())
    if (cell->reference_cell() == ReferenceCells::Tetrahedron)
      for (const unsigned int f : cell->face_indices())
        if (!cell->at_boundary(f) && cell->face(f)->has_children())
          {
            ++orientations[cell->combined_face_orientation(f)];
            for (unsigned int s = 0; s < cell->face(f)->n_children(); ++s)
              {
                fe_values.reinit(cell, f, s);
                if (fe_values.quadrature_point(0).distance(
                      cell->face(f)->child(s)->center()) > 1e-12)
                  ++n_errors;
              }
          }

  deallog.push(name);
  deallog << "orientations of hanging faces:";
  for (const auto &[orientation, count] : orientations)
    deallog << ' ' << orientation << ':' << count;
  deallog << ", errors " << n_errors << std::endl;
  deallog.pop();
}



int
main()
{
  initlog();

  {
    Triangulation<3> hypercubes, tria;
    GridGenerator::non_standard_orientation_mesh(
      hypercubes, false, true, true, false);
    GridGenerator::convert_hypercube_to_simplex_mesh(hypercubes, tria);
    unsigned int i = 0;
    for (const auto &cell : tria.active_cell_iterators())
      if (i++ % 3 == 0)
        cell->set_refine_flag();
    tria.execute_coarsening_and_refinement();
    check("tetrahedra", tria);
  }
  {
    Triangulation<3> tria;
    make_wedge_tetrahedron_mesh(tria, 3);
    for (const auto &cell : tria.active_cell_iterators())
      if (cell->reference_cell() == ReferenceCells::Wedge)
        cell->set_refine_flag();
    tria.execute_coarsening_and_refinement();
    check("wedges below tetrahedra", tria);
  }
}
