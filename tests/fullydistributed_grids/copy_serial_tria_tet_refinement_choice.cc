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


// Copy a refined serial mesh of tetrahedra into a fully distributed
// triangulation. The tetrahedra are refined with the default (best) choice and
// with explicitly set choices, and the copy has to refine every tetrahedron in
// the same way, i.e., the refinement choice has to be carried through the
// TriangulationDescription.

#include <deal.II/base/mpi.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <map>

#include "../tests.h"


void
test(const MPI_Comm comm)
{
  Triangulation<3> hypercubes;
  GridGenerator::subdivided_hyper_cube(hypercubes, 2);
  // distort the mesh so that the best refinement choice is not the same for
  // all tetrahedra
  GridTools::transform(
    [](const Point<3> &p) {
      return Point<3>(p[0] + 0.3 * p[1] * p[1],
                      p[1] * (1. + 0.5 * p[0]),
                      p[2] + 0.2 * p[0] * p[1]);
    },
    hypercubes);
  Triangulation<3> basetria;
  GridGenerator::convert_hypercube_to_simplex_mesh(hypercubes, basetria);

  for (unsigned int step = 0; step < 2; ++step)
    {
      unsigned int c = 0;
      for (const auto &cell : basetria.active_cell_iterators())
        {
          if (c % 4 == 1)
            // the default choice
            cell->set_refine_flag();
          else if (c % 4 != 0)
            {
              cell->set_refine_flag();
              cell->set_refine_choice(static_cast<std::uint8_t>(
                c % 4 == 2 ? IsotropicRefinementChoice::cut_tet_57 :
                             IsotropicRefinementChoice::cut_tet_49));
            }
          ++c;
        }
      basetria.execute_coarsening_and_refinement();
    }

  std::map<unsigned int, unsigned int> choices;
  for (const auto &cell : basetria.cell_iterators())
    if (cell->has_children())
      ++choices[static_cast<unsigned int>(cell->refinement_case())];
  deallog << "serial: " << basetria.n_active_cells() << " active cells";
  for (const auto &[choice, n] : choices)
    deallog << ", choice " << choice << ": " << n << " cells";
  deallog << std::endl;

  GridTools::partition_triangulation_zorder(
    Utilities::MPI::n_mpi_processes(comm), basetria);

  parallel::fullydistributed::Triangulation<3> tria_pft(comm);
  tria_pft.create_triangulation(
    TriangulationDescription::Utilities::create_description_from_triangulation(
      basetria, comm));

  // compare every cell of the copy with the cell of the same id
  unsigned int n_cells = 0, n_wrong_vertices = 0, n_wrong_choices = 0;
  for (const auto &cell : tria_pft.cell_iterators())
    {
      const auto serial_cell = basetria.create_cell_iterator(cell->id());
      ++n_cells;
      for (const unsigned int v : cell->vertex_indices())
        if (cell->vertex(v).distance(serial_cell->vertex(v)) > 1e-12)
          {
            ++n_wrong_vertices;
            break;
          }
      if (cell->has_children() &&
          cell->refinement_case() != serial_cell->refinement_case())
        ++n_wrong_choices;
    }
  deallog << "copy: " << n_cells << " cells checked, " << n_wrong_vertices
          << " with wrong vertices, " << n_wrong_choices
          << " with a wrong refinement choice" << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  MPILogInitAll                    all;

  test(MPI_COMM_WORLD);
}
