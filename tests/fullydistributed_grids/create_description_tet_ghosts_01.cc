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


// Create a parallel::fullydistributed::Triangulation from a serial mesh of two
// tetrahedra, where the second one is refined. Process 0 owns the coarse
// tetrahedron, process 1 the children of the other one. The middle child of
// the refined common face belongs to a child that has none of the vertices of
// the coarse tetrahedron. It must still be a ghost cell on process 0, as all
// other cells behind the children of the common face.

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include "../tests.h"


void
test()
{
  const unsigned int dim  = 3;
  const MPI_Comm     comm = MPI_COMM_WORLD;

  Triangulation<dim> serial_tria;
  {
    const std::vector<Point<dim>> vertices = {
      {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}};
    std::vector<CellData<dim>> cells(2);
    cells[0].vertices = {0, 1, 2, 3};
    cells[1].vertices = {1, 2, 3, 4};
    serial_tria.create_triangulation(vertices, cells, SubCellData());
  }
  // refine the second tetrahedron
  std::next(serial_tria.begin_active())->set_refine_flag();
  serial_tria.execute_coarsening_and_refinement();

  // the cells behind the children of the faces of the coarse tetrahedron
  const auto       coarse_cell = serial_tria.begin_active(0);
  std::set<CellId> cells_behind_subfaces;
  for (const unsigned int f : coarse_cell->face_indices())
    if (coarse_cell->face(f)->has_children())
      for (unsigned int c = 0; c < coarse_cell->face(f)->n_children(); ++c)
        for (const auto &cell : serial_tria.active_cell_iterators())
          for (const unsigned int g : cell->face_indices())
            if (cell->face(g) == coarse_cell->face(f)->child(c))
              cells_behind_subfaces.insert(cell->id());

  for (const auto &cell : serial_tria.active_cell_iterators())
    cell->set_subdomain_id(cell == coarse_cell ? 0 : 1);

  parallel::fullydistributed::Triangulation<dim> tria(comm);
  tria.create_triangulation(
    TriangulationDescription::Utilities::create_description_from_triangulation(
      serial_tria, comm));

  for (const auto &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned())
      deallog << "locally owned: " << cell->id() << std::endl;

  if (Utilities::MPI::this_mpi_process(comm) == 0)
    for (const auto &id : cells_behind_subfaces)
      {
        deallog << "cell " << id << " behind a subface: ";
        if (tria.contains_cell(id) &&
            tria.create_cell_iterator(id)->is_active() &&
            !tria.create_cell_iterator(id)->is_artificial())
          deallog << (tria.create_cell_iterator(id)->is_ghost() ? "ghost" :
                                                                  "owned")
                  << std::endl;
        else
          deallog << "missing" << std::endl;
      }
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  MPILogInitAll                    all;

  test();
}
