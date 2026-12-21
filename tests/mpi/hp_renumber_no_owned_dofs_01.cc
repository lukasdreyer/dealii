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


// Renumber the DoFs of a DoFHandler with two (identical) elements on a
// parallel::fullydistributed::Triangulation, where process 1 owns cells but
// no DoFs: the only cell of process 1 is surrounded by cells of process 0,
// which own all DoFs on the common vertices. The cell of process 1 uses the
// second element, the ghost cells the first one, so the vertices store one
// DoF index per element. Process 1 has nothing to renumber itself, but must
// still delete the old indices of the element of its cell and receive the
// new ones.

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/hp/fe_collection.h>

#include "../tests.h"


template <int dim>
void
print_dofs(const DoFHandler<dim> &dof_handler)
{
  std::vector<types::global_dof_index> dof_indices;
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (!cell->is_artificial())
      {
        dof_indices.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(dof_indices);
        deallog << cell->id()
                << (cell->is_locally_owned() ? " owned" : " ghost")
                << " fe_index " << cell->active_fe_index() << ':';
        for (const auto i : dof_indices)
          deallog << ' ' << i;
        deallog << std::endl;
      }
}



template <int dim>
void
test()
{
  const MPI_Comm comm = MPI_COMM_WORLD;

  // a serial mesh of 3^dim cells, the middle one for process 1
  Triangulation<dim> serial_tria;
  GridGenerator::subdivided_hyper_cube(serial_tria, 3);
  for (const auto &cell : serial_tria.active_cell_iterators())
    {
      bool is_middle = true;
      for (unsigned int d = 0; d < dim; ++d)
        if (std::abs(cell->center()[d] - 0.5) > 0.1)
          is_middle = false;
      cell->set_subdomain_id(is_middle ? 1 : 0);
    }

  parallel::fullydistributed::Triangulation<dim> tria(comm);
  tria.create_triangulation(
    TriangulationDescription::Utilities::create_description_from_triangulation(
      serial_tria, comm));

  const hp::FECollection<dim> fe(FE_Q<dim>(1), FE_Q<dim>(1));
  DoFHandler<dim>             dof_handler(tria);
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      cell->set_active_fe_index(cell->subdomain_id() == 1 ? 1 : 0);
  dof_handler.distribute_dofs(fe);

  deallog << "dim " << dim << ", " << dof_handler.n_dofs() << " DoFs, "
          << dof_handler.locally_owned_dofs().n_elements() << " locally owned"
          << std::endl;
  print_dofs(dof_handler);

  // reverse the numbering of the locally owned DoFs
  const IndexSet                      &owned = dof_handler.locally_owned_dofs();
  std::vector<types::global_dof_index> new_numbers(owned.n_elements());
  for (unsigned int i = 0; i < new_numbers.size(); ++i)
    new_numbers[i] = owned.nth_index_in_set(owned.n_elements() - 1 - i);
  dof_handler.renumber_dofs(new_numbers);

  deallog << "after renumbering" << std::endl;
  print_dofs(dof_handler);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  MPILogInitAll                    all;

  test<2>();
}
