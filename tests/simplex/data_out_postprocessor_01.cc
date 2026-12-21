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


// Check DataOut with a DataPostprocessor on a mesh with triangles and
// quadrilaterals: the number of evaluation points grows from the triangle to
// the quadrilateral, and the postprocessor must still get output vectors of
// the right size for all points.

#include <deal.II/base/function_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/tria.h>

#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/mapping_collection.h>

#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/data_postprocessor.h>
#include <deal.II/numerics/vector_tools.h>

#include "../tests.h"


template <int dim>
class Square : public DataPostprocessorScalar<dim>
{
public:
  Square()
    : DataPostprocessorScalar<dim>("square", update_values)
  {}

  void
  evaluate_scalar_field(
    const DataPostprocessorInputs::Scalar<dim> &inputs,
    std::vector<Vector<double>> &computed_quantities) const override
  {
    AssertDimension(computed_quantities.size(), inputs.solution_values.size());
    for (unsigned int q = 0; q < computed_quantities.size(); ++q)
      {
        AssertDimension(computed_quantities[q].size(), 1);
        computed_quantities[q](0) =
          inputs.solution_values[q] * inputs.solution_values[q];
      }
  }
};



template <int dim>
void
test(const bool triangle_first)
{
  deallog << (triangle_first ? "triangle first" : "quadrilateral first")
          << std::endl;

  Triangulation<dim> tria;
  {
    const std::vector<Point<dim>> vertices = {
      {0, 0}, {1, 0}, {2, 0}, {0, 1}, {1, 1}};
    CellData<dim> quad, tri;
    quad.vertices = {0, 1, 3, 4};
    tri.vertices  = {1, 2, 4};
    std::vector<CellData<dim>> cells;
    if (triangle_first)
      cells = {tri, quad};
    else
      cells = {quad, tri};
    tria.create_triangulation(vertices, cells, SubCellData());
  }

  const hp::FECollection<dim>      fe(FE_SimplexP<dim>(1), FE_Q<dim>(1));
  const hp::MappingCollection<dim> mapping(MappingFE<dim>(FE_SimplexP<dim>(1)),
                                           MappingQ<dim>(1));

  DoFHandler<dim> dof_handler(tria);
  for (const auto &cell : dof_handler.active_cell_iterators())
    cell->set_active_fe_index(
      cell->reference_cell() == ReferenceCells::Triangle ? 0 : 1);
  dof_handler.distribute_dofs(fe);

  Vector<double> solution(dof_handler.n_dofs());
  VectorTools::interpolate(mapping,
                           dof_handler,
                           Functions::SquareFunction<dim>(),
                           solution);

  Square<dim>  square;
  DataOut<dim> data_out;
  data_out.attach_dof_handler(dof_handler);
  data_out.add_data_vector(solution, "solution");
  data_out.add_data_vector(solution, square);
  data_out.build_patches(mapping, 1);
  data_out.write_gnuplot(deallog.get_file_stream());
}



int
main()
{
  initlog();

  test<2>(true);
  test<2>(false);
}
