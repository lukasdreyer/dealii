/* ------------------------------------------------------------------------
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright (C) 2026 by the deal.II authors
 *
 * This file is part of the deal.II library.
 *
 * ------------------------------------------------------------------------
 *
 * Benchmark for advection_hybrid (3D): the DG upwind advection operator A u
 * (cell terms int u beta . grad v, upwind fluxes on interior faces, also
 * between cells of different shapes and at hanging faces, outflow boundary) as
 * an assembled Trilinos matrix and with MatrixFree, on the meshes of
 * advection_hybrid (hex, hybrid16, hybrid21) and a mesh of tetrahedra, with
 * global and optional local refinement (hanging faces), on a
 * parallel::distributed::Triangulation. Reported: the setup (sparsity pattern
 * and assembly against MatrixFree::reinit), the memory, and the time of one
 * application of A, averaged over many applications, and the difference of
 * the two results. The inverse of the block diagonal mass matrix, which is the
 * same for both, is not part of it.
 *
 * Usage: mpirun -np N ./advection_mf_benchmark [key=value ...]
 *   mesh=hybrid21   hybrid21, hybrid16, hex (as advection_hybrid) or tet
 *   degree=2        polynomial degree
 *   global=3        global refinements
 *   local=0         additional refinements in balls around (0.75, 0.5, 0.5)
 *   repeat=50       applications of the operator to average over
 *   kernel=dynamic  dynamic (FEEvaluation with fe_degree -1) or templated
 *                   (fe_degree and n_q_points_1d as template arguments)
 *   matrix=1        0: MatrixFree only
 */

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_pyramid_p.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/fe_wedge_p.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/fe_values.h>
#include <deal.II/hp/mapping_collection.h>
#include <deal.II/hp/q_collection.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>

#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace AdvectionBenchmark
{
  using namespace dealii;

  constexpr int dim = 3;
  using VectorType  = LinearAlgebra::distributed::Vector<double>;

  struct Parameters
  {
    std::string  mesh   = "hybrid21";
    unsigned int degree = 2;
    unsigned int global = 3;
    unsigned int local  = 0;
    unsigned int repeat = 50;
    std::string  kernel = "dynamic";
    bool         matrix = true;

    void parse(int argc, char *argv[])
    {
      for (int i = 1; i < argc; ++i)
        {
          const std::string arg = argv[i];
          const auto        eq  = arg.find('=');
          AssertThrow(eq != std::string::npos,
                      ExcMessage("Arguments have the form key=value: " + arg));
          const std::string key = arg.substr(0, eq), value = arg.substr(eq + 1);
          if (key == "mesh")
            mesh = value;
          else if (key == "degree")
            degree = std::stoi(value);
          else if (key == "global")
            global = std::stoi(value);
          else if (key == "local")
            local = std::stoi(value);
          else if (key == "repeat")
            repeat = std::stoi(value);
          else if (key == "kernel")
            kernel = value;
          else if (key == "matrix")
            matrix = std::stoi(value) != 0;
          else
            AssertThrow(false, ExcMessage("Unknown argument " + key));
        }
      AssertThrow(mesh == "hybrid21" || mesh == "hybrid16" || mesh == "hex" ||
                    mesh == "tet",
                  ExcMessage("mesh must be hybrid21, hybrid16, hex or tet"));
      AssertThrow(kernel == "dynamic" || kernel == "templated",
                  ExcMessage("kernel must be dynamic or templated"));
    }
  };



  // the solid body rotation of advection_hybrid
  template <typename Number>
  Tensor<1, dim, Number> velocity(const Point<dim, Number> &p)
  {
    Tensor<1, dim, Number> b;
    b[0] = -2 * numbers::PI * (p[1] - 0.5);
    b[1] = 2 * numbers::PI * (p[0] - 0.5);
    return b;
  }



  // the meshes of advection_hybrid: the unit cube in octants of side 0.5,
  // hybrid21 with 6 tetrahedra at the origin, 2 wedges in each face neighbor,
  // 6 pyramids in [0.5,1]^3 and hexahedra elsewhere; hybrid16 with a
  // hexahedron instead of the pyramids; hex with hexahedra only; tet: 2^3 cubes
  // of tetrahedra
  void make_mesh(Triangulation<dim> &tria, const std::string &type)
  {
    if (type == "tet")
      {
        GridGenerator::subdivided_hyper_cube_with_simplices(tria, 2);
        return;
      }
    const bool              pyramids = type == "hybrid21";
    const bool              hex_only = type == "hex";
    std::vector<Point<dim>> vertices;
    for (unsigned int z = 0; z <= 2; ++z)
      for (unsigned int y = 0; y <= 2; ++y)
        for (unsigned int x = 0; x <= 2; ++x)
          vertices.emplace_back(0.5 * x, 0.5 * y, 0.5 * z);
    const unsigned int apex = vertices.size();
    if (pyramids)
      vertices.emplace_back(0.75, 0.75, 0.75);
    const auto volume =
      [&](unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
        return cross_product_3d(vertices[b] - vertices[a],
                                vertices[c] - vertices[a]) *
               (vertices[d] - vertices[a]);
      };
    std::vector<CellData<dim>> cells;
    const auto add_cell = [&](const std::vector<unsigned int> &v) {
      CellData<dim> cell(v.size());
      for (unsigned int i = 0; i < v.size(); ++i)
        cell.vertices[i] = v[i];
      cells.push_back(cell);
    };
    static const unsigned int cube_faces[6][4] = {{0, 2, 4, 6},
                                                  {1, 3, 5, 7},
                                                  {0, 4, 1, 5},
                                                  {2, 6, 3, 7},
                                                  {0, 1, 2, 3},
                                                  {4, 5, 6, 7}};
    for (unsigned int oz = 0; oz < 2; ++oz)
      for (unsigned int oy = 0; oy < 2; ++oy)
        for (unsigned int ox = 0; ox < 2; ++ox)
          {
            const auto corner =
              [&](unsigned int i, unsigned int j, unsigned int k) {
                return (ox + i) + 3 * ((oy + j) + 3 * (oz + k));
              };
            std::array<unsigned int, 8> cube;
            for (unsigned int v = 0; v < 8; ++v)
              cube[v] = corner(v & 1, (v >> 1) & 1, v >> 2);
            const unsigned int n_offsets = ox + oy + oz;
            if (hex_only)
              add_cell({cube.begin(), cube.end()});
            else if (n_offsets == 0)
              {
                std::array<unsigned int, 3> directions = {{0, 1, 2}};
                do
                  {
                    const unsigned int v1       = 1u << directions[0],
                                       v2       = v1 | (1u << directions[1]);
                    std::vector<unsigned int> t = {cube[0],
                                                   cube[v1],
                                                   cube[v2],
                                                   cube[7]};
                    if (volume(t[0], t[1], t[2], t[3]) < 0)
                      std::swap(t[2], t[3]);
                    add_cell(t);
                  }
                while (
                  std::next_permutation(directions.begin(), directions.end()));
              }
            else if (n_offsets == 1)
              {
                const unsigned int a = ox ? 0 : (oy ? 1 : 2), b = (a + 1) % 3,
                                   c = (a + 2) % 3;
                const auto local =
                  [&](unsigned int ia, unsigned int ib, unsigned int ic) {
                    unsigned int idx[3];
                    idx[a] = ia, idx[b] = ib, idx[c] = ic;
                    return corner(idx[0], idx[1], idx[2]);
                  };
                const unsigned int triangles[2][3][2] = {
                  {{0, 0}, {1, 0}, {1, 1}}, {{0, 0}, {1, 1}, {0, 1}}};
                for (const auto &t : triangles)
                  {
                    std::vector<unsigned int> w(6);
                    for (unsigned int i = 0; i < 3; ++i)
                      w[i]     = local(0, t[i][0], t[i][1]),
                      w[i + 3] = local(1, t[i][0], t[i][1]);
                    if (volume(w[0], w[1], w[2], w[3]) < 0)
                      std::swap(w[1], w[2]), std::swap(w[4], w[5]);
                    add_cell(w);
                  }
              }
            else if (n_offsets == 3 && pyramids)
              for (unsigned int f = 0; f < 6; ++f)
                {
                  std::vector<unsigned int> base = {cube[cube_faces[f][0]],
                                                    cube[cube_faces[f][1]],
                                                    cube[cube_faces[f][2]],
                                                    cube[cube_faces[f][3]],
                                                    apex};
                  if (volume(base[0], base[1], base[2], apex) < 0)
                    std::swap(base[1], base[2]);
                  add_cell(base);
                }
            else
              add_cell({cube.begin(), cube.end()});
          }
    tria.create_triangulation(vertices, cells, SubCellData());
  }



  unsigned int fe_index(const ReferenceCell &r)
  {
    return r == ReferenceCells::Hexahedron  ? 0 :
           r == ReferenceCells::Tetrahedron ? 1 :
           r == ReferenceCells::Wedge       ? 2 :
                                              3;
  }



  // A u with MatrixFree; fe_degree -1: the degree at run time
  template <int fe_degree>
  void apply_matrix_free(const MatrixFree<dim, double> &matrix_free,
                         VectorType                    &dst,
                         const VectorType              &src)
  {
    constexpr int n_q_points_1d = fe_degree == -1 ? 0 : fe_degree + 1;
    using CellIntegrator =
      FEEvaluation<dim, fe_degree, n_q_points_1d, 1, double>;
    using FaceIntegrator =
      FEFaceEvaluation<dim, fe_degree, n_q_points_1d, 1, double>;
    matrix_free.template loop<VectorType, VectorType>(
      [](const auto &data, auto &dst, const auto &src, const auto range) {
        CellIntegrator phi(data, range);
        for (unsigned int cell = range.first; cell < range.second; ++cell)
          {
            phi.reinit(cell);
            phi.gather_evaluate(src, EvaluationFlags::values);
            for (const unsigned int q : phi.quadrature_point_indices())
              phi.submit_gradient(velocity(phi.quadrature_point(q)) *
                                    phi.get_value(q),
                                  q);
            phi.integrate_scatter(EvaluationFlags::gradients, dst);
          }
      },
      [](const auto &data, auto &dst, const auto &src, const auto range) {
        FaceIntegrator phi_m(data, range, true);
        FaceIntegrator phi_p(data, range, false);
        for (unsigned int face = range.first; face < range.second; ++face)
          {
            phi_m.reinit(face);
            phi_p.reinit(face);
            phi_m.gather_evaluate(src, EvaluationFlags::values);
            phi_p.gather_evaluate(src, EvaluationFlags::values);
            for (const unsigned int q : phi_m.quadrature_point_indices())
              {
                // the upwind flux (beta . n) u_upwind with the normal of the
                // interior side
                const auto beta_n =
                  velocity(phi_m.quadrature_point(q)) * phi_m.normal_vector(q);
                const auto abs_beta_n = std::abs(beta_n);
                const auto flux =
                  0.5 * ((beta_n + abs_beta_n) * phi_m.get_value(q) +
                         (beta_n - abs_beta_n) * phi_p.get_value(q));
                phi_m.submit_value(-flux, q);
                phi_p.submit_value(flux, q);
              }
            phi_m.integrate_scatter(EvaluationFlags::values, dst);
            phi_p.integrate_scatter(EvaluationFlags::values, dst);
          }
      },
      [](const auto &data, auto &dst, const auto &src, const auto range) {
        FaceIntegrator phi(data, range, true);
        for (unsigned int face = range.first; face < range.second; ++face)
          {
            phi.reinit(face);
            phi.gather_evaluate(src, EvaluationFlags::values);
            for (const unsigned int q : phi.quadrature_point_indices())
              {
                // outflow only, the inflow values are zero
                const auto beta_n =
                  velocity(phi.quadrature_point(q)) * phi.normal_vector(q);
                phi.submit_value(-0.5 * (beta_n + std::abs(beta_n)) *
                                   phi.get_value(q),
                                 q);
              }
            phi.integrate_scatter(EvaluationFlags::values, dst);
          }
      },
      dst,
      src,
      true,
      MatrixFree<dim, double>::DataAccessOnFaces::values,
      MatrixFree<dim, double>::DataAccessOnFaces::values);
  }



  void run(const Parameters &parameters)
  {
    const MPI_Comm     comm = MPI_COMM_WORLD;
    ConditionalOStream pcout(std::cout,
                             Utilities::MPI::this_mpi_process(comm) == 0);
    const auto         now = []() { return std::chrono::steady_clock::now(); };
    const auto         seconds = [](const auto start, const auto stop) {
      return std::chrono::duration<double>(stop - start).count();
    };
    std::map<std::string, double> times;

    // mesh
    parallel::distributed::Triangulation<dim> tria(comm);
    make_mesh(tria, parameters.mesh);
    tria.refine_global(parameters.global);
    for (unsigned int l = 0; l < parameters.local; ++l)
      {
        for (const auto &cell : tria.active_cell_iterators())
          if (cell->is_locally_owned() &&
              cell->center().distance(Point<dim>(0.75, 0.5, 0.5)) <
                0.3 / (l + 1))
            cell->set_refine_flag();
        tria.execute_coarsening_and_refinement();
      }

    // elements as in advection_hybrid, but only for the shapes of the mesh
    // (on a mesh of one shape a single element, as without hp)
    const unsigned int          p             = parameters.degree;
    std::array<unsigned int, 4> shape_present = {{0, 0, 0, 0}};
    for (const auto &cell : tria.active_cell_iterators())
      if (cell->is_locally_owned())
        shape_present[fe_index(cell->reference_cell())] = 1;
    for (auto &s : shape_present)
      s = Utilities::MPI::max(s, comm);
    AssertThrow(parameters.kernel == "dynamic" ||
                  (shape_present[1] + shape_present[2] + shape_present[3] == 0),
                ExcMessage("kernel=templated only for meshes of hexahedra"));
    const QGauss<dim - 1>                 qq(p + 1);
    const QGaussSimplex<dim - 1>          qt(p + 1);
    hp::FECollection<dim>                 fe;
    hp::MappingCollection<dim>            mapping;
    hp::QCollection<dim>                  quadrature;
    std::vector<hp::QCollection<dim - 1>> face_quadratures;
    std::array<unsigned int, 4>           index_of_shape;
    for (unsigned int s = 0; s < 4; ++s)
      if (shape_present[s])
        {
          index_of_shape[s] = fe.size();
          switch (s)
            {
              case 0:
                fe.push_back(FE_DGQ<dim>(p));
                mapping.push_back(MappingQ<dim>(1));
                quadrature.push_back(QGauss<dim>(p + 1));
                face_quadratures.emplace_back(qq);
                break;
              case 1:
                fe.push_back(FE_SimplexDGP<dim>(p));
                mapping.push_back(MappingFE<dim>(FE_SimplexP<dim>(1)));
                quadrature.push_back(QGaussSimplex<dim>(p + 1));
                face_quadratures.emplace_back(qt);
                break;
              case 2:
                fe.push_back(FE_WedgeDGP<dim>(p));
                mapping.push_back(MappingFE<dim>(FE_WedgeP<dim>(1)));
                quadrature.push_back(QGaussWedge<dim>(p + 1));
                face_quadratures.emplace_back(qt, qt, qq, qq, qq);
                break;
              default:
                fe.push_back(FE_PyramidDGP<dim>(p));
                mapping.push_back(MappingFE<dim>(FE_PyramidP<dim>(1)));
                quadrature.push_back(QGaussPyramid<dim>(p + 1));
                face_quadratures.emplace_back(qq, qt, qt, qt, qt);
            }
        }

    DoFHandler<dim> dof_handler(tria);
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        cell->set_active_fe_index(
          index_of_shape[fe_index(cell->reference_cell())]);
    dof_handler.distribute_dofs(fe);
    const IndexSet locally_owned_dofs = dof_handler.locally_owned_dofs();
    const IndexSet locally_relevant_dofs =
      DoFTools::extract_locally_relevant_dofs(dof_handler);

    // the mesh in numbers
    std::array<unsigned int, 4> n_cells_of_shape = {{0, 0, 0, 0}};
    unsigned int                n_hanging        = 0;
    for (const auto &cell : tria.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          ++n_cells_of_shape[fe_index(cell->reference_cell())];
          for (const unsigned int f : cell->face_indices())
            if (!cell->at_boundary(f) && cell->neighbor_is_coarser(f))
              ++n_hanging;
        }
    for (auto &n : n_cells_of_shape)
      n = Utilities::MPI::sum(n, comm);
    n_hanging = Utilities::MPI::sum(n_hanging, comm);

    // the input: smooth, the same in both vectors
    VectorType src_mf, dst_mf;

    // MatrixFree
    MatrixFree<dim, double> matrix_free;
    {
      MPI_Barrier(comm);
      const auto                              start = now();
      AffineConstraints<double>               constraints;
      MatrixFree<dim, double>::AdditionalData data;
      data.tasks_parallel_scheme =
        MatrixFree<dim, double>::AdditionalData::none;
      data.mapping_update_flags = update_values | update_gradients |
                                  update_quadrature_points | update_JxW_values;
      data.mapping_update_flags_inner_faces =
        update_values | update_quadrature_points | update_normal_vectors |
        update_JxW_values;
      data.mapping_update_flags_boundary_faces =
        data.mapping_update_flags_inner_faces;
      constraints.close();
      matrix_free.reinit(mapping, dof_handler, constraints, quadrature, data);
      MPI_Barrier(comm);
      times["mf setup"] = seconds(start, now());
    }
    matrix_free.initialize_dof_vector(src_mf);
    matrix_free.initialize_dof_vector(dst_mf);
    for (const auto i : locally_owned_dofs)
      src_mf(i) = std::sin(0.37 * i) + 0.5 * std::cos(1.3 * i);

    const auto mf_apply = [&]() {
      if (parameters.kernel == "templated")
        switch (p)
          {
            case 1:
              apply_matrix_free<1>(matrix_free, dst_mf, src_mf);
              return;
            case 2:
              apply_matrix_free<2>(matrix_free, dst_mf, src_mf);
              return;
            case 3:
              apply_matrix_free<3>(matrix_free, dst_mf, src_mf);
              return;
            default:
              AssertThrow(false, ExcMessage("templated: degree 1 to 3"));
          }
      apply_matrix_free<-1>(matrix_free, dst_mf, src_mf);
    };
    // the average time of one application, after a few for warming up
    const auto time_apply = [&](const auto &apply) {
      for (unsigned int i = 0; i < 3; ++i)
        apply();
      MPI_Barrier(comm);
      const auto start = now();
      for (unsigned int i = 0; i < parameters.repeat; ++i)
        apply();
      MPI_Barrier(comm);
      return seconds(start, now()) / parameters.repeat;
    };
    times["mf apply"] = time_apply(mf_apply);
    mf_apply();
    const double mf_memory =
      Utilities::MPI::sum(1. * matrix_free.memory_consumption(), comm);

    // the matrix, assembled as in advection_hybrid (faces=interface)
    double                  matrix_memory = 0, relative_difference = 0;
    types::global_dof_index nnz = 0;
    if (parameters.matrix)
      {
        TrilinosWrappers::SparseMatrix system_matrix;
        {
          MPI_Barrier(comm);
          const auto             start = now();
          DynamicSparsityPattern dsp(locally_relevant_dofs);
          DoFTools::make_flux_sparsity_pattern(dof_handler, dsp);
          SparsityTools::distribute_sparsity_pattern(dsp,
                                                     locally_owned_dofs,
                                                     comm,
                                                     locally_relevant_dofs);
          system_matrix.reinit(locally_owned_dofs,
                               locally_owned_dofs,
                               dsp,
                               comm);
          MPI_Barrier(comm);
          times["matrix sparsity"] = seconds(start, now());
        }
        {
          MPI_Barrier(comm);
          const auto        start = now();
          const UpdateFlags flags = update_values | update_gradients |
                                    update_quadrature_points |
                                    update_JxW_values;
          const UpdateFlags face_flags =
            update_values | update_quadrature_points | update_normal_vectors |
            update_JxW_values;
          hp::FEValues<dim>      hp_fe_values(mapping, fe, quadrature, flags);
          hp::FEFaceValues<dim>  hp_fe_face_values(mapping,
                                                  fe,
                                                  face_quadratures,
                                                  face_flags);
          FEInterfaceValues<dim> fe_iv(mapping,
                                       fe,
                                       face_quadratures,
                                       face_flags);
          const AffineConstraints<double>      no_constraints;
          FullMatrix<double>                   cell_matrix, face_matrix;
          std::vector<types::global_dof_index> dof_indices;
          for (const auto &cell : dof_handler.active_cell_iterators())
            if (cell->is_locally_owned())
              {
                hp_fe_values.reinit(cell);
                const FEValues<dim> &fv = hp_fe_values.get_present_fe_values();
                const unsigned int   n  = cell->get_fe().n_dofs_per_cell();
                cell_matrix.reinit(n, n);
                for (const unsigned int q : fv.quadrature_point_indices())
                  {
                    const Tensor<1, dim> beta =
                      velocity(fv.quadrature_point(q));
                    for (unsigned int i = 0; i < n; ++i)
                      for (unsigned int j = 0; j < n; ++j)
                        cell_matrix(i, j) += fv.shape_value(j, q) *
                                             (beta * fv.shape_grad(i, q)) *
                                             fv.JxW(q);
                  }
                for (const unsigned int f : cell->face_indices())
                  if (cell->at_boundary(f))
                    {
                      hp_fe_face_values.reinit(cell, f);
                      const FEFaceValues<dim> &ffv =
                        hp_fe_face_values.get_present_fe_values();
                      for (const unsigned int q :
                           ffv.quadrature_point_indices())
                        {
                          const double beta_n =
                            velocity(ffv.quadrature_point(q)) *
                            ffv.normal_vector(q);
                          if (beta_n > 0)
                            for (unsigned int i = 0; i < n; ++i)
                              for (unsigned int j = 0; j < n; ++j)
                                cell_matrix(i, j) -=
                                  beta_n * ffv.shape_value(i, q) *
                                  ffv.shape_value(j, q) * ffv.JxW(q);
                        }
                    }
                dof_indices.resize(n);
                cell->get_dof_indices(dof_indices);
                no_constraints.distribute_local_to_global(cell_matrix,
                                                          dof_indices,
                                                          system_matrix);

                // interior faces: from the finer side at hanging faces, else
                // from the cell with the smaller id or subdomain
                for (const unsigned int f : cell->face_indices())
                  {
                    if (cell->at_boundary(f))
                      continue;
                    const auto neighbor = cell->neighbor(f);
                    if (neighbor->has_children())
                      continue;
                    const bool coarser = cell->neighbor_is_coarser(f);
                    if (!coarser &&
                        !(neighbor->is_locally_owned() ?
                            cell->id() < neighbor->id() :
                            cell->subdomain_id() < neighbor->subdomain_id()))
                      continue;
                    if (coarser)
                      {
                        const auto [nf, nsf] =
                          cell->neighbor_of_coarser_neighbor(f);
                        fe_iv.reinit(cell,
                                     f,
                                     numbers::invalid_unsigned_int,
                                     neighbor,
                                     nf,
                                     nsf);
                      }
                    else
                      fe_iv.reinit(cell,
                                   f,
                                   numbers::invalid_unsigned_int,
                                   neighbor,
                                   cell->neighbor_of_neighbor(f),
                                   numbers::invalid_unsigned_int);
                    const unsigned int m = fe_iv.n_current_interface_dofs();
                    face_matrix.reinit(m, m);
                    const auto &q_points = fe_iv.get_quadrature_points();
                    const auto &normals  = fe_iv.get_normal_vectors();
                    for (unsigned int q = 0; q < fe_iv.n_quadrature_points; ++q)
                      {
                        const double beta_n =
                          velocity(q_points[q]) * normals[q];
                        for (unsigned int i = 0; i < m; ++i)
                          for (unsigned int j = 0; j < m; ++j)
                            face_matrix(i, j) -=
                              fe_iv.jump_in_shape_values(i, q) * beta_n *
                              fe_iv.shape_value(beta_n > 0, j, q) *
                              fe_iv.JxW(q);
                      }
                    no_constraints.distribute_local_to_global(
                      face_matrix,
                      fe_iv.get_interface_dof_indices(),
                      system_matrix);
                  }
              }
          system_matrix.compress(VectorOperation::add);
          MPI_Barrier(comm);
          times["matrix assembly"] = seconds(start, now());
        }
        nnz = system_matrix.n_nonzero_elements();
        matrix_memory =
          Utilities::MPI::sum(1. * system_matrix.memory_consumption(), comm);

        TrilinosWrappers::MPI::Vector src(locally_owned_dofs, comm),
          dst(locally_owned_dofs, comm);
        for (const auto i : locally_owned_dofs)
          src(i) = src_mf(i);
        src.compress(VectorOperation::insert);
        times["matrix apply"] =
          time_apply([&]() { system_matrix.vmult(dst, src); });

        double max_difference = 0, max_value = 0;
        for (const auto i : locally_owned_dofs)
          {
            max_difference =
              std::max(max_difference, std::abs(dst(i) - dst_mf(i)));
            max_value = std::max(max_value, std::abs(dst(i)));
          }
        relative_difference = Utilities::MPI::max(max_difference, comm) /
                              Utilities::MPI::max(max_value, comm);
      }

    const double       n_dofs = dof_handler.n_dofs();
    std::ostringstream line;
    line << std::setprecision(4) << "result mesh=" << parameters.mesh
         << " degree=" << p << " global=" << parameters.global
         << " local=" << parameters.local << " kernel=" << parameters.kernel
         << " ranks=" << Utilities::MPI::n_mpi_processes(comm)
         << " cells=" << tria.n_global_active_cells()
         << " hex=" << n_cells_of_shape[0] << " tet=" << n_cells_of_shape[1]
         << " wedge=" << n_cells_of_shape[2]
         << " pyramid=" << n_cells_of_shape[3] << " hanging_faces=" << n_hanging
         << " dofs=" << n_dofs << " mf_setup=" << times["mf setup"]
         << " mf_memory_gb=" << mf_memory / 1e9
         << " mf_apply_ms=" << 1e3 * times["mf apply"]
         << " mf_gdofs_per_s=" << n_dofs / times["mf apply"] / 1e9;
    if (parameters.matrix)
      line << " nnz=" << nnz << " matrix_memory_gb=" << matrix_memory / 1e9
           << " matrix_sparsity=" << times["matrix sparsity"]
           << " matrix_assembly=" << times["matrix assembly"]
           << " matrix_apply_ms=" << 1e3 * times["matrix apply"]
           << " matrix_gdofs_per_s=" << n_dofs / times["matrix apply"] / 1e9
           << " speedup=" << times["matrix apply"] / times["mf apply"]
           << " relative_difference=" << relative_difference;
    pcout << line.str() << std::endl;
  }
} // namespace AdvectionBenchmark



int main(int argc, char *argv[])
{
  try
    {
      dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
      AdvectionBenchmark::Parameters           parameters;
      parameters.parse(argc, argv);
      AdvectionBenchmark::run(parameters);
    }
  catch (std::exception &exc)
    {
      std::cerr << "Exception: " << exc.what() << std::endl;
      return 1;
    }
  return 0;
}
