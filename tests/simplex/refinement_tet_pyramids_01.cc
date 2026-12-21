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


// Refine the tetrahedra that are descendants of pyramids into four tetrahedra
// and two pyramids (RefinementChoices::Pyramids49 etc., the scheme of
// t8code), all other tetrahedra into eight tetrahedra. Refine adaptively,
// coarsen back to the coarse mesh, and refine again. Check
// - the measures of the children relative to their parent (1/8 for the
//   tetrahedra, 1/4 for the pyramids of a tetrahedron),
// - that no face is twisted,
// - child_cell_on_face() for the children of all cells,
// - neighbor_child_on_subface() for all faces with a refined neighbor.

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <map>
#include <set>
#include <string>

#include "../tests.h"

#include "pyramid_meshes.h"


// the refinement choice of a refined cell
RefinementChoice<3>
refinement_choice(const Triangulation<3>::cell_iterator &cell)
{
  if (cell->reference_cell() == ReferenceCells::Tetrahedron)
    return RefinementChoice<3>(static_cast<IsotropicRefinementChoice>(
      static_cast<std::uint8_t>(cell->refinement_case())));
  return RefinementChoices::Isotropic<3>;
}



bool
in_pyramid_tree(Triangulation<3>::cell_iterator cell)
{
  while (cell->level() > 0)
    {
      cell = cell->parent();
      if (cell->reference_cell() == ReferenceCells::Pyramid)
        return true;
    }
  return cell->reference_cell() == ReferenceCells::Pyramid;
}



// flag a cell for refinement, with one of the choices that create pyramids
// for the tetrahedra in pyramid trees
void
flag(const Triangulation<3>::active_cell_iterator &cell, const unsigned int i)
{
  cell->set_refine_flag();
  if (cell->reference_cell() == ReferenceCells::Tetrahedron &&
      in_pyramid_tree(cell))
    cell->set_refine_choice(static_cast<std::uint8_t>(
      i % 3 == 0 ? IsotropicRefinementChoice::cut_tet_pyramids_49 :
      i % 3 == 1 ? IsotropicRefinementChoice::cut_tet_pyramids_57 :
                   IsotropicRefinementChoice::cut_tet_pyramids_68));
}



std::string
counts(const Triangulation<3> &tria)
{
  std::map<std::string, unsigned int> types;
  for (const auto &cell : tria.active_cell_iterators())
    ++types[cell->reference_cell().to_string()];
  std::string s = std::to_string(tria.n_active_cells()) + " cells (";
  for (const auto &[type, n] : types)
    s += type + " " + std::to_string(n) + ", ";
  return s + std::to_string(tria.n_used_vertices()) + " vertices, " +
         std::to_string(tria.n_lines()) + " lines, " +
         std::to_string(tria.n_quads()) + " faces), " +
         std::to_string(tria.n_levels()) + " levels";
}



void
check_mesh(Triangulation<3> &tria)
{
  double       volume      = 0;
  unsigned int n_bad_cells = 0, n_bad_children = 0, n_twisted_faces = 0,
               n_wrong_children = 0, n_subfaces = 0;
  std::map<std::string, unsigned int> choices;

  for (const auto &cell : tria.active_cell_iterators())
    {
      const double measure = cell->measure();
      volume += measure;
      if (!(measure > 0))
        ++n_bad_cells;
    }

  for (const auto &cell : tria.cell_iterators())
    {
      if (cell->has_children())
        {
          const RefinementChoice<3> choice = refinement_choice(cell);
          ++choices[cell->reference_cell().to_string() + " " +
                    choice.to_string()];
          if (choice.has_pyramid_children())
            {
              AssertDimension(cell->n_children(), 6);
              for (unsigned int c = 0; c < 6; ++c)
                if (std::abs(cell->child(c)->measure() / cell->measure() -
                             (c < 4 ? 1. / 8 : 1. / 4)) > 1e-12 ||
                    cell->child(c)->reference_cell() !=
                      (c < 4 ? ReferenceCells::Tetrahedron :
                               ReferenceCells::Pyramid))
                  ++n_bad_children;
            }
        }

      for (const unsigned int f : cell->face_indices())
        {
          std::set<unsigned int> vertices;
          for (const unsigned int v : cell->face(f)->vertex_indices())
            vertices.insert(cell->face(f)->vertex_index(v));
          if (vertices.size() != cell->face(f)->n_vertices())
            ++n_twisted_faces;

          if (cell->has_children())
            for (unsigned int s = 0; s < cell->face(f)->n_children(); ++s)
              {
                const auto child =
                  cell->child(cell->reference_cell().child_cell_on_face(
                    f,
                    s,
                    cell->combined_face_orientation(f),
                    refinement_choice(cell),
                    RefinementChoices::Isotropic<2>));
                bool found = false;
                for (const unsigned int j : child->face_indices())
                  if (child->face(j) == cell->face(f)->child(s))
                    found = true;
                n_wrong_children += !found;
              }
          else if (cell->is_active() && !cell->at_boundary(f) &&
                   cell->neighbor(f)->has_children())
            for (unsigned int s = 0; s < cell->face(f)->n_children(); ++s)
              {
                // neighbor_child_on_subface() checks the result itself in
                // debug mode, check it here as well
                const auto child = cell->neighbor_child_on_subface(f, s);
                bool       found = false;
                for (const unsigned int j : child->face_indices())
                  if (child->face(j) == cell->face(f)->child(s))
                    found = true;
                n_wrong_children += !found;
                ++n_subfaces;
              }
        }
    }

  deallog << counts(tria) << std::endl;
  deallog << "  refined:";
  for (const auto &[choice, n] : choices)
    deallog << " " << choice << " " << n << ",";
  deallog << " volume " << volume << ", bad cells " << n_bad_cells
          << ", bad children " << n_bad_children << ", twisted faces "
          << n_twisted_faces << ", subfaces " << n_subfaces
          << ", wrong children " << n_wrong_children << std::endl;
}



void
test(const unsigned int mesh)
{
  deallog.push("mesh " + std::to_string(mesh));

  Triangulation<3> tria(Triangulation<3>::limit_level_difference_at_vertices);
  make_pyramid_mesh(tria, 2, mesh);
  const std::string coarse = counts(tria);
  deallog << "coarse mesh: " << coarse << std::endl;

  // refine adaptively: every third cell
  for (unsigned int cycle = 0; cycle < 3; ++cycle)
    {
      unsigned int c = 0;
      for (const auto &cell : tria.active_cell_iterators())
        if (c++ % 3 == 0)
          flag(cell, c);
      tria.execute_coarsening_and_refinement();
      check_mesh(tria);
    }

  // coarsen back to the coarse mesh
  while (tria.n_levels() > 1)
    {
      for (const auto &cell : tria.active_cell_iterators())
        cell->set_coarsen_flag();
      tria.execute_coarsening_and_refinement();
    }
  deallog << "back at the coarse mesh: "
          << (counts(tria) == coarse ? "yes" : "no") << std::endl;

  // refine all cells twice, which reuses the deleted objects
  for (unsigned int cycle = 0; cycle < 2; ++cycle)
    {
      unsigned int c = 0;
      for (const auto &cell : tria.active_cell_iterators())
        flag(cell, c++);
      tria.execute_coarsening_and_refinement();
      check_mesh(tria);
    }

  deallog.pop();
}



int
main()
{
  initlog();

  for (unsigned int mesh = 0; mesh < 3; ++mesh)
    test(mesh);
}
