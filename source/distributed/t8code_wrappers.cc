// ------------------------------------------------------------------------
//
// SPDX-License-Identifier: LGPL-2.1-or-later
// Copyright (C) 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Part of the source code is dual licensed under Apache-2.0 WITH
// LLVM-exception OR LGPL-2.1-or-later. Detailed license information
// governing the source code and code contributions can be found in
// LICENSE.md and CONTRIBUTING.md at the top level directory of deal.II.
//
// ------------------------------------------------------------------------


#include <deal.II/base/exception_macros.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/mpi_large_count.h>
#include <deal.II/base/types.h>

#include <deal.II/distributed/t8code_wrappers.h>
#include <deal.II/distributed/tria.h>

#include <deal.II/grid/reference_cell.h>
#include <deal.II/grid/refinement_choice.h>
#include <deal.II/grid/tria.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>


#ifdef DEAL_II_WITH_T8CODE
#  include <deal.II/distributed/p4est_wrappers.h>

#  include <t8_eclass.h>
#  include <t8_forest/t8_forest_adapt.h>
#  include <t8_forest/t8_forest_general.h>
#  include <t8_forest/t8_forest_ghost.h>
#  include <t8_forest/t8_forest_io.h>
#  include <t8_forest/t8_forest_types.h>
#  include <t8_geometry/t8_geometry_implementations/t8_geometry_linear.hxx>

// From the uninstalled t8_forest/t8_forest_balance.h, used for a debug check
extern "C" int
t8_forest_is_balanced(t8_forest_t forest);
#  include <t8_schemes/t8_scheme.hxx>
// #  include <t8_cmesh/t8_cmesh.h>
#  include <t8_cmesh/t8_cmesh.hxx>
#  include <t8_cmesh/t8_cmesh_helpers.h>
#  include <t8_cmesh/t8_cmesh_internal/t8_cmesh_types.h>
#  include <zlib.h>


// Debug output of the t8code coupling, discarded by a stream without buffer.

DEAL_II_NAMESPACE_OPEN

namespace internal
{
  namespace t8code
  {
    namespace
    {
      // Tetrahedral trees: a state is a t8code tetrahedron type together with
      // the position of the deal.II vertices on the t8code vertices. For
      // every state, the child of deal.II (refined with the choice in
      // tet_refine_choices, whose inner line is the one t8code cuts along)
      // that is child i of t8code, and the states of the deal.II children.
      // Generated with contrib/utilities/t8code_coupling/generate_tet.py
      // from the child tables of
      // ReferenceCell::new_isotropic_child_cell_vertices() (left-handed
      // trees, state 0: tree vertex i is deal.II vertex (0,3,2,1)[i], see
      // tree_vertex_to_dealii).
      // 72 states (t8 type, deal.II vertex i on t8 vertex p[i]):
      //   0: (0, (0, 3, 2, 1)), cut_tet_68
      //   1: (6, (3, 0, 1, 2)), cut_tet_68
      //   2: (5, (0, 3, 2, 1)), cut_tet_68
      //   3: (1, (2, 0, 1, 3)), cut_tet_49
      //   4: (2, (2, 1, 3, 0)), cut_tet_57
      //   5: (5, (3, 0, 1, 2)), cut_tet_68
      //   6: (7, (1, 3, 2, 0)), cut_tet_49
      //   7: (2, (1, 2, 0, 3)), cut_tet_57
      //   8: (0, (3, 0, 1, 2)), cut_tet_68
      //   9: (6, (0, 3, 2, 1)), cut_tet_68
      //   10: (7, (2, 0, 1, 3)), cut_tet_49
      //   11: (1, (2, 1, 3, 0)), cut_tet_57
      //   12: (0, (0, 2, 1, 3)), cut_tet_49
      //   13: (7, (3, 1, 0, 2)), cut_tet_49
      //   14: (5, (2, 3, 1, 0)), cut_tet_57
      //   15: (2, (2, 3, 0, 1)), cut_tet_68
      //   16: (0, (2, 3, 1, 0)), cut_tet_57
      //   17: (6, (1, 0, 2, 3)), cut_tet_57
      //   18: (1, (1, 0, 3, 2)), cut_tet_68
      //   19: (7, (0, 2, 3, 1)), cut_tet_49
      //   20: (1, (1, 3, 2, 0)), cut_tet_49
      //   21: (7, (1, 2, 0, 3)), cut_tet_57
      //   22: (6, (3, 1, 2, 0)), cut_tet_49
      //   23: (1, (0, 2, 3, 1)), cut_tet_49
      //   24: (5, (1, 0, 2, 3)), cut_tet_57
      //   25: (2, (1, 0, 3, 2)), cut_tet_68
      //   26: (7, (2, 3, 0, 1)), cut_tet_68
      //   27: (1, (3, 1, 0, 2)), cut_tet_49
      //   28: (2, (1, 3, 2, 0)), cut_tet_49
      //   29: (1, (1, 2, 0, 3)), cut_tet_57
      //   30: (2, (2, 0, 1, 3)), cut_tet_49
      //   31: (7, (2, 1, 3, 0)), cut_tet_57
      //   32: (5, (0, 2, 1, 3)), cut_tet_49
      //   33: (2, (3, 1, 0, 2)), cut_tet_49
      //   34: (6, (2, 3, 1, 0)), cut_tet_57
      //   35: (1, (2, 3, 0, 1)), cut_tet_68
      //   36: (0, (1, 0, 2, 3)), cut_tet_57
      //   37: (7, (1, 0, 3, 2)), cut_tet_68
      //   38: (2, (0, 2, 3, 1)), cut_tet_49
      //   39: (6, (1, 3, 0, 2)), cut_tet_49
      //   40: (5, (3, 2, 0, 1)), cut_tet_57
      //   41: (2, (3, 2, 1, 0)), cut_tet_68
      //   42: (2, (0, 3, 1, 2)), cut_tet_57
      //   43: (5, (2, 1, 0, 3)), cut_tet_68
      //   44: (0, (0, 1, 3, 2)), cut_tet_57
      //   45: (7, (0, 1, 2, 3)), cut_tet_68
      //   46: (6, (2, 0, 3, 1)), cut_tet_49
      //   47: (0, (1, 2, 3, 0)), cut_tet_68
      //   48: (6, (0, 2, 1, 3)), cut_tet_49
      //   49: (7, (3, 0, 2, 1)), cut_tet_57
      //   50: (6, (0, 1, 3, 2)), cut_tet_57
      //   51: (1, (0, 1, 2, 3)), cut_tet_68
      //   52: (5, (2, 0, 3, 1)), cut_tet_49
      //   53: (0, (3, 2, 0, 1)), cut_tet_57
      //   54: (7, (3, 2, 1, 0)), cut_tet_68
      //   55: (5, (1, 3, 0, 2)), cut_tet_49
      //   56: (0, (2, 1, 0, 3)), cut_tet_68
      //   57: (5, (3, 1, 2, 0)), cut_tet_49
      //   58: (7, (0, 3, 1, 2)), cut_tet_57
      //   59: (1, (3, 0, 2, 1)), cut_tet_57
      //   60: (6, (1, 2, 3, 0)), cut_tet_68
      //   61: (0, (2, 0, 3, 1)), cut_tet_49
      //   62: (5, (0, 1, 3, 2)), cut_tet_57
      //   63: (2, (0, 1, 2, 3)), cut_tet_68
      //   64: (2, (3, 0, 2, 1)), cut_tet_57
      //   65: (5, (1, 2, 3, 0)), cut_tet_68
      //   66: (6, (3, 2, 0, 1)), cut_tet_57
      //   67: (1, (3, 2, 1, 0)), cut_tet_68
      //   68: (0, (1, 3, 0, 2)), cut_tet_49
      //   69: (6, (2, 1, 0, 3)), cut_tet_68
      //   70: (0, (3, 1, 2, 0)), cut_tet_49
      //   71: (1, (0, 3, 1, 2)), cut_tet_57
      constexpr ::dealii::ndarray<unsigned int, 72, 8> tet_perms_t8_to_dealii =
        {{{{0, 3, 6, 5, 2, 7, 4, 1}}, {{1, 4, 7, 2, 5, 3, 6, 0}},
          {{0, 3, 5, 6, 4, 7, 2, 1}}, {{1, 4, 2, 7, 0, 6, 5, 3}},
          {{3, 1, 5, 7, 4, 6, 0, 2}}, {{1, 2, 4, 7, 5, 6, 3, 0}},
          {{3, 5, 6, 0, 7, 4, 2, 1}}, {{2, 0, 4, 6, 5, 7, 1, 3}},
          {{1, 2, 7, 4, 3, 6, 5, 0}}, {{0, 5, 6, 3, 4, 2, 7, 1}},
          {{1, 7, 4, 2, 5, 6, 0, 3}}, {{3, 5, 1, 7, 0, 4, 6, 2}},
          {{0, 2, 4, 6, 1, 7, 5, 3}}, {{2, 4, 7, 1, 6, 5, 3, 0}},
          {{3, 2, 7, 6, 5, 4, 0, 1}}, {{2, 3, 6, 7, 5, 4, 0, 1}},
          {{3, 2, 6, 7, 0, 4, 5, 1}}, {{1, 5, 4, 0, 7, 2, 6, 3}},
          {{1, 5, 0, 4, 3, 6, 7, 2}}, {{0, 6, 5, 3, 4, 7, 1, 2}},
          {{3, 6, 0, 5, 2, 4, 7, 1}}, {{2, 6, 4, 0, 7, 5, 1, 3}},
          {{3, 5, 7, 1, 6, 2, 4, 0}}, {{0, 5, 3, 6, 1, 7, 4, 2}},
          {{1, 0, 5, 4, 7, 6, 2, 3}}, {{1, 0, 5, 4, 6, 7, 3, 2}},
          {{2, 7, 6, 3, 4, 5, 0, 1}}, {{2, 7, 1, 4, 3, 5, 6, 0}},
          {{3, 0, 6, 5, 4, 7, 2, 1}}, {{2, 4, 0, 6, 1, 5, 7, 3}},
          {{1, 2, 4, 7, 6, 5, 0, 3}}, {{3, 7, 5, 1, 6, 4, 0, 2}},
          {{0, 2, 6, 4, 5, 7, 1, 3}}, {{2, 1, 7, 4, 5, 6, 3, 0}},
          {{3, 7, 6, 2, 5, 0, 4, 1}}, {{2, 6, 3, 7, 0, 5, 4, 1}},
          {{1, 0, 4, 5, 2, 6, 7, 3}}, {{1, 4, 5, 0, 7, 6, 3, 2}},
          {{0, 3, 5, 6, 7, 4, 1, 2}}, {{2, 4, 6, 0, 7, 3, 5, 1}},
          {{2, 3, 6, 7, 4, 5, 1, 0}}, {{3, 2, 7, 6, 4, 5, 1, 0}},
          {{0, 2, 6, 4, 7, 5, 3, 1}}, {{2, 1, 7, 4, 6, 5, 0, 3}},
          {{0, 1, 5, 4, 3, 7, 6, 2}}, {{0, 5, 4, 1, 6, 7, 2, 3}},
          {{1, 7, 5, 3, 4, 0, 6, 2}}, {{3, 0, 5, 6, 1, 4, 7, 2}},
          {{0, 6, 4, 2, 5, 1, 7, 3}}, {{1, 5, 7, 3, 4, 6, 2, 0}},
          {{0, 4, 5, 1, 6, 3, 7, 2}}, {{0, 4, 1, 5, 2, 7, 6, 3}},
          {{1, 3, 7, 5, 4, 6, 0, 2}}, {{2, 3, 7, 6, 1, 5, 4, 0}},
          {{3, 6, 7, 2, 5, 4, 1, 0}}, {{2, 0, 4, 6, 7, 5, 3, 1}},
          {{2, 1, 4, 7, 0, 5, 6, 3}}, {{3, 1, 5, 7, 6, 4, 2, 0}},
          {{0, 4, 6, 2, 5, 7, 3, 1}}, {{1, 7, 3, 5, 2, 6, 4, 0}},
          {{3, 6, 5, 0, 7, 1, 4, 2}}, {{1, 3, 5, 7, 0, 6, 4, 2}},
          {{0, 1, 4, 5, 6, 7, 3, 2}}, {{0, 1, 4, 5, 7, 6, 2, 3}},
          {{1, 3, 7, 5, 6, 4, 2, 0}}, {{3, 0, 6, 5, 7, 4, 1, 2}},
          {{2, 6, 7, 3, 4, 1, 5, 0}}, {{3, 7, 2, 6, 1, 4, 5, 0}},
          {{2, 0, 6, 4, 3, 5, 7, 1}}, {{2, 7, 4, 1, 6, 0, 5, 3}},
          {{3, 1, 7, 5, 2, 4, 6, 0}}, {{0, 6, 2, 4, 3, 7, 5, 1}}}};
      constexpr ::dealii::ndarray<unsigned int, 72, 8> tet_child_types = {
        {{{0, 0, 0, 0, 1, 2, 3, 4}},
         {{1, 1, 1, 1, 0, 5, 6, 7}},
         {{2, 2, 2, 2, 8, 9, 10, 11}},
         {{3, 3, 3, 3, 12, 13, 14, 15}},
         {{4, 4, 4, 4, 16, 17, 18, 19}},
         {{5, 5, 5, 5, 9, 8, 20, 21}},
         {{6, 6, 6, 6, 22, 23, 24, 25}},
         {{7, 7, 7, 7, 17, 16, 26, 27}},
         {{8, 8, 8, 8, 2, 1, 28, 29}},
         {{9, 9, 9, 9, 5, 0, 30, 31}},
         {{10, 10, 10, 10, 32, 33, 34, 35}},
         {{11, 11, 11, 11, 14, 36, 37, 38}},
         {{12, 12, 12, 12, 3, 39, 40, 41}},
         {{13, 13, 13, 13, 23, 22, 42, 43}},
         {{14, 14, 14, 14, 11, 44, 45, 46}},
         {{15, 15, 15, 15, 18, 47, 48, 49}},
         {{16, 16, 16, 16, 4, 50, 51, 52}},
         {{17, 17, 17, 17, 7, 53, 54, 55}},
         {{18, 18, 18, 18, 15, 56, 57, 58}},
         {{19, 19, 19, 19, 33, 32, 59, 60}},
         {{20, 20, 20, 20, 57, 38, 36, 37}},
         {{21, 21, 21, 21, 24, 34, 35, 33}},
         {{22, 22, 22, 22, 6, 61, 62, 63}},
         {{23, 23, 23, 23, 13, 12, 64, 65}},
         {{24, 24, 24, 24, 21, 66, 67, 68}},
         {{25, 25, 25, 25, 26, 69, 70, 71}},
         {{26, 26, 26, 26, 25, 60, 32, 59}},
         {{27, 27, 27, 27, 38, 57, 58, 56}},
         {{28, 28, 28, 28, 70, 19, 17, 18}},
         {{29, 29, 29, 29, 36, 14, 15, 13}},
         {{30, 30, 30, 30, 48, 27, 16, 26}},
         {{31, 31, 31, 31, 34, 24, 25, 23}},
         {{32, 32, 32, 32, 10, 68, 66, 67}},
         {{33, 33, 33, 33, 19, 70, 71, 69}},
         {{34, 34, 34, 34, 31, 62, 63, 61}},
         {{35, 35, 35, 35, 37, 65, 12, 64}},
         {{36, 36, 36, 36, 29, 40, 41, 39}},
         {{37, 37, 37, 37, 35, 43, 22, 42}},
         {{38, 38, 38, 38, 27, 48, 49, 47}},
         {{39, 39, 39, 39, 61, 6, 7, 5}},
         {{40, 40, 40, 40, 44, 11, 9, 10}},
         {{41, 41, 41, 41, 47, 18, 19, 17}},
         {{42, 42, 42, 42, 49, 71, 69, 70}},
         {{43, 43, 43, 43, 45, 67, 68, 66}},
         {{44, 44, 44, 44, 40, 29, 1, 28}},
         {{45, 45, 45, 45, 43, 35, 33, 34}},
         {{46, 46, 46, 46, 55, 30, 31, 0}},
         {{47, 47, 47, 47, 41, 51, 52, 50}},
         {{48, 48, 48, 48, 30, 55, 53, 54}},
         {{49, 49, 49, 49, 42, 59, 60, 32}},
         {{50, 50, 50, 50, 53, 7, 5, 6}},
         {{51, 51, 51, 51, 56, 15, 13, 14}},
         {{52, 52, 52, 52, 68, 10, 11, 9}},
         {{53, 53, 53, 53, 50, 4, 2, 3}},
         {{54, 54, 54, 54, 60, 25, 23, 24}},
         {{55, 55, 55, 55, 46, 20, 21, 8}},
         {{56, 56, 56, 56, 51, 41, 39, 40}},
         {{57, 57, 57, 57, 20, 46, 44, 45}},
         {{58, 58, 58, 58, 59, 42, 43, 22}},
         {{59, 59, 59, 59, 58, 64, 65, 12}},
         {{60, 60, 60, 60, 54, 63, 61, 62}},
         {{61, 61, 61, 61, 39, 3, 4, 2}},
         {{62, 62, 62, 62, 66, 21, 8, 20}},
         {{63, 63, 63, 63, 69, 26, 27, 16}},
         {{64, 64, 64, 64, 71, 49, 47, 48}},
         {{65, 65, 65, 65, 67, 45, 46, 44}},
         {{66, 66, 66, 66, 62, 31, 0, 30}},
         {{67, 67, 67, 67, 65, 37, 38, 36}},
         {{68, 68, 68, 68, 52, 28, 29, 1}},
         {{69, 69, 69, 69, 63, 54, 55, 53}},
         {{70, 70, 70, 70, 28, 52, 50, 51}},
         {{71, 71, 71, 71, 64, 58, 56, 57}}}};
      constexpr std::array<IsotropicRefinementChoice, 72> tet_refine_choices = {
        {IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_57,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_68,
         IsotropicRefinementChoice::cut_tet_49,
         IsotropicRefinementChoice::cut_tet_57}};

      constexpr unsigned int n_tetrahedron_states = 72;
    } // namespace



    std::uint8_t
    tetrahedron_refine_choice(const unsigned int dealii_type)
    {
      // TODO (pyramids): the tetrahedra of pyramid trees (dealii_type >=
      // n_tetrahedron_states) are refined into tetrahedra and pyramids by
      // t8code, which needs the opt-in refinement choices of deal.II that
      // refine like t8code; until then, use the line (6,8).
      if (dealii_type >= n_tetrahedron_states)
        return static_cast<std::uint8_t>(IsotropicRefinementChoice::cut_tet_68);
      return static_cast<std::uint8_t>(tet_refine_choices[dealii_type]);
    }



    template <int dim>
    std::pair<unsigned int, unsigned int>
    amr_to_dealii_child_index_and_type(const ReferenceCell<dim> &ref_cell,
                                       const unsigned int        dealii_type,
                                       const unsigned int        child)
    {
      if (ref_cell.is_hyper_cube())
        return std::pair<unsigned int, unsigned int>{child, dealii_type};
      else if (ref_cell == ReferenceCells::Triangle)
        {
          // generated with contrib/utilities/t8code_coupling/
          // generate_triangle.py from the children of
          // Triangulation::execute_refinement_isotropic(), see there for the
          // states (state 0: t8 type 0, deal.II vertex i on t8 vertex i;
          // state 1: t8 type 1, deal.II vertices (0,1,2) on t8 vertices
          // (2,1,0))
          static constexpr ::dealii::ndarray<unsigned int, 2, 4>
            triangle_perms_t8_to_dealii = {{{{0, 1, 3, 2}}, {{2, 3, 1, 0}}}};
          static constexpr ::dealii::ndarray<unsigned int, 2, 4>
            triangle_child_types = {{{{0, 0, 0, 1}}, {{1, 1, 1, 0}}}};
          AssertIndexRange(dealii_type, triangle_perms_t8_to_dealii.size());

          const unsigned int dealii_child_index =
            triangle_perms_t8_to_dealii[dealii_type][child];

          return std::pair<unsigned int, unsigned int>{
            dealii_child_index,
            triangle_child_types[dealii_type][dealii_child_index]};
        }
      else if (ref_cell == ReferenceCells::Tetrahedron &&
               dealii_type < n_tetrahedron_states)
        {
          AssertIndexRange(dealii_type, tet_perms_t8_to_dealii.size());
          const unsigned int dealii_child_index =
            tet_perms_t8_to_dealii[dealii_type][child];

          const unsigned int dealii_child_type =
            tet_child_types[dealii_type][dealii_child_index];

          return std::pair<unsigned int, unsigned int>{dealii_child_index,
                                                       dealii_child_type};
        }
      else if (ref_cell == ReferenceCells::Wedge)
        {
          // generated with contrib/utilities/t8code_coupling/
          // generate_prism.py, see there for the states
          // State = 6 * t8_type + allowed_permutation_index
          const ::dealii::ndarray<unsigned int, 12, 8>
            prism_perms_t8_to_dealii = {{{{0, 1, 3, 2, 4, 5, 7, 6}},
                                         {{2, 0, 3, 1, 6, 4, 7, 5}},
                                         {{1, 2, 3, 0, 5, 6, 7, 4}},
                                         {{4, 6, 7, 5, 0, 2, 3, 1}},
                                         {{5, 4, 7, 6, 1, 0, 3, 2}},
                                         {{6, 5, 7, 4, 2, 1, 3, 0}},
                                         {{0, 3, 2, 1, 4, 7, 6, 5}},
                                         {{1, 3, 0, 2, 5, 7, 4, 6}},
                                         {{2, 3, 1, 0, 6, 7, 5, 4}},
                                         {{4, 7, 5, 6, 0, 3, 1, 2}},
                                         {{6, 7, 4, 5, 2, 3, 0, 1}},
                                         {{5, 7, 6, 4, 1, 3, 2, 0}}}};
          const ::dealii::ndarray<unsigned int, 12, 8> prism_child_types = {
            {{{0, 0, 0, 8, 0, 0, 0, 8}},
             {{1, 1, 1, 7, 1, 1, 1, 7}},
             {{2, 2, 2, 6, 2, 2, 2, 6}},
             {{3, 3, 3, 11, 3, 3, 3, 11}},
             {{4, 4, 4, 10, 4, 4, 4, 10}},
             {{5, 5, 5, 9, 5, 5, 5, 9}},
             {{6, 6, 6, 2, 6, 6, 6, 2}},
             {{7, 7, 7, 1, 7, 7, 7, 1}},
             {{8, 8, 8, 0, 8, 8, 8, 0}},
             {{9, 9, 9, 5, 9, 9, 9, 5}},
             {{10, 10, 10, 4, 10, 10, 10, 4}},
             {{11, 11, 11, 3, 11, 11, 11, 3}}}};

          const unsigned int dealii_child_index =
            prism_perms_t8_to_dealii[dealii_type][child];

          return std::pair<unsigned int, unsigned int>{
            dealii_child_index,
            prism_child_types[dealii_type][dealii_child_index]};
        }
      else if (ref_cell == ReferenceCells::Pyramid ||
               (ref_cell == ReferenceCells::Tetrahedron &&
                dealii_type >= n_tetrahedron_states))
        {
          // TODO (pyramids): these tables map t8code's children onto the
          // children of the fork's pyramid and tet-in-pyramid refinement
          // (6 pyramids + 4 tetrahedra, and 4 tetrahedra + 2 pyramids), not
          // onto deal.II's default 10-child pyramid refinement. They stay
          // in t8code's order and become valid once deal.II has the opt-in
          // refinement choices that refine like t8code (see the TODO in
          // parallel::distributed::Triangulation::
          // copy_local_forest_to_triangulation() where they must be set);
          // only the deal.II side (child index and vertex order of each
          // child) has to be checked against those choices.
          //
          // pyramid trees: t8code's pyramid scheme has pyramids and
          // tetrahedra, whose children are pyramids and tetrahedra. The types
          // of the pyramids are the states below, the ones of the tetrahedra
          // n_tetrahedron_states + state, which distinguishes them from the
          // states of tetrahedral trees above. (The tetrahedra of pyramid
          // trees still use the fork's labeled-edge vertex order, see the
          // TODO above.)
          // generated with contrib/utilities/t8code_coupling/
          // generate_pyramid.py of the fork (tag pre-master-merge-2026-12),
          // see there for the states; the types of tetrahedra are shifted
          // from 24 + state to n_tetrahedron_states + state
          // 16 states (t8 type, deal.II vertex i on t8 vertex p[i]):
          //   0: (0, (0, 1, 2, 3, 4))
          //   73: (2, (2, 3, 0, 1))
          //   74: (1, (2, 3, 1, 0))
          //   3: (3, (3, 1, 2, 0, 4))
          //   4: (3, (2, 3, 0, 1, 4))
          //   5: (0, (1, 3, 0, 2, 4))
          //   6: (3, (0, 2, 1, 3, 4))
          //   7: (0, (3, 2, 1, 0, 4))
          //   80: (1, (0, 1, 3, 2))
          //   81: (2, (0, 1, 2, 3))
          //   82: (1, (1, 0, 2, 3))
          //   83: (2, (3, 2, 1, 0))
          //   84: (2, (1, 0, 3, 2))
          //   85: (1, (3, 2, 0, 1))
          //   14: (3, (1, 0, 3, 2, 4))
          //   15: (0, (2, 0, 3, 1, 4))
          const ::dealii::ndarray<unsigned int, 16, 10>
            pyramid_perms_t8_to_dealii                                      = {{
              {{0, 1, 6, 2, 4, 3, 5, 7, 8, 9}},
              {{2, 3, 5, 4, 0, 1, 0, 0, 0, 0}},
              {{3, 2, 5, 4, 0, 1, 0, 0, 0, 0}},
              {{9, 8, 4, 6, 0, 7, 2, 5, 1, 3}},
              {{9, 8, 6, 5, 1, 4, 0, 7, 3, 2}},
              {{2, 0, 4, 3, 7, 1, 6, 5, 8, 9}},
              {{9, 8, 5, 7, 3, 6, 1, 4, 2, 0}},
              {{3, 2, 7, 1, 5, 0, 4, 6, 8, 9}},
              {{0, 1, 4, 5, 3, 2, 0, 0, 0, 0}},
              {{0, 1, 4, 5, 2, 3, 0, 0, 0, 0}},
              {{1, 0, 4, 5, 2, 3, 0, 0, 0, 0}},
              {{3, 2, 5, 4, 1, 0, 0, 0, 0, 0}},
              {{1, 0, 4, 5, 3, 2, 0, 0, 0, 0}},
              {{2, 3, 5, 4, 1, 0, 0, 0, 0, 0}},
              {{9, 8, 7, 4, 2, 5, 3, 6, 0, 1}},
              {{1, 3, 5, 0, 6, 2, 7, 4, 8, 9}},
            }};
          const ::dealii::ndarray<unsigned int, 16, 10> pyramid_child_types = {{
            {{0, 0, 0, 0, 74, 74, 73, 73, 3, 0}},
            {{73, 73, 73, 73, 5, 4, 0, 0, 0, 0}},
            {{74, 74, 74, 74, 7, 6, 0, 0, 0, 0}},
            {{3, 3, 3, 3, 80, 80, 81, 81, 0, 3}},
            {{4, 4, 4, 4, 81, 81, 82, 82, 5, 4}},
            {{5, 5, 5, 5, 83, 83, 74, 74, 4, 5}},
            {{6, 6, 6, 6, 82, 82, 84, 84, 7, 6}},
            {{7, 7, 7, 7, 85, 85, 83, 83, 6, 7}},
            {{80, 80, 80, 80, 6, 7, 0, 0, 0, 0}},
            {{81, 81, 81, 81, 14, 15, 0, 0, 0, 0}},
            {{82, 82, 82, 82, 3, 0, 0, 0, 0, 0}},
            {{83, 83, 83, 83, 15, 14, 0, 0, 0, 0}},
            {{84, 84, 84, 84, 4, 5, 0, 0, 0, 0}},
            {{85, 85, 85, 85, 0, 3, 0, 0, 0, 0}},
            {{14, 14, 14, 14, 84, 84, 80, 80, 15, 14}},
            {{15, 15, 15, 15, 73, 73, 85, 85, 14, 15}},
          }};

          const unsigned int state = ref_cell == ReferenceCells::Pyramid ?
                                       dealii_type :
                                       dealii_type - n_tetrahedron_states;
          AssertIndexRange(state, pyramid_perms_t8_to_dealii.size());
          const unsigned int dealii_child_index =
            pyramid_perms_t8_to_dealii[state][child];

          return std::pair<unsigned int, unsigned int>{
            dealii_child_index, pyramid_child_types[state][dealii_child_index]};
        }
      else
        {
          DEAL_II_NOT_IMPLEMENTED();
        }

      return std::pair<unsigned int, unsigned int>{
        numbers::invalid_unsigned_int, numbers::invalid_unsigned_int};
    }

    template std::pair<unsigned int, unsigned int>
    amr_to_dealii_child_index_and_type<2>(const ReferenceCell<2> &,
                                          const unsigned int,
                                          const unsigned int);
    template std::pair<unsigned int, unsigned int>
    amr_to_dealii_child_index_and_type<3>(const ReferenceCell<3> &,
                                          const unsigned int,
                                          const unsigned int);



    const std::vector<std::vector<int>> dealii_to_t8_faces = {
      {},                       // vertex has no faces
      {0, 1},                   // line is oriented the same
      {0, 1, 2, 3},             // quad is oriented the same
      {2, 0, 1},                // tri is rotated by one
      {0, 1, 2, 3, 4, 5, 6, 7}, // hex
      {1, 2, 3, 0},             // tet, t8 face i is opposite to tree vertex i
                                //   (tree vertices see tree_vertex_to_dealii)
      {3, 4, 2, 0, 1},          // prism, triangles are the last t8 faces
      {4, 0, 1, 2, 3}           // pyramid, the base is the last t8 face
    };

    /**
     * The deal.II vertex of a cell that is vertex @p tree_vertex of its tree.
     * t8code expects left-handed tetrahedra (see its negative volume check and
     * t8_eclass_face_orientation), deal.II tetrahedra are right-handed, so
     * the vertices 1 and 3 are swapped. This keeps the edges (0,2) and (1,3),
     * between whose midpoints both deal.II (line (6,8)) and t8code (type 0)
     * refine. All other cells keep the deal.II vertex order.
     */
    template <int dim>
    static unsigned int
    tree_vertex_to_dealii(const ReferenceCell<dim> &ref_cell,
                          const unsigned int        tree_vertex)
    {
      static constexpr std::array<unsigned int, 4> tetrahedron = {{0, 3, 2, 1}};
      return ref_cell == ReferenceCells::Tetrahedron ?
               tetrahedron[tree_vertex] :
               tree_vertex;
    }

    template <int dim>
    static t8_eclass_t
    t8_eclass_from_reference_cell(const ReferenceCell<dim> &ref_cell)
    {
      switch (ref_cell)
        {
          case ReferenceCells::Quadrilateral:
            return T8_ECLASS_QUAD;
          case ReferenceCells::Triangle:
            return T8_ECLASS_TRIANGLE;
          case ReferenceCells::Hexahedron:
            return T8_ECLASS_HEX;
          case ReferenceCells::Tetrahedron:
            return T8_ECLASS_TET;
          case ReferenceCells::Wedge:
            return T8_ECLASS_PRISM;
          case ReferenceCells::Pyramid:
            return T8_ECLASS_PYRAMID;
          default:
            DEAL_II_NOT_IMPLEMENTED();
            return T8_ECLASS_INVALID;
        }
    }

    template <int dim, int spacedim>
    typename types<dim>::connectivity
    dealii_to_connectivity(
      typename ::dealii::parallel::distributed::Triangulation<dim, spacedim>
        *tria)
    {
      t8_cmesh_t cmesh;
      t8_cmesh_init(&cmesh);
      t8_cmesh_register_geometry<t8_geometry_linear>(cmesh);
      const auto &coarse_cell_permutation =
        tria->get_coarse_cell_to_p4est_tree_permutation();
      // const auto &coarse_cell_permutation =
      // tria->get_p4est_tree_to_coarse_cell_permutation();
      for (const auto &cell : tria->active_cell_iterators())
        {
          const auto  t8_index = coarse_cell_permutation[cell->index()];
          t8_eclass_t eclass =
            t8_eclass_from_reference_cell(cell->reference_cell());
          t8_cmesh_set_tree_class(cmesh, t8_index, eclass);
          std::vector<double> coords(3 * cell->n_vertices());
          for (unsigned int ivertex = 0; ivertex < cell->n_vertices();
               ivertex++)
            {
              const auto &vertex = cell->vertex(
                tree_vertex_to_dealii(cell->reference_cell(), ivertex));
              for (unsigned int idim = 0; idim < dim; idim++)
                {
                  coords[3 * ivertex + idim] = vertex[idim];
                }
            }

          t8_cmesh_set_tree_vertices(cmesh,
                                     t8_index,
                                     coords.data(),
                                     cell->n_vertices());

          for (unsigned int iface = 0; iface < cell->n_faces(); iface++)
            {
              if (cell->neighbor_index(iface) == -1)
                {
                  continue;
                }


              const auto &t8_neighbor_index =
                coarse_cell_permutation[cell->neighbor_index(iface)];
              if (t8_index < t8_neighbor_index)
                {
                  const auto  ineighface   = cell->neighbor_of_neighbor(iface);
                  int         t8_iface     = dealii_to_t8_faces[eclass][iface];
                  t8_eclass_t neigh_eclass = t8_eclass_from_reference_cell(
                    cell->neighbor(iface)->reference_cell());
                  int t8_ineighface =
                    dealii_to_t8_faces[neigh_eclass][ineighface];

                  // The t8code orientation follows from the global vertex
                  // indices of both cells in the vertex order of the trees.
                  const auto               neighbor = cell->neighbor(iface);
                  std::vector<t8_gloidx_t> vertex_ids(cell->n_vertices());
                  for (unsigned int ivertex = 0; ivertex < cell->n_vertices();
                       ivertex++)
                    vertex_ids[ivertex] = cell->vertex_index(
                      tree_vertex_to_dealii(cell->reference_cell(), ivertex));
                  std::vector<t8_gloidx_t> neigh_vertex_ids(
                    neighbor->n_vertices());
                  for (unsigned int ivertex = 0;
                       ivertex < neighbor->n_vertices();
                       ivertex++)
                    neigh_vertex_ids[ivertex] = neighbor->vertex_index(
                      tree_vertex_to_dealii(neighbor->reference_cell(),
                                            ivertex));
                  const int orientation =
                    t8_cmesh_face_orientation_by_vertex_ids(
                      eclass,
                      t8_iface,
                      vertex_ids.data(),
                      neigh_eclass,
                      t8_ineighface,
                      neigh_vertex_ids.data());

                  t8_cmesh_set_join(cmesh,
                                    t8_index,
                                    t8_neighbor_index,
                                    t8_iface,
                                    t8_ineighface,
                                    orientation);
                }
            }

          std::vector<t8_gloidx_t> vertex_list(cell->n_vertices());
          for (unsigned int ivertex = 0; ivertex < cell->n_vertices();
               ivertex++)
            {
              vertex_list[ivertex] = cell->vertex_index(
                tree_vertex_to_dealii(cell->reference_cell(), ivertex));
            }
          t8_cmesh_set_global_vertices_of_tree(cmesh,
                                               t8_index,
                                               vertex_list.data(),
                                               cell->n_vertices());
        }
      t8_cmesh_commit(cmesh, tria->get_mpi_communicator());
      return cmesh;
    }

    template <int dim, int spacedim>
    static void
    fill_adapt_list_recursively(
      const typename Triangulation<dim, spacedim>::cell_iterator &dealii_cell,
      const unsigned int                                          dealii_type,
      std::vector<int>                                           &adapt_list)
    {
      if (!dealii_cell->has_children())
        {
          if (dealii_cell->is_locally_owned())
            {
              if (dealii_cell->refine_flag_set())
                {
                  adapt_list.push_back(1);
                }
              else if (dealii_cell->coarsen_flag_set())
                {
                  adapt_list.push_back(-1);
                }
              else
                {
                  adapt_list.push_back(0);
                }
            }
          return;
        }

      // loop over children in t8code order
      for (unsigned int t8code_child = 0;
           t8code_child < dealii_cell->n_children();
           ++t8code_child)
        {
          const std::pair<unsigned int, unsigned int>
                      dealii_child_index_and_type =
                        amr_to_dealii_child_index_and_type(dealii_cell->reference_cell(),
                                                           dealii_type,
                                                           t8code_child);
          const auto &dealii_child =
            dealii_cell->child(dealii_child_index_and_type.first);

          fill_adapt_list_recursively<dim, spacedim>(
            dealii_child, dealii_child_index_and_type.second, adapt_list);
        }
    }


    int
    adapt_from_vec(t8_forest_t,
                   t8_forest_t forest_from,
                   t8_locidx_t which_tree,
                   const t8_eclass_t,
                   t8_locidx_t lelement_id,
                   const t8_scheme_c *,
                   const int is_family,
                   const int,
                   t8_element_t *[])
    {
      std::vector<int> *adapt_vec =
        (std::vector<int> *)t8_forest_get_user_data(forest_from);
      const int idata =
        t8_forest_get_tree_element_offset(forest_from, which_tree) +
        lelement_id;
      // A family that is not complete on this process (split by the
      // partition, as possible without repartitioning for coarsening) cannot
      // be coarsened; p4est does not offer such families for coarsening.
      if ((*adapt_vec)[idata] == -1 && !is_family)
        return 0;
      return (*adapt_vec)[idata];
    }


    template <int dim, int spacedim>
    typename types<dim>::forest *
    adapt(typename types<dim>::forest *parallel_forest,
          typename ::dealii::parallel::distributed::Triangulation<dim, spacedim>
            *triangulation)
    {
      // count how many cells will be refined and coarsened, and allocate that
      // much memory
      std::vector<int> adapt_list;
      // copy refine and coarsen flags into p4est and execute the refinement
      // and coarsening. this uses the refine_and_coarsen_list just built,
      // which is communicated to the callback functions through
      // p4est's user_pointer object
      Assert(forest_get_user_pointer<dim>(parallel_forest) == triangulation,
             ExcInternalError());
      forest_set_user_pointer<dim>(parallel_forest, &adapt_list);



      const auto &perm =
        triangulation->get_p4est_tree_to_coarse_cell_permutation();
      for (unsigned int i = 0; i < perm.size(); ++i)
        {
          const unsigned int cell_index = perm[i];

          typename dealii::Triangulation<dim, spacedim>::cell_iterator
            dealii_cell(triangulation, 0, cell_index);

          fill_adapt_list_recursively<dim, spacedim>(dealii_cell,
                                                     0,
                                                     adapt_list);
        }


      t8_forest_t new_forest;

      t8_forest_init(&new_forest);
      t8_forest_set_adapt(new_forest, parallel_forest, adapt_from_vec, false);
      t8_forest_set_ghost(new_forest, true, T8_GHOST_VERTICES);
      t8_forest_commit(new_forest);


      // reset the pointer
      forest_set_user_pointer<dim>(new_forest, triangulation);

      return new_forest;
    }

    template <int dim>
    typename types<dim>::forest *
    balance_full(typename types<dim>::forest *forest,
                 const bool                   balance_vertices,
                 const bool                   with_ghost_layer)
    {
      t8_forest_t new_forest;
      t8_forest_init(&new_forest);
      t8_forest_set_balance(new_forest, forest, 1);
      // Balance across faces and edges (deal.II's hanging node constraints
      // need both in 3d), and also across vertices if requested, like p4est's
      // P8EST_CONNECT_EDGE and P8EST_CONNECT_FULL. In 2d edges are faces.
      t8_forest_set_balance_type(new_forest,
                                 balance_vertices ? T8_GHOST_VERTICES :
                                                    T8_GHOST_EDGES);
      // the ghost layer, if no partition (which builds one) follows
      if (with_ghost_layer)
        t8_forest_set_ghost(new_forest, 1, T8_GHOST_VERTICES);
      t8_forest_set_user_data(new_forest, t8_forest_get_user_data(forest));
      t8_forest_commit(new_forest);
      return new_forest;
    }

    template <int dim>
    typename types<dim>::forest *
    partition(typename types<dim>::forest *forest,
              typename types<dim>::weight  weight_callback)
    {
      t8_forest_t new_forest;
      t8_forest_init(&new_forest);
      t8_forest_set_partition(new_forest, forest, 1);
      // t8code calls the weights with the old forest, a local tree and the
      // index of an element in it; with partition for coarsening, it moves
      // the weighted boundaries behind families that would be split
      if (weight_callback != nullptr)
        t8_forest_set_partition_weight_function(new_forest, weight_callback);
      t8_forest_set_ghost(new_forest, 1, T8_GHOST_VERTICES);
      t8_forest_set_user_data(new_forest, t8_forest_get_user_data(forest));
      t8_forest_commit(new_forest);
      if constexpr (running_in_debug_mode())
        {
          // The forest must be balanced at least across faces and edges (see
          // balance_full), which t8code checks with the vertex ghost layer.
          const t8_ghost_type_t balance_type = new_forest->balance_type;
          new_forest->balance_type           = T8_GHOST_EDGES;
          const int locally_balanced = t8_forest_is_balanced(new_forest);
          new_forest->balance_type   = balance_type;
          const int balanced =
            Utilities::MPI::min(locally_balanced,
                                t8_forest_get_mpicomm(new_forest));
          AssertThrow(balanced,
                      ExcMessage(
                        "The t8code forest is not balanced across "
                        "faces and edges after partitioning (on " +
                        std::string(locally_balanced ? "another" : "this") +
                        " process)."));
        }
      return new_forest;
    }

    template <int dim>
    unsigned int
    element_children(const typename types<dim>::forest  *forest,
                     typename types<dim>::eclass         eclass,
                     const typename types<dim>::element *element,
                     typename types<dim>::element       *children)
    {
      typename types<dim>::scheme_collection *scheme =
        t8_forest_get_scheme(const_cast<t8_forest_t>(forest));
      int num_children =
        scheme->element_get_num_children(eclass, (const t8_element_t *)element);
      for (int ichild = 0; ichild < num_children; ichild++)
        {
          scheme->element_get_child(eclass,
                                    (const t8_element_t *)element,
                                    ichild,
                                    (t8_element_t *)(children + ichild));
        }
      return num_children;
    }

    template <int dim>
    void
    init_coarse_element(const typename types<dim>::forest *forest,
                        typename types<dim>::eclass        eclass,
                        typename types<dim>::element      *element)
    {
      typename types<dim>::scheme_collection *scheme =
        t8_forest_get_scheme(const_cast<t8_forest_t>(forest));
      //      scheme->element_get_level(eclass, (const t8_element_t*)element);
      scheme->set_to_root(eclass, (t8_element_t *)element);
    }

    template <int dim>
    int
    element_level(const typename types<dim>::forest  *forest,
                  typename types<dim>::eclass         eclass,
                  const typename types<dim>::element *element)
    {
      typename types<dim>::scheme_collection *scheme =
        t8_forest_get_scheme(const_cast<t8_forest_t>(forest));
      return scheme->element_get_level(
        eclass, reinterpret_cast<const t8_element_t *>(element));
    }

    template <int dim>
    bool
    element_is_equal(const typename types<dim>::forest  *forest,
                     typename types<dim>::eclass         eclass,
                     const typename types<dim>::element *element1,
                     const typename types<dim>::element *element2)
    {
      typename types<dim>::scheme_collection *scheme =
        t8_forest_get_scheme(const_cast<t8_forest_t>(forest));
      return scheme->element_is_equal(eclass,
                                      (const t8_element_t *)element1,
                                      (const t8_element_t *)element2);
    }


    template <int dim>
    void
    element_child(const typename types<dim>::forest  *forest,
                  typename types<dim>::eclass         eclass,
                  const typename types<dim>::element *element,
                  int                                 childid,
                  typename types<dim>::element       *child)
    {
      typename types<dim>::scheme_collection *scheme =
        t8_forest_get_scheme(const_cast<t8_forest_t>(forest));
      scheme->element_get_child(eclass,
                                (const t8_element_t *)element,
                                childid,
                                (t8_element_t *)child);
    }


    namespace
    {
      /**
       * The linear ids of the leaves of the trees of a forest, see
       * TreeLookupScope.
       */
      struct TreeLookupCache
      {
        struct Tree
        {
          // the level at which the ids are computed: the finest level of the
          // leaves of the tree
          int                         id_level;
          std::vector<t8_linearidx_t> ids;
        };

        const t8_forest                          *forest;
        std::unordered_map<const t8_tree *, Tree> trees;
      };

      TreeLookupCache *tree_lookup_cache = nullptr;

      // the cached ids of a tree, computed on first use, or nullptr outside a
      // TreeLookupScope of the forest
      const TreeLookupCache::Tree *
      cached_tree(const t8_forest *forest, const t8_tree *tree)
      {
        if (tree_lookup_cache == nullptr || tree_lookup_cache->forest != forest)
          return nullptr;
        auto found = tree_lookup_cache->trees.find(tree);
        if (found != tree_lookup_cache->trees.end())
          return &found->second;

        const t8_scheme *scheme =
          t8_forest_get_scheme(const_cast<t8_forest_t>(forest));
        const t8_element_array_t *leaves   = &tree->leaf_elements;
        const size_t              n_leaves = t8_element_array_get_count(leaves);
        TreeLookupCache::Tree     entry;
        entry.id_level = 0;
        for (size_t i = 0; i < n_leaves; ++i)
          entry.id_level =
            std::max(entry.id_level,
                     scheme->element_get_level(
                       tree->eclass, t8_element_array_index_locidx(leaves, i)));
        entry.ids.resize(n_leaves);
        for (size_t i = 0; i < n_leaves; ++i)
          entry.ids[i] =
            scheme->element_get_linear_id(tree->eclass,
                                          t8_element_array_index_locidx(leaves,
                                                                        i),
                                          entry.id_level);
        return &tree_lookup_cache->trees.emplace(tree, std::move(entry))
                  .first->second;
      }

      // the index of element in the leaves of tree if it is a leaf, -1
      // otherwise, using the cached ids. Since the ids are computed at the
      // finest level of the leaves, they keep the order of the leaves, and an
      // element is a leaf iff a leaf has its id and its level.
      int
      cached_leaf_index(const t8_forest             *forest,
                        const t8_tree               *tree,
                        const TreeLookupCache::Tree &cached,
                        const t8_element_t          *element)
      {
        const t8_scheme *scheme =
          t8_forest_get_scheme(const_cast<t8_forest_t>(forest));
        const int level = scheme->element_get_level(tree->eclass, element);
        if (level > cached.id_level)
          return -1;
        const t8_linearidx_t id =
          scheme->element_get_linear_id(tree->eclass, element, cached.id_level);
        const auto it =
          std::lower_bound(cached.ids.begin(), cached.ids.end(), id);
        if (it == cached.ids.end() || *it != id)
          return -1;
        const int           index = it - cached.ids.begin();
        const t8_element_t *leaf =
          t8_element_array_index_locidx(&tree->leaf_elements, index);
        return scheme->element_get_level(tree->eclass, leaf) == level ? index :
                                                                        -1;
      }
    } // namespace



    template <int dim>
    TreeLookupScope<dim>::TreeLookupScope(
      const typename types<dim>::forest *forest)
      : previous_cache(tree_lookup_cache)
      , owns_cache(tree_lookup_cache == nullptr ||
                   tree_lookup_cache->forest != forest)
    {
      if (owns_cache)
        {
          tree_lookup_cache         = new TreeLookupCache;
          tree_lookup_cache->forest = forest;
        }
    }



    template <int dim>
    TreeLookupScope<dim>::~TreeLookupScope()
    {
      if (owns_cache)
        {
          delete tree_lookup_cache;
          tree_lookup_cache = static_cast<TreeLookupCache *>(previous_cache);
        }
    }



    template <int dim>
    bool
    cell_exists_in_tree(const typename types<dim>::forest  *forest,
                        typename types<dim>::tree           tree,
                        const typename types<dim>::element *element)
    {
      if (const auto *cached = cached_tree(forest, tree))
        return cached_leaf_index(forest,
                                 tree,
                                 *cached,
                                 (const t8_element_t *)element) >= 0;
      typename types<dim>::eclass             eclass = tree->eclass;
      typename types<dim>::scheme_collection *scheme =
        t8_forest_get_scheme(const_cast<t8_forest_t>(forest));
      //      scheme->t8_element_debug_print(eclass,t8code_cell);
      auto compare_lambda = [scheme, eclass](auto x, auto y) {
        return scheme->element_compare(eclass,
                                       (t8_element_t *)x,
                                       (t8_element_t *)y) < 0;
      };


      return std::binary_search(t8_element_array_begin(&tree->leaf_elements),
                                t8_element_array_end(&tree->leaf_elements),
                                element,
                                compare_lambda);
    }

    template <int dim>
    bool
    element_overlaps_tree(const typename types<dim>::forest  *forest,
                          typename types<dim>::tree           tree,
                          const typename types<dim>::element *element)
    {
      typename types<dim>::eclass             eclass = tree->eclass;
      typename types<dim>::scheme_collection *scheme =
        t8_forest_get_scheme(const_cast<t8_forest_t>(forest));
      if (const auto *cached = cached_tree(forest, tree))
        {
          // compare the ranges of the linear ids of the descendants at the
          // finest level of the leaves (an element on a finer level lies in
          // the range of its ancestor on that level)
          if (cached->ids.empty())
            return false;
          const t8_element_t  *el    = (const t8_element_t *)element;
          const int            level = scheme->element_get_level(eclass, el);
          const t8_linearidx_t first =
            scheme->element_get_linear_id(eclass, el, cached->id_level);
          const t8_linearidx_t last =
            level <= cached->id_level ?
              first +
                scheme->element_count_leaves(eclass, el, cached->id_level) - 1 :
              first;
          const t8_element_t *last_leaf =
            t8_element_array_index_locidx(&tree->leaf_elements,
                                          cached->ids.size() - 1);
          const t8_linearidx_t tree_first = cached->ids.front();
          const t8_linearidx_t tree_last =
            cached->ids.back() +
            scheme->element_count_leaves(eclass, last_leaf, cached->id_level) -
            1;
          return first <= tree_last && last >= tree_first;
        }

      typename types<dim>::element element_last_desc;
      bool                         element_overlaps = true;

      const unsigned int maxlevel = scheme->get_maxlevel(eclass);
      scheme->element_get_last_descendant(eclass,
                                          (const t8_element_t *)element,
                                          (t8_element_t *)&element_last_desc,
                                          maxlevel);
      if (scheme->element_compare(eclass,
                                  (t8_element_t *)&element_last_desc,
                                  tree->first_desc) < 0)
        element_overlaps = false;

      /* check if q is after the last tree quadrant */
      if (scheme->element_compare(eclass,
                                  tree->last_desc,
                                  (const t8_element_t *)element) < 0)
        element_overlaps = false;

      return element_overlaps;
    }

    template <int dim>
    int
    element_ancestor_id(const typename types<dim>::forest  *forest,
                        typename types<dim>::eclass         eclass,
                        const typename types<dim>::element *element,
                        int                                 level)
    {
      typename types<dim>::scheme_collection *scheme =
        t8_forest_get_scheme(const_cast<t8_forest_t>(forest));
      return scheme->element_get_ancestor_id(eclass,
                                             (const t8_element_t *)element,
                                             level);
    }

    template <int dim>
    typename types<dim>::locidx
    leaf_index_in_tree(const typename types<dim>::forest  *forest,
                       const typename types<dim>::locidx   ltreeid,
                       const typename types<dim>::element *leaf)
    {
      const t8_tree *tree =
        t8_forest_get_tree(const_cast<t8_forest_t>(forest), ltreeid);
      if (const auto *cached = cached_tree(forest, tree))
        return cached_leaf_index(forest,
                                 tree,
                                 *cached,
                                 (const t8_element_t *)leaf);
      return t8_forest_element_leaf_index_in_tree(
        const_cast<t8_forest_t>(forest), (const t8_element_t *)leaf, ltreeid);
    }

    template <int dim>
    typename types<dim>::eclass
    get_ghost_eclass(const typename types<dim>::forest *forest,
                     const typename types<dim>::locidx  ghost_treeid)
    {
      return t8_forest_ghost_get_tree_class(const_cast<t8_forest_t>(forest),
                                            ghost_treeid);
    }

    template <int dim>
    types<dim>::gloidx
    tree_get_offset(const typename types<dim>::tree tree)
    {
      return tree->elements_offset;
    }

    template <int dim>
    typename types<dim>::tree
    forest_get_tree(const typename types<dim>::forest *forest,
                    const typename types<dim>::locidx  ltreeid)
    {
      return t8_forest_get_tree(const_cast<t8_forest_t>(forest), ltreeid);
    }

    template <int dim>
    typename types<dim>::locidx
    get_num_leafs(const typename types<dim>::forest *forest)
    {
      return t8_forest_get_local_num_leaf_elements(
        const_cast<t8_forest_t>(forest));
    }


    template <int dim>
    typename types<dim>::ghost *
    ghost_new(typename types<dim>::forest *forest)
    {
      return forest->ghosts;
    }

    template <int dim>
    void
    ghost_destroy(typename types<dim>::ghost **)
    {
      // do nothing, ghost gets destroyed by forest?
    }

    template <int dim>
    void
    forest_destroy(typename types<dim>::forest **forest)
    {
      t8_forest_unref(forest);
    }

    template <int dim>
    void
    vtk_write_file(const typename types<dim>::forest *forest, const char *path)
    {
      t8_forest_write_vtk_ext(const_cast<types<dim>::forest *>(forest),
                              path,
                              1,
                              1,
                              1,
                              1,
                              1,
                              0,
                              0,
                              0,
                              NULL);
    }


    template <int dim>
    void
    forest_set_user_pointer(typename types<dim>::forest *forest,
                            void                        *user_pointer)
    {
      forest->user_data = user_pointer; // replace by function
    };

    template <int dim>
    void *
    forest_get_user_pointer(const typename types<dim>::forest *forest)
    {
      return forest->user_data; // replace by function
    };



    template <int dim>
    ::dealii::types::subdomain_id
    comm_find_owner(const typename types<dim>::forest *,
                    const typename types<dim>::locidx,
                    const typename types<dim>::element *,
                    const ::dealii::types::subdomain_id)
    {
      DEAL_II_NOT_IMPLEMENTED();
    }



    template <int dim>
    unsigned int
    functions<dim>::checksum(const typename types<dim>::forest *forest)
    {
      // Like p4est_checksum: each process computes the Adler-32 checksum of
      // its leaves in the order of the space-filling curve (global tree id,
      // level and linear id of each leaf), and the checksums are combined in
      // the order of the processes, which gives the checksum of all leaves
      // independent of the partition.
      const t8_forest_t f      = const_cast<t8_forest_t>(forest);
      const t8_scheme  *scheme = t8_forest_get_scheme(f);

      std::vector<std::uint64_t> leaves;
      for (t8_locidx_t itree = 0; itree < t8_forest_get_num_local_trees(f);
           ++itree)
        {
          const t8_eclass_t eclass = t8_forest_get_tree_class(f, itree);
          const t8_gloidx_t gtree  = t8_forest_global_tree_id(f, itree);
          for (t8_locidx_t ielement = 0;
               ielement < t8_forest_get_tree_num_leaf_elements(f, itree);
               ++ielement)
            {
              const t8_element_t *element =
                t8_forest_get_leaf_element_in_tree(f, itree, ielement);
              const int level = scheme->element_get_level(eclass, element);
              leaves.push_back(gtree);
              leaves.push_back(level);
              leaves.push_back(
                scheme->element_get_linear_id(eclass, element, level));
            }
        }

      const std::size_t n_bytes = leaves.size() * sizeof(std::uint64_t);
      const uLong       checksum =
        adler32(adler32(0L, Z_NULL, 0),
                reinterpret_cast<const Bytef *>(leaves.data()),
                n_bytes);
      const std::vector<std::pair<unsigned long, std::size_t>> checksums =
        Utilities::MPI::all_gather(t8_forest_get_mpicomm(f),
                                   std::make_pair(checksum, n_bytes));

      uLong combined = adler32(0L, Z_NULL, 0);
      for (const auto &[process_checksum, process_bytes] : checksums)
        combined = adler32_combine(combined, process_checksum, process_bytes);
      return combined;
    }



    namespace
    {
      /**
       * The header of a file written by functions<dim>::save() has
       * saved_forest_header_size entries of 64 bits: the magic number
       * saved_forest_magic, the format version saved_forest_version, the
       * dimension, the number of trees, the number of leaves, the finest
       * level of the leaves, the checksum of the leaves (functions::checksum)
       * and the checksum of the classes of the trees (tree_classes_checksum).
       */
      constexpr std::uint64_t saved_forest_magic       = 0x6465616c69697438;
      constexpr std::uint64_t saved_forest_version     = 1;
      constexpr unsigned int  saved_forest_header_size = 8;

      /**
       * A leaf as stored after the header of a saved forest. The position of
       * the first descendant of the leaf on the finest level of the forest
       * (@p key) orders the leaves of a tree, and finds the element of a
       * coarser forest that contains the leaf: the one with the same tree
       * and the last position that is not after the one of the leaf.
       */
      struct SavedLeaf
      {
        std::uint64_t tree;
        std::uint64_t level;
        // the linear id on the level of the leaf
        std::uint64_t id;
        // the linear id on the finest level of the forest
        std::uint64_t key;
      };
      static_assert(sizeof(SavedLeaf) == 4 * sizeof(std::uint64_t),
                    "SavedLeaf must not have padding.");

      bool
      precedes(const SavedLeaf &leaf_1, const SavedLeaf &leaf_2)
      {
        return std::tie(leaf_1.tree, leaf_1.key) <
               std::tie(leaf_2.tree, leaf_2.key);
      }

      /**
       * The Adler-32 checksum of the classes of all trees of the coarse mesh
       * of @p forest, or 0 if the coarse mesh is partitioned (then not all
       * trees are known).
       */
      std::uint64_t
      tree_classes_checksum(const t8_forest_t forest)
      {
        const t8_cmesh_t cmesh = t8_forest_get_cmesh(forest);
        if (t8_cmesh_is_partitioned(cmesh))
          return 0;
        std::vector<unsigned char> classes(t8_cmesh_get_num_trees(cmesh));
        for (std::size_t tree = 0; tree < classes.size(); ++tree)
          classes[tree] =
            t8_cmesh_get_tree_class(cmesh, static_cast<t8_locidx_t>(tree));
        return adler32(adler32(0L, Z_NULL, 0), classes.data(), classes.size());
      }

      /**
       * Send the saved leaves @p leaves, which are sorted and lie on the
       * processes in their order, to the processes that own the elements of
       * @p forest containing them, if @p forest is a coarsening of the saved
       * forest. Returns the leaves in the elements of this process, sorted.
       */
      std::vector<SavedLeaf>
      send_to_owners(const t8_forest_t             forest,
                     const std::vector<SavedLeaf> &leaves,
                     const int                     key_level)
      {
        const MPI_Comm   comm   = t8_forest_get_mpicomm(forest);
        const t8_scheme *scheme = t8_forest_get_scheme(forest);

        // the position of the first element of each process: whether the
        // process has elements, the tree and the position in the tree
        std::array<std::uint64_t, 3> first{{0, 0, 0}};
        for (t8_locidx_t itree = 0;
             itree < t8_forest_get_num_local_trees(forest);
             ++itree)
          if (t8_forest_get_tree_num_leaf_elements(forest, itree) > 0)
            {
              first = {{1,
                        static_cast<std::uint64_t>(
                          t8_forest_global_tree_id(forest, itree)),
                        scheme->element_get_linear_id(
                          t8_forest_get_tree_class(forest, itree),
                          t8_forest_get_leaf_element_in_tree(forest, itree, 0),
                          key_level)}};
              break;
            }
        std::vector<std::array<std::uint64_t, 3>> firsts(
          Utilities::MPI::n_mpi_processes(comm));
        const int ierr = MPI_Allgather(
          first.data(), 3, MPI_UINT64_T, firsts.data(), 3, MPI_UINT64_T, comm);
        AssertThrowMPI(ierr);

        std::vector<unsigned int> owners;
        std::vector<SavedLeaf>    owner_firsts;
        for (unsigned int process = 0; process < firsts.size(); ++process)
          if (firsts[process][0] == 1)
            {
              owners.push_back(process);
              owner_firsts.push_back(
                {firsts[process][1], 0, 0, firsts[process][2]});
            }

        // the owner of a leaf is the last process whose first element is not
        // after the leaf (sent as integers, which pack without
        // serialization)
        std::map<unsigned int, std::vector<std::uint64_t>> leaves_to_send;
        for (const SavedLeaf &leaf : leaves)
          {
            const auto next_owner = std::upper_bound(owner_firsts.begin(),
                                                     owner_firsts.end(),
                                                     leaf,
                                                     precedes);
            Assert(next_owner != owner_firsts.begin(), ExcInternalError());
            std::vector<std::uint64_t> &data =
              leaves_to_send[owners[next_owner - owner_firsts.begin() - 1]];
            data.insert(data.end(), {leaf.tree, leaf.level, leaf.id, leaf.key});
          }

        // the processes send their leaves in order, so the leaves received
        // in the order of the processes are sorted
        const std::map<unsigned int, std::vector<std::uint64_t>> received =
          Utilities::MPI::some_to_some(comm, leaves_to_send);
        std::vector<SavedLeaf> local_leaves;
        for (const auto &[process, data] : received)
          for (std::size_t i = 0; i < data.size(); i += 4)
            local_leaves.push_back(
              {data[i], data[i + 1], data[i + 2], data[i + 3]});
        return local_leaves;
      }

      /**
       * The data of the adaptation callback in functions<dim>::load(), as
       * user data of the forest to adapt.
       */
      struct LoadAdaptData
      {
        // the saved leaves in the elements of this process
        const std::vector<SavedLeaf> *leaves;
        int                           key_level;
      };

      /**
       * The adaptation callback of functions<dim>::load(): refine an element
       * if the saved leaf at its position is finer.
       */
      int
      adapt_to_saved_leaves(t8_forest_t,
                            t8_forest_t       forest_from,
                            t8_locidx_t       which_tree,
                            const t8_eclass_t tree_class,
                            t8_locidx_t,
                            const t8_scheme_c *,
                            const int,
                            const int,
                            t8_element_t *elements[])
      {
        const auto *data = static_cast<const LoadAdaptData *>(
          t8_forest_get_user_data(forest_from));
        const t8_scheme *scheme = t8_forest_get_scheme(forest_from);

        const SavedLeaf position{static_cast<std::uint64_t>(
                                   t8_forest_global_tree_id(forest_from,
                                                            which_tree)),
                                 0,
                                 0,
                                 scheme->element_get_linear_id(
                                   tree_class, elements[0], data->key_level)};
        const auto      leaf = std::lower_bound(data->leaves->begin(),
                                                data->leaves->end(),
                                                position,
                                                precedes);
        // the first leaf in the element has its position
        Assert(leaf != data->leaves->end() && leaf->tree == position.tree &&
                 leaf->key == position.key,
               ExcInternalError());
        const std::uint64_t level =
          scheme->element_get_level(tree_class, elements[0]);
        Assert(leaf->level >= level, ExcInternalError());
        return leaf->level > level ? 1 : 0;
      }
    } // namespace



    template <int dim>
    void
    functions<dim>::save(const char                  *filename,
                         typename types<dim>::forest *forest,
                         int                          save_data)
    {
      AssertThrow(save_data == 0, ExcNotImplemented());

      const t8_forest_t f      = forest;
      const MPI_Comm    comm   = t8_forest_get_mpicomm(f);
      const t8_scheme  *scheme = t8_forest_get_scheme(f);

      int max_level = 0;
      for (t8_locidx_t itree = 0; itree < t8_forest_get_num_local_trees(f);
           ++itree)
        for (t8_locidx_t ielement = 0;
             ielement < t8_forest_get_tree_num_leaf_elements(f, itree);
             ++ielement)
          max_level =
            std::max(max_level,
                     scheme->element_get_level(
                       t8_forest_get_tree_class(f, itree),
                       t8_forest_get_leaf_element_in_tree(f, itree, ielement)));
      const int key_level = Utilities::MPI::max(max_level, comm);

      std::vector<SavedLeaf> leaves;
      leaves.reserve(t8_forest_get_local_num_leaf_elements(f));
      for (t8_locidx_t itree = 0; itree < t8_forest_get_num_local_trees(f);
           ++itree)
        {
          const t8_eclass_t   eclass = t8_forest_get_tree_class(f, itree);
          const std::uint64_t gtree  = t8_forest_global_tree_id(f, itree);
          for (t8_locidx_t ielement = 0;
               ielement < t8_forest_get_tree_num_leaf_elements(f, itree);
               ++ielement)
            {
              const t8_element_t *element =
                t8_forest_get_leaf_element_in_tree(f, itree, ielement);
              const int level = scheme->element_get_level(eclass, element);
              leaves.push_back(
                {gtree,
                 static_cast<std::uint64_t>(level),
                 scheme->element_get_linear_id(eclass, element, level),
                 scheme->element_get_linear_id(eclass, element, key_level)});
            }
        }

      // the collective calls before writing
      const std::uint64_t first_leaf =
        t8_forest_get_first_local_leaf_element_id(f);
      const std::array<std::uint64_t, saved_forest_header_size> header{
        {saved_forest_magic,
         saved_forest_version,
         static_cast<std::uint64_t>(dim),
         static_cast<std::uint64_t>(t8_forest_get_num_global_trees(f)),
         static_cast<std::uint64_t>(t8_forest_get_global_num_leaf_elements(f)),
         static_cast<std::uint64_t>(key_level),
         checksum(forest),
         tree_classes_checksum(f)}};

      MPI_File fh;
      int      ierr = MPI_File_open(
        comm, filename, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
      AssertThrowMPI(ierr);
      ierr = MPI_File_set_size(fh, 0); // delete the file contents
      AssertThrowMPI(ierr);
      // nobody may write before the file is emptied
      ierr = MPI_Barrier(comm);
      AssertThrowMPI(ierr);

      if (Utilities::MPI::this_mpi_process(comm) == 0)
        {
          ierr = Utilities::MPI::LargeCount::File_write_at_c(fh,
                                                             0,
                                                             header.data(),
                                                             header.size(),
                                                             MPI_UINT64_T,
                                                             MPI_STATUS_IGNORE);
          AssertThrowMPI(ierr);
        }

      const MPI_Offset position =
        sizeof(header) +
        static_cast<MPI_Offset>(first_leaf) * sizeof(SavedLeaf);
      ierr = Utilities::MPI::LargeCount::File_write_at_c(
        fh,
        position,
        leaves.data(),
        static_cast<MPI_Count>(leaves.size()) * 4,
        MPI_UINT64_T,
        MPI_STATUS_IGNORE);
      AssertThrowMPI(ierr);

      ierr = MPI_File_close(&fh);
      AssertThrowMPI(ierr);
    }



    template <int dim>
    typename types<dim>::forest *
    functions<dim>::load(const char                  *filename,
                         typename types<dim>::forest *coarse_forest)
    {
      t8_forest_t    forest = coarse_forest;
      const MPI_Comm comm   = t8_forest_get_mpicomm(forest);

      MPI_File fh;
      int      ierr =
        MPI_File_open(comm, filename, MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
      AssertThrowMPI(ierr);

      std::array<std::uint64_t, saved_forest_header_size> header;
      ierr = Utilities::MPI::LargeCount::File_read_at_c(
        fh, 0, header.data(), header.size(), MPI_UINT64_T, MPI_STATUS_IGNORE);
      AssertThrowMPI(ierr);

      AssertThrow(header[0] == saved_forest_magic,
                  ExcMessage("The file " + std::string(filename) +
                             " does not contain a forest saved with t8code."));
      AssertThrow(header[1] == saved_forest_version,
                  ExcMessage("The forest in " + std::string(filename) +
                             " was saved in an incompatible format."));
      AssertThrow(header[2] == static_cast<std::uint64_t>(dim),
                  ExcMessage("The forest in " + std::string(filename) +
                             " has another dimension."));
      AssertThrow(header[3] == static_cast<std::uint64_t>(
                                 t8_forest_get_num_global_trees(forest)),
                  ExcMessage("The forest in " + std::string(filename) +
                             " has another number of coarse cells."));
      const std::uint64_t classes_checksum = tree_classes_checksum(forest);
      AssertThrow(header[7] == 0 || classes_checksum == 0 ||
                    header[7] == classes_checksum,
                  ExcMessage("The coarse cells of the forest in " +
                             std::string(filename) +
                             " have other reference cells."));
      AssertThrow(t8_forest_get_global_num_leaf_elements(forest) ==
                    t8_forest_get_num_global_trees(forest),
                  ExcMessage("The forest to load into must be the coarse "
                             "mesh without refinement."));

      // read an equal share of the leaves
      const std::uint64_t n_leaves    = header[4];
      const int           key_level   = header[5];
      const std::uint64_t n_processes = Utilities::MPI::n_mpi_processes(comm);
      const std::uint64_t process     = Utilities::MPI::this_mpi_process(comm);
      const auto          first_leaf  = [&](const std::uint64_t p) {
        return n_leaves / n_processes * p + std::min(p, n_leaves % n_processes);
      };
      std::vector<SavedLeaf> leaves(first_leaf(process + 1) -
                                    first_leaf(process));
      ierr = Utilities::MPI::LargeCount::File_read_at_c(
        fh,
        sizeof(header) +
          static_cast<MPI_Offset>(first_leaf(process)) * sizeof(SavedLeaf),
        leaves.data(),
        static_cast<MPI_Count>(leaves.size()) * 4,
        MPI_UINT64_T,
        MPI_STATUS_IGNORE);
      AssertThrowMPI(ierr);

      ierr = MPI_File_close(&fh);
      AssertThrowMPI(ierr);

      // Refine the forest level by level until its elements are the saved
      // leaves. The forest is a coarsening of the saved one at all times, so
      // every saved leaf lies in one of its elements.
      const LoadAdaptData data{&leaves, key_level};
      while (true)
        {
          leaves = send_to_owners(forest, leaves, key_level);
          const std::size_t n_local_elements =
            t8_forest_get_local_num_leaf_elements(forest);
          AssertThrow(leaves.size() >= n_local_elements, ExcInternalError());
          if (!Utilities::MPI::logical_or(leaves.size() > n_local_elements,
                                          comm))
            break;

          t8_forest_set_user_data(forest, const_cast<LoadAdaptData *>(&data));
          t8_forest_t refined_forest;
          t8_forest_init(&refined_forest);
          t8_forest_set_adapt(refined_forest,
                              forest,
                              adapt_to_saved_leaves,
                              /* recursive */ 0);
          t8_forest_set_partition(refined_forest,
                                  nullptr,
                                  /* set_for_coarsening */ 0);
          t8_forest_commit(refined_forest);
          forest = refined_forest;
        }

      // The order of the leaves of a forest only depends on the coarse mesh
      // and the leaves, so the leaves have their saved global indices if they
      // are the saved ones.
      AssertThrow(static_cast<std::uint64_t>(
                    t8_forest_get_global_num_leaf_elements(forest)) == n_leaves,
                  ExcInternalError());
      AssertThrow(checksum(forest) == header[6],
                  ExcMessage("The leaves of the forest loaded from " +
                             std::string(filename) +
                             " differ from the saved ones."));
      return forest;
    }

  } // namespace t8code
} // namespace internal

/*-------------- Explicit Instantiations -------------------------------*/
#  include "distributed/t8code_wrappers.inst"


DEAL_II_NAMESPACE_CLOSE

#endif // DEAL_II_WITH_T8CODE
