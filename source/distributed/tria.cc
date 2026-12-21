// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2010 - 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------


#include <deal.II/base/exception_macros.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/logstream.h>
#include <deal.II/base/memory_consumption.h>
#include <deal.II/base/point.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/amr.h>
#include <deal.II/distributed/tria.h>

#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <mpi.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>



DEAL_II_NAMESPACE_OPEN



namespace internal
{
  namespace parallel
  {
    namespace distributed
    {
      namespace TriangulationImplementation
      {
        /**
         * Communicate refinement flags on ghost cells from the owner of the
         * cell.
         *
         * This is necessary to get consistent refinement, as mesh smoothing
         * would undo some of the requested coarsening/refinement.
         */
        template <int dim, int spacedim>
        void
        exchange_refinement_flags(
          dealii::parallel::distributed::Triangulation<dim, spacedim> &tria)
        {
          auto pack =
            [](const typename Triangulation<dim, spacedim>::active_cell_iterator
                 &cell) -> std::uint8_t {
            if (cell->refine_flag_set())
              return 1;
            if (cell->coarsen_flag_set())
              return 2;
            return 0;
          };

          auto unpack =
            [](const typename Triangulation<dim, spacedim>::active_cell_iterator
                                  &cell,
               const std::uint8_t &flag) -> void {
            cell->clear_coarsen_flag();
            cell->clear_refine_flag();
            if (flag == 1)
              cell->set_refine_flag();
            else if (flag == 2)
              cell->set_coarsen_flag();
          };

          GridTools::exchange_cell_data_to_ghosts<std::uint8_t>(tria,
                                                                pack,
                                                                unpack);
        }
      } // namespace TriangulationImplementation
    } // namespace distributed
  } // namespace parallel
} // namespace internal



#if defined(DEAL_II_WITH_P4EST) || defined(DEAL_II_WITH_T8CODE)

namespace
{
  template <int dim, int spacedim>
  void
  get_vertex_to_cell_mappings(
    const Triangulation<dim, spacedim> &triangulation,
    std::vector<unsigned int>          &vertex_touch_count,
    std::vector<std::list<
      std::pair<typename Triangulation<dim, spacedim>::active_cell_iterator,
                unsigned int>>>        &vertex_to_cell)
  {
    vertex_touch_count.resize(triangulation.n_vertices());
    vertex_to_cell.resize(triangulation.n_vertices());

    for (const auto &cell : triangulation.active_cell_iterators())
      for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
        {
          ++vertex_touch_count[cell->vertex_index(v)];
          vertex_to_cell[cell->vertex_index(v)].emplace_back(cell, v);
        }
  }



  template <int dim, int spacedim>
  void
  get_edge_to_cell_mappings(
    const Triangulation<dim, spacedim> &triangulation,
    std::vector<unsigned int>          &edge_touch_count,
    std::vector<std::list<
      std::pair<typename Triangulation<dim, spacedim>::active_cell_iterator,
                unsigned int>>>        &edge_to_cell)
  {
    Assert(triangulation.n_levels() == 1, ExcInternalError());

    edge_touch_count.resize(triangulation.n_active_lines());
    edge_to_cell.resize(triangulation.n_active_lines());

    for (const auto &cell : triangulation.active_cell_iterators())
      for (unsigned int l = 0; l < GeometryInfo<dim>::lines_per_cell; ++l)
        {
          ++edge_touch_count[cell->line(l)->index()];
          edge_to_cell[cell->line(l)->index()].emplace_back(cell, l);
        }
  }



  /**
   * Set all vertex and cell related information in the p4est connectivity
   * structure.
   */
  template <int dim, int spacedim>
  void
  set_vertex_and_cell_info(
    const Triangulation<dim, spacedim> &triangulation,
    const std::vector<unsigned int>    &vertex_touch_count,
    const std::vector<std::list<
      std::pair<typename Triangulation<dim, spacedim>::active_cell_iterator,
                unsigned int>>>        &vertex_to_cell,
    const std::vector<types::global_dof_index>
              &coarse_cell_to_p4est_tree_permutation,
    const bool set_vertex_info,
    typename dealii::internal::amr::types<dim>::connectivity *connectivity)
  {
    // copy the vertices into the connectivity structure. the triangulation
    // exports the array of vertices, but some of the entries are sometimes
    // unused; this shouldn't be the case for a newly created triangulation,
    // but make sure
    //
    // note that p4est stores coordinates as a triplet of values even in 2d
    Assert(triangulation.get_used_vertices().size() ==
             triangulation.get_vertices().size(),
           ExcInternalError());
    Assert(std::find(triangulation.get_used_vertices().begin(),
                     triangulation.get_used_vertices().end(),
                     false) == triangulation.get_used_vertices().end(),
           ExcInternalError());
    if (set_vertex_info == true)
      for (unsigned int v = 0; v < triangulation.n_vertices(); ++v)
        {
          connectivity->vertices[3 * v] = triangulation.get_vertices()[v][0];
          connectivity->vertices[3 * v + 1] =
            triangulation.get_vertices()[v][1];
          connectivity->vertices[3 * v + 2] =
            (spacedim == 2 ? 0 : triangulation.get_vertices()[v][2]);
        }

    // next store the tree_to_vertex indices (each tree is here only a single
    // cell in the coarse mesh). p4est requires vertex numbering in clockwise
    // orientation
    //
    // while we're at it, also copy the neighborship information between cells
    typename Triangulation<dim, spacedim>::active_cell_iterator
      cell = triangulation.begin_active(),
      endc = triangulation.end();
    for (; cell != endc; ++cell)
      {
        const unsigned int index =
          coarse_cell_to_p4est_tree_permutation[cell->index()];

        for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
          {
            if (set_vertex_info == true)
              connectivity
                ->tree_to_vertex[index * GeometryInfo<dim>::vertices_per_cell +
                                 v] = cell->vertex_index(v);
            connectivity
              ->tree_to_corner[index * GeometryInfo<dim>::vertices_per_cell +
                               v] = cell->vertex_index(v);
          }

        // neighborship information. if a cell is at a boundary, then enter
        // the index of the cell itself here
        for (auto f : GeometryInfo<dim>::face_indices())
          if (cell->face(f)->at_boundary() == false)
            connectivity
              ->tree_to_tree[index * GeometryInfo<dim>::faces_per_cell + f] =
              coarse_cell_to_p4est_tree_permutation[cell->neighbor(f)->index()];
          else
            connectivity
              ->tree_to_tree[index * GeometryInfo<dim>::faces_per_cell + f] =
              coarse_cell_to_p4est_tree_permutation[cell->index()];

        // fill tree_to_face, which is essentially neighbor_to_neighbor;
        // however, we have to remap the resulting face number as well
        for (auto f : GeometryInfo<dim>::face_indices())
          if (cell->face(f)->at_boundary() == false)
            {
              switch (dim)
                {
                  case 2:
                    {
                      connectivity->tree_to_face
                        [index * GeometryInfo<dim>::faces_per_cell + f] =
                        cell->neighbor_of_neighbor(f);
                      break;
                    }

                  case 3:
                    {
                      /*
                       * The values for tree_to_face are in 0..23 where ttf % 6
                       * gives the face number and ttf / 4 the face orientation
                       * code.  The orientation is determined as follows.  Let
                       * my_face and other_face be the two face numbers of the
                       * connecting trees in 0..5.  Then the first face vertex
                       * of the lower of my_face and other_face connects to a
                       * face vertex numbered 0..3 in the higher of my_face and
                       * other_face.  The face orientation is defined as this
                       * number.  If my_face == other_face, treating either of
                       * both faces as the lower one leads to the same result.
                       */

                      connectivity->tree_to_face[index * 6 + f] =
                        cell->neighbor_of_neighbor(f);

                      unsigned int face_idx_list[2] = {
                        f, cell->neighbor_of_neighbor(f)};
                      typename Triangulation<dim>::active_cell_iterator
                                   cell_list[2] = {cell, cell->neighbor(f)};
                      unsigned int smaller_idx  = 0;

                      if (f > cell->neighbor_of_neighbor(f))
                        smaller_idx = 1;

                      unsigned int larger_idx = (smaller_idx + 1) % 2;
                      // smaller = *_list[smaller_idx]
                      // larger = *_list[larger_idx]

                      unsigned int v = 0;

                      // global vertex index of vertex 0 on face of cell with
                      // smaller local face index
                      unsigned int g_idx = cell_list[smaller_idx]->vertex_index(
                        GeometryInfo<dim>::face_to_cell_vertices(
                          face_idx_list[smaller_idx],
                          0,
                          cell_list[smaller_idx]->face_orientation(
                            face_idx_list[smaller_idx]),
                          cell_list[smaller_idx]->face_flip(
                            face_idx_list[smaller_idx]),
                          cell_list[smaller_idx]->face_rotation(
                            face_idx_list[smaller_idx])));

                      // loop over vertices on face from other cell and compare
                      // global vertex numbers
                      for (unsigned int i = 0;
                           i < GeometryInfo<dim>::vertices_per_face;
                           ++i)
                        {
                          unsigned int idx =
                            cell_list[larger_idx]->vertex_index(
                              GeometryInfo<dim>::face_to_cell_vertices(
                                face_idx_list[larger_idx], i));

                          if (idx == g_idx)
                            {
                              v = i;
                              break;
                            }
                        }

                      connectivity->tree_to_face[index * 6 + f] += 6 * v;
                      break;
                    }

                  default:
                    DEAL_II_NOT_IMPLEMENTED();
                }
            }
          else
            connectivity
              ->tree_to_face[index * GeometryInfo<dim>::faces_per_cell + f] = f;
      }

    // now fill the vertex information
    connectivity->ctt_offset[0] = 0;
    std::partial_sum(vertex_touch_count.begin(),
                     vertex_touch_count.end(),
                     &connectivity->ctt_offset[1]);

    [[maybe_unused]] const typename dealii::internal::amr::types<dim>::locidx
      num_vtt = std::accumulate(vertex_touch_count.begin(),
                                vertex_touch_count.end(),
                                0u);
    Assert(connectivity->ctt_offset[triangulation.n_vertices()] == num_vtt,
           ExcInternalError());

    for (unsigned int v = 0; v < triangulation.n_vertices(); ++v)
      {
        Assert(vertex_to_cell[v].size() == vertex_touch_count[v],
               ExcInternalError());

        typename std::list<
          std::pair<typename Triangulation<dim, spacedim>::active_cell_iterator,
                    unsigned int>>::const_iterator p =
          vertex_to_cell[v].begin();
        for (unsigned int c = 0; c < vertex_touch_count[v]; ++c, ++p)
          {
            connectivity->corner_to_tree[connectivity->ctt_offset[v] + c] =
              coarse_cell_to_p4est_tree_permutation[p->first->index()];
            connectivity->corner_to_corner[connectivity->ctt_offset[v] + c] =
              p->second;
          }
      }
  }



  template <int dim, int spacedim>
  void
  delete_all_children_and_self(
    const typename Triangulation<dim, spacedim>::cell_iterator &cell)
  {
    if (cell->has_children())
      for (unsigned int c = 0; c < cell->n_children(); ++c)
        delete_all_children_and_self<dim, spacedim>(cell->child(c));
    else
      cell->set_coarsen_flag();
  }



  template <int dim, int spacedim>
  void
  delete_all_children(
    const typename Triangulation<dim, spacedim>::cell_iterator &cell)
  {
    if (cell->has_children())
      for (unsigned int c = 0; c < cell->n_children(); ++c)
        delete_all_children_and_self<dim, spacedim>(cell->child(c));
  }


  template <int dim, int spacedim>
  void
  determine_level_subdomain_id_recursively(
    const typename dealii::internal::amr::types<dim>::tree      tree,
    const typename dealii::internal::amr::types<dim>::locidx   &tree_index,
    const typename Triangulation<dim, spacedim>::cell_iterator &dealii_cell,
    const typename dealii::internal::amr::types<dim>::element  &amr_cell,
    const typename dealii::internal::amr::types<dim>::forest   *forest,
    const types::subdomain_id                                   my_subdomain,
    const std::vector<std::vector<bool>>                       &marked_vertices)
  {
    if (dealii_cell->level_subdomain_id() == numbers::artificial_subdomain_id)
      {
        // important: only assign the level_subdomain_id if it is a ghost cell
        // even though we could fill in all.
        bool used = false;
        for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
          {
            if (marked_vertices[dealii_cell->level()]
                               [dealii_cell->vertex_index(v)])
              {
                used = true;
                break;
              }
          }

        // Special case: if this cell is active we might be a ghost neighbor
        // to a locally owned cell across a vertex that is finer.
        // Example (M= my, O=dealii_cell, owned by somebody else):
        //         *------*
        //         |      |
        //         |  O   |
        //         |      |
        // *---*---*------*
        // | M | M |
        // *---*---*
        // |   | M |
        // *---*---*
        if (!used && dealii_cell->is_active() &&
            dealii_cell->is_artificial() == false &&
            dealii_cell->level() + 1 < static_cast<int>(marked_vertices.size()))
          {
            for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
              {
                if (marked_vertices[dealii_cell->level() + 1]
                                   [dealii_cell->vertex_index(v)])
                  {
                    used = true;
                    break;
                  }
              }
          }

        // Like above, but now the other way around
        if (!used && dealii_cell->is_active() &&
            dealii_cell->is_artificial() == false && dealii_cell->level() > 0)
          {
            for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
              {
                if (marked_vertices[dealii_cell->level() - 1]
                                   [dealii_cell->vertex_index(v)])
                  {
                    used = true;
                    break;
                  }
              }
          }

        if (used)
          {
            int owner = dealii::internal::amr::comm_find_owner<dim>(
              forest, tree_index, &amr_cell, my_subdomain);
            Assert((owner != -2) && (owner != -1),
                   ExcMessage("p4est should know the owner."));
            dealii_cell->set_level_subdomain_id(owner);
          }
      }

    if (dealii_cell->has_children())
      {
        typename dealii::internal::amr::types<dim>::eclass eclass =
          dealii::internal::amr::get_eclass<dim>(forest, tree_index);
        typename dealii::internal::amr::types<dim>::element
          p4est_child[ReferenceCells::max_n_children<dim>()];


        const unsigned int n_children =
          dealii::internal::amr::element_children<dim>(forest,
                                                       eclass,
                                                       &amr_cell,
                                                       p4est_child);

        // the t8code children in their order and the deal.II children in
        // theirs, which are the same for hypercubes, the only cells for
        // which levels are supported
        for (unsigned int c = 0; c < n_children; ++c)
          {
            determine_level_subdomain_id_recursively<dim, spacedim>(
              tree,
              tree_index,
              dealii_cell->child(c),
              p4est_child[c],
              forest,
              my_subdomain,
              marked_vertices);
          }
      }
  }


  /**
   * Set the refine flag of the active cell @p cell, whose element in the
   * forest has children. For tetrahedra, also choose the inner line along
   * which the forest refines the element in state @p dealii_type, so that
   * the children of the cell are the ones of the element.
   */
  template <int dim, int spacedim>
  void
  set_refine_flag_as_in_forest(
    const typename Triangulation<dim, spacedim>::cell_iterator &cell,
    const unsigned int                                          dealii_type)
  {
    cell->set_refine_flag();
#  ifdef DEAL_II_WITH_T8CODE
    // TODO (pyramids): the tetrahedra of pyramid trees need the opt-in
    // refinement choices that refine like t8code, see
    // tetrahedron_refine_choice()
    if (cell->reference_cell() == ReferenceCells::Tetrahedron)
      cell->set_refine_choice(
        dealii::internal::t8code::tetrahedron_refine_choice(dealii_type));
#  else
    (void)dealii_type;
#  endif
  }



  template <int dim, int spacedim>
  void
  match_tree_recursively(
    const typename dealii::internal::amr::types<dim>::tree      tree,
    const typename Triangulation<dim, spacedim>::cell_iterator &dealii_cell,
    const typename dealii::internal::amr::types<dim>::element  &amr_cell,
    const typename dealii::internal::amr::types<dim>::forest   *forest,
    const types::subdomain_id                                   my_subdomain,
    const unsigned int                                          dealii_type)
  {
    typename dealii::internal::amr::types<dim>::eclass eclass =
      dealii::internal::amr::get_eclass_from_tree<dim>(tree);
    if (dealii::internal::amr::cell_exists_in_tree<dim>(forest,
                                                        tree,
                                                        &amr_cell))
      {
        // yes, cell found in local part of p4est
        delete_all_children<dim, spacedim>(dealii_cell);
        if (dealii_cell->is_active())
          dealii_cell->set_subdomain_id(my_subdomain);
      }
    else
      {
        // no, cell not found in local part of p4est. this means that the
        // local part is more refined than the current cell. if this cell has
        // no children of its own, we need to refine it, and if it does
        // already have children then loop over all children and see if they
        // are locally available as well
        if (dealii_cell->is_active())
          set_refine_flag_as_in_forest<dim, spacedim>(dealii_cell, dealii_type);
        else
          {
            typename dealii::internal::amr::types<dim>::element
              p4est_child[ReferenceCells::max_n_children<dim>()];

            const unsigned int n_children =
              dealii::internal::amr::element_children<dim>(forest,
                                                           eclass,
                                                           &amr_cell,
                                                           p4est_child);
            AssertDimension(n_children, dealii_cell->n_children());

            for (unsigned int t8_child = 0; t8_child < n_children; ++t8_child)
              {
                const std::pair<unsigned int, unsigned int>
                                   dealii_child_index_and_type =
                                     dealii::internal::amr::amr_to_dealii_child_index_and_type(
                                       dealii_cell->reference_cell(), dealii_type, t8_child);
                const unsigned int dealii_child_index =
                  dealii_child_index_and_type.first;
                if (dealii::internal::amr::element_overlaps_tree<dim>(
                      forest, tree, p4est_child + t8_child) == false)
                  {
                    // no, this child is locally not available in the p4est.
                    // delete all its children but, because this may not be
                    // successful, make sure to mark all children recursively
                    // as not local.
                    delete_all_children<dim, spacedim>(
                      dealii_cell->child(dealii_child_index));
                    dealii_cell->child(dealii_child_index)
                      ->recursively_set_subdomain_id(
                        numbers::artificial_subdomain_id);
                  }
                else
                  {
                    // at least some part of the tree rooted in this child is
                    // locally available
                    match_tree_recursively<dim, spacedim>(
                      tree,
                      dealii_cell->child(dealii_child_index),
                      p4est_child[t8_child],
                      forest,
                      my_subdomain,
                      dealii_child_index_and_type.second);
                  }
              }
          }
      }
  }


  template <int dim, int spacedim>
  void
  match_element(
    const dealii::Triangulation<dim, spacedim>                *tria,
    unsigned int                                               dealii_index,
    const typename dealii::internal::amr::types<dim>::forest  *forest,
    const typename dealii::internal::amr::types<dim>::element &ghost_element,
    const typename dealii::internal::amr::types<dim>::eclass   ghost_eclass,
    types::subdomain_id                                        ghost_owner)
  {
    const unsigned int l =
      dealii::internal::amr::element_level<dim>(forest,
                                                ghost_eclass,
                                                &ghost_element);
    int dealii_type = 0;
    for (unsigned int i = 0; i < l; ++i)
      {
        typename Triangulation<dim, spacedim>::cell_iterator cell(tria,
                                                                  i,
                                                                  dealii_index);
        if (cell->is_active())
          {
            cell->clear_coarsen_flag();
            set_refine_flag_as_in_forest<dim, spacedim>(cell, dealii_type);
            return;
          }

        const int t8_child_id = dealii::internal::amr::element_ancestor_id<dim>(
          forest, ghost_eclass, &ghost_element, i + 1);
        const std::pair<unsigned int, unsigned int>
                           dealii_child_index_and_type =
                             dealii::internal::amr::amr_to_dealii_child_index_and_type(
                               cell->reference_cell(), dealii_type, t8_child_id);
        const unsigned int dealii_child_index =
          dealii_child_index_and_type.first;
        dealii_type = dealii_child_index_and_type.second;

        dealii_index = cell->child_index(dealii_child_index);
      }

    typename Triangulation<dim, spacedim>::cell_iterator cell(tria,
                                                              l,
                                                              dealii_index);
    if (cell->has_children())
      delete_all_children<dim, spacedim>(cell);
    else
      {
        cell->clear_coarsen_flag();
        cell->set_subdomain_id(ghost_owner);
      }
  }

#  ifdef DEAL_II_WITH_P4EST
  // TODO
  template <int dim>
  class PartitionSearch
  {
  public:
    PartitionSearch()
    {
      Assert(dim > 1, ExcNotImplemented());
    }

    PartitionSearch(const PartitionSearch<dim> &other) = delete;

    PartitionSearch<dim> &
    operator=(const PartitionSearch<dim> &other) = delete;

  public:
    /**
     * Callback executed before point function. Last argument is always
     * nullptr.
     *
     * @return `int` interpreted as a C "bool". Zero means "stop the recursion".
     *
     * @note We never stop the recursion in this callback since we search for
     * each point individually.
     */
    static int
    local_element_fn(
      typename dealii::internal::amr::types<dim>::forest  *forest,
      typename dealii::internal::amr::types<dim>::topidx   which_tree,
      typename dealii::internal::amr::types<dim>::element *element,
      int                                                  rank_begin,
      int                                                  rank_end,
      void                                                *point);

    /**
     * Callback for point function. Check whether a point is in a (physical)
     * element.
     *
     * @note We can handle a element that is mapped by bi-linear or tri-linear
     * mappings. Checking for a point in a cell of a curved domain required
     * knowledge of the attached manifold.
     *
     * @return `int` interpreted as a C "bool". Zero means "stop the recursion".
     * This can happen once we know the owner rank or if we know that a point
     * does not belong to a element.
     */
    static int
    local_point_fn(
      typename dealii::internal::amr::types<dim>::forest  *forest,
      typename dealii::internal::amr::types<dim>::topidx   which_tree,
      typename dealii::internal::amr::types<dim>::element *element,
      int                                                  rank_begin,
      int                                                  rank_end,
      void                                                *point);

  private:
    /**
     * Simple struct to keep relevant data. Can be accessed though p4est's user
     * pointer.
     */
    class elementData
    {
    public:
      elementData();

      void
      set_cell_vertices(
        typename dealii::internal::amr::types<dim>::forest  *forest,
        typename dealii::internal::amr::types<dim>::topidx   which_tree,
        typename dealii::internal::amr::types<dim>::element *element,
        const typename dealii::internal::amr::types<dim>::element_coord
          quad_length_on_level);

      void
      initialize_mapping();

      Point<dim>
      map_real_to_unit_cell(const Point<dim> &p) const;

      bool
      is_in_this_element(const Point<dim> &p) const;

    private:
      std::vector<Point<dim>> cell_vertices;

      /**
       * Matrix holds coefficients mapping from this physical cell to unit
       * cell.
       */
      FullMatrix<double> element_mapping_matrix;

      bool are_vertices_initialized;

      bool is_reference_mapping_initialized;
    };

    /**
     * element data to be filled upon call of `local_element_fn`.
     */
    elementData element_data;
  }; // class PartitionSearch



  template <int dim>
  int
  PartitionSearch<dim>::local_element_fn(
    typename dealii::internal::amr::types<dim>::forest  *forest,
    typename dealii::internal::amr::types<dim>::topidx   which_tree,
    typename dealii::internal::amr::types<dim>::element *element,
    int /* rank_begin */,
    int /* rank_end */,
    void * /* this is always nullptr */ point)
  {
    // point must be nullptr here
    Assert(point == nullptr, dealii::ExcInternalError());

    // we need the user pointer
    // note that this is not available since function is static
    PartitionSearch<dim> *this_object =
      reinterpret_cast<PartitionSearch<dim> *>(forest->user_pointer);

    // Avoid p4est macros, instead do bitshifts manually with fixed size types
    const typename dealii::internal::amr::types<dim>::element_coord
      quad_length_on_level =
        1 << (static_cast<
                typename dealii::internal::amr::types<dim>::element_coord>(
                (dim == 2 ? P4EST_MAXLEVEL : P8EST_MAXLEVEL)) -
              static_cast<
                typename dealii::internal::amr::types<dim>::element_coord>(
                element->level));

    this_object->element_data.set_cell_vertices(forest,
                                                which_tree,
                                                element,
                                                quad_length_on_level);

    // from cell vertices we can initialize the mapping
    this_object->element_data.initialize_mapping();

    // always return true since we must decide by point
    return /* true */ 1;
  }



  template <int dim>
  int
  PartitionSearch<dim>::local_point_fn(
    typename dealii::internal::amr::types<dim>::forest *forest,
    typename dealii::internal::amr::types<dim>::topidx /* which_tree */,
    typename dealii::internal::amr::types<dim>::element * /* element */,
    int   rank_begin,
    int   rank_end,
    void *point)
  {
    // point must NOT be be nullptr here
    Assert(point != nullptr, dealii::ExcInternalError());

    // we need the user pointer
    // note that this is not available since function is static
    PartitionSearch<dim> *this_object =
      reinterpret_cast<PartitionSearch<dim> *>(forest->user_pointer);

    // point with rank as double pointer
    double *this_point_dptr = static_cast<double *>(point);

    Point<dim> this_point =
      (dim == 2 ? Point<dim>(this_point_dptr[0], this_point_dptr[1]) :
                  Point<dim>(this_point_dptr[0],
                             this_point_dptr[1],
                             this_point_dptr[2]));

    // use reference mapping to decide whether this point is in this element
    const bool is_in_this_element =
      this_object->element_data.is_in_this_element(this_point);



    if (!is_in_this_element)
      {
        // no need to search further, stop recursion
        return /* false */ 0;
      }



    // From here we have a candidate
    if (rank_begin < rank_end)
      {
        // continue recursion
        return /* true */ 1;
      }

    // Now, we know that the point is found (rank_begin==rank_end) and we have
    // the MPI rank, so no need to search further.
    this_point_dptr[dim] = static_cast<double>(rank_begin);

    // stop recursion.
    return /* false */ 0;
  }



  template <int dim>
  bool
  PartitionSearch<dim>::elementData::is_in_this_element(
    const Point<dim> &p) const
  {
    const Point<dim> p_ref = map_real_to_unit_cell(p);

    return GeometryInfo<dim>::is_inside_unit_cell(p_ref);
  }



  template <int dim>
  Point<dim>
  PartitionSearch<dim>::elementData::map_real_to_unit_cell(
    const Point<dim> &p) const
  {
    Assert(is_reference_mapping_initialized,
           dealii::ExcMessage(
             "Cell vertices and mapping coefficients must be fully "
             "initialized before transforming a point to the unit cell."));

    Point<dim> p_out;

    if (dim == 2)
      {
        for (unsigned int alpha = 0;
             alpha < GeometryInfo<dim>::vertices_per_cell;
             ++alpha)
          {
            const Point<dim> &p_ref =
              GeometryInfo<dim>::unit_cell_vertex(alpha);

            p_out += (element_mapping_matrix(alpha, 0) +
                      element_mapping_matrix(alpha, 1) * p(0) +
                      element_mapping_matrix(alpha, 2) * p(1) +
                      element_mapping_matrix(alpha, 3) * p(0) * p(1)) *
                     p_ref;
          }
      }
    else
      {
        for (unsigned int alpha = 0;
             alpha < GeometryInfo<dim>::vertices_per_cell;
             ++alpha)
          {
            const Point<dim> &p_ref =
              GeometryInfo<dim>::unit_cell_vertex(alpha);

            p_out += (element_mapping_matrix(alpha, 0) +
                      element_mapping_matrix(alpha, 1) * p(0) +
                      element_mapping_matrix(alpha, 2) * p(1) +
                      element_mapping_matrix(alpha, 3) * p(2) +
                      element_mapping_matrix(alpha, 4) * p(0) * p(1) +
                      element_mapping_matrix(alpha, 5) * p(1) * p(2) +
                      element_mapping_matrix(alpha, 6) * p(0) * p(2) +
                      element_mapping_matrix(alpha, 7) * p(0) * p(1) * p(2)) *
                     p_ref;
          }
      }

    return p_out;
  }


  template <int dim>
  PartitionSearch<dim>::elementData::elementData()
    : cell_vertices(GeometryInfo<dim>::vertices_per_cell)
    , element_mapping_matrix(GeometryInfo<dim>::vertices_per_cell,
                             GeometryInfo<dim>::vertices_per_cell)
    , are_vertices_initialized(false)
    , is_reference_mapping_initialized(false)
  {}



  template <int dim>
  void
  PartitionSearch<dim>::elementData::initialize_mapping()
  {
    Assert(
      are_vertices_initialized,
      dealii::ExcMessage(
        "Cell vertices must be initialized before the cell mapping can be filled."));

    FullMatrix<double> point_matrix(GeometryInfo<dim>::vertices_per_cell,
                                    GeometryInfo<dim>::vertices_per_cell);

    if (dim == 2)
      {
        for (unsigned int alpha = 0;
             alpha < GeometryInfo<dim>::vertices_per_cell;
             ++alpha)
          {
            // point matrix to be inverted
            point_matrix(0, alpha) = 1;
            point_matrix(1, alpha) = cell_vertices[alpha](0);
            point_matrix(2, alpha) = cell_vertices[alpha](1);
            point_matrix(3, alpha) =
              cell_vertices[alpha](0) * cell_vertices[alpha](1);
          }

        /*
         * Rows of element_mapping_matrix are the coefficients of the basis
         * on the physical cell
         */
        element_mapping_matrix.invert(point_matrix);
      }
    else
      {
        for (unsigned int alpha = 0;
             alpha < GeometryInfo<dim>::vertices_per_cell;
             ++alpha)
          {
            // point matrix to be inverted
            point_matrix(0, alpha) = 1;
            point_matrix(1, alpha) = cell_vertices[alpha](0);
            point_matrix(2, alpha) = cell_vertices[alpha](1);
            point_matrix(3, alpha) = cell_vertices[alpha](2);
            point_matrix(4, alpha) =
              cell_vertices[alpha](0) * cell_vertices[alpha](1);
            point_matrix(5, alpha) =
              cell_vertices[alpha](1) * cell_vertices[alpha](2);
            point_matrix(6, alpha) =
              cell_vertices[alpha](0) * cell_vertices[alpha](2);
            point_matrix(7, alpha) = cell_vertices[alpha](0) *
                                     cell_vertices[alpha](1) *
                                     cell_vertices[alpha](2);
          }

        /*
         * Rows of element_mapping_matrix are the coefficients of the basis
         * on the physical cell
         */
        element_mapping_matrix.invert(point_matrix);
      }

    is_reference_mapping_initialized = true;
  }



  template <>
  void
  PartitionSearch<2>::elementData::set_cell_vertices(
    typename dealii::internal::amr::types<2>::forest  *forest,
    typename dealii::internal::amr::types<2>::topidx   which_tree,
    typename dealii::internal::amr::types<2>::element *element,
    const typename dealii::internal::amr::types<2>::element_coord
      quad_length_on_level)
  {
    constexpr unsigned int dim = 2;

    // p4est for some reason always needs double vxyz[3] as last argument to
    // element_coord_to_vertex
    double corner_point[dim + 1] = {0};

    // A lambda to avoid code duplication.
    const auto copy_vertex = [&](unsigned int vertex_index) -> void {
      // copy into local struct
      for (unsigned int d = 0; d < dim; ++d)
        {
          cell_vertices[vertex_index](d) = corner_point[d];
          // reset
          corner_point[d] = 0;
        }
    };

    // Fill points of elementData in lexicographic order
    /*
     * Corner #0
     */
    unsigned int vertex_index = 0;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity, which_tree, element->x, element->y, corner_point);

    // copy into local struct
    copy_vertex(vertex_index);

    /*
     * Corner #1
     */
    vertex_index = 1;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity,
      which_tree,
      element->x + quad_length_on_level,
      element->y,
      corner_point);

    // copy into local struct
    copy_vertex(vertex_index);

    /*
     * Corner #2
     */
    vertex_index = 2;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity,
      which_tree,
      element->x,
      element->y + quad_length_on_level,
      corner_point);

    // copy into local struct
    copy_vertex(vertex_index);

    /*
     * Corner #3
     */
    vertex_index = 3;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity,
      which_tree,
      element->x + quad_length_on_level,
      element->y + quad_length_on_level,
      corner_point);

    // copy into local struct
    copy_vertex(vertex_index);

    are_vertices_initialized = true;
  }



  template <>
  void
  PartitionSearch<3>::elementData::set_cell_vertices(
    typename dealii::internal::amr::types<3>::forest  *forest,
    typename dealii::internal::amr::types<3>::topidx   which_tree,
    typename dealii::internal::amr::types<3>::element *element,
    const typename dealii::internal::amr::types<3>::element_coord
      quad_length_on_level)
  {
    constexpr unsigned int dim = 3;

    double corner_point[dim] = {0};

    // A lambda to avoid code duplication.
    auto copy_vertex = [&](unsigned int vertex_index) -> void {
      // copy into local struct
      for (unsigned int d = 0; d < dim; ++d)
        {
          cell_vertices[vertex_index](d) = corner_point[d];
          // reset
          corner_point[d] = 0;
        }
    };

    // Fill points of elementData in lexicographic order
    /*
     * Corner #0
     */
    unsigned int vertex_index = 0;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity,
      which_tree,
      element->x,
      element->y,
      element->z,
      corner_point);

    // copy into local struct
    copy_vertex(vertex_index);


    /*
     * Corner #1
     */
    vertex_index = 1;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity,
      which_tree,
      element->x + quad_length_on_level,
      element->y,
      element->z,
      corner_point);

    // copy into local struct
    copy_vertex(vertex_index);

    /*
     * Corner #2
     */
    vertex_index = 2;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity,
      which_tree,
      element->x,
      element->y + quad_length_on_level,
      element->z,
      corner_point);

    // copy into local struct
    copy_vertex(vertex_index);

    /*
     * Corner #3
     */
    vertex_index = 3;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity,
      which_tree,
      element->x + quad_length_on_level,
      element->y + quad_length_on_level,
      element->z,
      corner_point);

    // copy into local struct
    copy_vertex(vertex_index);

    /*
     * Corner #4
     */
    vertex_index = 4;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity,
      which_tree,
      element->x,
      element->y,
      element->z + quad_length_on_level,
      corner_point);

    // copy into local struct
    copy_vertex(vertex_index);

    /*
     * Corner #5
     */
    vertex_index = 5;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity,
      which_tree,
      element->x + quad_length_on_level,
      element->y,
      element->z + quad_length_on_level,
      corner_point);

    // copy into local struct
    copy_vertex(vertex_index);

    /*
     * Corner #6
     */
    vertex_index = 6;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity,
      which_tree,
      element->x,
      element->y + quad_length_on_level,
      element->z + quad_length_on_level,
      corner_point);

    // copy into local struct
    copy_vertex(vertex_index);

    /*
     * Corner #7
     */
    vertex_index = 7;
    dealii::internal::amr::functions<dim>::element_coord_to_vertex(
      forest->connectivity,
      which_tree,
      element->x + quad_length_on_level,
      element->y + quad_length_on_level,
      element->z + quad_length_on_level,
      corner_point);

    // copy into local struct
    copy_vertex(vertex_index);


    are_vertices_initialized = true;
  }

#  endif

#  ifdef DEAL_II_WITH_P4EST
  /**
   * A data structure that we use to store the weights of all cells to
   * be used upon partitioning. The class stores them in the order in
   * which p4est will encounter cells, not in the order in which
   * deal.II walks over them.
   */
  template <int dim, int spacedim>
  class PartitionWeights
  {
  public:
    /**
     * This constructor assumes the @p cell_weights are already sorted in the
     * order that p4est will encounter the cells, and they do not contain
     * ghost cells or artificial cells.
     */
    explicit PartitionWeights(const std::vector<unsigned int> &cell_weights);

    /**
     * A callback function that we pass to the p4est data structures when a
     * forest is to be partitioned. The p4est functions call it back with a tree
     * (the index of the tree that grows out of a given coarse cell) and a
     * refinement path from that coarse cell to a terminal/leaf cell. The
     * function returns the weight of the cell.
     */
    static int
    cell_weight(
      typename dealii::internal::amr::types<dim>::forest  *forest,
      typename dealii::internal::amr::types<dim>::topidx   coarse_cell_index,
      typename dealii::internal::amr::types<dim>::element *element);

  private:
    std::vector<unsigned int>                 cell_weights_list;
    std::vector<unsigned int>::const_iterator current_pointer;
  };


  template <int dim, int spacedim>
  PartitionWeights<dim, spacedim>::PartitionWeights(
    const std::vector<unsigned int> &cell_weights)
    : cell_weights_list(cell_weights)
  {
    // set the current pointer to the first element of the list, given that
    // we will walk through it sequentially
    current_pointer = cell_weights_list.begin();
  }


  template <int dim, int spacedim>
  int
  PartitionWeights<dim, spacedim>::cell_weight(
    typename dealii::internal::amr::types<dim>::forest *forest,
    typename dealii::internal::amr::types<dim>::topidx,
    typename dealii::internal::amr::types<dim>::element *)
  {
    // the function gets two additional arguments, but we don't need them
    // since we know in which order p4est will walk through the cells
    // and have already built our weight lists in this order

    PartitionWeights<dim, spacedim> *this_object =
      reinterpret_cast<PartitionWeights<dim, spacedim> *>(forest->user_pointer);

    Assert(this_object->current_pointer >=
             this_object->cell_weights_list.begin(),
           ExcInternalError());
    Assert(this_object->current_pointer < this_object->cell_weights_list.end(),
           ExcInternalError());

    // Get the weight, increment the pointer, and return the weight. Also
    // make sure that we don't exceed the 'int' data type that p4est uses
    // to represent weights
    const unsigned int weight = *this_object->current_pointer;
    ++this_object->current_pointer;

    Assert(weight < static_cast<unsigned int>(std::numeric_limits<int>::max()),
           ExcMessage("p4est uses 'signed int' to represent the partition "
                      "weights for cells. The weight provided here exceeds "
                      "the maximum value represented as a 'signed int'."));
    return static_cast<int>(weight);
  }
#  endif

#  ifdef DEAL_II_WITH_T8CODE
  /**
   * The weights of all locally owned cells for a weighted repartitioning with
   * t8code, in the order of the leaf elements of the forest (which is the
   * order of local_cell_relations). t8code asks for the weight of an element
   * by its local tree and its index in that tree, so the list needs no
   * running position as for p4est.
   */
  template <int dim, int spacedim>
  class PartitionWeights
  {
  public:
    explicit PartitionWeights(const std::vector<unsigned int> &cell_weights)
      : cell_weights_list(cell_weights)
    {}

    /**
     * The callback for t8_forest_set_partition_weight_function(). The forest
     * is the one being partitioned, whose user pointer points to this object
     * during the partitioning.
     */
    static double
    cell_weight(t8_forest_t forest,
                t8_locidx_t local_tree,
                t8_locidx_t element_in_tree)
    {
      const auto *this_object =
        static_cast<const PartitionWeights<dim, spacedim> *>(
          dealii::internal::amr::forest_get_user_pointer<dim>(forest));
      const std::size_t index =
        t8_forest_get_tree_element_offset(forest, local_tree) + element_in_tree;
      AssertIndexRange(index, this_object->cell_weights_list.size());
      return this_object->cell_weights_list[index];
    }

  private:
    std::vector<unsigned int> cell_weights_list;
  };
#  endif

  template <int dim, int spacedim>
  using cell_relation_t = typename std::pair<
    typename dealii::Triangulation<dim, spacedim>::cell_iterator,
    CellStatus>;

  /**
   * Adds a pair of a @p dealii_cell and its @p status
   * to the vector containing all relations @p cell_rel.
   * The pair will be inserted in the position corresponding to the one
   * of the p4est element in the underlying p4est sc_array. The position
   * will be determined from @p idx, which is the position of the element
   * in its corresponding @p tree. The p4est element will be deduced from
   * the @p tree by @p idx.
   */
  template <int dim, int spacedim>
  void
  add_single_cell_relation(
    std::vector<cell_relation_t<dim, spacedim>>                &cell_rel,
    const typename dealii::internal::amr::types<dim>::tree      tree,
    const unsigned int                                          idx,
    const typename Triangulation<dim, spacedim>::cell_iterator &dealii_cell,
    const CellStatus                                            status)
  {
    const unsigned int local_element_index =
      dealii::internal::amr::tree_get_offset<dim>(tree) + idx;

    // check if we will be writing into valid memory
    Assert(local_element_index < cell_rel.size(), ExcInternalError());

    // store relation
    cell_rel[local_element_index] = std::make_pair(dealii_cell, status);
  }



  /**
   * This is the recursive part of the member function
   * update_cell_relations().
   *
   * Find the relation between the @p amr_cell and the @p dealii_cell in the
   * corresponding @p tree. Depending on the CellStatus relation between the two,
   * a new entry will either be inserted in @p cell_rel or the recursion
   * will be continued.
   */
  template <int dim, int spacedim>
  void
  update_cell_relations_recursively(
    const typename dealii::internal::amr::types<dim>::forest   *forest,
    std::vector<cell_relation_t<dim, spacedim>>                &cell_rel,
    const typename dealii::internal::amr::types<dim>::locidx    ltreeid,
    const typename Triangulation<dim, spacedim>::cell_iterator &dealii_cell,
    const typename dealii::internal::amr::types<dim>::element  &amr_cell,
    const unsigned int                                          dealii_type)
  {
    typename dealii::internal::amr::types<dim>::eclass eclass =
      dealii::internal::amr::get_eclass<dim>(forest, ltreeid);
    // find index of amr_cell in the elements array of the corresponding tree
    const int idx = dealii::internal::amr::leaf_index_in_tree<dim>(forest,
                                                                   ltreeid,
                                                                   &amr_cell);
    const typename dealii::internal::amr::types<dim>::tree tree =
      dealii::internal::amr::forest_get_tree<dim>(forest, ltreeid);
    if (idx == -1 && (dealii::internal::amr::element_overlaps_tree<dim>(
                        forest, tree, &amr_cell) == false))
      // this element and none of its children belong to us.
      return;

    // recurse further if both p4est and dealii still have children
    const bool p4est_has_children = (idx == -1);
    if (p4est_has_children && dealii_cell->has_children())
      {
        // recurse further
        typename dealii::internal::amr::types<dim>::element
          p4est_child[ReferenceCells::max_n_children<dim>()];

        dealii::internal::amr::element_children<dim>(forest,
                                                     eclass,
                                                     &amr_cell,
                                                     p4est_child);

        for (unsigned int t8_child = 0; t8_child < dealii_cell->n_children();
             ++t8_child)
          {
            const std::pair<unsigned int, unsigned int>
                        dealii_child_index_and_type =
                          dealii::internal::amr::amr_to_dealii_child_index_and_type(
                            dealii_cell->reference_cell(), dealii_type, t8_child);
            const auto &dealii_child =
              dealii_cell->child(dealii_child_index_and_type.first);
            update_cell_relations_recursively<dim, spacedim>(
              forest,
              cell_rel,
              ltreeid,
              dealii_child,
              p4est_child[t8_child],
              dealii_child_index_and_type.second);
          }
      }
    else if (!p4est_has_children && !dealii_cell->has_children())
      {
        // this active cell didn't change
        // save pair into corresponding position
        add_single_cell_relation<dim, spacedim>(
          cell_rel, tree, idx, dealii_cell, CellStatus::cell_will_persist);
      }
    else if (p4est_has_children) // based on the conditions above, we know that
                                 // dealii_cell has no children
      {
        // this cell got refined in p4est, but the dealii_cell has not yet been
        // refined

        // this element is not active
        // generate its children, and store information in those
        typename dealii::internal::amr::types<dim>::element
          p4est_child[ReferenceCells::max_n_children<dim>()];

        const unsigned int n_children =
          dealii::internal::amr::element_children<dim>(forest,
                                                       eclass,
                                                       &amr_cell,
                                                       p4est_child);

        // mark first child with CellStatus::cell_will_be_refined and the
        // remaining children with CellStatus::cell_invalid, but associate them
        // all with the parent cell unpack algorithm will be called only on
        // CellStatus::cell_will_be_refined flagged element
        CellStatus cell_status;
        for (unsigned int t8_child = 0; t8_child < n_children; ++t8_child)
          {
            const std::pair<unsigned int, unsigned int>
                      dealii_child_index_and_type =
                        dealii::internal::amr::amr_to_dealii_child_index_and_type(
                          dealii_cell->reference_cell(), dealii_type, t8_child);
            const int idx_in_tree =
              dealii::internal::amr::leaf_index_in_tree<dim>(
                forest, ltreeid, p4est_child + t8_child);

            // only put status on first child, partiiton for coarsening
            // gurantees that info can be distributed to other children
            cell_status = (dealii_child_index_and_type.first == 0) ?
                            CellStatus::cell_will_be_refined :
                            CellStatus::cell_invalid;

            add_single_cell_relation<dim, spacedim>(
              cell_rel, tree, idx_in_tree, dealii_cell, cell_status);
          }
      }
    else // based on the conditions above, we know that amr_cell has no
         // children, and the dealii_cell does
      {
        // its children got coarsened into this cell in p4est,
        // but the dealii_cell still has its children
        add_single_cell_relation<dim, spacedim>(
          cell_rel,
          tree,
          idx,
          dealii_cell,
          CellStatus::children_will_be_coarsened);
      }
  }
} // namespace



namespace parallel
{
  namespace distributed
  {
    /*----------------- class Triangulation<dim,spacedim> ---------------*/
    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    Triangulation<dim, spacedim>::Triangulation(
      const MPI_Comm mpi_communicator,
      const typename dealii::Triangulation<dim, spacedim>::MeshSmoothing
                     smooth_grid,
      const Settings settings)
      : // Do not check for distorted cells.
        // For multigrid, we need limit_level_difference_at_vertices
        // to make sure the transfer operators only need to consider two levels.
      dealii::parallel::DistributedTriangulationBase<dim, spacedim>(
        mpi_communicator,
        (settings & construct_multigrid_hierarchy) ?
          static_cast<
            typename dealii::Triangulation<dim, spacedim>::MeshSmoothing>(
            smooth_grid |
            Triangulation<dim, spacedim>::limit_level_difference_at_vertices) :
          smooth_grid,
        false)
      , settings(settings)
      , triangulation_has_content(false)
      , connectivity(nullptr)
      , parallel_forest(nullptr)
    {
      parallel_ghost = nullptr;
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    Triangulation<dim, spacedim>::~Triangulation()
    {
      try
        {
          // Calling virtual functions in constructors and destructors
          // is not entirely intuitive and may not result in what one
          // expects. For clarity be explicit on which function is
          // called:
          parallel::distributed::Triangulation<dim, spacedim>::clear();
        }
      catch (...)
        {}

      AssertNothrow(triangulation_has_content == false, ExcInternalError());
      AssertNothrow(connectivity == nullptr, ExcInternalError());
      AssertNothrow(parallel_forest == nullptr, ExcInternalError());
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim, spacedim>::create_triangulation(
      const std::vector<Point<spacedim>> &vertices,
      const std::vector<CellData<dim>>   &cells,
      const SubCellData                  &subcelldata)
    {
      try
        {
          dealii::Triangulation<dim, spacedim>::create_triangulation(
            vertices, cells, subcelldata);
        }
      catch (
        const typename dealii::Triangulation<dim, spacedim>::DistortedCellList
          &)
        {
          // the underlying triangulation should not be checking for distorted
          // cells
          DEAL_II_ASSERT_UNREACHABLE();
        }

      // Assert(
      //   this->all_reference_cells_are_hyper_cube(),
      //   ExcMessage(
      //     "The class parallel::distributed::Triangulation only supports
      //     meshes " "consisting only of hypercube-like cells."));

      // note that now we have some content in the p4est objects and call the
      // functions that do the actual work (which are dimension dependent, so
      // separate)
      triangulation_has_content = true;

      setup_coarse_cell_to_p4est_tree_permutation();

      copy_new_triangulation_to_amr(std::integral_constant<int, dim>());

      try
        {
          copy_local_forest_to_triangulation();
        }
      catch (const typename Triangulation<dim>::DistortedCellList &)
        {
          // the underlying triangulation should not be checking for distorted
          // cells
          DEAL_II_ASSERT_UNREACHABLE();
        }

      this->update_periodic_face_map();
      this->update_number_cache();
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim, spacedim>::create_triangulation(
      const TriangulationDescription::Description<dim, spacedim>
        & /*construction_data*/)
    {
      DEAL_II_ASSERT_UNREACHABLE();
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim, spacedim>::clear()
    {
      triangulation_has_content = false;

      if (parallel_ghost != nullptr)
        {
          dealii::internal::amr::ghost_destroy<dim>(&parallel_ghost);
          parallel_ghost = nullptr;
        }

      if (parallel_forest != nullptr)
        {
          dealii::internal::amr::forest_destroy<dim>(&parallel_forest);
          parallel_forest = nullptr;
        }

      if (connectivity != nullptr)
        {
          dealii::internal::amr::functions<dim>::connectivity_destroy(
            connectivity);
          connectivity = nullptr;
        }

      coarse_cell_to_p4est_tree_permutation.resize(0);
      p4est_tree_to_coarse_cell_permutation.resize(0);

      dealii::parallel::DistributedTriangulationBase<dim, spacedim>::clear();

      this->update_number_cache();
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    bool Triangulation<dim, spacedim>::is_multilevel_hierarchy_constructed()
      const
    {
      return settings &
             Triangulation<dim, spacedim>::construct_multigrid_hierarchy;
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    bool Triangulation<dim, spacedim>::are_vertices_communicated_to_p4est()
      const
    {
      return settings &
             Triangulation<dim, spacedim>::communicate_vertices_to_p4est;
    }



#  ifdef DEAL_II_WITH_P4EST
    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim, spacedim>::execute_transfer(
      const typename dealii::internal::amr::types<dim>::forest *parallel_forest,
      const typename dealii::internal::amr::types<dim>::gloidx
        *previous_global_first_element)
    {
      Assert(this->data_serializer.sizes_fixed_cumulative.size() > 0,
             ExcMessage("No data has been packed!"));

      // Resize memory according to the data that we will receive.
      this->data_serializer.dest_data_fixed.resize(
        dealii::internal::amr::get_num_leafs<dim>(parallel_forest) *
        this->data_serializer.sizes_fixed_cumulative.back());

      // Execute non-blocking fixed size transfer.
      typename dealii::internal::amr::types<dim>::transfer_context *tf_context;
      tf_context = dealii::internal::amr::functions<dim>::transfer_fixed_begin(
        parallel_forest->global_first_quadrant,
        previous_global_first_element,
        parallel_forest->mpicomm,
        0,
        this->data_serializer.dest_data_fixed.data(),
        this->data_serializer.src_data_fixed.data(),
        this->data_serializer.sizes_fixed_cumulative.back());

      if (this->data_serializer.variable_size_data_stored)
        {
          // Resize memory according to the data that we will receive.
          this->data_serializer.dest_sizes_variable.resize(
            dealii::internal::amr::get_num_leafs<dim>(parallel_forest));

          // Execute fixed size transfer of data sizes for variable size
          // transfer.
          dealii::internal::amr::functions<dim>::transfer_fixed(
            parallel_forest->global_first_quadrant,
            previous_global_first_element,
            parallel_forest->mpicomm,
            1,
            this->data_serializer.dest_sizes_variable.data(),
            this->data_serializer.src_sizes_variable.data(),
            sizeof(unsigned int));
        }

      dealii::internal::amr::functions<dim>::transfer_fixed_end(tf_context);

      // Release memory of previously packed data.
      this->data_serializer.src_data_fixed.clear();
      this->data_serializer.src_data_fixed.shrink_to_fit();

      if (this->data_serializer.variable_size_data_stored)
        {
          // Resize memory according to the data that we will receive.
          this->data_serializer.dest_data_variable.resize(
            std::accumulate(this->data_serializer.dest_sizes_variable.begin(),
                            this->data_serializer.dest_sizes_variable.end(),
                            std::vector<int>::size_type(0)));

          // Execute variable size transfer.
          dealii::internal::amr::functions<dim>::transfer_custom(
            parallel_forest->global_first_quadrant,
            previous_global_first_element,
            parallel_forest->mpicomm,
            1,
            this->data_serializer.dest_data_variable.data(),
            this->data_serializer.dest_sizes_variable.data(),
            this->data_serializer.src_data_variable.data(),
            this->data_serializer.src_sizes_variable.data());

          // Release memory of previously packed data.
          this->data_serializer.src_sizes_variable.clear();
          this->data_serializer.src_sizes_variable.shrink_to_fit();
          this->data_serializer.src_data_variable.clear();
          this->data_serializer.src_data_variable.shrink_to_fit();
        }
    }
#  endif
#  ifdef DEAL_II_WITH_T8CODE

    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim, spacedim>::execute_transfer(
      const typename dealii::internal::t8code::types<dim>::forest
        *parallel_forest,
      const typename dealii::internal::t8code::types<dim>::forest *old_forest)
    {
      Assert(this->data_serializer.sizes_fixed_cumulative.size() > 0,
             ExcMessage("No data has been packed!"));

      // Resize memory according to the data that we will receive.
      this->data_serializer.dest_data_fixed.resize(
        parallel_forest->local_num_leaf_elements *
        this->data_serializer.sizes_fixed_cumulative.back());


      sc_array_t src_data_view, dest_data_view;
      sc_array_init_data(&src_data_view,
                         this->data_serializer.src_data_fixed.data(),
                         this->data_serializer.sizes_fixed_cumulative.back(),
                         old_forest->local_num_leaf_elements);
      sc_array_init_data(&dest_data_view,
                         this->data_serializer.dest_data_fixed.data(),
                         this->data_serializer.sizes_fixed_cumulative.back(),
                         parallel_forest->local_num_leaf_elements);

      t8_forest_partition_data(
        const_cast<typename dealii::internal::amr::types<dim>::forest *>(
          old_forest),
        const_cast<typename dealii::internal::amr::types<dim>::forest *>(
          parallel_forest),
        &src_data_view,
        &dest_data_view);

      // Release memory of previously packed data.
      this->data_serializer.src_data_fixed.clear();
      this->data_serializer.src_data_fixed.shrink_to_fit();
      if (this->data_serializer.variable_size_data_stored)
        {
          // Resize memory according to the data that we will receive.
          this->data_serializer.dest_sizes_variable.resize(
            parallel_forest->local_num_leaf_elements);
          sc_array_t src_size_view, dest_size_view;
          sc_array_init_data(&src_size_view,
                             this->data_serializer.src_sizes_variable.data(),
                             sizeof(int),
                             old_forest->local_num_leaf_elements);
          sc_array_init_data(&dest_size_view,
                             this->data_serializer.dest_sizes_variable.data(),
                             sizeof(int),
                             parallel_forest->local_num_leaf_elements);

          t8_forest_partition_data(
            const_cast<typename dealii::internal::amr::types<dim>::forest *>(
              old_forest),
            const_cast<typename dealii::internal::amr::types<dim>::forest *>(
              parallel_forest),
            &src_size_view,
            &dest_size_view);

          // Resize memory according to the data that we will receive.
          this->data_serializer.dest_data_variable.resize(
            std::accumulate(this->data_serializer.dest_sizes_variable.begin(),
                            this->data_serializer.dest_sizes_variable.end(),
                            std::vector<int>::size_type(0)));

          int max_data_size_loc =
            (this->data_serializer.src_sizes_variable.size() ?
               *std::max_element(
                 this->data_serializer.src_sizes_variable.begin(),
                 this->data_serializer.src_sizes_variable.end()) :
               0); // collective?

          int max_data_size;
          MPI_Allreduce(&max_data_size_loc,
                        &max_data_size,
                        1,
                        MPI_INT,
                        MPI_MAX,
                        MPI_COMM_WORLD);

          sc_array_t src_data_padded, dest_data_padded;
          sc_array_init_count(&src_data_padded,
                              max_data_size,
                              old_forest->local_num_leaf_elements);
          sc_array_init_count(&dest_data_padded,
                              max_data_size,
                              parallel_forest->local_num_leaf_elements);



          // memcpy src_data_variable in padded
          size_t cumulative_index = 0;
          for (int idata = 0; idata < old_forest->local_num_leaf_elements;
               idata++)
            {
              if (this->data_serializer.src_sizes_variable[idata])
                {
                  memcpy(sc_array_index_int(&src_data_padded, idata),
                         &(this->data_serializer
                             .src_data_variable[cumulative_index]),
                         this->data_serializer.src_sizes_variable[idata]);
                }
              cumulative_index +=
                this->data_serializer.src_sizes_variable[idata];
            }

          // communicate padded data
          t8_forest_partition_data(
            const_cast<typename dealii::internal::amr::types<dim>::forest *>(
              old_forest),
            const_cast<typename dealii::internal::amr::types<dim>::forest *>(
              parallel_forest),
            &src_data_padded,
            &dest_data_padded);

          // memcpy dest_data_variable from padded
          cumulative_index = 0;
          for (int idata = 0; idata < parallel_forest->local_num_leaf_elements;
               idata++)
            {
              if (this->data_serializer.dest_sizes_variable[idata])
                {
                  memcpy(&(this->data_serializer
                             .dest_data_variable[cumulative_index]),
                         sc_array_index_int(&dest_data_padded, idata),
                         this->data_serializer.dest_sizes_variable[idata]);
                }
              cumulative_index +=
                this->data_serializer.dest_sizes_variable[idata];
            }


          // Release memory of padded data
          sc_array_reset(&src_data_padded);
          sc_array_reset(&dest_data_padded);
          // Release memory of previously packed data.
          this->data_serializer.src_sizes_variable.clear();
          this->data_serializer.src_sizes_variable.shrink_to_fit();
          this->data_serializer.src_data_variable.clear();
          this->data_serializer.src_data_variable.shrink_to_fit();
        }
    }

#  endif



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim,
                       spacedim>::setup_coarse_cell_to_p4est_tree_permutation()
    {
      DynamicSparsityPattern cell_connectivity;
      dealii::GridTools::get_vertex_connectivity_of_cells(*this,
                                                          cell_connectivity);
      coarse_cell_to_p4est_tree_permutation.resize(this->n_cells(0));
      SparsityTools::reorder_hierarchical(
        cell_connectivity, coarse_cell_to_p4est_tree_permutation);

      p4est_tree_to_coarse_cell_permutation =
        Utilities::invert_permutation(coarse_cell_to_p4est_tree_permutation);
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim, spacedim>::write_mesh_vtk(
      const std::string &file_basename) const
    {
      Assert(parallel_forest != nullptr,
             ExcMessage("Can't produce output when no forest is created yet."));

      AssertThrow(are_vertices_communicated_to_p4est(),
                  ExcMessage(
                    "To use this function the triangulation's flag "
                    "Settings::communicate_vertices_to_p4est must be set."));

      dealii::internal::amr::vtk_write_file<dim>(parallel_forest,
                                                 file_basename.c_str());
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim, spacedim>::save(
      const std::string &file_basename) const
    {
      Assert(
        this->cell_attached_data.n_attached_deserialize == 0,
        ExcMessage(
          "Not all SolutionTransfer objects have been deserialized after the last call to load()."));
      Assert(this->n_cells() > 0,
             ExcMessage("Can not save() an empty Triangulation."));

      // the global index of the first locally owned cell and the number of
      // all active cells, in the order of the forest
#  ifdef DEAL_II_WITH_P4EST
      const int myrank =
        Utilities::MPI::this_mpi_process(this->mpi_communicator);
      const auto global_first_cell =
        parallel_forest->global_first_quadrant[myrank];
      const auto global_num_cells = parallel_forest->global_num_quadrants;
#  else
      const auto global_first_cell =
        t8_forest_get_first_local_leaf_element_id(parallel_forest);
      const auto global_num_cells =
        t8_forest_get_global_num_leaf_elements(parallel_forest);
#  endif

      // signal that serialization is going to happen
      this->signals.pre_distributed_save();

      if (this->my_subdomain == 0)
        {
          std::string   fname = file_basename + ".info";
          std::ofstream f(fname);
          f << "version nproc n_attached_fixed_size_objs n_attached_variable_size_objs n_coarse_cells"
            << std::endl
            << 5 << " "
            << Utilities::MPI::n_mpi_processes(this->mpi_communicator) << " "
            << this->cell_attached_data.pack_callbacks_fixed.size() << " "
            << this->cell_attached_data.pack_callbacks_variable.size() << " "
            << this->n_cells(0) << std::endl;
        }

      // each cell should have been flagged `CellStatus::cell_will_persist`
      for ([[maybe_unused]] const auto &cell_rel : this->local_cell_relations)
        {
          Assert((cell_rel.second == // cell_status
                  CellStatus::cell_will_persist),
                 ExcInternalError());
        }

      // Save cell attached data.
      this->save_attached_data(global_first_cell,
                               global_num_cells,
                               file_basename);

      // t8code cannot save a forest itself: this writes the leaves of the
      // forest, see there
      dealii::internal::amr::functions<dim>::save(file_basename.c_str(),
                                                  parallel_forest,
                                                  false);

      // signal that serialization has finished
      this->signals.post_distributed_save();
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim, spacedim>::load(const std::string &file_basename)
    {
      Assert(
        this->n_cells() > 0,
        ExcMessage(
          "load() only works if the Triangulation already contains a coarse mesh!"));
      Assert(
        this->n_levels() == 1,
        ExcMessage(
          "Triangulation may only contain coarse cells when calling load()."));

      // signal that de-serialization is going to happen
      this->signals.pre_distributed_load();

      if (parallel_ghost != nullptr)
        {
          dealii::internal::amr::ghost_destroy<dim>(&parallel_ghost);
          parallel_ghost = nullptr;
        }
#  ifdef DEAL_II_WITH_P4EST
      dealii::internal::amr::forest_destroy<dim>(&parallel_forest);
      parallel_forest = nullptr;
      dealii::internal::amr::functions<dim>::connectivity_destroy(connectivity);
      connectivity = nullptr;
#  endif

      unsigned int version, numcpus, attached_count_fixed,
        attached_count_variable, n_coarse_cells;
      {
        std::string   fname = std::string(file_basename) + ".info";
        std::ifstream f(fname);
        AssertThrow(f.fail() == false, ExcIO());
        std::string firstline;
        getline(f, firstline); // skip first line
        f >> version >> numcpus >> attached_count_fixed >>
          attached_count_variable >> n_coarse_cells;
      }

      AssertThrow(version == 5,
                  ExcMessage("Incompatible version found in .info file."));
      Assert(this->n_cells(0) == n_coarse_cells,
             ExcMessage("Number of coarse cells differ!"));

      // clear all of the callback data, as explained in the documentation of
      // register_data_attach()
      this->cell_attached_data.n_attached_data_sets = 0;
      this->cell_attached_data.n_attached_deserialize =
        attached_count_fixed + attached_count_variable;

#  ifdef DEAL_II_WITH_P4EST
      parallel_forest =
        dealii::internal::amr::functions<dim>::load_ext(file_basename.c_str(),
                                                        this->mpi_communicator,
                                                        0,
                                                        0,
                                                        1,
                                                        0,
                                                        this,
                                                        &connectivity);
#  else
      // Refine the forest of the coarse mesh to the saved one (on any number
      // of processes). Its leaves have their saved global indices, in which
      // the attached data was saved.
      parallel_forest =
        dealii::internal::amr::functions<dim>::load(file_basename.c_str(),
                                                    parallel_forest);
      dealii::internal::amr::forest_set_user_pointer<dim>(parallel_forest,
                                                          this);
#  endif

      // We partition the p4est mesh that it conforms to the requirements of the
      // deal.II mesh, i.e., partition for coarsening.
      // This function call is optional.
      parallel_forest =
        dealii::internal::amr::partition<dim>(parallel_forest,
                                              /* weight_callback */ nullptr);

      try
        {
          copy_local_forest_to_triangulation();
        }
      catch (const typename Triangulation<dim>::DistortedCellList &)
        {
          // the underlying triangulation should not be checking for distorted
          // cells
          DEAL_II_ASSERT_UNREACHABLE();
        }

        // Load attached cell data, if any was stored.
#  ifdef DEAL_II_WITH_P4EST
      const int myrank =
        Utilities::MPI::this_mpi_process(this->mpi_communicator);
      const auto global_first_cell =
        parallel_forest->global_first_quadrant[myrank];
      const auto global_num_cells = parallel_forest->global_num_quadrants;
#  else
      const auto global_first_cell =
        t8_forest_get_first_local_leaf_element_id(parallel_forest);
      const auto global_num_cells =
        t8_forest_get_global_num_leaf_elements(parallel_forest);
#  endif
      this->load_attached_data(global_first_cell,
                               global_num_cells,
                               dealii::internal::amr::get_num_leafs<dim>(
                                 parallel_forest),
                               file_basename,
                               attached_count_fixed,
                               attached_count_variable);

      // signal that de-serialization is finished
      this->signals.post_distributed_load();

      this->update_periodic_face_map();
      this->update_number_cache();
    }


    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim, spacedim>::load(
      const typename dealii::internal::amr::types<dim>::forest *forest)
    {
      Assert(this->n_cells() > 0,
             ExcMessage(
               "load() only works if the Triangulation already contains "
               "a coarse mesh!"));
      Assert(this->n_cells() == forest->trees->elem_count,
             ExcMessage(
               "Coarse mesh of the Triangulation does not match the one "
               "of the provided forest!"));

      // clear the old forest
      if (parallel_ghost != nullptr)
        {
          dealii::internal::amr::ghost_destroy<dim>(&parallel_ghost);
          parallel_ghost = nullptr;
        }
      dealii::internal::amr::forest_destroy<dim>(&parallel_forest);
      parallel_forest = nullptr;

      // note: we can keep the connectivity, since the coarse grid does not
      // change

      // create deep copy of the new forest
      typename dealii::internal::amr::types<dim>::forest *temp =
        const_cast<typename dealii::internal::amr::types<dim>::forest *>(
          forest);
      parallel_forest =
        dealii::internal::amr::functions<dim>::copy_forest(temp, false);
#  ifdef DEAL_II_WITH_P4EST
      // TODOP4
      parallel_forest->connectivity = connectivity;
#  endif
      dealii::internal::amr::forest_set_user_pointer<dim>(parallel_forest,
                                                          this);

      try
        {
          copy_local_forest_to_triangulation();
        }
      catch (const typename Triangulation<dim>::DistortedCellList &)
        {
          // the underlying triangulation should not be checking for distorted
          // cells
          DEAL_II_ASSERT_UNREACHABLE();
        }

      this->update_periodic_face_map();
      this->update_number_cache();
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    unsigned int Triangulation<dim, spacedim>::get_checksum() const
    {
      Assert(parallel_forest != nullptr,
             ExcMessage(
               "Can't produce a check sum when no forest is created yet."));

      auto checksum =
        dealii::internal::amr::functions<dim>::checksum(parallel_forest);

#  if defined(DEAL_II_WITH_P4EST)
#    if !DEAL_II_P4EST_VERSION_GTE(2, 8, 6, 0)
      /*
       * p4est prior to 2.8.6 returns the proper checksum only on rank 0
       * and simply "0" on all other ranks. This is not really what we
       * want, thus broadcast the correct value to all other ranks:
       */
      checksum = Utilities::MPI::broadcast(this->mpi_communicator,
                                           checksum,
                                           /*root_process*/ 0);
#    endif
#  endif

      return checksum;
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    const typename dealii::internal::amr::types<dim>::forest
      *Triangulation<dim, spacedim>::get_p4est() const
    {
      Assert(parallel_forest != nullptr,
             ExcMessage("The forest has not been allocated yet."));
      return parallel_forest;
    }

// Note: this has been added here to prevent that these functions
// appear in the Doxygen documentation of dealii::Triangulation
#  ifndef DOXYGEN

#    ifdef DEAL_II_WITH_P4EST // TODOP4
    template <>
    void
    Triangulation<2, 2>::copy_new_triangulation_to_amr(
      std::integral_constant<int, 2>)
    {
      const unsigned int dim = 2, spacedim = 2;
      Assert(this->n_cells(0) > 0, ExcInternalError());
      Assert(this->n_levels() == 1, ExcInternalError());

      // data structures that counts how many cells touch each vertex
      // (vertex_touch_count), and which cells touch a given vertex (together
      // with the local numbering of that vertex within the cells that touch
      // it)
      std::vector<unsigned int> vertex_touch_count;
      std::vector<
        std::list<std::pair<Triangulation<dim, spacedim>::active_cell_iterator,
                            unsigned int>>>
        vertex_to_cell;
      get_vertex_to_cell_mappings(*this, vertex_touch_count, vertex_to_cell);
      const dealii::internal::amr::types<2>::locidx num_vtt =
        std::accumulate(vertex_touch_count.begin(),
                        vertex_touch_count.end(),
                        0u);

      // now create a connectivity object with the right sizes for all
      // arrays. set vertex information only in debug mode (saves a few bytes
      // in optimized mode)
      const bool set_vertex_info = this->are_vertices_communicated_to_p4est();

      connectivity = dealii::internal::amr::functions<2>::connectivity_new(
        (set_vertex_info == true ? this->n_vertices() : 0),
        this->n_cells(0),
        this->n_vertices(),
        num_vtt);

      set_vertex_and_cell_info(*this,
                               vertex_touch_count,
                               vertex_to_cell,
                               coarse_cell_to_p4est_tree_permutation,
                               set_vertex_info,
                               connectivity);

      //      Assert(p4est_connectivity_is_valid(connectivity) == 1,
      //             ExcInternalError());

      // now create a forest out of the connectivity data structure
      parallel_forest = dealii::internal::amr::functions<2>::new_forest(
        this->mpi_communicator,
        connectivity,
        /* minimum initial number of elements per tree */ 0,
        /* minimum level of upfront refinement */ 0,
        /* use uniform upfront refinement */ 1,
        /* user_data_size = */ 0,
        /* user_data_constructor = */ nullptr,
        /* user_pointer */ this);
    }



    // TODO: This is a verbatim copy of the 2,2 case. However, we can't just
    // specialize the dim template argument, but let spacedim open
    template <>
    void
    Triangulation<2, 3>::copy_new_triangulation_to_amr(
      std::integral_constant<int, 2>)
    {
      const unsigned int dim = 2, spacedim = 3;
      Assert(this->n_cells(0) > 0, ExcInternalError());
      Assert(this->n_levels() == 1, ExcInternalError());

      // data structures that counts how many cells touch each vertex
      // (vertex_touch_count), and which cells touch a given vertex (together
      // with the local numbering of that vertex within the cells that touch
      // it)
      std::vector<unsigned int> vertex_touch_count;
      std::vector<
        std::list<std::pair<Triangulation<dim, spacedim>::active_cell_iterator,
                            unsigned int>>>
        vertex_to_cell;
      get_vertex_to_cell_mappings(*this, vertex_touch_count, vertex_to_cell);
      const dealii::internal::amr::types<2>::locidx num_vtt =
        std::accumulate(vertex_touch_count.begin(),
                        vertex_touch_count.end(),
                        0u);

      // now create a connectivity object with the right sizes for all
      // arrays. set vertex information only in debug mode (saves a few bytes
      // in optimized mode)
      const bool set_vertex_info = this->are_vertices_communicated_to_p4est();

      connectivity = dealii::internal::amr::functions<2>::connectivity_new(
        (set_vertex_info == true ? this->n_vertices() : 0),
        this->n_cells(0),
        this->n_vertices(),
        num_vtt);

      set_vertex_and_cell_info(*this,
                               vertex_touch_count,
                               vertex_to_cell,
                               coarse_cell_to_p4est_tree_permutation,
                               set_vertex_info,
                               connectivity);

      Assert(p4est_connectivity_is_valid(connectivity) == 1,
             ExcInternalError());

      // now create a forest out of the connectivity data structure
      parallel_forest = dealii::internal::amr::functions<2>::new_forest(
        this->mpi_communicator,
        connectivity,
        /* minimum initial number of elements per tree */ 0,
        /* minimum level of upfront refinement */ 0,
        /* use uniform upfront refinement */ 1,
        /* user_data_size = */ 0,
        /* user_data_constructor = */ nullptr,
        /* user_pointer */ this);
    }



    template <>
    void
    Triangulation<3, 3>::copy_new_triangulation_to_amr(
      std::integral_constant<int, 3>)
    {
      const int dim = 3, spacedim = 3;
      Assert(this->n_cells(0) > 0, ExcInternalError());
      Assert(this->n_levels() == 1, ExcInternalError());

      // data structures that counts how many cells touch each vertex
      // (vertex_touch_count), and which cells touch a given vertex (together
      // with the local numbering of that vertex within the cells that touch
      // it)
      std::vector<unsigned int> vertex_touch_count;
      std::vector<std::list<
        std::pair<Triangulation<3>::active_cell_iterator, unsigned int>>>
        vertex_to_cell;
      get_vertex_to_cell_mappings(*this, vertex_touch_count, vertex_to_cell);
      const dealii::internal::amr::types<2>::locidx num_vtt =
        std::accumulate(vertex_touch_count.begin(),
                        vertex_touch_count.end(),
                        0u);

      std::vector<unsigned int> edge_touch_count;
      std::vector<std::list<
        std::pair<Triangulation<3>::active_cell_iterator, unsigned int>>>
        edge_to_cell;
      get_edge_to_cell_mappings(*this, edge_touch_count, edge_to_cell);
      const dealii::internal::amr::types<2>::locidx num_ett =
        std::accumulate(edge_touch_count.begin(), edge_touch_count.end(), 0u);

      // now create a connectivity object with the right sizes for all arrays
      const bool set_vertex_info = this->are_vertices_communicated_to_p4est();

      connectivity = dealii::internal::amr::functions<3>::connectivity_new(
        (set_vertex_info == true ? this->n_vertices() : 0),
        this->n_cells(0),
        this->n_active_lines(),
        num_ett,
        this->n_vertices(),
        num_vtt);

      set_vertex_and_cell_info(*this,
                               vertex_touch_count,
                               vertex_to_cell,
                               coarse_cell_to_p4est_tree_permutation,
                               set_vertex_info,
                               connectivity);

      // next to tree-to-edge
      // data. note that in p4est lines
      // are ordered as follows
      //      *---3---*        *---3---*
      //     /|       |       /       /|
      //    6 |       11     6       7 11
      //   /  10      |     /       /  |
      //  *   |       |    *---2---*   |
      //  |   *---1---*    |       |   *
      //  |  /       /     |       9  /
      //  8 4       5      8       | 5
      //  |/       /       |       |/
      //  *---0---*        *---0---*
      // whereas in deal.II they are like this:
      //      *---7---*        *---7---*
      //     /|       |       /       /|
      //    4 |       11     4       5 11
      //   /  10      |     /       /  |
      //  *   |       |    *---6---*   |
      //  |   *---3---*    |       |   *
      //  |  /       /     |       9  /
      //  8 0       1      8       | 1
      //  |/       /       |       |/
      //  *---2---*        *---2---*

      const unsigned int deal_to_p4est_line_index[12] = {
        4, 5, 0, 1, 6, 7, 2, 3, 8, 9, 10, 11};

      for (const auto &cell : this->active_cell_iterators())
        {
          const unsigned int index =
            coarse_cell_to_p4est_tree_permutation[cell->index()];
          for (unsigned int e = 0; e < cell->n_lines(); ++e)
            connectivity->tree_to_edge[index * GeometryInfo<3>::lines_per_cell +
                                       deal_to_p4est_line_index[e]] =
              cell->line(e)->index();
        }

      // now also set edge-to-tree
      // information
      connectivity->ett_offset[0] = 0;
      std::partial_sum(edge_touch_count.begin(),
                       edge_touch_count.end(),
                       &connectivity->ett_offset[1]);

      Assert(connectivity->ett_offset[this->n_active_lines()] == num_ett,
             ExcInternalError());

      for (unsigned int v = 0; v < this->n_active_lines(); ++v)
        {
          Assert(edge_to_cell[v].size() == edge_touch_count[v],
                 ExcInternalError());

          std::list<
            std::pair<Triangulation<dim, spacedim>::active_cell_iterator,
                      unsigned int>>::const_iterator p =
            edge_to_cell[v].begin();
          for (unsigned int c = 0; c < edge_touch_count[v]; ++c, ++p)
            {
              connectivity->edge_to_tree[connectivity->ett_offset[v] + c] =
                coarse_cell_to_p4est_tree_permutation[p->first->index()];
              connectivity->edge_to_edge[connectivity->ett_offset[v] + c] =
                deal_to_p4est_line_index[p->second];
            }
        }

      Assert(p8est_connectivity_is_valid(connectivity) == 1,
             ExcInternalError());

      // now create a forest out of the connectivity data structure
      parallel_forest = dealii::internal::amr::functions<3>::new_forest(
        this->mpi_communicator,
        connectivity,
        /* minimum initial number of elements per tree */ 0,
        /* minimum level of upfront refinement */ 0,
        /* use uniform upfront refinement */ 1,
        /* user_data_size = */ 0,
        /* user_data_constructor = */ nullptr,
        /* user_pointer */ this);
    }
#    else

    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim, spacedim>::copy_new_triangulation_to_amr(
      std::integral_constant<int, dim>)
    {
      t8_cmesh_t cmesh =
        dealii::internal::amr::dealii_to_connectivity<dim, spacedim>(this);

      typename dealii::internal::amr::types<dim>::scheme_collection
        *scheme_collection = t8_scheme_new_standalone();
      //      scheme_collection = t8_scheme_new_default();
      // like t8_forest_new_uniform, but with ghosts across faces, edges and
      // vertices as in all later forests (adapt, partition)
      t8_forest_init(&parallel_forest);
      t8_forest_set_cmesh(parallel_forest, cmesh, this->mpi_communicator);
      t8_forest_set_scheme(parallel_forest, scheme_collection);
      t8_forest_set_level(parallel_forest, 0);
      t8_forest_set_ghost(parallel_forest, 1, T8_GHOST_VERTICES);
      t8_forest_commit(parallel_forest);
      t8_forest_set_user_data(parallel_forest, this);
      parallel_ghost = dealii::internal::amr::ghost_new<dim>(parallel_forest);
      // a process without elements in the forest has no ghost layer (with
      // t8code); the deal.II triangulation still shows the old mesh here
      Assert(this->n_subdomains == 1 ||
               dealii::internal::amr::get_num_leafs<dim>(parallel_forest) ==
                 0 ||
               parallel_ghost != nullptr,
             ExcInternalError());
    }
#    endif
#  endif



    namespace
    {
      // ensures the 2:1 mesh balance for periodic boundary conditions in the
      // artificial cell layer (the active cells are taken care of by p4est)
      template <int dim, int spacedim>
      bool
      enforce_mesh_balance_over_periodic_boundaries(
        Triangulation<dim, spacedim> &tria)
      {
        if (tria.get_periodic_face_map().empty())
          return false;

        std::vector<bool> flags_before[2];
        tria.save_coarsen_flags(flags_before[0]);
        tria.save_refine_flags(flags_before[1]);

        std::vector<unsigned int> topological_vertex_numbering(
          tria.n_vertices());
        for (unsigned int i = 0; i < topological_vertex_numbering.size(); ++i)
          topological_vertex_numbering[i] = i;
        // combine vertices that have different locations (and thus, different
        // vertex_index) but represent the same topological entity over
        // periodic boundaries. The vector topological_vertex_numbering
        // contains a linear map from 0 to n_vertices at input and at output
        // relates periodic vertices with only one vertex index. The output is
        // used to always identify the same vertex according to the
        // periodicity, e.g. when finding the maximum cell level around a
        // vertex.
        //
        // Example: On a 3d cell with vertices numbered from 0 to 7 and
        // periodic boundary conditions in x direction, the vector
        // topological_vertex_numbering will contain the numbers
        // {0,0,2,2,4,4,6,6} (because the vertex pairs {0,1}, {2,3}, {4,5},
        // {6,7} belong together, respectively). If periodicity is set in x
        // and z direction, the output is {0,0,2,2,0,0,2,2}, and if
        // periodicity is in all directions, the output is simply
        // {0,0,0,0,0,0,0,0}.
        using cell_iterator =
          typename Triangulation<dim, spacedim>::cell_iterator;
        for (const auto &it : tria.get_periodic_face_map())
          {
            const cell_iterator &cell_1               = it.first.first;
            const unsigned int   face_no_1            = it.first.second;
            const cell_iterator &cell_2               = it.second.first.first;
            const unsigned int   face_no_2            = it.second.first.second;
            const auto           combined_orientation = it.second.second;

            if (cell_1->level() == cell_2->level())
              {
                for (const unsigned int v :
                     cell_1->face(face_no_1)->vertex_indices())
                  {
                    // take possible non-standard orientation of face on
                    // cell[0] into account
                    const unsigned int vface1 =
                      cell_1->reference_cell().standard_to_real_face_vertex(
                        v, face_no_1, combined_orientation);
                    const unsigned int vi1 =
                      topological_vertex_numbering[cell_1->face(face_no_1)
                                                     ->vertex_index(vface1)];
                    const unsigned int vi2 =
                      topological_vertex_numbering[cell_2->face(face_no_2)
                                                     ->vertex_index(v)];
                    const unsigned int min_index = std::min(vi1, vi2);
                    topological_vertex_numbering[cell_1->face(face_no_1)
                                                   ->vertex_index(vface1)] =
                      topological_vertex_numbering[cell_2->face(face_no_2)
                                                     ->vertex_index(v)] =
                        min_index;
                  }
              }
          }

        if constexpr (running_in_debug_mode())
          {
            // There must not be any chains!
            for (unsigned int i = 0; i < topological_vertex_numbering.size();
                 ++i)
              {
                const unsigned int j = topological_vertex_numbering[i];
                Assert(j == i || topological_vertex_numbering[j] == j,
                       ExcMessage(
                         "Got inconclusive constraints with chain: " +
                         std::to_string(i) + " vs " + std::to_string(j) +
                         " which should be equal to " +
                         std::to_string(topological_vertex_numbering[j])));
              }
          }


        // this code is replicated from grid/tria.cc but using an indirection
        // for periodic boundary conditions
        bool             continue_iterating = true;
        std::vector<int> vertex_level(tria.n_vertices());
        while (continue_iterating)
          {
            // store highest level one of the cells adjacent to a vertex
            // belongs to
            std::fill(vertex_level.begin(), vertex_level.end(), 0);
            typename Triangulation<dim, spacedim>::active_cell_iterator
              cell = tria.begin_active(),
              endc = tria.end();
            for (; cell != endc; ++cell)
              {
                if (cell->refine_flag_set())
                  for (const unsigned int vertex :
                       GeometryInfo<dim>::vertex_indices())
                    vertex_level[topological_vertex_numbering
                                   [cell->vertex_index(vertex)]] =
                      std::max(vertex_level[topological_vertex_numbering
                                              [cell->vertex_index(vertex)]],
                               cell->level() + 1);
                else if (!cell->coarsen_flag_set())
                  for (const unsigned int vertex :
                       GeometryInfo<dim>::vertex_indices())
                    vertex_level[topological_vertex_numbering
                                   [cell->vertex_index(vertex)]] =
                      std::max(vertex_level[topological_vertex_numbering
                                              [cell->vertex_index(vertex)]],
                               cell->level());
                else
                  {
                    // if coarsen flag is set then tentatively assume
                    // that the cell will be coarsened. this isn't
                    // always true (the coarsen flag could be removed
                    // again) and so we may make an error here. we try
                    // to correct this by iterating over the entire
                    // process until we are converged
                    Assert(cell->coarsen_flag_set(), ExcInternalError());
                    for (const unsigned int vertex :
                         GeometryInfo<dim>::vertex_indices())
                      vertex_level[topological_vertex_numbering
                                     [cell->vertex_index(vertex)]] =
                        std::max(vertex_level[topological_vertex_numbering
                                                [cell->vertex_index(vertex)]],
                                 cell->level() - 1);
                  }
              }

            continue_iterating = false;

            // loop over all cells in reverse order. do so because we
            // can then update the vertex levels on the adjacent
            // vertices and maybe already flag additional cells in this
            // loop
            //
            // note that not only may we have to add additional
            // refinement flags, but we will also have to remove
            // coarsening flags on cells adjacent to vertices that will
            // see refinement
            for (cell = tria.last_active(); cell != endc; --cell)
              if (cell->refine_flag_set() == false)
                {
                  for (const unsigned int vertex :
                       GeometryInfo<dim>::vertex_indices())
                    if (vertex_level[topological_vertex_numbering
                                       [cell->vertex_index(vertex)]] >=
                        cell->level() + 1)
                      {
                        // remove coarsen flag...
                        cell->clear_coarsen_flag();

                        // ...and if necessary also refine the current
                        // cell, at the same time updating the level
                        // information about vertices
                        if (vertex_level[topological_vertex_numbering
                                           [cell->vertex_index(vertex)]] >
                            cell->level() + 1)
                          {
                            cell->set_refine_flag();
                            continue_iterating = true;

                            for (const unsigned int v :
                                 GeometryInfo<dim>::vertex_indices())
                              vertex_level[topological_vertex_numbering
                                             [cell->vertex_index(v)]] =
                                std::max(
                                  vertex_level[topological_vertex_numbering
                                                 [cell->vertex_index(v)]],
                                  cell->level() + 1);
                          }

                        // continue and see whether we may, for example,
                        // go into the inner 'if' above based on a
                        // different vertex
                      }
                }

            // clear coarsen flag if not all children were marked
            for (const auto &cell : tria.cell_iterators())
              {
                // nothing to do if we are already on the finest level
                if (cell->is_active())
                  continue;

                const unsigned int n_children       = cell->n_children();
                unsigned int       flagged_children = 0;
                for (unsigned int child = 0; child < n_children; ++child)
                  if (cell->child(child)->is_active() &&
                      cell->child(child)->coarsen_flag_set())
                    ++flagged_children;

                // if not all children were flagged for coarsening, remove
                // coarsen flags
                if (flagged_children < n_children)
                  for (unsigned int child = 0; child < n_children; ++child)
                    if (cell->child(child)->is_active())
                      cell->child(child)->clear_coarsen_flag();
              }
          }
        std::vector<bool> flags_after[2];
        tria.save_coarsen_flags(flags_after[0]);
        tria.save_refine_flags(flags_after[1]);
        return ((flags_before[0] != flags_after[0]) ||
                (flags_before[1] != flags_after[1]));
      }
    } // namespace



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    bool Triangulation<dim, spacedim>::prepare_coarsening_and_refinement()
    {
      const bool match_periodic_levels =
        this->smooth_grid & dealii::Triangulation<dim, spacedim>::
                              match_refinement_across_periodic_boundaries;
      const bool has_periodic_faces = !this->get_periodic_face_map().empty();

      if (!match_periodic_levels || !has_periodic_faces)
        {
          // Without handling periodic faces we run a single
          // communication step and return.
          dealii::internal::parallel::distributed::TriangulationImplementation::
            exchange_refinement_flags(*this);

          return this->dealii::Triangulation<dim, spacedim>::
            prepare_coarsening_and_refinement();
        }

      const auto get_locally_owned_flags = [this]() {
        std::vector<std::uint8_t> flags;
        for (const auto &cell : this->active_cell_iterators())
          if (cell->is_locally_owned())
            {
              flags.push_back(
                static_cast<std::uint8_t>(cell->refine_flag_set()));
              flags.push_back(cell->coarsen_flag_set() ? 1 : 0);
            }
        return flags;
      };

      const std::vector<std::uint8_t> flags_before = get_locally_owned_flags();
      bool                            flags_changed_globally = false;
      unsigned int                    n_iterations           = 0;
      do
        {
          AssertThrow(n_iterations <= 10,
                      ExcMessage(
                        "The distributed refinement and coarsening flags "
                        "did not converge after 10 iterations."));

          // First get correct flags from the owner of the cells in
          // each iteration:
          dealii::internal::parallel::distributed::TriangulationImplementation::
            exchange_refinement_flags(*this);

          const std::vector<std::uint8_t> flags_before_pass =
            get_locally_owned_flags();

          // Apply the sequential smoothing algorithms:
          this->dealii::Triangulation<dim, spacedim>::
            prepare_coarsening_and_refinement();

          const bool flags_changed_locally =
            flags_before_pass != get_locally_owned_flags();

          flags_changed_globally =
            Utilities::MPI::logical_or(flags_changed_locally,
                                       this->get_mpi_communicator());

          ++n_iterations;
        }
      while (flags_changed_globally);

      // The sequential pass may have modified ghost copies while applying
      // smoothing. Restore the owner values before returning.
      dealii::internal::parallel::distributed::TriangulationImplementation::
        exchange_refinement_flags(*this);

      return Utilities::MPI::logical_or(flags_before !=
                                          get_locally_owned_flags(),
                                        this->get_mpi_communicator());
    }



    template <int dim, int spacedim>
    DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
    void Triangulation<dim, spacedim>::copy_local_forest_to_triangulation()
    {
      // Disable mesh smoothing for recreating the deal.II triangulation,
      // otherwise we might not be able to reproduce the p4est mesh
      // exactly. We restore the original smoothing at the end of this
      // function. Note that the smoothing flag is used in the normal
      // refinement process.
      typename Triangulation<dim, spacedim>::MeshSmoothing save_smooth =
        this->smooth_grid;

      // matching the deal.II mesh with the forest looks up many elements in
      // the leaves of the trees
      const dealii::internal::amr::TreeLookupScope<dim> lookup_scope(
        parallel_forest);

      // We will refine manually to match the p4est further down, which
      // obeys a level difference of 2 at each vertex (p4est), or at each
      // edge and at each vertex only with limit_level_difference_at_vertices
      // (t8code), see the balance call to p4est/t8code.
      // We can disable this here so we store fewer artificial
      // cells (in some cases).
      // For geometric multigrid it turns out that
      // we will miss level cells at shared vertices if we ignore this.
      // See tests/mpi/mg_06. In particular, the flag is still necessary
      // even though we force it for the original smooth_grid in the
      // constructor.
      if (settings & construct_multigrid_hierarchy)
        this->smooth_grid =
          dealii::Triangulation<dim,
                                spacedim>::limit_level_difference_at_vertices;
      else
        this->smooth_grid = dealii::Triangulation<dim, spacedim>::none;

      bool mesh_changed = false;

      // Remove all deal.II refinements. Note that we could skip this and
      // start from our current state, because the algorithm later coarsens as
      // necessary. This has the advantage of being faster when large parts
      // of the local partition changes (likely) and gives a deterministic
      // ordering of the cells (useful for snapshot/resume).
      // TODO: is there a more efficient way to do this?
      if (settings & mesh_reconstruction_after_repartitioning)
        while (this->n_levels() > 1)
          {
            // Instead of marking all active cells, we slice off the finest
            // level, one level at a time. This takes the same number of
            // iterations but solves an issue where not all cells on a
            // periodic boundary are indeed coarsened and we run into an
            // irrelevant Assert() in update_periodic_face_map().
            for (const auto &cell :
                 this->active_cell_iterators_on_level(this->n_levels() - 1))
              {
                cell->set_coarsen_flag();
              }
            try
              {
                dealii::Triangulation<dim, spacedim>::
                  execute_coarsening_and_refinement();
              }
            catch (
              const typename Triangulation<dim, spacedim>::DistortedCellList &)
              {
                // the underlying triangulation should not be checking for
                // distorted cells
                DEAL_II_ASSERT_UNREACHABLE();
              }
          }


      // query p4est for the ghost cells
      if (parallel_ghost != nullptr)
        {
          dealii::internal::amr::ghost_destroy<dim>(&parallel_ghost);
          parallel_ghost = nullptr;
        }
      parallel_ghost = dealii::internal::amr::ghost_new<dim>(parallel_forest);

      // a process without elements in the forest has no ghost layer (with
      // t8code); the deal.II triangulation still shows the old mesh here
      Assert(this->n_subdomains == 1 ||
               dealii::internal::amr::get_num_leafs<dim>(parallel_forest) ==
                 0 ||
               parallel_ghost != nullptr,
             ExcInternalError());


      // set all cells to artificial. we will later set it to the correct
      // subdomain in match_tree_recursively
      for (const auto &cell : this->cell_iterators_on_level(0))
        cell->recursively_set_subdomain_id(numbers::artificial_subdomain_id);

      do
        {
          for (const auto &cell : this->cell_iterators_on_level(0))
            {
              typename dealii::internal::amr::types<dim>::gloidx gtreeid =
                coarse_cell_to_p4est_tree_permutation[cell->index()];
              typename dealii::internal::amr::types<dim>::locidx ltreeid =
                dealii::internal::amr::global_to_local_tree<dim>(
                  parallel_forest, gtreeid);
              // if this processor stores no part of
              // the forest that comes out of this coarse grid cell, then we
              // need to delete all children of this cell (the coarse grid cell
              // remains)
              if (dealii::internal::amr::tree_exists_locally<dim>(
                    parallel_forest, gtreeid) == false)
                {
                  delete_all_children<dim, spacedim>(cell);
                  if (cell->is_active())
                    cell->set_subdomain_id(numbers::artificial_subdomain_id);
                }

              else
                {
                  // this processor stores at least a part of the tree that
                  // comes out of this cell.

                  typename dealii::internal::amr::types<dim>::element
                    p4est_coarse_cell;

                  typename dealii::internal::amr::types<dim>::tree tree =
                    dealii::internal::amr::forest_get_tree<dim>(parallel_forest,
                                                                ltreeid);

                  const auto eclass =
                    dealii::internal::amr::get_eclass<dim>(parallel_forest,
                                                           ltreeid);


                  dealii::internal::amr::init_coarse_element<dim>(
                    parallel_forest, eclass, &p4est_coarse_cell);

                  match_tree_recursively<dim, spacedim>(tree,
                                                        cell,
                                                        p4est_coarse_cell,
                                                        parallel_forest,
                                                        this->my_subdomain,
                                                        0 /*dealii_type*/);
                }
            }

            // check mesh for ghost cells, refine as necessary. iterate over
            // every ghostelement, find corresponding deal coarsecell and
            // recurse.
#  ifdef DEAL_II_WITH_P4EST
          typename dealii::internal::amr::types<dim>::element
                             *local_ghost_element;
          types::subdomain_id ghost_owner                               = 0;
          typename dealii::internal::amr::types<dim>::topidx ghost_tree = 0;

          for (unsigned int g_idx = 0;
               g_idx < parallel_ghost->ghosts.elem_count;
               ++g_idx)
            {
              while (g_idx >= static_cast<unsigned int>(
                                parallel_ghost->proc_offsets[ghost_owner + 1]))
                ++ghost_owner;
              while (g_idx >= static_cast<unsigned int>(
                                parallel_ghost->tree_offsets[ghost_tree + 1]))
                ++ghost_tree;

              local_ghost_element = static_cast<
                typename dealii::internal::amr::types<dim>::element *>(
                sc_array_index(&parallel_ghost->ghosts, g_idx));

              unsigned int coarse_cell_index =
                p4est_tree_to_coarse_cell_permutation[ghost_tree];
              typename dealii::internal::amr::types<dim>::eclass ghost_eclass =
                0;
              {
#  endif
#  ifdef DEAL_II_WITH_T8CODE
                types::subdomain_id ghost_owner = 0;
                typename dealii::internal::t8code::types<dim>::gloidx
                  global_tree_idx = 0;
                typename dealii::internal::t8code::types<dim>::locidx
                  num_ghost_trees =
                    t8_forest_get_num_ghost_trees(parallel_forest);
                typename dealii::internal::t8code::types<dim>::locidx
                  num_ghosts_in_tree;


                for (typename dealii::internal::t8code::types<dim>::locidx
                       local_ghost_tree_idx = 0;
                     local_ghost_tree_idx < num_ghost_trees;
                     local_ghost_tree_idx++)
                  {
                    t8_element_array_t *element_array =
                      t8_forest_ghost_get_tree_leaf_elements(
                        parallel_forest, local_ghost_tree_idx);
                    typename dealii::internal::t8code::types<dim>::eclass
                      ghost_eclass =
                        t8_forest_ghost_get_tree_class(parallel_forest,
                                                       local_ghost_tree_idx);

                    global_tree_idx =
                      t8_forest_ghost_get_global_treeid(parallel_forest,
                                                        local_ghost_tree_idx);

                    num_ghosts_in_tree = t8_forest_ghost_tree_num_leaf_elements(
                      parallel_forest, local_ghost_tree_idx);
                    for (typename dealii::internal::t8code::types<dim>::locidx
                           local_ghost_element_idx = 0;
                         local_ghost_element_idx < num_ghosts_in_tree;
                         local_ghost_element_idx++)
                      {
                        typename dealii::internal::t8code::types<dim>::element
                          *local_ghost_element = reinterpret_cast<
                            dealii::internal::t8code::types<dim>::element *>(
                            t8_element_array_index_locidx_mutable(
                              element_array, local_ghost_element_idx));
                        ghost_owner = t8_forest_element_find_owner(
                          parallel_forest,
                          global_tree_idx,
                          reinterpret_cast<t8_element_t *>(local_ghost_element),
                          ghost_eclass);
                        unsigned int coarse_cell_index =
                          p4est_tree_to_coarse_cell_permutation
                            [global_tree_idx];

#  endif

                        match_element<dim, spacedim>(this,
                                                     coarse_cell_index,
                                                     parallel_forest,
                                                     *local_ghost_element,
                                                     ghost_eclass,
                                                     ghost_owner);
                      }
                  }



                // Fix all the flags to make sure we have a consistent local
                // mesh. For some reason periodic boundaries involving
                // artificial cells are not obeying the 2:1 ratio that we
                // require (and that is enforced by p4est between active cells).
                // So, here we will loop refining across periodic boundaries
                // until 2:1 is satisfied. Note that we are using the base class
                // (sequential) prepare and execute calls here, not involving
                // communication, because we are only trying to recreate a local
                // triangulation from the p4est data.
                {
                  bool         mesh_changed = true;
                  unsigned int loop_counter = 0;

                  do
                    {
                      this->dealii::Triangulation<dim, spacedim>::
                        prepare_coarsening_and_refinement();

                      this->update_periodic_face_map();

                      mesh_changed =
                        enforce_mesh_balance_over_periodic_boundaries(*this);

                      // We can't be sure that we won't run into a situation
                      // where we can not reconcile mesh smoothing and balancing
                      // of periodic faces. As we don't know what else to do, at
                      // least abort with an error message.
                      ++loop_counter;

                      AssertThrow(
                        loop_counter < 32,
                        ExcMessage(
                          "Infinite loop in "
                          "parallel::distributed::Triangulation::copy_local_forest_to_triangulation() "
                          "for periodic boundaries detected. Aborting."));
                    }
                  while (mesh_changed);
                }

                // see if any flags are still set
                mesh_changed =
                  std::any_of(this->begin_active(),
                              active_cell_iterator{this->end()},
                              [](const CellAccessor<dim, spacedim> &cell) {
                                return cell.refine_flag_set() ||
                                       cell.coarsen_flag_set();
                              });

                // The tetrahedra flagged by match_tree_recursively() and
                // match_element() carry the refinement choice of their state
                // (set_refine_flag_as_in_forest()), which set_refine_flag()
                // keeps.

                // TODO (pyramids): t8code refines pyramids into 6 pyramids and
                // 4 tetrahedra and the tetrahedra inside a pyramid tree into
                // 4 tetrahedra and 2 pyramids, with the children ordered as in
                // the pyramid tables of amr_to_dealii_child_index_and_type()
                // (t8code_wrappers.cc). deal.II's default pyramid refinement
                // (10 children) has another tetrahedron vertex order and no
                // counterpart for the tetrahedra inside pyramids. Once deal.II
                // offers opt-in refinement choices that refine like t8code,
                // set them for pyramids and for the tetrahedra of pyramid
                // trees in set_refine_flag_as_in_forest(), as for the
                // tetrahedra of tetrahedral trees.

                // actually do the refinement to change the local mesh by
                // calling the base class refinement function directly
                try
                  {
                    dealii::Triangulation<dim, spacedim>::
                      execute_coarsening_and_refinement();
                  }
                catch (
                  const typename Triangulation<dim, spacedim>::DistortedCellList
                    &)
                  {
                    // the underlying triangulation should not be checking for
                    // distorted cells
                    DEAL_II_ASSERT_UNREACHABLE();
                  }
              }
              while (mesh_changed)
                ;
              if constexpr (running_in_debug_mode())
                {
                  // check if correct number of ghosts is created
                  unsigned int num_ghosts = 0;

                  for (const auto &cell : this->active_cell_iterators())
                    {
                      if (cell->subdomain_id() != this->my_subdomain &&
                          cell->subdomain_id() !=
                            numbers::artificial_subdomain_id)
                        ++num_ghosts;
                    }
#  ifdef DEAL_II_WITH_P4EST
                  Assert(num_ghosts == parallel_ghost->ghosts.elem_count,
                         ExcInternalError());
#  endif
                }



              // fill level_subdomain_ids for geometric multigrid
              // the level ownership of a cell is defined as the owner if the
              // cell is active or as the owner of child(0) we need this
              // information for all our ancestors and the same-level neighbors
              // of our own cells (=level ghosts)
              if (settings & construct_multigrid_hierarchy)
                {
                  // step 1: We set our own ids all the way down and all the
                  // others to -1. Note that we do not fill other cells we could
                  // figure out the same way, because we might accidentally set
                  // an id for a cell that is not a ghost cell.
                  for (unsigned int lvl = this->n_levels(); lvl > 0;)
                    {
                      --lvl;
                      for (const auto &cell :
                           this->cell_iterators_on_level(lvl))
                        {
                          if ((cell->is_active() &&
                               cell->subdomain_id() ==
                                 this->locally_owned_subdomain()) ||
                              (cell->has_children() &&
                               cell->child(0)->level_subdomain_id() ==
                                 this->locally_owned_subdomain()))
                            cell->set_level_subdomain_id(
                              this->locally_owned_subdomain());
                          else
                            {
                              // not our cell
                              cell->set_level_subdomain_id(
                                numbers::artificial_subdomain_id);
                            }
                        }
                    }

                  // step 2: make sure all the neighbors to our level_cells
                  // exist. Need to look up in p4est...
                  std::vector<std::vector<bool>> marked_vertices(
                    this->n_levels());
                  for (unsigned int lvl = 0; lvl < this->n_levels(); ++lvl)
                    marked_vertices[lvl] =
                      mark_locally_active_vertices_on_level(lvl);

                  for (const auto &cell : this->cell_iterators_on_level(0))
                    {
                      typename dealii::internal::amr::types<dim>::element
                                         p4est_coarse_cell;
                      const unsigned int tree_index =
                        dealii::internal::amr::global_to_local_tree<dim>(
                          parallel_forest,
                          coarse_cell_to_p4est_tree_permutation[cell->index()]);

                      typename dealii::internal::amr::types<dim>::tree tree =
                        dealii::internal::amr::forest_get_tree<dim>(
                          parallel_forest, tree_index);

                      const auto eclass =
                        dealii::internal::amr::get_eclass<dim>(parallel_forest,
                                                               tree_index);

                      dealii::internal::amr::init_coarse_element<dim>(
                        parallel_forest, eclass, &p4est_coarse_cell);


                      determine_level_subdomain_id_recursively<dim, spacedim>(
                        tree,
                        tree_index,
                        cell,
                        p4est_coarse_cell,
                        parallel_forest,
                        this->my_subdomain,
                        marked_vertices);
                    }

                  // step 3: make sure we have the parent of our level cells
                  for (unsigned int lvl = this->n_levels(); lvl > 0;)
                    {
                      --lvl;
                      for (const auto &cell :
                           this->cell_iterators_on_level(lvl))
                        {
                          if (cell->has_children())
                            for (unsigned int c = 0; c < cell->n_children();
                                 ++c)
                              {
                                if (cell->child(c)->level_subdomain_id() ==
                                    this->locally_owned_subdomain())
                                  {
                                    // at least one of the children belongs to
                                    // us, so make sure we set the level
                                    // subdomain id
                                    const types::subdomain_id mark =
                                      cell->child(0)->level_subdomain_id();
                                    Assert(
                                      mark != numbers::artificial_subdomain_id,
                                      ExcInternalError()); // we should know the
                                                           // child(0)
                                    cell->set_level_subdomain_id(mark);
                                    break;
                                  }
                              }
                        }
                    }
                }



              if constexpr (running_in_debug_mode())
                {
                  // check that our local copy has exactly as many cells as the
                  // p4est original (at least if we are on only one processor);
                  // for parallel computations, we want to check that we have at
                  // least as many as p4est stores locally (in the future we
                  // should check that we have exactly as many non-artificial
                  // cells as
                  // dealii::internal::amr::get_num_leafs<dim>(parallel_forest))
                  {
                    const unsigned int total_local_cells =
                      this->n_active_cells();


                    if (Utilities::MPI::n_mpi_processes(
                          this->mpi_communicator) == 1)
                      {
                        Assert(static_cast<unsigned int>(
                                 dealii::internal::amr::get_num_leafs<dim>(
                                   parallel_forest)) == total_local_cells,
                               ExcInternalError());
                      }
                    else
                      {
                        Assert(static_cast<unsigned int>(
                                 dealii::internal::amr::get_num_leafs<dim>(
                                   parallel_forest)) <= total_local_cells,
                               ExcInternalError());
                      }

                    // count the number of owned, active cells and compare with
                    // p4est.
                    unsigned int n_owned = 0;
                    for (const auto &cell : this->active_cell_iterators())
                      {
                        if (cell->subdomain_id() == this->my_subdomain)
                          ++n_owned;
                      }

                    Assert(static_cast<unsigned int>(
                             dealii::internal::amr::get_num_leafs<dim>(
                               parallel_forest)) == n_owned,
                           ExcInternalError());
                  }
                }

              this->smooth_grid = save_smooth;

              // finally, after syncing the parallel_forest with the
              // triangulation, also update the cell_relations, which will be
              // used for repartitioning, further refinement/coarsening, and
              // unpacking of stored or transferred data.
              update_cell_relations();
            }



#  ifdef DEAL_II_WITH_P4EST
          // TODO
          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          types::subdomain_id
          Triangulation<dim, spacedim>::find_point_owner_rank(
            const Point<dim> &p)
          {
            // Call the other function
            std::vector<Point<dim>>          point{p};
            std::vector<types::subdomain_id> owner =
              find_point_owner_rank(point);

            return owner[0];
          }


          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          std::vector<types::subdomain_id>
          Triangulation<dim, spacedim>::find_point_owner_rank(
            const std::vector<Point<dim>> &points)
          {
            // We can only use this function if vertices are communicated to
            // p4est
            AssertThrow(
              this->are_vertices_communicated_to_p4est(),
              ExcMessage(
                "Vertices need to be communicated to p4est to use this "
                "function. This must explicitly be turned on in the "
                "settings of the triangulation's constructor."));

            // We can only use this function if all manifolds are flat
            for (const auto &manifold_id : this->get_manifold_ids())
              {
                AssertThrow(
                  manifold_id == numbers::flat_manifold_id,
                  ExcMessage(
                    "This function can only be used if the triangulation "
                    "has no other manifold than a Cartesian (flat) manifold attached."));
              }

            // Create object for callback
            PartitionSearch<dim> partition_search;

            // Pointer should be this triangulation before we set it to
            // something else
            Assert(parallel_forest->user_pointer == this, ExcInternalError());

            // re-assign p4est's user pointer
            parallel_forest->user_pointer = &partition_search;

            //
            // Copy points into p4est internal array data struct
            //
            // pointer to an array of points.
            sc_array_t *point_sc_array;
            // allocate memory for a number of dim-dimensional points including
            // their MPI rank, i.e., dim + 1 fields
            point_sc_array =
              sc_array_new_count(sizeof(double[dim + 1]), points.size());

            // now assign the actual value
            for (size_t i = 0; i < points.size(); ++i)
              {
                // alias
                const Point<dim> &p = points[i];
                // get a non-const view of the array
                double *this_sc_point = static_cast<double *>(
                  sc_array_index_ssize_t(point_sc_array, i));
                // fill this with the point data
                for (unsigned int d = 0; d < dim; ++d)
                  {
                    this_sc_point[d] = p(d);
                  }
                this_sc_point[dim] = -1.0; // owner rank
              }

            dealii::internal::amr::functions<dim>::search_partition(
              parallel_forest,
              /* execute element function when leaving element */
              static_cast<int>(false),
              &PartitionSearch<dim>::local_element_fn,
              &PartitionSearch<dim>::local_point_fn,
              point_sc_array);

            // copy the points found to an std::array
            std::vector<types::subdomain_id> owner_rank(
              points.size(), numbers::invalid_subdomain_id);

            // fill the array
            for (size_t i = 0; i < points.size(); ++i)
              {
                // get a non-const view of the array
                double *this_sc_point = static_cast<double *>(
                  sc_array_index_ssize_t(point_sc_array, i));
                Assert(this_sc_point[dim] >= 0. || this_sc_point[dim] == -1.,
                       ExcInternalError());
                if (this_sc_point[dim] < 0.)
                  owner_rank[i] = numbers::invalid_subdomain_id;
                else
                  owner_rank[i] =
                    static_cast<types::subdomain_id>(this_sc_point[dim]);
              }

            // reset the internal pointer to this triangulation
            parallel_forest->user_pointer = this;

            // release the memory (otherwise p4est will complain)
            sc_array_destroy_null(&point_sc_array);

            return owner_rank;
          }
#  endif


          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          void Triangulation<dim, spacedim>::execute_coarsening_and_refinement()
          {
            // do not allow anisotropic refinement
            if constexpr (running_in_debug_mode())
              {
                for (const auto &cell : this->active_cell_iterators())
                  if (cell->is_locally_owned() && cell->refine_flag_set())
                    Assert(
                      cell->refine_flag_set() ==
                        RefinementPossibilities<dim>::isotropic_refinement,
                      ExcMessage(
                        "This class does not support anisotropic refinement"));
              }


            // safety check: p4est has an upper limit on the level of a cell
            if (this->n_levels() ==
                dealii::internal::amr::functions<dim>::get_max_level(
                  parallel_forest))
              {
                for (typename Triangulation<dim, spacedim>::active_cell_iterator
                       cell = this->begin_active(
                         dealii::internal::amr::functions<dim>::get_max_level(
                           parallel_forest) -
                         1);
                     cell !=
                     this->end(
                       dealii::internal::amr::functions<dim>::get_max_level(
                         parallel_forest) -
                       1);
                     ++cell)
                  {
                    AssertThrow(
                      !(cell->refine_flag_set()),
                      ExcMessage(
                        "Fatal Error: maximum refinement level of p4est reached."));
                  }
              }

            this->prepare_coarsening_and_refinement();

            // signal that refinement is going to happen
            this->signals.pre_distributed_refinement();

            // now do the work we're supposed to do when we are in charge
            // make sure all flags are cleared on cells we don't own, since
            // nothing good can come of that if they are still around
            for (const auto &cell : this->active_cell_iterators())
              if (cell->is_ghost() || cell->is_artificial())
                {
                  cell->clear_refine_flag();
                  cell->clear_coarsen_flag();
                }

            if (parallel_ghost != nullptr)
              {
                dealii::internal::amr::ghost_destroy<dim>(&parallel_ghost);
                parallel_ghost = nullptr;
              }

            const double time_start = MPI_Wtime();
            parallel_forest =
              dealii::internal::amr::adapt<dim>(parallel_forest, this);
            const double time_adapted = MPI_Wtime();


            // enforce 2:1 hanging node condition across faces and edges, and
            // across vertices if requested by the mesh smoothing (always for
            // multigrid, see the constructor); p4est always balances across
            // vertices
            // With t8code, the forest needs a ghost layer for
            // copy_local_forest_to_triangulation; the partition below builds
            // one, so the balance only does without repartitioning.
            parallel_forest = dealii::internal::amr::balance_full<dim>(
              parallel_forest,
              this->smooth_grid & dealii::Triangulation<dim, spacedim>::
                                    limit_level_difference_at_vertices,
              (settings & no_automatic_repartitioning) != 0);
            const double time_balanced = MPI_Wtime();

            // since refinement and/or coarsening on the parallel forest
            // has happened, we need to update the element cell relations
            update_cell_relations();

            // signals that parallel_forest has been refined and cell relations
            // have been updated
            this->signals.post_p4est_refinement();

// before repartitioning the mesh, save a copy of the current positions
// of elements only if data needs to be transferred later
#  ifdef DEAL_II_WITH_P4EST
            std::vector<typename dealii::internal::amr::types<dim>::gloidx>
              previous_global_first_element;

            if (this->cell_attached_data.n_attached_data_sets > 0)
              {
                previous_global_first_element.resize(parallel_forest->mpisize +
                                                     1);
                std::memcpy(
                  previous_global_first_element.data(),
                  parallel_forest->global_first_quadrant,
                  sizeof(typename dealii::internal::amr::types<dim>::gloidx) *
                    (parallel_forest->mpisize + 1));
              }
#  endif
#  ifdef DEAL_II_WITH_T8CODE
            t8_forest_t old_forest;
            if (this->cell_attached_data.n_attached_data_sets > 0)
              {
                old_forest = parallel_forest;
                t8_forest_ref(old_forest);
              }
#  endif

            if (!(settings & no_automatic_repartitioning))
              {
                // partition the new mesh between all processors. If cell
                // weights have not been given balance the number of cells.
                if (this->signals.weight.empty())
                  parallel_forest = dealii::internal::amr::partition<dim>(
                    parallel_forest,
                    /* weight_callback */ nullptr);
                else
                  {
#  ifdef DEAL_II_WITH_P4EST
                    // get cell weights for a weighted repartitioning.
                    const std::vector<unsigned int> cell_weights =
                      get_cell_weights();

                    // verify that the global sum of weights is larger than 0
                    Assert(
                      Utilities::MPI::sum(std::accumulate(cell_weights.begin(),
                                                          cell_weights.end(),
                                                          std::uint64_t(0)),
                                          this->mpi_communicator) > 0,
                      ExcMessage(
                        "The global sum of weights over all active cells "
                        "is zero. Please verify how you generate weights."));

                    PartitionWeights<dim, spacedim> partition_weights(
                      cell_weights);

                    // attach (temporarily) a pointer to the cell weights
                    // through p4est's user_pointer object
                    Assert(dealii::internal::amr::forest_get_user_pointer<dim>(
                             parallel_forest) == this,
                           ExcInternalError());
                    dealii::internal::amr::forest_set_user_pointer<dim>(
                      parallel_forest, &partition_weights);

                    parallel_forest = dealii::internal::amr::partition<dim>(
                      parallel_forest,
                      /* weight_callback */
                      &PartitionWeights<dim, spacedim>::cell_weight);

                    // release data
                    dealii::internal::amr::forest_set_user_pointer<dim>(
                      parallel_forest, nullptr);
#  elif defined(DEAL_II_WITH_T8CODE)
          // get cell weights for a weighted repartitioning, in the order of
          // the elements of the forest
          const std::vector<unsigned int> cell_weights = get_cell_weights();

          // verify that the global sum of weights is larger than 0
          Assert(Utilities::MPI::sum(std::accumulate(cell_weights.begin(),
                                                     cell_weights.end(),
                                                     std::uint64_t(0)),
                                     this->mpi_communicator) > 0,
                 ExcMessage(
                   "The global sum of weights over all active cells "
                   "is zero. Please verify how you generate weights."));

          PartitionWeights<dim, spacedim> partition_weights(cell_weights);

          // attach (temporarily) a pointer to the cell weights through the
          // user pointer of the forest that is partitioned
          Assert(dealii::internal::amr::forest_get_user_pointer<dim>(
                   parallel_forest) == this,
                 ExcInternalError());
          dealii::internal::amr::forest_set_user_pointer<dim>(
            parallel_forest, &partition_weights);

          parallel_forest = dealii::internal::amr::partition<dim>(
            parallel_forest,
            /* weight_callback */
            &PartitionWeights<dim, spacedim>::cell_weight);

          // the new forest took over the user pointer of the old one: point
          // it to the triangulation again
          dealii::internal::amr::forest_set_user_pointer<dim>(parallel_forest,
                                                              this);
#  else
          DEAL_II_NOT_IMPLEMENTED();
#  endif
                  }
              }

            // pack data before triangulation gets updated
            if (this->cell_attached_data.n_attached_data_sets > 0)
              {
                this->data_serializer.pack_data(
                  this->local_cell_relations,
                  this->cell_attached_data.pack_callbacks_fixed,
                  this->cell_attached_data.pack_callbacks_variable,
                  this->get_mpi_communicator());
              }

            // finally copy back from local part of tree to deal.II
            // triangulation. before doing so, make sure there are no refine or
            // coarsen flags pending
            for (const auto &cell : this->active_cell_iterators())
              {
                cell->clear_refine_flag();
                cell->clear_coarsen_flag();
              }

            const double time_partitioned = MPI_Wtime();
            try
              {
                copy_local_forest_to_triangulation();
              }
            catch (const typename Triangulation<dim>::DistortedCellList &)
              {
                // the underlying triangulation should not be checking for
                // distorted cells
                DEAL_II_ASSERT_UNREACHABLE();
              }
            refinement_times.adapt     = time_adapted - time_start;
            refinement_times.balance   = time_balanced - time_adapted;
            refinement_times.partition = time_partitioned - time_balanced;
            refinement_times.copy      = MPI_Wtime() - time_partitioned;

            // transfer data after triangulation got updated
            if (this->cell_attached_data.n_attached_data_sets > 0)
              {
#  ifdef DEAL_II_WITH_P4EST
                this->execute_transfer(parallel_forest,
                                       previous_global_first_element.data());
#  endif
#  ifdef DEAL_II_WITH_T8CODE
                this->execute_transfer(parallel_forest, old_forest);
                t8_forest_unref(&old_forest);
                Assert(old_forest == nullptr,
                       ExcMessage("old forest not freed"));
#  endif
                // also update the CellStatus information on the new mesh
                this->data_serializer.unpack_cell_status(
                  this->local_cell_relations);
              }

            if constexpr (running_in_debug_mode())
              {
                // Check that we know the level subdomain ids of all our
                // neighbors. This also involves coarser cells that share a
                // vertex if they are active.
                //
                // Example (M= my, O=other):
                //         *------*
                //         |      |
                //         |  O   |
                //         |      |
                // *---*---*------*
                // | M | M |
                // *---*---*
                // |   | M |
                // *---*---*
                //  ^- the parent can be owned by somebody else, so O is not a
                //  neighbor
                // one level coarser
                if (settings & construct_multigrid_hierarchy)
                  {
                    for (unsigned int lvl = 0; lvl < this->n_global_levels();
                         ++lvl)
                      {
                        std::vector<bool> active_verts =
                          this->mark_locally_active_vertices_on_level(lvl);

                        const unsigned int maybe_coarser_lvl =
                          (lvl > 0) ? (lvl - 1) : lvl;
                        typename Triangulation<dim, spacedim>::cell_iterator
                          cell = this->begin(maybe_coarser_lvl),
                          endc = this->end(lvl);
                        for (; cell != endc; ++cell)
                          if (cell->level() == static_cast<int>(lvl) ||
                              cell->is_active())
                            {
                              const bool is_level_artificial =
                                (cell->level_subdomain_id() ==
                                 numbers::artificial_subdomain_id);
                              bool need_to_know = false;
                              for (const unsigned int vertex :
                                   GeometryInfo<dim>::vertex_indices())
                                if (active_verts[cell->vertex_index(vertex)])
                                  {
                                    need_to_know = true;
                                    break;
                                  }

                              Assert(
                                !need_to_know || !is_level_artificial,
                                ExcMessage(
                                  "Internal error: the owner of cell" +
                                  cell->id().to_string() +
                                  " is unknown even though it is needed for geometric multigrid."));
                            }
                      }
                  }
              }

            this->update_periodic_face_map();
            this->update_number_cache();

            if (this->smooth_grid &
                dealii::Triangulation<dim, spacedim>::
                  match_refinement_across_periodic_boundaries)
              {
                unsigned int n_mismatched_periodic_faces = 0;
                for (const auto &cell : this->active_cell_iterators())
                  if (cell->is_locally_owned())
                    for (const unsigned int face : cell->face_indices())
                      if (cell->has_periodic_neighbor(face) &&
                          cell->level() !=
                            cell->periodic_neighbor(face)->level())
                        ++n_mismatched_periodic_faces;

                AssertThrow(
                  Utilities::MPI::sum(n_mismatched_periodic_faces,
                                      this->get_mpi_communicator()) == 0,
                  ExcMessage(
                    "p4est produced periodic neighbors at different levels despite the"
                    "match_refinement_across_periodic_boundaries smoothing flag."));
              }

            // signal that refinement is finished
            this->signals.post_distributed_refinement();
          }



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          void
          Triangulation<dim, spacedim>::repartition()
          {
            if constexpr (running_in_debug_mode())
              {
                for (const auto &cell : this->active_cell_iterators())
                  if (cell->is_locally_owned())
                    Assert(
                      !cell->refine_flag_set() && !cell->coarsen_flag_set(),
                      ExcMessage(
                        "Error: There shouldn't be any cells flagged for coarsening/refinement when calling repartition()."));
              }

            // signal that repartitioning is going to happen
            this->signals.pre_distributed_repartition();

// before repartitioning the mesh, save a copy of the current positions
// of elements only if data needs to be transferred later
#  ifdef DEAL_II_WITH_P4EST
            std::vector<typename dealii::internal::amr::types<dim>::gloidx>
              previous_global_first_element;

            if (this->cell_attached_data.n_attached_data_sets > 0)
              {
                previous_global_first_element.resize(parallel_forest->mpisize +
                                                     1);
                std::memcpy(
                  previous_global_first_element.data(),
                  parallel_forest->global_first_quadrant,
                  sizeof(typename dealii::internal::amr::types<dim>::gloidx) *
                    (parallel_forest->mpisize + 1));
              }
#  endif

#  ifdef DEAL_II_WITH_T8CODE
            t8_forest_t old_forest;
            if (this->cell_attached_data.n_attached_data_sets > 0)
              {
                old_forest = parallel_forest;
                t8_forest_ref(old_forest);
              }
#  endif



            if (this->signals.weight.empty())
              {
                // no cell weights given -- call p4est's 'partition' without a
                // callback for cell weights
                parallel_forest = dealii::internal::amr::partition<dim>(
                  parallel_forest,
                  /* weight_callback */ nullptr);
              }
            else
              {
#  ifdef DEAL_II_WITH_P4EST
                //  get cell weights for a weighted repartitioning.
                const std::vector<unsigned int> cell_weights =
                  get_cell_weights();

                // verify that the global sum of weights is larger than 0
                Assert(Utilities::MPI::sum(std::accumulate(cell_weights.begin(),
                                                           cell_weights.end(),
                                                           std::uint64_t(0)),
                                           this->mpi_communicator) > 0,
                       ExcMessage(
                         "The global sum of weights over all active cells "
                         "is zero. Please verify how you generate weights."));

                PartitionWeights<dim, spacedim> partition_weights(cell_weights);

                // attach (temporarily) a pointer to the cell weights through
                // p4est's user_pointer object
                Assert(dealii::internal::amr::forest_get_user_pointer<dim>(
                         parallel_forest) == this,
                       ExcInternalError());
                dealii::internal::amr::forest_set_user_pointer<dim>(
                  parallel_forest, &partition_weights);

                parallel_forest = dealii::internal::amr::partition<dim>(
                  parallel_forest,
                  /* weight_callback */
                  &PartitionWeights<dim, spacedim>::cell_weight);

                // reset the user pointer to its previous state
                dealii::internal::amr::forest_set_user_pointer<dim>(
                  parallel_forest, this);
#  elif defined(DEAL_II_WITH_T8CODE)
      // get cell weights for a weighted repartitioning, in the order of
      // the elements of the forest
      const std::vector<unsigned int> cell_weights = get_cell_weights();

      // verify that the global sum of weights is larger than 0
      Assert(Utilities::MPI::sum(std::accumulate(cell_weights.begin(),
                                                 cell_weights.end(),
                                                 std::uint64_t(0)),
                                 this->mpi_communicator) > 0,
             ExcMessage("The global sum of weights over all active cells "
                        "is zero. Please verify how you generate weights."));

      PartitionWeights<dim, spacedim> partition_weights(cell_weights);

      // attach (temporarily) a pointer to the cell weights through the
      // user pointer of the forest that is partitioned
      Assert(dealii::internal::amr::forest_get_user_pointer<dim>(
               parallel_forest) == this,
             ExcInternalError());
      dealii::internal::amr::forest_set_user_pointer<dim>(parallel_forest,
                                                          &partition_weights);

      parallel_forest = dealii::internal::amr::partition<dim>(
        parallel_forest,
        /* weight_callback */
        &PartitionWeights<dim, spacedim>::cell_weight);

      // the new forest took over the user pointer of the old one: point
      // it to the triangulation again
      dealii::internal::amr::forest_set_user_pointer<dim>(parallel_forest,
                                                          this);
#  else
      DEAL_II_NOT_IMPLEMENTED();
#  endif
              }

            // pack data before triangulation gets updated
            if (this->cell_attached_data.n_attached_data_sets > 0)
              {
                this->data_serializer.pack_data(
                  this->local_cell_relations,
                  this->cell_attached_data.pack_callbacks_fixed,
                  this->cell_attached_data.pack_callbacks_variable,
                  this->get_mpi_communicator());
              }

            try
              {
                copy_local_forest_to_triangulation();
              }
            catch (const typename Triangulation<dim>::DistortedCellList &)
              {
                // the underlying triangulation should not be checking for
                // distorted cells
                DEAL_II_ASSERT_UNREACHABLE();
              }

            // transfer data after triangulation got updated
            if (this->cell_attached_data.n_attached_data_sets > 0)
              {
#  ifdef DEAL_II_WITH_P4EST
                this->execute_transfer(parallel_forest,
                                       previous_global_first_element.data());
#  endif
#  ifdef DEAL_II_WITH_T8CODE
                this->execute_transfer(parallel_forest, old_forest);
                t8_forest_unref(&old_forest);
                Assert(old_forest == nullptr,
                       ExcMessage("old forest not freed"));
#  endif
              }

            this->update_periodic_face_map();

            // update how many cells, edges, etc, we store locally
            this->update_number_cache();

            // signal that repartitioning is finished
            this->signals.post_distributed_repartition();
          }



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          const std::vector<types::global_dof_index> &
          Triangulation<dim,
                        spacedim>::get_p4est_tree_to_coarse_cell_permutation()
            const
          {
            return p4est_tree_to_coarse_cell_permutation;
          }



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          const std::vector<types::global_dof_index> &
          Triangulation<dim,
                        spacedim>::get_coarse_cell_to_p4est_tree_permutation()
            const
          {
            return coarse_cell_to_p4est_tree_permutation;
          }



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          std::vector<bool>
          Triangulation<dim, spacedim>::mark_locally_active_vertices_on_level(
            const int level) const
          {
            Assert(dim > 1, ExcNotImplemented());

            std::vector<bool> marked_vertices(this->n_vertices(), false);
            for (const auto &cell : this->cell_iterators_on_level(level))
              if (cell->level_subdomain_id() == this->locally_owned_subdomain())
                for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
                  marked_vertices[cell->vertex_index(v)] = true;

            /**
             * ensure that if one of the two vertices on a periodic face is
             * marked as active (i.e., belonging to an owned level cell), also
             * the other one is active
             */
            // When a connectivity in the code below is detected, the assignment
            // 'marked_vertices[v1] = marked_vertices[v2] = true' makes sure
            // that the information about the periodicity propagates back to
            // vertices on cells that are not owned locally. However, in the
            // worst case we want to connect to a vertex that is 'dim' hops away
            // from the locally owned cell. Depending on the order of the
            // periodic face map, we might connect to that point by chance or
            // miss it. However, after looping through all the periodic
            // directions (which are at most as many as the number of space
            // dimensions) we can be sure that all connections to vertices have
            // been created.
            for (unsigned int repetition = 0; repetition < dim; ++repetition)
              for (const auto &it : this->get_periodic_face_map())
                {
                  const cell_iterator &cell_1    = it.first.first;
                  const unsigned int   face_no_1 = it.first.second;
                  const cell_iterator &cell_2    = it.second.first.first;
                  const unsigned int   face_no_2 = it.second.first.second;
                  const auto           combined_orientation = it.second.second;
                  const auto [orientation, rotation, flip] =
                    ::dealii::internal::split_face_orientation(
                      combined_orientation);

                  if (cell_1->level() == level && cell_2->level() == level)
                    {
                      for (unsigned int v = 0;
                           v < GeometryInfo<dim - 1>::vertices_per_cell;
                           ++v)
                        {
                          // take possible non-standard orientation of faces
                          // into account
                          const unsigned int vface0 =
                            GeometryInfo<dim>::standard_to_real_face_vertex(
                              v, orientation, flip, rotation);
                          if (marked_vertices[cell_1->face(face_no_1)
                                                ->vertex_index(vface0)] ||
                              marked_vertices[cell_2->face(face_no_2)
                                                ->vertex_index(v)])
                            marked_vertices[cell_1->face(face_no_1)
                                              ->vertex_index(vface0)] =
                              marked_vertices[cell_2->face(face_no_2)
                                                ->vertex_index(v)] = true;
                        }
                    }
                }

            return marked_vertices;
          }



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          unsigned int
          Triangulation<dim, spacedim>::coarse_cell_id_to_coarse_cell_index(
            const types::coarse_cell_id coarse_cell_id) const
          {
            return p4est_tree_to_coarse_cell_permutation[coarse_cell_id];
          }



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          types::coarse_cell_id
          Triangulation<dim, spacedim>::coarse_cell_index_to_coarse_cell_id(
            const unsigned int coarse_cell_index) const
          {
            return coarse_cell_to_p4est_tree_permutation[coarse_cell_index];
          }


#  ifdef DEAL_II_WITH_P4EST
          // TODO
          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          void
          Triangulation<dim, spacedim>::add_periodicity(
            const std::vector<
              dealii::GridTools::PeriodicFacePair<cell_iterator>>
              &periodicity_vector)
          {
            Assert(triangulation_has_content == true,
                   ExcMessage("The triangulation is empty!"));
            Assert(this->n_levels() == 1,
                   ExcMessage("The triangulation is refined!"));

            // call the base class for storing the periodicity information; we
            // must do this before going to p4est and rebuilding the
            // triangulation to get the level subdomain ids correct in the
            // multigrid case
            dealii::Triangulation<dim, spacedim>::add_periodicity(
              periodicity_vector);

            const auto reference_cell = ReferenceCells::get_hypercube<dim>();
            const auto face_reference_cell =
              ReferenceCells::get_hypercube<dim - 1>();
            for (const auto &face_pair : periodicity_vector)
              {
                const cell_iterator first_cell  = face_pair.cell[0];
                const cell_iterator second_cell = face_pair.cell[1];
                const unsigned int  face_left   = face_pair.face_idx[0];
                const unsigned int  face_right  = face_pair.face_idx[1];

                // respective cells of the matching faces in p4est
                const unsigned int tree_left =
                  coarse_cell_to_p4est_tree_permutation[first_cell->index()];
                const unsigned int tree_right =
                  coarse_cell_to_p4est_tree_permutation[second_cell->index()];

                // p4est wants to know which corner the first corner on the face
                // with the lower id is mapped to on the face with with the
                // higher id. For d==2 there are only two possibilities: i.e.,
                // face_pair.orientation must be 0 or 1. For d==3 we have to use
                // a lookup table. The result is given below.

                unsigned int p4est_orientation = 0;
                if (dim == 2)
                  {
                    AssertIndexRange(face_pair.orientation, 2);
                    p4est_orientation =
                      face_pair.orientation ==
                          numbers::default_geometric_orientation ?
                        0u :
                        1u;
                  }
                else
                  {
                    const unsigned int  face_idx_list[] = {face_left,
                                                           face_right};
                    const cell_iterator cell_list[] = {first_cell, second_cell};
                    unsigned int        lower_idx, higher_idx;
                    types::geometric_orientation orientation;
                    if (face_left <= face_right)
                      {
                        higher_idx = 1;
                        lower_idx  = 0;
                        orientation =
                          face_reference_cell.get_inverse_combined_orientation(
                            face_pair.orientation);
                      }
                    else
                      {
                        higher_idx  = 0;
                        lower_idx   = 1;
                        orientation = face_pair.orientation;
                      }

                    // get the cell index of the first index on the face with
                    // the lower id
                    unsigned int first_p4est_idx_on_cell =
                      p8est_face_corners[face_idx_list[lower_idx]][0];
                    unsigned int first_dealii_idx_on_face =
                      numbers::invalid_unsigned_int;
                    for (unsigned int i = 0;
                         i < GeometryInfo<dim>::vertices_per_face;
                         ++i)
                      {
                        const unsigned int first_dealii_idx_on_cell =
                          GeometryInfo<dim>::face_to_cell_vertices(
                            face_idx_list[lower_idx],
                            i,
                            cell_list[lower_idx]->face_orientation(
                              face_idx_list[lower_idx]),
                            cell_list[lower_idx]->face_flip(
                              face_idx_list[lower_idx]),
                            cell_list[lower_idx]->face_rotation(
                              face_idx_list[lower_idx]));
                        if (first_p4est_idx_on_cell == first_dealii_idx_on_cell)
                          {
                            first_dealii_idx_on_face = i;
                            break;
                          }
                      }
                    Assert(first_dealii_idx_on_face !=
                             numbers::invalid_unsigned_int,
                           ExcInternalError());

                    // Now map dealii_idx_on_face according to the orientation.
                    const unsigned int second_dealii_idx_on_face =
                      reference_cell.standard_to_real_face_vertex(
                        first_dealii_idx_on_face,
                        face_idx_list[lower_idx],
                        orientation);
                    const unsigned int second_dealii_idx_on_cell =
                      reference_cell.face_to_cell_vertices(
                        face_idx_list[higher_idx],
                        second_dealii_idx_on_face,
                        cell_list[higher_idx]->combined_face_orientation(
                          face_idx_list[higher_idx]));
                    // map back to p4est
                    const unsigned int second_p4est_idx_on_face =
                      p8est_corner_face_corners[second_dealii_idx_on_cell]
                                               [face_idx_list[higher_idx]];
                    p4est_orientation = second_p4est_idx_on_face;
                  }

                dealii::internal::amr::functions<dim>::connectivity_join_faces(
                  connectivity,
                  tree_left,
                  tree_right,
                  face_left,
                  face_right,
                  p4est_orientation);
              }


            Assert(dealii::internal::amr::functions<dim>::connectivity_is_valid(
                     connectivity) == 1,
                   ExcInternalError());

            // now create a forest out of the connectivity data structure
            dealii::internal::amr::forest_destroy<dim>(&parallel_forest);
            parallel_forest = dealii::internal::amr::functions<dim>::new_forest(
              this->mpi_communicator,
              connectivity,
              /* minimum initial number of elements per tree */ 0,
              /* minimum level of upfront refinement */ 0,
              /* use uniform upfront refinement */ 1,
              /* user_data_size = */ 0,
              /* user_data_constructor = */ nullptr,
              /* user_pointer */ this);

            try
              {
                copy_local_forest_to_triangulation();
              }
            catch (const typename Triangulation<dim>::DistortedCellList &)
              {
                // the underlying triangulation should not be checking for
                // distorted cells
                DEAL_II_ASSERT_UNREACHABLE();
              }

            // The range of ghost_owners might have changed so update that
            // information
            this->update_number_cache();
          }

#  else
template <int dim, int spacedim>
DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<dim, spacedim>))
void Triangulation<dim, spacedim>::add_periodicity(
  const std::vector<dealii::GridTools::PeriodicFacePair<cell_iterator>> &)
{
  DEAL_II_NOT_IMPLEMENTED();
}
#  endif



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          std::size_t Triangulation<dim, spacedim>::memory_consumption() const
          {
            std::size_t mem =
              this->dealii::parallel::TriangulationBase<dim, spacedim>::
                memory_consumption() +
              MemoryConsumption::memory_consumption(triangulation_has_content) +
              MemoryConsumption::memory_consumption(connectivity) +
              MemoryConsumption::memory_consumption(parallel_forest) +
              MemoryConsumption::memory_consumption(
                this->cell_attached_data.n_attached_data_sets) +
              // MemoryConsumption::memory_consumption(cell_attached_data.pack_callbacks_fixed)
              // +
              // MemoryConsumption::memory_consumption(cell_attached_data.pack_callbacks_variable)
              // +
              // TODO[TH]: how?
              MemoryConsumption::memory_consumption(
                coarse_cell_to_p4est_tree_permutation) +
              MemoryConsumption::memory_consumption(
                p4est_tree_to_coarse_cell_permutation) +
              memory_consumption_p4est();

            return mem;
          }



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          std::size_t
          Triangulation<dim, spacedim>::memory_consumption_p4est() const
          {
            return dealii::internal::amr::functions<dim>::forest_memory_used(
                     parallel_forest) +
                   dealii::internal::amr::functions<
                     dim>::connectivity_memory_used(connectivity);
          }



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          void
          Triangulation<dim, spacedim>::copy_triangulation(
            const dealii::Triangulation<dim, spacedim> &other_tria)
          {
            if (const dealii::parallel::distributed::Triangulation<dim,
                                                                   spacedim>
                  *other_distributed =
                    dynamic_cast<const dealii::parallel::distributed::
                                   Triangulation<dim, spacedim> *>(&other_tria))
              copy_triangulation(other_tria, other_distributed->settings);
            else
              copy_triangulation(other_tria, default_setting);
          }



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          void
          Triangulation<dim, spacedim>::copy_triangulation(
            const dealii::Triangulation<dim, spacedim> &other_tria,
            const Settings                              settings)
          {
            Assert((dynamic_cast<const dealii::parallel::distributed::
                                   Triangulation<dim, spacedim> *>(
                     &other_tria)) ||
                     (other_tria.n_global_levels() == 1),
                   ExcNotImplemented());

            dealii::parallel::distributed::Triangulation<dim,
                                                         spacedim>::clear();

            try
              {
                dealii::parallel::TriangulationBase<dim, spacedim>::
                  copy_triangulation(other_tria);
              }
            catch (const typename dealii::Triangulation<dim, spacedim>::
                     DistortedCellList &)
              {
                // the underlying triangulation should not be checking for
                // distorted cells
                DEAL_II_ASSERT_UNREACHABLE();
              }

            if (const dealii::parallel::distributed::Triangulation<dim,
                                                                   spacedim>
                  *other_distributed =
                    dynamic_cast<const dealii::parallel::distributed::
                                   Triangulation<dim, spacedim> *>(&other_tria))
              {
                // use settings from the provided parameter instead of copying
                // them
                this->settings = settings;
                // copy parallel distributed specifics
                triangulation_has_content =
                  other_distributed->triangulation_has_content;
                coarse_cell_to_p4est_tree_permutation =
                  other_distributed->coarse_cell_to_p4est_tree_permutation;
                p4est_tree_to_coarse_cell_permutation =
                  other_distributed->p4est_tree_to_coarse_cell_permutation;

                // create deep copy of connectivity graph
                typename dealii::internal::amr::types<dim>::connectivity
                  *temp_connectivity = const_cast<
                    typename dealii::internal::amr::types<dim>::connectivity *>(
                    other_distributed->connectivity);
                connectivity = dealii::internal::amr::copy_connectivity<dim>(
                  temp_connectivity);

                // create deep copy of parallel forest
                typename dealii::internal::amr::types<dim>::forest
                  *temp_forest = const_cast<
                    typename dealii::internal::amr::types<dim>::forest *>(
                    other_distributed->parallel_forest);
                parallel_forest =
                  dealii::internal::amr::functions<dim>::copy_forest(
                    temp_forest, false);
#  ifdef DEAL_II_WITH_P4EST
                // TODOP4
                parallel_forest->connectivity = connectivity;
#  endif
                dealii::internal::amr::forest_set_user_pointer<dim>(
                  parallel_forest, this);
              }
            else
              {
                triangulation_has_content = true;
                setup_coarse_cell_to_p4est_tree_permutation();
                copy_new_triangulation_to_amr(
                  std::integral_constant<int, dim>());
              }

            try
              {
                copy_local_forest_to_triangulation();
              }
            catch (const typename Triangulation<dim>::DistortedCellList &)
              {
                // the underlying triangulation should not be checking for
                // distorted cells
                DEAL_II_ASSERT_UNREACHABLE();
              }

            this->update_periodic_face_map();
            this->update_number_cache();
          }



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          void
          Triangulation<dim, spacedim>::update_cell_relations()
          {
            // reorganize memory for local_cell_relations
            this->local_cell_relations.resize(
              dealii::internal::amr::get_num_leafs<dim>(parallel_forest));
            this->local_cell_relations.shrink_to_fit();

            // the recursion looks up many elements in the leaves of the trees
            const dealii::internal::amr::TreeLookupScope<dim> lookup_scope(
              parallel_forest);

            // recurse over p4est
            for (const auto &cell : this->cell_iterators_on_level(0))
              {
                typename dealii::internal::amr::types<dim>::gloidx gtreeid =
                  coarse_cell_to_p4est_tree_permutation[cell->index()];
                typename dealii::internal::amr::types<dim>::locidx ltreeid =
                  dealii::internal::amr::global_to_local_tree<dim>(
                    parallel_forest, gtreeid);
                // skip coarse cells that are not ours
                if (dealii::internal::amr::tree_exists_locally<dim>(
                      parallel_forest, gtreeid) == false)
                  continue;

                // initialize auxiliary top level p4est element
                typename dealii::internal::amr::types<dim>::element
                  p4est_coarse_cell;

                const auto eclass =
                  dealii::internal::amr::get_eclass<dim>(parallel_forest,
                                                         ltreeid);

                dealii::internal::amr::init_coarse_element<dim>(
                  parallel_forest, eclass, &p4est_coarse_cell);


                update_cell_relations_recursively<dim, spacedim>(
                  parallel_forest,
                  this->local_cell_relations,
                  ltreeid,
                  cell,
                  p4est_coarse_cell,
                  /*dealii_type*/ 0);
              }
          }



          template <int dim, int spacedim>
          DEAL_II_CXX20_REQUIRES(
            (concepts::is_valid_dim_spacedim<dim, spacedim>))
          std::vector<unsigned int>
          Triangulation<dim, spacedim>::get_cell_weights() const
          {
            // check if local_cell_relations have been previously gathered
            // correctly
            Assert(this->local_cell_relations.size() ==
                     static_cast<unsigned int>(
                       dealii::internal::amr::get_num_leafs<dim>(
                         parallel_forest)),
                   ExcInternalError());

            // Allocate the space for the weights. We reserve an integer for
            // each locally owned element on the already refined p4est object.
            std::vector<unsigned int> weights;
            weights.reserve(this->local_cell_relations.size());

            // Iterate over p4est and Triangulation relations
            // to find refined/coarsened/kept
            // cells. Then append weight.
            // Note that we need to follow the p4est ordering
            // instead of the deal.II ordering to get the weights
            // in the same order p4est will encounter them during
            // repartitioning.
            for (const auto &[cell_it, cell_status] :
                 this->local_cell_relations)
              {
                weights.push_back(this->signals.weight(cell_it, cell_status));
              }

            return weights;
          }



          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          Triangulation<1, spacedim>::Triangulation(
            const MPI_Comm mpi_communicator,
            const typename dealii::Triangulation<1, spacedim>::MeshSmoothing
              smooth_grid,
            const Settings /*settings*/)
            : dealii::parallel::DistributedTriangulationBase<1, spacedim>(
                mpi_communicator, smooth_grid, false)
          {
            DEAL_II_NOT_IMPLEMENTED();
          }


          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          Triangulation<1, spacedim>::~Triangulation()
          {
            AssertNothrow(false, ExcNotImplemented());
          }



          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          const std::vector<types::global_dof_index> &
          Triangulation<1,
                        spacedim>::get_p4est_tree_to_coarse_cell_permutation()
            const
          {
            return p4est_tree_to_coarse_cell_permutation;
          }



          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          std::map<unsigned int, std::set<dealii::types::subdomain_id>>
          Triangulation<1, spacedim>::
            compute_level_vertices_with_ghost_neighbors(
              const unsigned int /*level*/) const
          {
            DEAL_II_NOT_IMPLEMENTED();

            return std::map<unsigned int,
                            std::set<dealii::types::subdomain_id>>();
          }



          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          std::vector<bool>
          Triangulation<1, spacedim>::mark_locally_active_vertices_on_level(
            const unsigned int) const
          {
            DEAL_II_NOT_IMPLEMENTED();
            return std::vector<bool>();
          }



          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          unsigned int
          Triangulation<1, spacedim>::coarse_cell_id_to_coarse_cell_index(
            const types::coarse_cell_id) const
          {
            DEAL_II_NOT_IMPLEMENTED();
            return 0;
          }



          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          types::coarse_cell_id
          Triangulation<1, spacedim>::coarse_cell_index_to_coarse_cell_id(
            const unsigned int) const
          {
            DEAL_II_NOT_IMPLEMENTED();
            return 0;
          }



          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          void Triangulation<1, spacedim>::load(const std::string &)
          {
            DEAL_II_NOT_IMPLEMENTED();
          }



          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          void Triangulation<1, spacedim>::save(const std::string &) const
          {
            DEAL_II_NOT_IMPLEMENTED();
          }



          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          bool Triangulation<1, spacedim>::is_multilevel_hierarchy_constructed()
            const
          {
            DEAL_II_NOT_IMPLEMENTED();
            return false;
          }



          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          bool Triangulation<1, spacedim>::are_vertices_communicated_to_p4est()
            const
          {
            DEAL_II_NOT_IMPLEMENTED();
            return false;
          }



          template <int spacedim>
          DEAL_II_CXX20_REQUIRES((concepts::is_valid_dim_spacedim<1, spacedim>))
          void Triangulation<1, spacedim>::update_cell_relations()
          {
            DEAL_II_NOT_IMPLEMENTED();
          }

        } // namespace distributed
    } // namespace parallel


#endif // DEAL_II_WITH_P4EST



    namespace parallel
    {
      namespace distributed
      {
        template <int dim, int spacedim>
        TemporarilyMatchRefineFlags<dim, spacedim>::TemporarilyMatchRefineFlags(
          dealii::Triangulation<dim, spacedim> &tria)
          : distributed_tria(
              dynamic_cast<
                dealii::parallel::distributed::Triangulation<dim, spacedim> *>(
                &tria))
        {
          if (distributed_tria != nullptr)
            {
              // Save the current set of refinement flags, and adjust the
              // refinement flags to be consistent with the p4est oracle.
              distributed_tria->save_coarsen_flags(saved_coarsen_flags);
              distributed_tria->save_refine_flags(saved_refine_flags);

              for (const auto &[cell, status] :
                   distributed_tria->local_cell_relations)
                {
                  switch (status)
                    {
                      case CellStatus::cell_will_persist:
                        // cell remains unchanged
                        cell->clear_refine_flag();
                        cell->clear_coarsen_flag();
                        break;

                      case CellStatus::cell_will_be_refined:
                        // cell will be refined
                        cell->clear_coarsen_flag();
                        cell->set_refine_flag();
                        break;

                      case CellStatus::children_will_be_coarsened:
                        // children of this cell will be coarsened
                        for (const auto &child : cell->child_iterators())
                          {
                            child->clear_refine_flag();
                            child->set_coarsen_flag();
                          }
                        break;

                      case CellStatus::cell_invalid:
                        // do nothing as cell does not exist yet
                        break;

                      default:
                        DEAL_II_ASSERT_UNREACHABLE();
                        break;
                    }
                }
            }
        }



        template <int dim, int spacedim>
        TemporarilyMatchRefineFlags<dim,
                                    spacedim>::~TemporarilyMatchRefineFlags()
        {
          if (distributed_tria)
            {
              // Undo the refinement flags modification.
              distributed_tria->load_coarsen_flags(saved_coarsen_flags);
              distributed_tria->load_refine_flags(saved_refine_flags);
            }
          // pretend that this destructor does something to silence clang-tidy
          (void)distributed_tria;
        }
      } // namespace distributed
    } // namespace parallel



/*-------------- Explicit Instantiations -------------------------------*/
#include "distributed/tria.inst"


    DEAL_II_NAMESPACE_CLOSE
