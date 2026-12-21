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

#ifndef dealii_t8code_wrappers_h
#define dealii_t8code_wrappers_h

#include <deal.II/base/config.h>

#include <deal.II/base/types.h>

#include <deal.II/grid/tria.h>

#ifdef DEAL_II_WITH_T8CODE

// clang-format off
#include <t8_schemes/t8_standalone/t8_standalone_elements.hxx>

#include <t8.h>

#include <algorithm>
#include <iterator>
// #include <t8_cmesh/t8_cmesh.h>
#include <t8_cmesh/t8_cmesh_internal/t8_cmesh_types.h>
#include <t8_element.h>
#include <t8_forest/t8_forest.h>
#include <t8_forest/t8_forest_general.h>
#include <t8_forest/t8_forest_types.h>
#include <t8_schemes/t8_scheme.hxx>
#include <t8_forest/t8_forest_ghost.h>
#include <t8_forest/t8_forest_partition.h>
#include <t8_data/t8_element_array_iterator.hxx>
// clang-format on

#endif // DEAL_II_WITH_T8CODE

DEAL_II_NAMESPACE_OPEN

#ifdef DEAL_II_WITH_T8CODE
namespace internal
{
  namespace t8code
  {
    template <int dim>
    struct types
    {
      using connectivity = t8_cmesh_t;
      using forest       = struct t8_forest;
      using tree         = t8_tree_t;
      using element =
        t8_standalone_element<dim == 3 ? (t8_eclass_t)4 : (t8_eclass_t)dim>;
      // One element type per dimension: the standalone elements of all
      // classes of a dimension have the same layout (anchor coordinates,
      // level, type), so it holds the elements of every class of a hybrid
      // mesh.
      static_assert(
        dim != 3 ||
          (sizeof(element) == sizeof(t8_standalone_element<T8_ECLASS_TET>) &&
           sizeof(element) == sizeof(t8_standalone_element<T8_ECLASS_PRISM>) &&
           sizeof(element) == sizeof(t8_standalone_element<T8_ECLASS_PYRAMID>)),
        "The standalone elements of a dimension must share their layout.");
      static_assert(
        dim != 2 ||
          sizeof(element) == sizeof(t8_standalone_element<T8_ECLASS_TRIANGLE>),
        "The standalone elements of a dimension must share their layout.");
      // CellId stores the child indices of at most numbers::max_n_levels-1
      // levels (cell_id.h).
      static_assert(*std::max_element(std::begin(T8_ELEMENT_MAXLEVEL),
                                      std::end(T8_ELEMENT_MAXLEVEL)) <=
                      numbers::max_n_levels - 1,
                    "CellId::child_indices is too short for t8code.");
      using element_coord     = t8_element_coord;
      using eclass            = t8_eclass_t;
      using scheme_collection = const t8_scheme;
      using locidx            = t8_locidx_t;
      using gloidx            = t8_gloidx_t;
      using topidx            = t8_gloidx_t;
      using ghost             = struct t8_forest_ghost;
      using ghost_type        = t8_ghost_type_t;
      using balance_type      = t8_ghost_type_t;
      using weight            = t8_weight_fcn_t *;
      using element_array     = t8_element_array_t *;
    };

    template <int dim>
    std::pair<unsigned int, unsigned int>
    amr_to_dealii_child_index_and_type(const ReferenceCell<dim> &ref_cell,
                                       const unsigned int        dealii_type,
                                       const unsigned int        child);

    /**
     * The refinement choice (a value of IsotropicRefinementChoice) with which
     * deal.II has to refine a tetrahedron of a tetrahedral tree in state
     * @p dealii_type (see amr_to_dealii_child_index_and_type()) so that its
     * children are the ones of t8code: t8code cuts the inner octahedron along
     * one of the three inner lines, which depends on the state.
     */
    std::uint8_t
    tetrahedron_refine_choice(const unsigned int dealii_type);

    template <int dim>
    struct functions
    {
      static types<dim>::forest
      adapt_balance_partition(types<dim>::forest,
                              t8_forest_adapt_t adapt_callback,
                              t8_ghost_type_t   ghost_type);

      static void
      connectivity_destroy(types<dim>::connectivity *connectivity)
      {
        (void)connectivity;
        DEAL_II_NOT_IMPLEMENTED();
      };

      static std::size_t
      forest_memory_used(const types<dim>::forest *forest)
      {
        (void)forest;
        DEAL_II_NOT_IMPLEMENTED();
        return -1;
      };

      static std::size_t
      connectivity_memory_used(const types<dim>::connectivity *cmesh)
      {
        (void)cmesh;
        DEAL_II_NOT_IMPLEMENTED();
        return -1;
      };

      /**
       * An Adler-32 checksum of the leaves of the forest that does not
       * depend on the partition (like p4est_checksum, but with other
       * values). Collective, returns the same value on all processes.
       */
      static unsigned int
      checksum(const types<dim>::forest *forest);

      /**
       * Write the leaves of @p forest into the file @p filename (collective,
       * with MPI-IO), since t8code cannot save a forest itself
       * (t8_forest_save() is not implemented). After a header, the file
       * holds for each leaf, at the position of its global index in the
       * order of the space-filling curve, its global tree id, its level, its
       * linear id on its level and its linear id on the finest level of the
       * forest. Saving the data of the elements is not implemented, so
       * @p save_data must be false.
       */
      static void
      save(const char *filename, types<dim>::forest *forest, int save_data);

      /**
       * Rebuild a forest saved with save() from @p coarse_forest, the forest
       * of level 0 of the same coarse mesh (whose ownership the function
       * takes), on any number of processes. The forest is refined level by
       * level and partitioned in between; the saved leaves are sent to the
       * processes that own the elements containing them. Since the order of
       * the leaves of a forest only depends on its coarse mesh and its
       * leaves, the leaves of the returned forest have the global indices of
       * the saved ones, which is checked with checksum(). The returned forest
       * has no ghost layer and is not partitioned for coarsening.
       */
      static types<dim>::forest *
      load(const char *filename, types<dim>::forest *coarse_forest);

      static void
      element_destroy(const types<dim>::forest *forest,
                      types<dim>::eclass        eclass,
                      types<dim>::locidx        length,
                      types<dim>::element      *element);

      static unsigned int
      get_max_level(const typename types<dim>::forest *parallel_forest)
      {
        return t8_forest_get_maxlevel(
          const_cast<types<dim>::forest *>(parallel_forest));
      };

      /**
       * A copy of @p input with the same partition and a ghost layer (as all
       * forests of the triangulation). The copy shares the cmesh with
       * @p input; @p input stays valid. There is no user data to copy.
       */
      static types<dim>::forest *
      copy_forest(types<dim>::forest *input, int copy_data)
      {
        (void)copy_data;
        // t8_forest_set_copy takes ownership of the source forest
        t8_forest_ref(input);
        t8_forest_t new_forest;
        t8_forest_init(&new_forest);
        t8_forest_set_copy(new_forest, input);
        t8_forest_set_ghost(new_forest, 1, T8_GHOST_VERTICES);
        t8_forest_commit(new_forest);
        return new_forest;
      };
    }; // struct functions

    template <int dim, int spacedim>
    typename types<dim>::connectivity
    dealii_to_connectivity(
      typename ::dealii::parallel::distributed::Triangulation<dim, spacedim>
        *tria);

    template <int dim>
    types<dim>::forest *
    partition(typename types<dim>::forest *,
              typename types<dim>::weight weights);

    template <int dim>
    void
    vtk_write_file(const typename types<dim>::forest *forest,
                   const char                        *baseName);

    template <int dim>
    types<dim>::eclass
    get_eclass(const typename types<dim>::forest *parallel_forest,
               typename types<dim>::locidx        local_tree)
    {
      return t8_forest_get_eclass(
        const_cast<types<dim>::forest *>(parallel_forest), local_tree);
    }

    template <int dim>
    void
    ghost_destroy(typename types<dim>::ghost **ghost);

    template <int dim>
    types<dim>::ghost *
    ghost_new(typename types<dim>::forest *forest);

    template <int dim>
    void
    forest_destroy(typename types<dim>::forest **forest);

    template <int dim>
    int
    element_level(const typename types<dim>::forest  *forest,
                  typename types<dim>::eclass         eclass,
                  const typename types<dim>::element *element);

    template <int dim>
    void
    element_child(const typename types<dim>::forest  *forest,
                  typename types<dim>::eclass         tree_class,
                  const typename types<dim>::element *element,
                  int                                 childid,
                  typename types<dim>::element       *child);

    template <int dim>
    bool
    element_overlaps_tree(const typename types<dim>::forest  *forest,
                          const typename types<dim>::tree     tree,
                          const typename types<dim>::element *element);

    template <int dim>
    bool
    element_is_equal(const typename types<dim>::forest  *forest,
                     typename types<dim>::eclass         eclass,
                     const typename types<dim>::element *element_1,
                     const typename types<dim>::element *element_2);

    template <int dim>
    bool
    cell_exists_in_tree(const typename types<dim>::forest  *forest,
                        const typename types<dim>::tree     tree,
                        const typename types<dim>::element *element);

    /**
     * During the lifetime of an object of this class, cell_exists_in_tree(),
     * element_overlaps_tree() and leaf_index_in_tree() for @p forest compare
     * the linear ids of the elements with cached linear ids of the leaves of
     * each tree (at the finest level of its leaves), instead of comparing
     * elements, which computes two linear ids at the maximum level for each
     * comparison of the binary search. The forest must not change in the
     * meantime. Scopes can be nested (an inner scope of the same forest uses
     * the cache of the outer one).
     */
    template <int dim>
    class TreeLookupScope
    {
    public:
      explicit TreeLookupScope(const typename types<dim>::forest *forest);
      ~TreeLookupScope();

    private:
      // the cache of the enclosing scope, restored at the end of this one
      void *previous_cache;
      // whether this scope created its own cache
      bool owns_cache;
    };

    template <int dim>
    int
    element_ancestor_id(const typename types<dim>::forest  *forest,
                        typename types<dim>::eclass         eclass,
                        const typename types<dim>::element *element,
                        int                                 level);

    /**
     * Write the children of @p element into @p children and return their
     * number (which differs between the cells of t8code's pyramid scheme).
     */
    template <int dim>
    unsigned int
    element_children(const typename types<dim>::forest  *forest,
                     typename types<dim>::eclass         eclass,
                     const typename types<dim>::element *element,
                     typename types<dim>::element       *children);

    template <int dim>
    dealii::types::subdomain_id
    comm_find_owner(const typename types<dim>::forest  *forest,
                    const typename types<dim>::locidx   ltreeid,
                    const typename types<dim>::element *amr_cell,
                    dealii::types::subdomain_id         subdomain);

    template <int dim, int spacedim>
    typename types<dim>::forest *
    adapt(typename types<dim>::forest *parallel_forest,
          typename ::dealii::parallel::distributed::Triangulation<dim, spacedim>
            *triangulation);

    template <int dim>
    types<dim>::forest *
    balance_full(typename types<dim>::forest *forest,
                 const bool                   balance_vertices,
                 const bool                   with_ghost_layer);

    template <int dim>
    void
    forest_set_user_pointer(typename types<dim>::forest *forest,
                            void                        *user_pointer);

    template <int dim>
    void *
    forest_get_user_pointer(const typename types<dim>::forest *forest);

    template <int dim>
    types<dim>::scheme_collection *
    forest_get_scheme(const typename types<dim>::forest *forest);

    /*
    template <int dim>
    types<dim>::element
    get_ghost_elem_and_owner(
      const typename types<dim>::forest *parallel_forest,
      const typename types<dim>::topidx  global_tree_idx,
      const typename types<dim>::locidx  ghost_in_tree_idx,
      const typename types<dim>::eclass  ghost_eclass,
      dealii::types::subdomain_id       &subdomain);
    */

    template <int dim>
    types<dim>::eclass
    get_ghost_eclass(const typename types<dim>::forest *parallel_forest,
                     const typename types<dim>::locidx  local_ghost_tree_idx);

    template <int dim>
    types<dim>::eclass
    get_eclass_from_tree(const typename types<dim>::tree tree)
    {
      return tree->eclass;
    }

    template <int dim>
    types<dim>::tree
    forest_get_tree(const typename types<dim>::forest *forest,
                    const typename types<dim>::locidx  ltreeid);

    template <int dim>
    types<dim>::gloidx
    tree_get_offset(const typename types<dim>::tree tree);

    template <int dim>
    bool
    tree_exists_locally(const typename types<dim>::forest *parallel_forest,
                        const typename types<dim>::topidx  coarse_grid_cell)
    {
      return ((coarse_grid_cell >= parallel_forest->first_local_tree) &&
              (coarse_grid_cell <= parallel_forest->last_local_tree));
    }

    template <int dim>
    types<dim>::locidx
    global_to_local_tree(const typename types<dim>::forest *parallel_forest,
                         const typename types<dim>::topidx  coarse_grid_cell)
    {
      return t8_forest_get_local_id(const_cast<typename types<dim>::forest *>(
                                      parallel_forest),
                                    coarse_grid_cell);
    }

    template <int dim>
    typename types<dim>::connectivity *
    get_connectivity(const typename types<dim>::forest *forest);

    template <int dim>
    typename types<dim>::locidx
    leaf_index_in_tree(const typename types<dim>::forest  *forest,
                       const typename types<dim>::locidx   ltreeid,
                       const typename types<dim>::element *leaf);

    template <int dim>
    typename types<dim>::locidx
    get_num_leafs(const typename types<dim>::forest *forest);

    template <int dim>
    typename types<dim>::connectivity *
    copy_connectivity(const typename types<dim>::connectivity *connectivity)
    {
      // With t8code, the coarse mesh (cmesh) is owned by the forest and
      // shared by its copies (see copy_forest()); the triangulation does not
      // store a separate connectivity.
      Assert(connectivity == nullptr, ExcNotImplemented());
      return const_cast<typename types<dim>::connectivity *>(connectivity);
    };

    template <int dim>
    void
    init_coarse_element(const typename types<dim>::forest *forest,
                        typename types<dim>::eclass        eclass,
                        typename types<dim>::element      *element);
  } // namespace t8code
} // namespace internal

#endif // DEAL_II_WITH_T8CODE

DEAL_II_NAMESPACE_CLOSE

#endif // dealii_t8code_wrappers_h
