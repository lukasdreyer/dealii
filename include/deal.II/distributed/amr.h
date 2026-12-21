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

#ifndef dealii_distributed_amr_h
#define dealii_distributed_amr_h

#include <deal.II/base/config.h>

#ifdef DEAL_II_WITH_P4EST
#  include <deal.II/distributed/p4est_wrappers.h>
#endif // DEAL_II_WITH_P4EST
#ifdef DEAL_II_WITH_T8CODE
#  include <deal.II/distributed/t8code_wrappers.h>
#endif // DEAL_II_WITH_T8CODE

DEAL_II_NAMESPACE_OPEN

namespace internal
{
  /**
   * The backend of parallel::distributed::Triangulation: the wrappers of
   * t8code if deal.II was configured with t8code, otherwise the ones of
   * p4est. Both provide the same types and functions (on forests of
   * "elements" rather than p4est's "quadrants").
   */
  namespace amr
  {
#if defined(DEAL_II_WITH_T8CODE)
    using namespace dealii::internal::t8code;
#elif defined(DEAL_II_WITH_P4EST)
    using namespace dealii::internal::p4est;
#endif
  } // namespace amr
} // namespace internal

DEAL_II_NAMESPACE_CLOSE


#endif // dealii_distributed_amr_h
