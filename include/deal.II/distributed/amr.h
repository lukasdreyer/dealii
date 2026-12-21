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

DEAL_II_NAMESPACE_OPEN

namespace internal
{
  /**
   * The backend of parallel::distributed::Triangulation, currently the
   * wrappers of p4est. parallel::distributed::Triangulation and the classes
   * that work on its forest only use the types and functions of this
   * namespace, which work on forests of "elements" rather than p4est's
   * "quadrants", so that another backend can provide them.
   */
  namespace amr
  {
#ifdef DEAL_II_WITH_P4EST
    using namespace dealii::internal::p4est;
#endif
  } // namespace amr
} // namespace internal

DEAL_II_NAMESPACE_CLOSE


#endif // dealii_distributed_amr_h
