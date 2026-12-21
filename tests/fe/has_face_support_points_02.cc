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


// Check FiniteElement::has_face_support_points() for FE_SimplexDGP, which has
// no DoFs on faces and does not fill the unit face support points at all.

#include <deal.II/fe/fe_simplex_p.h>

#include "../tests.h"


template <int dim>
void
test(const FiniteElement<dim> &fe)
{
  deallog << fe.get_name() << ':';
  for (unsigned int f = 0; f < fe.reference_cell().n_faces(); ++f)
    deallog << ' ' << fe.has_face_support_points(f);
  deallog << std::endl;
}



int
main()
{
  initlog();

  test(FE_SimplexDGP<2>(1));
  test(FE_SimplexDGP<2>(2));
  test(FE_SimplexDGP<3>(1));
  test(FE_SimplexDGP<3>(2));
  test(FE_SimplexP<2>(1));
  test(FE_SimplexP<3>(2));
}
