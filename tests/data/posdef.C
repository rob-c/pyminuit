// Minuit2's MnPosDef over 24 symmetric matrices, most of them not positive definite.
#include "Minuit2/MnPosDef.h"
#include "Minuit2/MinimumError.h"
#include "Minuit2/MnMachinePrecision.h"
using namespace ROOT::Minuit2;
void posdef()
{
   TRandom3 random(5);
   for (int k = 0; k < 24; k++) {
      const int n = 2 + k % 4;
      MnAlgebraicSymMatrix m(n);
      printf("in");
      for (int i = 0; i < n; i++)
         for (int j = 0; j <= i; j++) {
            m(i, j) = i == j ? random.Uniform(k % 3 ? 0.5 : -0.5, 3) : random.Uniform(-1.5, 1.5);
            printf(" %.17g", m(i, j));
         }
      MinimumError found = MnPosDef()(MinimumError(m, 0.25), MnMachinePrecision());
      printf("\nout %d %.17g", int(found.IsMadePosDef()), found.Dcovar());
      for (int i = 0; i < n; i++)
         for (int j = 0; j <= i; j++) printf(" %.17g", found.InvHessian()(i, j));
      printf("\n");
   }
}
