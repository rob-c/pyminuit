// A Minuit2 oracle: the same problems the Python side fits, run through upstream Minuit2
// compiled on its own - no ROOT, no cppyy - and printed at full precision.
#include "Minuit2/FCNBase.h"
#include "Minuit2/FunctionMinimum.h"
#include "Minuit2/MnHesse.h"
#include "Minuit2/MnMigrad.h"
#include "Minuit2/MnMinos.h"
#include "Minuit2/MnUserCovariance.h"
#include "Minuit2/MnUserParameterState.h"
#include "Minuit2/MnUserParameters.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using ROOT::Minuit2::FCNBase;

struct Line : FCNBase {
   double operator()(const std::vector<double> &values) const override {
      static const double x[] = {0.0, 1.0, 2.0, 3.0, 4.0};
      static const double y[] = {1.1, 2.9, 5.2, 6.8, 9.1};
      double total = 0.0;
      for (int i = 0; i < 5; ++i) {
         const double residual = values[0] + values[1] * x[i] - y[i];
         total += residual * residual;
      }
      return total;
   }
   double Up() const override { return 1.0; }
};

struct Expo : FCNBase {
   double operator()(const std::vector<double> &values) const override {
      static const double x[] = {0.0, 1.0, 2.0, 3.0, 4.0};
      static const double y[] = {2.0, 1.35, 0.92, 0.62, 0.42};
      double total = 0.0;
      for (int i = 0; i < 5; ++i) {
         const double residual = values[0] * std::exp(-values[1] * x[i]) - y[i];
         total += residual * residual;
      }
      return total;
   }
   double Up() const override { return 1.0; }
};

struct Gauss : FCNBase {
   double operator()(const std::vector<double> &values) const override {
      static const double x[] = {-2.0, -1.0, 0.0, 1.0, 2.0};
      static const double y[] = {0.1, 0.6, 2.0, 0.6, 0.1};
      double total = 0.0;
      for (int i = 0; i < 5; ++i) {
         const double z = (x[i] - values[1]) / values[2];
         const double residual = values[0] * std::exp(-0.5 * z * z) - y[i];
         total += residual * residual;
      }
      return total;
   }
   double Up() const override { return 1.0; }
};

struct Rosenbrock : FCNBase {
   double operator()(const std::vector<double> &values) const override {
      const double x = values[0], y = values[1];
      return (1 - x) * (1 - x) + 100 * (y - x * x) * (y - x * x);
   }
   double Up() const override { return 1.0; }
};

void report(const char *name, const ROOT::Minuit2::FunctionMinimum &minimum)
{
   const auto &state = minimum.UserState();
   printf("%-10s valid %d fval %.17g edm %.3g\n", name, int(minimum.IsValid()), minimum.Fval(),
          minimum.Edm());
   for (unsigned int i = 0; i < state.VariableParameters(); ++i) {
      printf("%s%u %.17g error %.17g", i ? " " : "  ", i, state.Parameter(i).Value(),
             state.Parameter(i).Error());
   }
   printf("\n  cov");
   const auto &covariance = state.Covariance();
   for (unsigned int i = 0; i < covariance.Nrow(); ++i)
      printf(" %.17g", covariance(i, i));
   printf("\n");
}

} // namespace

int main(int argc, char **argv)
{
   const std::string which = argc > 1 ? argv[1] : "line";
   ROOT::Minuit2::MnUserParameters parameters;
   FCNBase *function = nullptr;
   if (which == "line") {
      parameters.Add("a", 0.0, 1.0);
      parameters.Add("b", 0.0, 1.0);
      static Line line;
      function = &line;
   } else if (which == "expo") {
      parameters.Add("a", 2.0, 0.1);
      parameters.Add("b", 0.1, 0.1);
      static Expo expo;
      function = &expo;
   } else if (which == "gauss") {
      parameters.Add("a", 2.0, 0.1);
      parameters.Add("mu", 0.0, 0.1);
      parameters.Add("sigma", 1.0, 0.1);
      static Gauss gauss;
      function = &gauss;
   } else {
      parameters.Add("x", -1.2, 0.1);
      parameters.Add("y", 1.0, 0.1);
      static Rosenbrock rosenbrock;
      function = &rosenbrock;
   }
   ROOT::Minuit2::MnMigrad migrad(*function, parameters, ROOT::Minuit2::MnStrategy(2));
   const auto minimum = migrad();
   report(which.c_str(), minimum);
   if (which != "rosenbrock") {
      ROOT::Minuit2::MnHesse hesse(2);
      const auto hesseState = hesse(*function, minimum.UserState(), 0);
      printf("  hesse");
      for (unsigned int i = 0; i < hesseState.VariableParameters(); ++i)
         printf(" %.17g", hesseState.Parameter(i).Error());
      printf("\n");
   }
   return 0;
}
