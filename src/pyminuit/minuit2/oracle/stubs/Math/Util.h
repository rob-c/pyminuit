#pragma once
// The one ROOT utility upstream Minuit2 uses - a timing scope it prints through - replaced for
// the standalone oracle so that Minuit2 compiles with no ROOT at all.
#include <cmath>
#include <string>
#include <utility>

namespace ROOT {
namespace Math {
namespace Util {

/// ``EvalLog``: ROOT's log that returns a floor for a non-positive argument.
inline double EvalLog(double x)
{
   return x > 0 ? std::log(x) : std::log(1e-300);
}

class TimingScope {
public:
   template <class F>
   TimingScope(F &&, std::string const &) {}
};

} // namespace Util
} // namespace Math
} // namespace ROOT
