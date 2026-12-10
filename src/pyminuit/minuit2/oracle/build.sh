#!/bin/sh
# Build the standalone Minuit2 oracle: upstream Minuit2 compiled on its own, no ROOT linked.
#
# The sources come from ROOT's own tree; `math/minuit2` ships StandAlone.cmake, but that export
# step wants headers from ~8 other ROOT modules, so this builds the translation units directly
# instead. Only two things are needed from outside: `ROOT/RSpan.hxx` and `Math/Util.h`, and the
# latter is stubbed here because the one function Minuit2 uses from it is a timing scope.
#
#   $ ROOTSRC=~/src/.xrdroot-scratch/rootsrc sh build.sh
#   $ ./minuit2-oracle line
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=${ROOTSRC:?set ROOTSRC to a ROOT source checkout that has math/minuit2 and math/mathcore}
minuit2=$root/math/minuit2
sources=$(ls "$minuit2"/src/*.cxx | grep -vE 'Fumili|Minuit2Minimizer|MnFumiliMinimize|TMinuit2TraceObject|NumericalDerivator')
# MnPlot and MnPrint are needed by the contour printing; the Fumili family and the ROOT
# `Minimizer` adapter are not, and they are the only translations units that need ROOT itself.
sources="$sources $minuit2/src/MnPrint.cxx $minuit2/src/MnPlot.cxx"
clang++ -std=c++17 -O2 -o "$here/minuit2-oracle" \
  -I "$here/stubs" -I "$minuit2/inc" -I "$root/math/mathcore/inc" -I "$root/core/foundation/inc" \
  "$here/oracle.cxx" $sources
echo "built $here/minuit2-oracle"
