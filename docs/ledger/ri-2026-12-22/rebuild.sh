#!/bin/sh
# Incremental twin of build/build.sh for the RI loop's witness step: recompiles only the sources
# named in RI_SOURCES and the suites named in RI_SUITES, with build.sh's own flags and link lines
# (the script is derived from build.sh at run time, so it cannot drift from it).
#   RI_SOURCES="compiler/frontend/topology/sema.cc" RI_SUITES="seeml_parser_test" sh rebuild.sh
# The gate of an item is always a full build/build.sh, never this.
set -e
cd "$(dirname "$0")/../../.."  # the tree's root, from out/review-2026-12-21/ri-2026-12-22
# A name build.sh does not have would rebuild nothing, silently, under "build complete", and the old
# binary would then be run as the new one: refuse it. The generated script matches names exactly, so
# these do too: a source is what a `compile` line or an Objective-C++/bench `-c` compiles (not an
# object such as sema.o), a suite is seeml_<basename> of an entry in build.sh's suite list.
for s in ${RI_SOURCES:-}; do
  grep -qE "^ *compile $s |-c $s " build/build.sh || { echo "rebuild.sh: build.sh compiles no source $s" >&2; exit 1; }
done
for t in ${RI_SUITES:-}; do
  case "$t" in
    seeml_*/*|seeml_) echo "rebuild.sh: $t is not a suite name (seeml_<basename>)" >&2; exit 1 ;;
    seeml_*) ;;
    *) echo "rebuild.sh: $t is not a suite name (seeml_<basename>)" >&2; exit 1 ;;
  esac
  grep -qE "/${t#seeml_}( |;|$)" build/build.sh || { echo "rebuild.sh: build.sh has no suite $t" >&2; exit 1; }
done
awk '
  # The two Objective-C++ compiles are direct evals: keep the object unless its source is listed.
  /^  eval "\$CXX \$FLAGS -x objective-c\+\+ -fobjc-arc -c runtime\/executor\/metal_gemm\.mm/ {
    print "  case \" $RI_SOURCES \" in *\" runtime/executor/metal_gemm.mm \"*)"; print; print "  ;; esac"; next }
  /^  eval "\$CXX \$FLAGS -x objective-c\+\+ -fobjc-arc -c runtime\/executor\/metal_backend\.mm/ {
    print "  case \" $RI_SOURCES \" in *\" runtime/executor/metal_backend.mm \"*)"; print; print "  ;; esac"; next }
  /^  eval "\$CXX \$FLAGS -c tool\/seeml_bench\.cc/ {
    print "  case \" $RI_SOURCES \" in *\" tool/seeml_bench.cc \"*)"; print; print "  ;; esac"; next }
  { print }
  /^compile\(\) \{/ {
    print "compile() { case \" $RI_SOURCES \" in *\" $1 \"*) echo \"  CXX $1\"; eval \"$CXX $FLAGS -c '"'"'$1'"'"' -o '"'"'build/$2'"'"'\";; esac; }"
  }
  /^  name="seeml_\$\(basename "\$suite"\)"/ {
    print "  case \" $RI_SUITES \" in *\" $name \"*) ;; *) continue;; esac"
  }
' build/build.sh > build/.ri_rebuild.gen.sh
SEEML_BENCH=1 SEEML_ACCELERATE=1 RI_SOURCES="${RI_SOURCES:-}" RI_SUITES="${RI_SUITES:-}" sh build/.ri_rebuild.gen.sh
