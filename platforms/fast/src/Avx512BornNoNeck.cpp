// The Born passes for the no-neck models (obc2.xml, GBSAOBCForce), compiled as their own translation unit: GCC's
// inlining budget is per unit, so the GBneck2-family code generated from Avx512Born.cpp stays as it was.
#define FASTGB_BORN_MODELS(PER, CUT) INSTANTIATE_MODEL(PER, CUT, false, false) INSTANTIATE_MODEL(PER, CUT, false, true)
#define FASTGB_BORN_NECK false
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wsubobject-linkage"  // its lambdas capture internal-linkage types, as intended
#endif
#include "Avx512Born.cpp"
