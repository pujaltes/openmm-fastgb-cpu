#ifndef FASTGB_BONDEDKERNEL_H_
#define FASTGB_BONDEDKERNEL_H_
#include "openmm/KernelImpl.h"
#include <string>
namespace FastGB {
OpenMM::KernelImpl* createBondedKernel(std::string name, const OpenMM::Platform& platform);
}
#endif
