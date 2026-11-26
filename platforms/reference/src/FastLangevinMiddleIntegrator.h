#ifndef FASTGB_FASTLANGEVINMIDDLEINTEGRATOR_H_
#define FASTGB_FASTLANGEVINMIDDLEINTEGRATOR_H_

// LangevinMiddleIntegrator (XML type FastLangevinMiddleIntegrator) whose step(n) runs n steps in one C++ call on
// Reference/CPU, calling the FastGB force impls directly when every force allows it. The update is LangevinCore's.
#include "LangevinCore.h"
#include "openmm/LangevinMiddleIntegrator.h"

namespace FastGB {

class FastLangevinMiddleIntegrator : public OpenMM::LangevinMiddleIntegrator {
public:
    explicit FastLangevinMiddleIntegrator(const OpenMM::LangevinMiddleIntegrator& stock)
        : OpenMM::LangevinMiddleIntegrator(stock) {}
    void step(int steps) override;

protected:
    void initialize(OpenMM::ContextImpl& context) override;
    void loadCheckpoint(std::istream& stream) override;

private:
    LangevinCore core;
    bool fused = false;
    bool checked = false;  // a stock force evaluation ran in this Context (it throws if positions were never set)
    int cmFrequency = 0;   // the CMMotionRemover's (0: none); -1: more than one, so CM motion stays with OpenMM
};

} // namespace FastGB

#endif
