#ifndef FASTGB_FASTBONDEDFORCE_H_
#define FASTGB_FASTBONDEDFORCE_H_

// FastBondedForce: HarmonicBondForce + HarmonicAngleForce + PeriodicTorsionForce in one force, same
// formulas as OpenMM's Reference platform, double precision. Torsion terms are grouped by atom quartet so cos(phi),
// sin(phi) are computed once and every cos(n phi - delta) follows by recursion (no trig calls).
//
// It derives from HarmonicAngleForce, which stores the angles: OpenMM's constraint solver (CCMA,
// ReferenceConstraints.cpp) finds the equilibrium angles between constrained bonds by dynamic_cast to
// HarmonicAngleForce. Without them CCMA converges less tightly than for the stock System and NVE runs drift
// (about -40 kJ/mol/ns for a 16-residue peptide at 1 fs). The Python wrapper therefore shows this force as a
// HarmonicAngleForce; its createImpl() is FastBondedForce's own.
#include "openmm/HarmonicAngleForce.h"
#include <vector>

namespace FastGB {

class FastBondedForce : public OpenMM::HarmonicAngleForce {
public:
    FastBondedForce() {}
    int addBond(int p1, int p2, double length, double k);
    int addTorsion(int p1, int p2, int p3, int p4, int periodicity, double phase, double k);
    int getNumBonds() const { return (int) bonds.size(); }
    int getNumTorsions() const { return (int) torsions.size(); }
    void getBondParameters(int index, int& p1, int& p2, double& length, double& k) const;
    void getTorsionParameters(int index, int& p1, int& p2, int& p3, int& p4, int& periodicity, double& phase,
                              double& k) const;
    bool usesPeriodicBoundaryConditions() const { return false; }
    // Not supported (hides HarmonicAngleForce's, which would address the wrong ForceImpl).
    void updateParametersInContext(OpenMM::Context& context);

    struct Bond { int p1, p2; double length, k; };
    struct Angle { int p1, p2, p3; double angle, k; };
    struct Torsion { int p1, p2, p3, p4, periodicity; double phase, k; };

protected:
    OpenMM::ForceImpl* createImpl() const;

private:
    std::vector<Bond> bonds;
    std::vector<Torsion> torsions;
};

} // namespace FastGB

#endif
