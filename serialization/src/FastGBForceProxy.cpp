// XML serialization of FastGBForce. fastgb.convert() writes this format from Python (no SWIG needed).
#include "FastBondedForce.h"
#include "FastGBForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/serialization/SerializationNode.h"
#include "openmm/serialization/SerializationProxy.h"
#include <typeinfo>

using namespace FastGB;
using namespace OpenMM;
using namespace std;

namespace {

class FastGBForceProxy : public SerializationProxy {
public:
    FastGBForceProxy() : SerializationProxy("FastGBForce") {}

    void serialize(const void* object, SerializationNode& node) const override {
        const FastGBForce& force = *reinterpret_cast<const FastGBForce*>(object);
        node.setIntProperty("version", force.hasModelParameter("gbsaobc") ? 3 : 2);  // 3: may carry gbsaobc
        node.setIntProperty("forceGroup", force.getForceGroup());
        node.setStringProperty("name", force.getName());
        node.setIntProperty("method", (int) force.getNonbondedMethod());
        node.setDoubleProperty("cutoff", force.getCutoffDistance());
        node.setStringProperty("impl", force.getImplementation());
        SerializationNode& model = node.createChildNode("Model");
        for (auto& kv : force.getModelParameters())
            model.setDoubleProperty(kv.first, kv.second);
        int n;
        vector<double> m0, d0;
        force.getNeckTables(n, m0, d0);
        SerializationNode& neck = node.createChildNode("Neck").setIntProperty("n", n);
        for (int i = 0; i < n * n; i++)
            neck.createChildNode("E").setDoubleProperty("m0", m0[i]).setDoubleProperty("d0", d0[i]);
        if (force.hasNonbonded()) {
            SerializationNode& nbp = node.createChildNode("NBParticles");
            for (int i = 0; i < force.getNumNonbondedParticles(); i++) {
                double q, sig, eps;
                force.getNonbondedParticleParameters(i, q, sig, eps);
                nbp.createChildNode("P").setDoubleProperty("q", q).setDoubleProperty("sig", sig).setDoubleProperty("eps", eps);
            }
            SerializationNode& exc = node.createChildNode("Exceptions");
            for (int i = 0; i < force.getNumExceptions(); i++) {
                int p1, p2;
                double q, sig, eps;
                force.getExceptionParameters(i, p1, p2, q, sig, eps);
                exc.createChildNode("E").setIntProperty("p1", p1).setIntProperty("p2", p2).setDoubleProperty("q", q)
                    .setDoubleProperty("sig", sig).setDoubleProperty("eps", eps);
            }
        }
        SerializationNode& particles = node.createChildNode("Particles");
        for (int i = 0; i < force.getNumParticles(); i++) {
            double q, orr, sr, a, b, g;
            int ri;
            force.getParticleParameters(i, q, orr, sr, a, b, g, ri);
            particles.createChildNode("P").setDoubleProperty("q", q).setDoubleProperty("or", orr)
                .setDoubleProperty("sr", sr).setDoubleProperty("a", a).setDoubleProperty("b", b)
                .setDoubleProperty("g", g).setIntProperty("ri", ri);
        }
    }

    void* deserialize(const SerializationNode& node) const override {
        const int version = node.getIntProperty("version");
        if (version < 1 || version > 3)
            throw OpenMMException("Unsupported version number for FastGBForce");
        FastGBForce* force = new FastGBForce();
        try {
            force->setForceGroup(node.getIntProperty("forceGroup", 0));
            force->setName(node.getStringProperty("name", "FastGBForce"));
            force->setNonbondedMethod((FastGBForce::NonbondedMethod) node.getIntProperty("method"));
            force->setCutoffDistance(node.getDoubleProperty("cutoff"));
            force->setImplementation(node.getStringProperty("impl", "fast"));
            for (auto& kv : node.getChildNode("Model").getProperties())
                force->setModelParameter(kv.first, node.getChildNode("Model").getDoubleProperty(kv.first));
            const SerializationNode& neck = node.getChildNode("Neck");
            vector<double> m0, d0;
            for (auto& e : neck.getChildren()) {
                m0.push_back(e.getDoubleProperty("m0"));
                d0.push_back(e.getDoubleProperty("d0"));
            }
            force->setNeckTables(neck.getIntProperty("n"), m0, d0);
            for (auto& child : node.getChildren()) {
                if (child.getName() == "NBParticles")
                    for (auto& p : child.getChildren())
                        force->addNonbondedParticle(p.getDoubleProperty("q"), p.getDoubleProperty("sig"), p.getDoubleProperty("eps"));
                else if (child.getName() == "Exceptions")
                    for (auto& e : child.getChildren())
                        force->addException(e.getIntProperty("p1"), e.getIntProperty("p2"), e.getDoubleProperty("q"),
                                            e.getDoubleProperty("sig"), e.getDoubleProperty("eps"));
            }
            for (auto& p : node.getChildNode("Particles").getChildren())
                force->addParticle(p.getDoubleProperty("q"), p.getDoubleProperty("or"), p.getDoubleProperty("sr"),
                                   p.getDoubleProperty("a"), p.getDoubleProperty("b"), p.getDoubleProperty("g"),
                                   p.getIntProperty("ri"));
        }
        catch (...) {
            delete force;
            throw;
        }
        return force;
    }
};

class FastBondedForceProxy : public SerializationProxy {
public:
    FastBondedForceProxy() : SerializationProxy("FastBondedForce") {}
    void serialize(const void* object, SerializationNode& node) const override {
        node.setIntProperty("version", 1);
        const FastBondedForce& f = *reinterpret_cast<const FastBondedForce*>(object);
        node.setIntProperty("forceGroup", f.getForceGroup());
        node.setStringProperty("name", f.getName());
        SerializationNode& bonds = node.createChildNode("Bonds");
        for (int i = 0; i < f.getNumBonds(); i++) {
            int p1, p2;
            double l, k;
            f.getBondParameters(i, p1, p2, l, k);
            bonds.createChildNode("B").setIntProperty("p1", p1).setIntProperty("p2", p2).setDoubleProperty("d", l).setDoubleProperty("k", k);
        }
        SerializationNode& angles = node.createChildNode("Angles");
        for (int i = 0; i < f.getNumAngles(); i++) {
            int p1, p2, p3;
            double a, k;
            f.getAngleParameters(i, p1, p2, p3, a, k);
            angles.createChildNode("A").setIntProperty("p1", p1).setIntProperty("p2", p2).setIntProperty("p3", p3)
                .setDoubleProperty("a", a).setDoubleProperty("k", k);
        }
        SerializationNode& tors = node.createChildNode("Torsions");
        for (int i = 0; i < f.getNumTorsions(); i++) {
            int p1, p2, p3, p4, n;
            double ph, k;
            f.getTorsionParameters(i, p1, p2, p3, p4, n, ph, k);
            tors.createChildNode("T").setIntProperty("p1", p1).setIntProperty("p2", p2).setIntProperty("p3", p3)
                .setIntProperty("p4", p4).setIntProperty("n", n).setDoubleProperty("ph", ph).setDoubleProperty("k", k);
        }
    }
    void* deserialize(const SerializationNode& node) const override {
        if (node.getIntProperty("version") != 1)
            throw OpenMMException("Unsupported version number for FastBondedForce");
        FastBondedForce* f = new FastBondedForce();
        try {
            f->setForceGroup(node.getIntProperty("forceGroup", 0));
            f->setName(node.getStringProperty("name", "FastBondedForce"));
            for (auto& b : node.getChildNode("Bonds").getChildren())
                f->addBond(b.getIntProperty("p1"), b.getIntProperty("p2"), b.getDoubleProperty("d"), b.getDoubleProperty("k"));
            for (auto& a : node.getChildNode("Angles").getChildren())
                f->addAngle(a.getIntProperty("p1"), a.getIntProperty("p2"), a.getIntProperty("p3"), a.getDoubleProperty("a"),
                            a.getDoubleProperty("k"));
            for (auto& t : node.getChildNode("Torsions").getChildren())
                f->addTorsion(t.getIntProperty("p1"), t.getIntProperty("p2"), t.getIntProperty("p3"), t.getIntProperty("p4"),
                              t.getIntProperty("n"), t.getDoubleProperty("ph"), t.getDoubleProperty("k"));
        }
        catch (...) {
            delete f;
            throw;
        }
        return f;
    }
};

} // namespace

extern "C" void __attribute__((constructor)) registerFastGBSerializationProxies();

extern "C" OPENMM_EXPORT void registerFastGBSerializationProxies() {
    SerializationProxy::registerProxy(typeid(FastGBForce), new FastGBForceProxy());
    SerializationProxy::registerProxy(typeid(FastBondedForce), new FastBondedForceProxy());
}
