// XML proxy for FastLangevinMiddleIntegrator: the stock LangevinMiddleIntegrator format under its own type name.
#include "FastLangevinMiddleIntegrator.h"
#include "openmm/serialization/SerializationNode.h"
#include "openmm/serialization/SerializationProxy.h"
#include <memory>
#include <typeinfo>

using namespace FastGB;
using namespace OpenMM;

namespace {

class FastIntegratorProxy : public SerializationProxy {
public:
    FastIntegratorProxy() : SerializationProxy("FastLangevinMiddleIntegrator") {}
    void serialize(const void* object, SerializationNode& node) const override {
        getProxy(typeid(LangevinMiddleIntegrator)).serialize(object, node);
    }
    void* deserialize(const SerializationNode& node) const override {
        std::unique_ptr<LangevinMiddleIntegrator> stock(
            static_cast<LangevinMiddleIntegrator*>(getProxy(typeid(LangevinMiddleIntegrator)).deserialize(node)));
        return new FastLangevinMiddleIntegrator(*stock);
    }
};

} // namespace

extern "C" void __attribute__((constructor)) registerFastIntegratorProxy() {
    SerializationProxy::registerProxy(typeid(FastLangevinMiddleIntegrator), new FastIntegratorProxy());
}
