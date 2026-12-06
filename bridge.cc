/*
    bridge.cc

    Python <--> C++ bridge. This enables communication between the
    autoencoders and the nodes, all bundled inside the ns-3 scenario.
*/

#include "types.h"

#include <ns3/ns3-ai-ntn-module.h>
#include <cstdint>
#include <pybind11/detail/common.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace {
    template<typename StructT>
    py::list GetLatent(const StructT& s) {
        py::list out;
        for (uint32_t i = 0; i < LATENT_DIM; ++i) {
            out.append(s.latent[i]);
        }
        return out;
    }

    template<typename StructT>
    void SetLatent(StructT& s, const py::sequence& vals) {
        if (py::len(vals) != LATENT_DIM) {
            throw py::value_error("Expected latent list of length LATENT_DIM");
        }
        for (uint32_t i = 0; i < LATENT_DIM; ++i) {
            s.latent[i] = vals[i].cast<float>();
        }
    }
} // namespace

PYBIND11_MODULE(semcom_bridge, m) {
    // Expose the structs as Python classes
    // -- EnvStruct
    py::class_<EnvStruct>(m, "PyEnvStruct")
        .def(py::init<>())
        .def_readwrite("step", &EnvStruct::step)
        .def_readwrite("sat_index", &EnvStruct::sat_index)
        .def_readwrite("delay_ms", &EnvStruct::delay_ms)
        .def_readwrite("snr_db", &EnvStruct::snr_db)
        .def("get_latent", &GetLatent<EnvStruct>);
    // -- ActStruct
    py::class_<ActStruct>(m, "PyActStruct")
        .def(py::init<>())
        .def("get_latent", &GetLatent<ActStruct>)
        .def("set_latent", &SetLatent<ActStruct>)
        .def_readwrite("recon_loss", &ActStruct::recon_loss)
        .def_readwrite("valid", &ActStruct::valid);

    // Expose the NS3-AI-NTN message interface
    py::class_<ns3::Ns3AiMsgInterfaceImpl<EnvStruct, ActStruct>>(m, "Ns3AiMsgInterfaceImpl")
        .def(py::init<bool,
                bool,
                bool,
                uint32_t,
                const char*,
                const char*,
                const char*,
                const char*>())
        .def("PyRecvBegin", &ns3::Ns3AiMsgInterfaceImpl<EnvStruct, ActStruct>::PyRecvBegin)
        .def("PyRecvEnd", &ns3::Ns3AiMsgInterfaceImpl<EnvStruct, ActStruct>::PyRecvEnd)
        .def("PySendBegin", &ns3::Ns3AiMsgInterfaceImpl<EnvStruct, ActStruct>::PySendBegin)
        .def("PySendEnd", &ns3::Ns3AiMsgInterfaceImpl<EnvStruct, ActStruct>::PySendEnd)
        .def("PyGetFinished", &ns3::Ns3AiMsgInterfaceImpl<EnvStruct, ActStruct>::PyGetFinished)
        .def("GetCpp2PyStruct",
             &ns3::Ns3AiMsgInterfaceImpl<EnvStruct, ActStruct>::GetCpp2PyStruct,
             py::return_value_policy::reference)
        .def("GetPy2CppStruct",
             &ns3::Ns3AiMsgInterfaceImpl<EnvStruct, ActStruct>::GetPy2CppStruct,
             py::return_value_policy::reference);
} // PYBIND_MODULE