/*
    bridge.cc

    Python <--> C++ bridge. Exposes the shared structs (with their
    byte payloads) and the ns3-ai message interface to Python as
    module semcom_bridge.
*/

#include "types.h"

#include <ns3/ns3-ai-ntn-module.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace {
    template<typename StructT>
    py::bytes GetPayload(const StructT& s) {
        const uint32_t n = std::min(s.len, MAX_PAYLOAD);
        return py::bytes(reinterpret_cast<const char*>(s.payload), n);
    } // GetPayload

    template<typename StructT>
    void SetPayload(StructT& s, const py::bytes& b) {
        const std::string v = static_cast<std::string>(b);
        if (v.size() > MAX_PAYLOAD) {
            throw py::value_error("payload larger than MAX_PAYLOAD");
        }
        std::memcpy(s.payload, v.data(), v.size());
        s.len = static_cast<uint32_t>(v.size());
    } // SetPayload
    
} // namespace

PYBIND11_MODULE(semcom_bridge, m) {
    // Expose the structs as Python classes
    // -- Constants
    m.attr("FRAG_BYTES") = FRAG_BYTES;
    m.attr("MAX_PAYLOAD") = MAX_PAYLOAD;
    m.attr("OP_ENCODE") = OP_ENCODE;
    m.attr("OP_DECODE") = OP_DECODE;

    // -- EnvStruct
    py::class_<EnvStruct>(m, "PyEnvStruct")
        .def(py::init<>())
        .def_readwrite("rxMask", &EnvStruct::rxMask)
        .def_readwrite("op", &EnvStruct::op)
        .def_readwrite("item", &EnvStruct::item)
        .def_readwrite("len", &EnvStruct::len)
        .def_readwrite("nFrags", &EnvStruct::nFrags)
        .def("get_payload", &GetPayload<EnvStruct>);
    // -- ActStruct
    py::class_<ActStruct>(m, "PyActStruct")
        .def(py::init<>())
        .def_readwrite("len", &ActStruct::len)
        .def_readwrite("status", &ActStruct::status)
        .def_readwrite("mse", &ActStruct::mse)
        .def_readwrite("psnr", &ActStruct::psnr)
        .def_readwrite("ssim", &ActStruct::ssim)
        .def("get_payload", &GetPayload<ActStruct>)
        .def("set_payload", &SetPayload<ActStruct>);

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
} // PYBIND11_MODULE