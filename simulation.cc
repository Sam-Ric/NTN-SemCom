/*
    simulation.cc

    Scenario orchestration script.
*/

#include "types.h"
#include "topology.h"

#include "ns3/core-module.h"
#include <ns3/ns3-ai-ntn-module.h>

#include <cstdint>
#include <iostream>

using namespace ns3;

namespace {
    void Exchange(
        Ns3AiMsgInterfaceImpl<EnvStruct, ActStruct>* msg,
        uint32_t step,
        const StepLink& link
    ) {
        // Send data
        msg->CppSendBegin();
        auto* out = msg->GetCpp2PyStruct();
        out->step = step;
        out->sat_index = link.sat_index;
        out->delay_ms = link.delay_ms;
        out->snr_db = link.snr_db;
        for (uint32_t i = 0; i < LATENT_DIM; i++)
            out->latent[i] = static_cast<float>(step) + 0.1f * static_cast<float>(i);
        msg->CppSendEnd();

        // Receive data
        msg->CppRecvBegin();
        const auto* in = msg->GetPy2CppStruct();
        if (!link.packet_lost && in->valid == 1) {
            std::cout << "step=" << step
                      << " sat=" << link.sat_index
                      << " delay_ms=" << link.delay_ms
                      << " snr_db=" << link.snr_db
                      << " val=" << (in->latent[0] + in->recon_loss)
                      << std::endl;
        } else {
            std::cout << "step=" << step
                      << " sat=" << link.sat_index
                      << " delay_ms=" << link.delay_ms
                      << " snr_db=" << link.snr_db
                      << " [PKT_LOST]"
                      << std::endl;
        }
        msg->CppRecvEnd();
    }
} // namespace

int main(int argc, char* argv[]) {
    // Define the simulation's parameters
    uint32_t steps = 30;
    double dtS = 1.0;
    double altKm = 550.0;
    double minElevDeg = 25.0;

    // Set the command line arguments
    CommandLine cmd(__FILE__);
    cmd.AddValue("steps", "number of discrete steps", steps);
    cmd.AddValue("dtS", "step interval in seconds", dtS);
    cmd.AddValue("altKm", "Walker shell altitude in km", altKm);
    cmd.AddValue("minElevDeg", "minimum joint elevation in deg", minElevDeg);
    cmd.Parse(argc, argv);

    // Create the topology
    NtnTopology topology;
    topology.Build(altKm, 53.0, minElevDeg);

    // Set up the bridge interface
    auto interface = Ns3AiMsgInterface::Get();
    interface->SetIsMemoryCreator(false);
    interface->SetUseVector(false);
    interface->SetHandleFinish(true);
    auto msgInterface = interface->GetInterface<EnvStruct, ActStruct>();

    // Simulation scheduling
    for (uint32_t i = 0; i < steps; ++i) {
        StepLink link = topology.EvaluateAt(i * dtS);
        Simulator::Schedule(Seconds(i * dtS), &Exchange, msgInterface, i, link);
    }
    Simulator::Stop(Seconds(steps * dtS));
    Simulator::Run();
    Simulator::Destroy();

    return 0;
} // main