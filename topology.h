/*
    topology.h

    UE and LEO satellite declarations
*/

#ifndef TOPOLOGY_H
#define TOPOLOGY_H

#include "ns3/ntn-geocentric-mobility-adapter.h"
#include "ns3/orbital-elements.h"
#include "ns3/sgp4-mobility-model.h"
#include "ns3/simulator.h"
#include "ns3/walker-constellation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

struct StepLink {
    int32_t sat_index{-1};
    double delay_ms{0.0};
    double snr_db{-100.0};
    bool packet_lost{false};
};

class NtnTopology {
    public:
        void Build(double altKm = 550.0, double inclinationDeg = 53.0, double minElevationDeg = 25.0) {
            m_minElevDeg = minElevationDeg;
            
            // UEs
            m_ue1 = ns3::ntncon::NtnGeocentricMobilityAdapter::GeodeticToEcef(
                ns3::Vector(40.6405, -8.6538, 30.0)
            );
            m_ue2 = ns3::ntncon::NtnGeocentricMobilityAdapter::GeodeticToEcef(
                ns3::Vector(38.7223, -9.1393, 80.0)
            );

            // LEO satellite constellation
            ns3::ntncon::WalkerConfig w;
            w.num_planes = 24;
            w.total_sats = 24 * 22;
            w.altitude_km = altKm;
            w.inclination_deg = inclinationDeg;
            w.epoch_unix_s = 1735689600.0;

            m_sats.clear();
            for(const auto& elem : ns3::ntncon::WalkerConstellation::BuildDelta(w)) {
                auto sat = ns3::CreateObject<ns3::ntncon::Sgp4MobilityModel>();
                sat->SetElementsSgp4(elem);
                m_sats.push_back(sat);
            }
        } // Build

        StepLink EvaluateAt(double tSec) const {
            StepLink out;
            int32_t bestIndex = -1;
            double bestJointElev = m_minElevDeg;
            ns3::Vector bestPos;

            for (uint32_t i = 0; i < m_sats.size(); i++) {
                ns3::Vector pos;
                ns3::Vector vel;
                m_sats[i]->GetEcefStateAt(ns3::Seconds(tSec), pos, vel);
                double e1 = ElevationDeg(m_ue1, pos);
                double e2 = ElevationDeg(m_ue2, pos);
                double joint = std::min(e1, e2);
                if (joint >= bestJointElev) {
                    bestJointElev = joint;
                    bestIndex = static_cast<int32_t>(i);
                    bestPos = pos;
                }
            }

            // Assemble payload
            // -- Satellite Index
            out.sat_index = bestIndex;
            if (bestIndex < 0)
                return out;
            // -- Delay (ms)
            constexpr double cMps = 299792458.0;
            const double d1 = ns3::CalculateDistance(m_ue1, bestPos);
            const double d2 = ns3::CalculateDistance(bestPos, m_ue2);
            const double twoHopMeters = std::max(d1 + d2, 1.0);
            out.delay_ms = (twoHopMeters / cMps) * 1000.0;

            // -- SNR (dB)
            // --> Realistic Ka-band (20 GHz) link budget with elevation & shadowing degradation
            constexpr double fcHz = 20.0e9;
            constexpr double txEirpDbw = 34.0;
            constexpr double rxGainDbi = 30.0;
            constexpr double boltzmannDbwPerHz = -228.6;
            constexpr double bwHz = 20.0e6;
            constexpr double noiseFigureDb = 4.5;
            const double fsplDb = 20.0 * std::log10(twoHopMeters)
                                + 20.0 * std::log10(fcHz)
                                + 20.0 * std::log10(4.0 * M_PI / cMps);
            // --> Elevation-dependent atmospheric attenuation + log-normal shadowing + fading
            const double elevRad = std::clamp(bestJointElev, 5.0, 90.0) * M_PI / 180.0;
            const double atmLossDb = 0.5 / std::sin(elevRad);
            const double shadowSigmaDb = (bestJointElev < 35.0) ? 2.5 : 1.0;
            std::normal_distribution<double> shadowDist(0.0, shadowSigmaDb);
            const double shadowDb = shadowDist(m_rng);
            const double fadingDb = 1.2 * std::sin(tSec * 0.8 + static_cast<double>(bestIndex));
            const double noisePowerDbw = boltzmannDbwPerHz
                                    + 10.0 * std::log10(bwHz)
                                    + noiseFigureDb;
            const double rxPowerDbw = txEirpDbw + rxGainDbi - fsplDb - atmLossDb + shadowDb + fadingDb;
            out.snr_db = rxPowerDbw - noisePowerDbw;

            // -- Packet loss (increases sharply as SNR drops below ~7 dB)
            const double lossProb = std::clamp(
                0.05 + 0.75 / (1.0 + std::exp((out.snr_db - 7.0) / 2.0)),
                0.0,
                0.95
            );
            std::uniform_real_distribution<double> uniDist(0.0, 1.0);
            out.packet_lost = (uniDist(m_rng) < lossProb);

            return out;

            
        } // StepLink
    
    private:
        static double ElevationDeg(const ns3::Vector& ground, const ns3::Vector& sat) {
            const ns3::Vector lla =
                ns3::ntncon::NtnGeocentricMobilityAdapter::EcefToGeodetic(ground);
            const double latRad = lla.x * M_PI / 180.0;
            const double lonRad = lla.y * M_PI / 180.0;
            const ns3::Vector up(std::cos(latRad) * std::cos(lonRad),
                                 std::cos(latRad) * std::sin(lonRad),
                                 std::sin(latRad));
            const ns3::Vector diff(sat.x - ground.x, sat.y - ground.y, sat.z - ground.z);
            const double range =
                std::sqrt(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z);
            if (range == 0.0) {
                return 0.0;
            }
            const double sinElev =
                (diff.x * up.x + diff.y * up.y + diff.z * up.z) / range;
            return std::asin(std::clamp(sinElev, -1.0, 1.0)) * 180.0 / M_PI;
            return 0.0;
        }

        double m_minElevDeg{25.0};
        ns3::Vector m_ue1;
        ns3::Vector m_ue2;
        std::vector<ns3::Ptr<ns3::ntncon::Sgp4MobilityModel>> m_sats;
        mutable std::mt19937 m_rng{42u};

}; // NtnTopology

#endif