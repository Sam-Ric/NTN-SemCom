/*
    topology.h

    UE + LEO constellation model. For a given simulation time it returns the
    state of the two-hop path UE1 -> SAT -> UE2: serving satellite, and for each
    hop the delay, SNR and packet-loss probability.
*/

#ifndef TOPOLOGY_H
#define TOPOLOGY_H

#include "ns3/double.h"
#include "ns3/vector.h"
#include "ns3/random-walk-2d-mobility-model.h"
#include "ns3/ntn-geocentric-mobility-adapter.h"
#include "ns3/orbital-elements.h"
#include "ns3/sgp4-mobility-model.h"
#include "ns3/simulator.h"
#include "ns3/walker-constellation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct HopLink {
    double delay_ms{0.0};
    double snr_db{-100.0};
    double loss_prob{1.0};
}; // HopLink

struct PathState {
int32_t sat_index{-1};                              // -1 = outage | 0+ = serving satellite index
    bool handover{false};                           // serving satellite changed
    double joint_elev_deg{0.0};                     // min(elevation at UE1, elevation at UE2)
    ns3::Vector sat_ecef{0.0, 0.0, 0.0};    // satellite coordinates
    HopLink up;                                     // UE1 -> SAT
    HopLink down;                                   // SAT -> UE2
}; // PathState

class NtnTopology {
    public:
        // Loss curve: loss(snr) = floor + (1 - floor) / (1 + exp((snr - center) / slope))
        double lossFloor{0.01};
        double lossCenterDb{6.0};
        double lossSlopeDb{1.5};
        // Shadowing correlation
        double shadowCorr{0.9};

        ns3::Vector GetUe1Ecef() const {
            return m_ue1; 
        } // GetUe1Ecef

        ns3::Vector GetUe2Ecef() const {
            return m_ue2;
        } // GetUe2Ecef

        uint32_t NumSatellites() const {
            return static_cast<uint32_t>(m_sats.size());
        } // NumSatellites

        bool GetSatEcefAt(uint32_t satIdx, double tSec, ns3::Vector& outPos) const {
            if (satIdx >= m_sats.size() || !m_sats[satIdx]) {
                return false;
            }
            ns3::Vector vel;
            m_sats[satIdx]->GetEcefStateAt(ns3::Seconds(tSec), outPos, vel);
            return std::isfinite(outPos.x) && std::isfinite(outPos.y) &&
                std::isfinite(outPos.z) && outPos.GetLength() > 1e6;
        } // GetSatEcefAt

        void Build(double altKm = 550.0, double inclinationDeg = 53.0, double minElevationDeg = 25.0) {
            m_minElevDeg = minElevationDeg;
            m_serving = -1;
            m_shadow[0] = m_shadow[1] = 0.0;
            
            // UEs
            m_ue1 = ns3::ntncon::NtnGeocentricMobilityAdapter::GeodeticToEcef(
                ns3::Vector(41.1579, -8.6291, 100.0)
            );
            m_ue2 = ns3::ntncon::NtnGeocentricMobilityAdapter::GeodeticToEcef(
                ns3::Vector(48.8566, 2.3522, 65.0)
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

            // Randomness
            m_normal = ns3::CreateObject<ns3::NormalRandomVariable>();
            m_normal->SetAttribute("Mean", ns3::DoubleValue(0.0));
            m_normal->SetAttribute("Variance", ns3::DoubleValue(1.0));
        } // Build

        PathState EvaluateAt(double tSec) {
            PathState out;
            ns3::Vector pos;
            int32_t chosen = -1;
            double chosenElev = 0.0;
 
            // 1) Sticky: keep the serving satellite while it is still usable
            if (m_serving >= 0) {
                ns3::Vector vel;
                m_sats[m_serving]->GetEcefStateAt(ns3::Seconds(tSec), pos, vel);
                const double joint = std::min(ElevationDeg(m_ue1, pos), ElevationDeg(m_ue2, pos));
                if (joint >= m_minElevDeg) {
                    chosen = m_serving;
                    chosenElev = joint;
                }
            }
 
            // 2) Otherwise pick the satellite with the best joint elevation
            if (chosen < 0) {
                double best = m_minElevDeg;
                ns3::Vector bestPos;
                for (uint32_t i = 0; i < m_sats.size(); i++) {
                    ns3::Vector p;
                    ns3::Vector v;
                    m_sats[i]->GetEcefStateAt(ns3::Seconds(tSec), p, v);
                    const double joint = std::min(ElevationDeg(m_ue1, p), ElevationDeg(m_ue2, p));
                    if (joint >= best) {
                        best = joint;
                        chosen = static_cast<int32_t>(i);
                        bestPos = p;
                    }
                }
                if (chosen >= 0) {
                    chosenElev = best;
                    pos = bestPos;
                }
                out.sat_ecef = pos;
            }
 
            out.handover = (chosen >= 0 && m_serving >= 0 && chosen != m_serving);
            out.sat_index = chosen;
            m_serving = chosen;
            if (chosen < 0) {
                return out;  // outage
            }
 
            out.joint_elev_deg = chosenElev;
            out.up = ComputeHop(ns3::CalculateDistance(m_ue1, pos),
                                ElevationDeg(m_ue1, pos), tSec, chosen, 0);
            out.down = ComputeHop(ns3::CalculateDistance(pos, m_ue2),
                                  ElevationDeg(m_ue2, pos), tSec, chosen, 1);
            return out;
        } // EvaluateAt
    
    private:
        double LossFromSnr(double snrDb) const {
            const double p = lossFloor + (1.0 - lossFloor) / (1.0 + std::exp((snrDb - lossCenterDb) / lossSlopeDb));
            return std::clamp(p, 0.0, 1.0);
        } // LossFromSnr

        HopLink ComputeHop(double distM, double elevDeg, double tSec, int32_t satIndex, int hop) {
            constexpr double cMps = 299792458.0;
            constexpr double fcHz = 20.0e9;
            constexpr double txEirpDbw = 34.0;
            constexpr double rxGainDbi = 30.0;
            constexpr double boltzmannDbwPerKPerHz = -228.6;  // dBW / (K * Hz)
            constexpr double systemRefTempK = 290.0;
            constexpr double bwHz = 20.0e6;
            constexpr double noiseFigureDb = 4.5;
 
            HopLink h;
            distM = std::max(distM, 1.0);
            h.delay_ms = (distM / cMps) * 1000.0;
 
            const double fsplDb = 20.0 * std::log10(distM)
                                + 20.0 * std::log10(fcHz)
                                + 20.0 * std::log10(4.0 * M_PI / cMps);
            const double elevRad = std::clamp(elevDeg, 5.0, 90.0) * M_PI / 180.0;
            const double atmLossDb = 0.5 / std::sin(elevRad);
 
            // Correlated log-normal shadowing (stronger at low elevation)
            const double sigmaDb = (elevDeg < 35.0) ? 2.5 : 1.0;
            m_shadow[hop] = shadowCorr * m_shadow[hop]
                          + std::sqrt(1.0 - shadowCorr * shadowCorr) * sigmaDb * m_normal->GetValue();
            const double fadingDb = 1.2 * std::sin(tSec * 0.8 + static_cast<double>(satIndex) + 1.7 * hop);
 
            // Noise power includes the thermal temperature term 10*log10(T0)
            const double noisePowerDbw = boltzmannDbwPerKPerHz
                                       + 10.0 * std::log10(systemRefTempK)
                                       + 10.0 * std::log10(bwHz)
                                       + noiseFigureDb;
            const double rxPowerDbw = txEirpDbw + rxGainDbi - fsplDb - atmLossDb
                                    + m_shadow[hop] + fadingDb;
 
            h.snr_db = rxPowerDbw - noisePowerDbw;
            h.loss_prob = LossFromSnr(h.snr_db);
            return h;
        } // ComputeHop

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
        } // ElevationDeg

        double m_minElevDeg{25.0};
        int32_t m_serving{-1};
        double m_shadow[2]{0.0, 0.0};
        ns3::Vector m_ue1;
        ns3::Vector m_ue2;
        std::vector<ns3::Ptr<ns3::ntncon::Sgp4MobilityModel>> m_sats;
        ns3::Ptr<ns3::NormalRandomVariable> m_normal;

}; // NtnTopology

#endif