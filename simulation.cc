/*
    simulation.cc

    Scenario orchestration script.
*/

#include "types.h"
#include "topology.h"

#include "ns3/core-module.h"
#include "ns3/error-model.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include <ns3/ns3-ai-ntn-module.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <sys/types.h>
#include <vector>

using namespace ns3;

/* ------------------------------------------------------------------------ */
/* Fragment header (20 bytes), prepended to every fragment                  */
/* ------------------------------------------------------------------------ */
class SemHeader : public Header {
    public:
        uint32_t item{0};
        uint32_t totalBytes{0};
        uint16_t fragIdx{0};
        uint16_t nFrags{0};
        uint64_t txNs{0};

        static TypeId GetTypeId() {
            static TypeId tid = TypeId("ns3::SemHeader")
                .SetParent<Header>()
                .SetGroupName("SemCom")
                .AddConstructor<SemHeader>();
            return tid;
        } // GetTypeId

        TypeId GetInstanceTypeId() const override {
            return GetTypeId();
        } // GetInstanceTypeId

        uint32_t GetSerializedSize() const override {
            return 20;
        } // GetSerializedSize
        
        void Serialize(Buffer::Iterator s) const override {
            s.WriteHtonU32(item);
            s.WriteHtonU32(totalBytes);
            s.WriteHtonU16(fragIdx);
            s.WriteHtonU16(nFrags);
            s.WriteHtonU64(txNs);
        } // Serialize

        uint32_t Deserialize(Buffer::Iterator s) override {
            item = s.ReadNtohU32();
            totalBytes = s.ReadNtohU32();
            fragIdx = s.ReadNtohU16();
            nFrags = s.ReadNtohU16();
            txNs = s.ReadNtohU64();
            return 20;
        } // Deserialize

        void Print(std::ostream& os) const override {
            os << "item=" << item << " frag=" << fragIdx << "/" << nFrags;
        } // Print
}; // SemHeader
NS_OBJECT_ENSURE_REGISTERED(SemHeader);

namespace {
    constexpr uint16_t PORT = 9000;

    /* ------------------------------------------------------------------------ */
    /* Parameters                                                               */
    /* ------------------------------------------------------------------------ */
    struct Config {
        uint32_t items{20};          // number of semantic items to send
        double startS{1.0};          // first item time
        double periodS{5.0};         // time between items
        double deadlineMs{500.0};    // receiver decodes this long after item creation
        double encodeMs{20.0};       // modelled encoder latency before the first fragment leaves
        double handoverMs{50.0};     // forced outage after a satellite change
        double linkUpdateMs{100.0};  // how often the geometry is re-evaluated
        double dataRateMbps{20.0};
        double altKm{550.0};
        double inclDeg{53.0};
        double minElevDeg{25.0};
        double lossFloor{0.01};
        double lossCenterDb{6.0};
        double lossSlopeDb{1.5};
        std::string csv{"semcom_results.csv"};
    }; // Config

    Config cfg;

    /* ------------------------------------------------------------------------ */
    /* Global state                                                             */
    /* ------------------------------------------------------------------------ */
    Ns3AiMsgInterfaceImpl<EnvStruct, ActStruct>* msg = nullptr;
    NtnTopology topology;
    PathState state;
    Time interruptUntil;

    Ptr<PointToPointChannel> chUp;
    Ptr<PointToPointChannel> chDown;
    Ptr<RateErrorModel> emUp;
    Ptr<RateErrorModel> emDown;
    Ptr<Socket> txSock;
    Ptr<Socket> rxSock;

    struct TxInfo {
        Time t0;
        uint32_t nFrags{0};
        uint32_t bytes{0};
        int32_t sat{-1};
        double snrUp{0.0};
        double snrDn{0.0};
    }; // TxInfo
    std::map<uint32_t, TxInfo> tx;
    
    struct RxState {
        std::vector<uint8_t> buf;
        uint64_t mask{0};
        uint32_t got{0};
        uint32_t late{0};
        int64_t maxLatNs{-1};
        bool done{false};
    }; // RxState
    std::map<uint32_t, RxState> rx;

    struct CzmlSample {
        double tSec;
        int32_t sat;
        Vector satPos;
        double snrUp;
        double snrDn;
        double lossUp;
        double lossDn;
    }; // CzmlSample
    std::vector<CzmlSample> czmlSamples;

    std::ofstream csv;
    uint32_t failures{0};
    uint32_t decoded{0};
    double psnrSum{0.0};

    
    /* ------------------------------------------------------------------------ */
    /* Bridge calls                                                             */
    /* ------------------------------------------------------------------------ */
    std::vector<uint8_t> BridgeEncode(uint32_t item, bool& ok) {
        msg->CppSendBegin();
        auto* q = msg->GetCpp2PyStruct();
        q->op = OP_ENCODE;
        q->item = item;
        q->rxMask = 0;
        q->nFrags = 0;
        q->len = 0;
        msg->CppSendEnd();

        msg->CppRecvBegin();
        const auto* r = msg->GetPy2CppStruct();
        std::vector<uint8_t> out;
        ok = (r->status == 0 && r->len > 0 && r->len <= MAX_PAYLOAD);
        if (ok) {
            out.assign(r->payload, r->payload + r->len);
        }
        msg->CppRecvEnd();
        return out;
    } // BridgeEncode

    struct DecodeResult {
        uint32_t status{1};
        float mse{1.0f};
        float psnr{0.0f};
        float ssim{0.0f};
    }; // DecodeResult

    DecodeResult BridgeDecode(uint32_t item, const std::vector<uint8_t>& buf, uint64_t mask, uint32_t nFrags) {
        NS_ABORT_MSG_IF(buf.size() > MAX_PAYLOAD, "latent larger than MAX_PAYLOAD");
        msg->CppSendBegin();
        auto* q = msg->GetCpp2PyStruct();
        q->op = OP_DECODE;
        q->item = item;
        q->rxMask = mask;
        q->nFrags = nFrags;
        if (!buf.empty()) {
            std::memcpy(q->payload, buf.data(), buf.size());
        }
        q->len = static_cast<uint32_t>(buf.size());
        msg->CppSendEnd();

        msg->CppRecvBegin();
        const auto* r = msg->GetPy2CppStruct();
        DecodeResult out;
        out.status = r->status;
        out.mse = r->mse;
        out.psnr = r->psnr;
        out.ssim = r->ssim;
        msg->CppRecvEnd();
        return out;
    } // BridgeDecode

    /* ------------------------------------------------------------------------ */
    /* Channel: apply the current path state to the two hops                    */
    /* ------------------------------------------------------------------------ */
    void ApplyRates() {
        const bool blocked = (state.sat_index < 0) || (Simulator::Now() < interruptUntil);
        emUp->SetAttribute("ErrorRate", DoubleValue(blocked ? 1.0 : state.up.loss_prob));
        emDown->SetAttribute("ErrorRate", DoubleValue(blocked ? 1.0 : state.down.loss_prob));
    } // ApplyRates

    void UpdateLinks() {
        const Time now = Simulator::Now();
        state = topology.EvaluateAt(now.GetSeconds());
        czmlSamples.push_back({
            now.GetSeconds(),
            state.sat_index,
            state.sat_ecef,
            state.up.snr_db,
            state.down.snr_db,
            state.up.loss_prob,
            state.down.loss_prob
        });

        if(state.sat_index >= 0) {
            chUp->SetAttribute("Delay", TimeValue(Seconds(state.up.delay_ms / 1000.0)));
            chDown->SetAttribute("Delay", TimeValue(Seconds(state.down.delay_ms / 1000.0)));
        }

        if (state.handover && cfg.handoverMs > 0.0) {
            interruptUntil = now + Seconds(cfg.handoverMs / 1000.0);
            Simulator::Schedule(Seconds(cfg.handoverMs / 1000.0), &ApplyRates);
        }
        ApplyRates();
        Simulator::Schedule(Seconds(cfg.linkUpdateMs / 1000.0), &UpdateLinks);
    } // UpdateLinks

    /* ------------------------------------------------------------------------ */
    /* Tx side (UE1)                                                            */
    /* ------------------------------------------------------------------------ */
    void SendFragments(uint32_t item, std::vector<uint8_t> bytes) {
        const TxInfo& ti = tx.at(item);
        for (uint32_t i = 0; i < ti.nFrags; ++i) {
            const uint32_t off = i * FRAG_BYTES;
            const uint32_t len = std::min<uint32_t>(FRAG_BYTES, bytes.size() - off);
            Ptr<Packet> p = Create<Packet>(bytes.data() + off, len);  // real payload bytes
            SemHeader h;
            h.item = item;
            h.totalBytes = static_cast<uint32_t>(bytes.size());
            h.fragIdx = static_cast<uint16_t>(i);
            h.nFrags = static_cast<uint16_t>(ti.nFrags);
            h.txNs = static_cast<uint64_t>(ti.t0.GetNanoSeconds());
            p->AddHeader(h);
            txSock->Send(p);
        }
    } // SendFragments

    void OnDeadline(uint32_t item);

    void SendItem(uint32_t item) {
        // Schedule the next item first, so a failure here does not stop the run
        if (item + 1 < cfg.items) {
            Simulator::Schedule(Seconds(cfg.periodS), &SendItem, item + 1);
        }
    
        bool ok = false;
        std::vector<uint8_t> bytes = BridgeEncode(item, ok);
        if (!ok) {
            std::cerr << "[semcom] encode failed for item " << item << std::endl;
            ++failures;
            return;
        }
    
        TxInfo ti;
        ti.t0 = Simulator::Now();
        ti.bytes = static_cast<uint32_t>(bytes.size());
        ti.nFrags = (ti.bytes + FRAG_BYTES - 1) / FRAG_BYTES;
        ti.sat = state.sat_index;
        ti.snrUp = state.up.snr_db;
        ti.snrDn = state.down.snr_db;
        NS_ABORT_MSG_IF(ti.nFrags > 64, "item needs more than 64 fragments");
        tx[item] = ti;
    
        // Fragments leave after the modelled encoder latency; the deadline is
        // measured from item creation, so late fragments count as lost.
        Simulator::Schedule(Seconds(cfg.encodeMs / 1000.0), &SendFragments, item, bytes);
        Simulator::Schedule(Seconds(cfg.deadlineMs / 1000.0), &OnDeadline, item);
    } // SendItem

    /* ------------------------------------------------------------------------ */
    /* Rx side (UE2)                                                            */
    /* ------------------------------------------------------------------------ */
    void OnRecv(Ptr<Socket> s) {
        Ptr<Packet> p;
        Address from;
        while ((p = s->RecvFrom(from))) {
            SemHeader h;
            p->RemoveHeader(h);
            RxState& st = rx[h.item];
            if (st.done) {      // arrived after the decode deadline
                ++st.late;
                continue;
            }
            if (st.buf.empty()) {
                st.buf.assign(h.totalBytes, 0);
            }
            const uint32_t off = static_cast<uint32_t>(h.fragIdx) * FRAG_BYTES;
            if (off + p->GetSize() > st.buf.size() || h.fragIdx >= 64) {
                continue;       // malformed
            }
            p->CopyData(st.buf.data() + off, p->GetSize());
            st.mask |= (1ULL << h.fragIdx);
            ++st.got;
            const int64_t latNs = Simulator::Now().GetNanoSeconds() - static_cast<int64_t>(h.txNs);
            st.maxLatNs = std::max(st.maxLatNs, latNs);
        }
    }
    
    void OnDeadline(uint32_t item) {
        auto it = tx.find(item);
        if (it == tx.end()) {
            return;
        }
        const TxInfo& ti = it->second;
        RxState& st = rx[item];   // creates an empty state if nothing ever arrived
        st.done = true;
    
        std::vector<uint8_t> buf = std::move(st.buf);
        st.buf.clear();
        if (buf.empty()) {
            buf.assign(ti.bytes, 0);
        }
    
        const DecodeResult r = BridgeDecode(item, buf, st.mask, ti.nFrags);
        if (r.status != 0) {
            ++failures;
        } else {
            ++decoded;
            psnrSum += r.psnr;
        }
    
        const double latMs = (st.maxLatNs >= 0) ? st.maxLatNs / 1e6 : -1.0;
        csv << std::fixed << std::setprecision(4)
            << Simulator::Now().GetSeconds() << ','
            << item << ','
            << st.got << ',' << ti.nFrags << ','
            << std::setprecision(2) << latMs << ','
            << ti.sat << ','
            << ti.snrUp << ',' << ti.snrDn << ','
            << r.status << ','
            << std::setprecision(5) << r.mse << ','
            << std::setprecision(2) << r.psnr << ','
            << std::setprecision(4) << r.ssim << '\n';
        csv.flush();
    
        std::cout << "[semcom] t=" << Simulator::Now().GetSeconds()
                << " item=" << item
                << " frags=" << st.got << "/" << ti.nFrags
                << " sat=" << ti.sat
                << " psnr=" << r.psnr << " dB"
                << (r.status ? " [DECODE ERROR]" : "") << std::endl;
    } // OnDeadline


    /* ------------------------------------------------------------------------ */
    /* CZML Scenario                                                            */
    /* ------------------------------------------------------------------------ */
    std::string IsoUtcFromEpoch(double offsetSec) {
        // Base epoch: 2025-01-01T00:00:00Z + offsetSec
        const int64_t totalSec = static_cast<int64_t>(std::llround(std::max(0.0, offsetSec)));
        const int64_t days = totalSec / 86400;
        const int64_t rem = totalSec % 86400;
        const int64_t hh = rem / 3600;
        const int64_t mm = (rem % 3600) / 60;
        const int64_t ss = rem % 60;

        // Simple calendar offset from 2025-01-01 for short simulation horizons
        int y = 2025;
        int m = 1;
        int d = 1 + static_cast<int>(days);
        while (true) {
            const bool leap = (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0));
            const int mdays[12] = {31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
            if (d <= mdays[m - 1]) break;
            d -= mdays[m - 1];
            ++m;
            if (m > 12) { m = 1; ++y; }
        }

        std::ostringstream oss;
        oss << std::setfill('0')
            << std::setw(4) << y << '-'
            << std::setw(2) << m << '-'
            << std::setw(2) << d << 'T'
            << std::setw(2) << hh << ':'
            << std::setw(2) << mm << ':'
            << std::setw(2) << ss << 'Z';
        return oss.str();
    }

    void WriteCzml(const std::string& path, double endSec) {
        const Vector ue1 = topology.GetUe1Ecef();
        const Vector ue2 = topology.GetUe2Ecef();
        const double safeEnd = std::max(endSec, 1.0);
        const std::string startIso = IsoUtcFromEpoch(0.0);
        const std::string endIso = IsoUtcFromEpoch(safeEnd);

        // Sample constellation every ~2s (at least 2 time samples) to keep CZML responsive
        const double sampleDt = std::max(2.0, cfg.linkUpdateMs / 1000.0);
        std::vector<double> sampleTimes;
        for (double t = 0.0; t <= safeEnd + 1e-9; t += sampleDt) {
            sampleTimes.push_back(std::min(t, safeEnd));
        }
        if (sampleTimes.size() < 2) {
            sampleTimes = {0.0, safeEnd};
        }

        std::ofstream out(path);
        out << "[\n"
            << "  {\"id\":\"document\",\"name\":\"NTN SemCom Constellation\",\"version\":\"1.0\","
            << "\"clock\":{\"interval\":\"" << startIso << "/" << endIso << "\","
            << "\"currentTime\":\"" << startIso << "\",\"multiplier\":5}},\n";

        // UE1 & UE2
        out << "  {\"id\":\"ue1\",\"name\":\"UE1 (Porto)\","
            << "\"position\":{\"cartesian\":[" << ue1.x << "," << ue1.y << "," << ue1.z << "]},"
            << "\"point\":{\"pixelSize\":10,\"color\":{\"rgba\":[0,220,255,255]}},"
            << "\"label\":{\"text\":\"UE1 (Porto)\",\"scale\":0.55,\"pixelOffset\":{\"cartesian2\":[0,-16]}}},\n";

        out << "  {\"id\":\"ue2\",\"name\":\"UE2 (Paris)\","
            << "\"position\":{\"cartesian\":[" << ue2.x << "," << ue2.y << "," << ue2.z << "]},"
            << "\"point\":{\"pixelSize\":10,\"color\":{\"rgba\":[0,255,140,255]}},"
            << "\"label\":{\"text\":\"UE2 (Paris)\",\"scale\":0.55,\"pixelOffset\":{\"cartesian2\":[0,-16]}}},\n";

        // Entire Walker constellation
        const uint32_t nSats = topology.NumSatellites();
        for (uint32_t s = 0; s < nSats; ++s) {
            std::ostringstream pts;
            bool hasAny = false;
            for (double t : sampleTimes) {
                Vector pos;
                if (topology.GetSatEcefAt(s, t, pos)) {
                    if (hasAny) pts << ",";
                    pts << t << "," << pos.x << "," << pos.y << "," << pos.z;
                    hasAny = true;
                }
            }
            if (!hasAny) continue;

            out << "  {\"id\":\"sat_" << s << "\",\"name\":\"SAT-" << s << "\","
                << "\"availability\":\"" << startIso << "/" << endIso << "\","
                << "\"position\":{\"epoch\":\"" << startIso << "\",\"cartesian\":[" << pts.str() << "]},"
                << "\"point\":{\"pixelSize\":4,\"color\":{\"rgba\":[255,215,0,130]}}},\n";
        }

        // Build contiguous intervals per serving satellite from czmlSamples so handovers switch cleanly
        struct LinkSeg {
            int32_t sat;
            double tStart;
            double tEnd;
        };
        std::vector<LinkSeg> segs;
        for (size_t i = 0; i < czmlSamples.size(); ++i) {
            const auto& smp = czmlSamples[i];
            const double t0 = std::clamp(smp.tSec, 0.0, safeEnd);
            const double t1 = (i + 1 < czmlSamples.size())
                                ? std::clamp(czmlSamples[i + 1].tSec, t0, safeEnd)
                                : safeEnd;
            if (smp.sat < 0 || t1 <= t0) continue;

            if (!segs.empty() && segs.back().sat == smp.sat &&
                std::abs(segs.back().tEnd - t0) < 1e-6) {
                segs.back().tEnd = t1;
            } else {
                segs.push_back({smp.sat, t0, t1});
            }
        }

        for (size_t k = 0; k < segs.size(); ++k) {
            const auto& seg = segs[k];
            const std::string segStart = IsoUtcFromEpoch(seg.tStart);
            const std::string segEnd = IsoUtcFromEpoch(seg.tEnd);
            const bool isLast = (k + 1 == segs.size());

            out << "  {\"id\":\"link_seg_" << k << "\",\"name\":\"Link via SAT-" << seg.sat << "\","
                << "\"availability\":\"" << segStart << "/" << segEnd << "\","
                << "\"polyline\":{\"width\":4,"
                << "\"material\":{\"solidColor\":{\"color\":{\"rgba\":[80,255,120,235]}}},"
                << "\"positions\":{\"references\":[\"ue1#position\",\"sat_" << seg.sat << "#position\",\"ue2#position\"]}}}"
                << (isLast ? "\n" : ",\n");
        }

        out << "]\n";
    }
}; // namespace


 
/* ------------------------------------------------------------------------ */
int main(int argc, char* argv[]) {
    CommandLine cmd(__FILE__);
    cmd.AddValue("items", "number of semantic items to send", cfg.items);
    cmd.AddValue("startS", "time of the first item (s)", cfg.startS);
    cmd.AddValue("periodS", "time between items (s)", cfg.periodS);
    cmd.AddValue("deadlineMs", "receiver decode deadline after item creation (ms)", cfg.deadlineMs);
    cmd.AddValue("encodeMs", "modelled encoder latency (ms)", cfg.encodeMs);
    cmd.AddValue("handoverMs", "forced outage after a satellite change (ms)", cfg.handoverMs);
    cmd.AddValue("linkUpdateMs", "geometry re-evaluation interval (ms)", cfg.linkUpdateMs);
    cmd.AddValue("dataRateMbps", "p2p link data rate (Mbps)", cfg.dataRateMbps);
    cmd.AddValue("altKm", "Walker shell altitude (km)", cfg.altKm);
    cmd.AddValue("inclDeg", "Walker shell inclination (deg)", cfg.inclDeg);
    cmd.AddValue("minElevDeg", "minimum joint elevation (deg)", cfg.minElevDeg);
    cmd.AddValue("lossFloor", "loss-curve floor", cfg.lossFloor);
    cmd.AddValue("lossCenterDb", "loss-curve center SNR (dB)", cfg.lossCenterDb);
    cmd.AddValue("lossSlopeDb", "loss-curve slope (dB)", cfg.lossSlopeDb);
    cmd.AddValue("csv", "output CSV path", cfg.csv);
    cmd.Parse(argc, argv);
 
    // Link model
    topology.lossFloor = cfg.lossFloor;
    topology.lossCenterDb = cfg.lossCenterDb;
    topology.lossSlopeDb = cfg.lossSlopeDb;
    topology.Build(cfg.altKm, cfg.inclDeg, cfg.minElevDeg);
 
    // Python bridge (Python has already created the shared memory)
    auto interface = Ns3AiMsgInterface::Get();
    interface->SetIsMemoryCreator(false);
    interface->SetUseVector(false);
    interface->SetHandleFinish(true);
    msg = interface->GetInterface<EnvStruct, ActStruct>();
 
    // Network: UE1 - SAT - UE2
    NodeContainer nodes;
    nodes.Create(3);
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate",
        DataRateValue(DataRate(static_cast<uint64_t>(cfg.dataRateMbps * 1e6))));
    p2p.SetChannelAttribute("Delay", StringValue("5ms"));
    NetDeviceContainer dUp = p2p.Install(nodes.Get(0), nodes.Get(1));
    NetDeviceContainer dDn = p2p.Install(nodes.Get(1), nodes.Get(2));
 
    InternetStackHelper stack;
    stack.Install(nodes);
    Ipv4AddressHelper ip;
    ip.SetBase("10.1.1.0", "255.255.255.0");
    ip.Assign(dUp);
    ip.SetBase("10.1.2.0", "255.255.255.0");
    Ipv4InterfaceContainer ifDn = ip.Assign(dDn);
    Ipv4GlobalRoutingHelper::PopulateRoutingTables();
 
    // Loss: one error model per hop, on the receiving device, per packet
    emUp = CreateObject<RateErrorModel>();
    emUp->SetAttribute("ErrorUnit", EnumValue(RateErrorModel::ERROR_UNIT_PACKET));
    emUp->SetAttribute("ErrorRate", DoubleValue(1.0));
    dUp.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(emUp));
    emDown = CreateObject<RateErrorModel>();
    emDown->SetAttribute("ErrorUnit", EnumValue(RateErrorModel::ERROR_UNIT_PACKET));
    emDown->SetAttribute("ErrorRate", DoubleValue(1.0));
    dDn.Get(1)->SetAttribute("ReceiveErrorModel", PointerValue(emDown));
 
    chUp = DynamicCast<PointToPointChannel>(dUp.Get(0)->GetChannel());
    chDown = DynamicCast<PointToPointChannel>(dDn.Get(0)->GetChannel());
 
    // Sockets
    rxSock = Socket::CreateSocket(nodes.Get(2), UdpSocketFactory::GetTypeId());
    rxSock->Bind(InetSocketAddress(Ipv4Address::GetAny(), PORT));
    rxSock->SetRecvCallback(MakeCallback(&OnRecv));
    txSock = Socket::CreateSocket(nodes.Get(0), UdpSocketFactory::GetTypeId());
    txSock->Connect(InetSocketAddress(ifDn.GetAddress(1), PORT));
 
    // Results file
    csv.open(cfg.csv);
    csv << "t_s,item,frags_rx,frags_total,latency_ms,sat,snr_up_db,snr_dn_db,"
             "status,mse,psnr_db,ssim\n";
 
    // Start: evaluate the link now (re-schedules itself), then the first item
    UpdateLinks();
    Simulator::Schedule(Seconds(cfg.startS), &SendItem, 0u);
    Simulator::Stop(Seconds(cfg.startS + cfg.items * cfg.periodS + cfg.deadlineMs / 1000.0 + 1.0));
    Simulator::Run();
    std::filesystem::path czmlPath = std::filesystem::path(cfg.csv).parent_path() / "scene.czml";
    WriteCzml(czmlPath.string(), cfg.startS + cfg.items * cfg.periodS);
    Simulator::Destroy();
 
    uint32_t late = 0;
    for (const auto& kv : rx) {
        late += kv.second.late;
    }
    std::cout << "[semcom] decoded=" << decoded << "/" << cfg.items
              << " mean_psnr=" << (decoded ? psnrSum / decoded : 0.0) << " dB"
              << " late_fragments=" << late
              << " failures=" << failures << std::endl;
    csv.close();
    return failures == 0 ? 0 : 1;
} // main