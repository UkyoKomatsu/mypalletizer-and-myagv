#include "safe_protocol.hpp"
#include <cassert>
#include <limits>

int main() {
    using namespace angle_agv;
    assert(command(0., 0., 0.) == (std::array<unsigned char, 8>{{254,254,128,128,128,128,0,0}}));
    assert(command(-.01, 0., 0.)[2] == 127);
    assert(command(-.009, 0., 0.)[2] == 128);  // Explicit legacy quantization.
    assert(command(std::numeric_limits<double>::quiet_NaN(),0.,0.)[2] == 128);
    CommandGate gate;
    gate.update(-.01, 0., 0., 10.);
    assert(gate.value(10.1, false, .25, .01)[0] == 0.);
    assert(gate.value(10.1, true, .25, .01)[0] == -.01);
    assert(gate.value(10.3, true, .25, .01)[0] == 0.);
    gate.update(std::numeric_limits<double>::infinity(), 0., 0., 11.);
    assert(gate.value(11., true, .25, .01)[0] == 0.);
    LegacyParser parser;
    std::array<unsigned char,29> frame = {{254,254}};
    frame[2] = frame[3] = frame[4] = 128;
    unsigned checksum=0;
    for (int i=2; i<28; ++i) checksum += frame[i];
    frame[28] = checksum & 255;
    LegacyParser::Payload payload;
    for (std::size_t i=0; i<frame.size(); ++i) {
        parser.feed(&frame[i],1);
        assert(parser.next(payload) == (i == frame.size()-1));
    }
    assert(payload[0] == 128 && payload.size() == 27);
    auto corrupt=frame; corrupt[6] = 1;
    parser.feed(corrupt.data(), corrupt.size());
    parser.feed(frame.data(), frame.size());
    assert(parser.next(payload) && parser.bad_checksums > 0);
    const unsigned char stall[] = {254,254,1,0,0,0,1};
    parser.feed(stall, sizeof(stall));
    assert(!parser.next(payload) && parser.stalled);
    return 0;
}
