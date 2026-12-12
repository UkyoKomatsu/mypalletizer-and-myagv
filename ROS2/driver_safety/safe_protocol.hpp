#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace angle_agv {

// This is the 27-byte legacy telemetry format observed on this vehicle.
// It contains no Euler angles at offsets 26..31. Do not read beyond byte 26.
class LegacyParser {
 public:
  using Payload = std::array<unsigned char, 27>;
  bool stalled = false;
  std::size_t bad_checksums = 0;

  void feed(const unsigned char* first, std::size_t size) {
    if (buffer_.size()+size > 8192) {
      buffer_.clear();
      stalled = true;  // An overrun must never silently keep a motion command.
    }
    buffer_.insert(buffer_.end(), first, first+size);
  }

  bool next(Payload& result) {
    const unsigned char header[] = {0xfe, 0xfe};
    while (true) {
      auto begin = std::search(buffer_.begin(), buffer_.end(), header, header+2);
      if (begin == buffer_.end()) {
        const bool trailing_header = !buffer_.empty() && buffer_.back() == 0xfe;
        buffer_.clear();
        if (trailing_header) buffer_.push_back(0xfe);
        return false;
      }
      buffer_.erase(buffer_.begin(), begin);
      if (buffer_.size() < 7) return false;
      bool flags = true;
      unsigned sum = 0;
      for (int i=2; i<6; ++i) { flags = flags && buffer_[i]<=1; sum += buffer_[i]; }
      if (flags && sum>0 && sum==buffer_[6]) {
        stalled = true;
        buffer_.erase(buffer_.begin(), buffer_.begin()+7);
        continue;
      }
      if (buffer_.size() < 29) return false;
      sum = 0;
      for (int i=2; i<28; ++i) sum += buffer_[i];
      if ((sum & 0xff) != buffer_[28]) {
        ++bad_checksums;
        buffer_.erase(buffer_.begin());
        continue;
      }
      std::copy_n(buffer_.begin()+2, 27, result.begin());
      buffer_.erase(buffer_.begin(), buffer_.begin()+29);
      return true;
    }
  }

 private:
  std::vector<unsigned char> buffer_;
};

// Preserve this vehicle's known-working eight-byte write, including the two
// trailing zero bytes. The SDK's six-byte format is not assumed interchangeable.
inline std::array<unsigned char, 8> command(double x, double y, double w) {
  std::array<unsigned char, 8> result = {{0xfe, 0xfe, 128, 128, 128, 128, 0, 0}};
  const double values[] = {x, y, w};
  unsigned sum=0;
  for (int i=0; i<3; ++i) {
    const double value = std::isfinite(values[i]) ? std::max(-1., std::min(1., values[i])) : 0.;
    result[i+2] = static_cast<unsigned char>(static_cast<int>(value*100.)+128);
    sum += result[i+2];
  }
  result[5] = sum & 0xff;
  return result;
}

class CommandGate {
 public:
  void update(double x, double y, double w, double now) {
    valid_ = std::isfinite(x) && std::isfinite(y) && std::isfinite(w);
    values_ = {{x, y, w}};
    time_ = now;
  }
  std::array<double, 3> value(double now, bool allowed, double timeout, double limit) const {
    if (!allowed || !valid_ || now-time_ > timeout || now<time_) return {{0., 0., 0.}};
    std::array<double, 3> result = values_;
    for (auto& v: result) v = std::max(-limit, std::min(limit, v));
    return result;
  }
 private:
  bool valid_ = false;
  double time_ = 0.;
  std::array<double, 3> values_ = {{0., 0., 0.}};
};
}  // namespace angle_agv
