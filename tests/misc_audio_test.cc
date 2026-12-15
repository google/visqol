// Copyright 2019 Google LLC, Andrew Hines
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "misc_audio.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <ios>
#include <sstream>
#include <string>

#include "file_path.h"
#include "gtest/gtest.h"

namespace Visqol {
namespace {

const size_t kMonoTestsample_rate = 48000;
const size_t kMonoTestNumRows = 131444;
const size_t kMonoTestNumCols = 1;
const double kMonoDuration = 2.74;

const size_t kStereoTestsample_rate = 48000;
const size_t kStereoTestNumRows = 597784;
const size_t kStereoTestNumCols = 1;
const double kStereoDuration = 12.45;

// Duration tolerance of 10ms
const double kDurationTolerance = 0.01;

TEST(LoadAsMono, Mono) {
  FilePath mono_file{"testdata/clean_speech/CA01_01.wav"};

  auto wavreader_audio = Visqol::MiscAudio::LoadAsMono(mono_file);
  ASSERT_EQ(kMonoTestsample_rate, wavreader_audio.sample_rate);
  ASSERT_EQ(kMonoTestNumRows, wavreader_audio.data_matrix.NumRows());
  ASSERT_EQ(kMonoTestNumCols, wavreader_audio.data_matrix.NumCols());
  ASSERT_EQ(kMonoTestNumRows, wavreader_audio.data_matrix.NumElements());
  ASSERT_NEAR(kMonoDuration, wavreader_audio.GetDuration(), kDurationTolerance);
}

TEST(LoadAsMono, MonoFromStream) {
  std::ifstream wav_file("testdata/clean_speech/CA01_01.wav", std::ios::binary);
  std::stringstream wav_string_stream;
  wav_string_stream << wav_file.rdbuf();
  wav_file.close();

  auto wavreader_audio = Visqol::MiscAudio::LoadAsMono(&wav_string_stream);
  ASSERT_EQ(kMonoTestsample_rate, wavreader_audio.sample_rate);
  ASSERT_EQ(kMonoTestNumRows, wavreader_audio.data_matrix.NumRows());
  ASSERT_EQ(kMonoTestNumCols, wavreader_audio.data_matrix.NumCols());
  ASSERT_EQ(kMonoTestNumRows, wavreader_audio.data_matrix.NumElements());
  ASSERT_NEAR(kMonoDuration, wavreader_audio.GetDuration(), kDurationTolerance);
}

TEST(LoadAsMono, MonoFromEmptyStream) {
  std::stringstream wav_string_stream;
  auto wavreader_audio = Visqol::MiscAudio::LoadAsMono(&wav_string_stream);
  // sample_rate will be garbage in this case.
  ASSERT_NE(kMonoTestsample_rate, wavreader_audio.sample_rate);
}

TEST(LoadAsMono, Stereo) {
  FilePath stereo_file{
      "testdata/conformance_testdata_subset/"
      "guitar48_stereo.wav"};

  auto wavreader_audio = Visqol::MiscAudio::LoadAsMono(stereo_file);
  ASSERT_EQ(kStereoTestsample_rate, wavreader_audio.sample_rate);
  ASSERT_EQ(kStereoTestNumRows, wavreader_audio.data_matrix.NumRows());
  ASSERT_EQ(kStereoTestNumCols, wavreader_audio.data_matrix.NumCols());
  ASSERT_EQ(kStereoTestNumRows, wavreader_audio.data_matrix.NumElements());
  ASSERT_NEAR(kStereoDuration, wavreader_audio.GetDuration(),
              kDurationTolerance);
}

TEST(ScaleToMatchSoundPressureLevel, SubnormalAndSilentDegradedStayFinite) {
  const AudioSignal reference{
      AMatrix<double>::Filled(/*rows=*/8, /*cols=*/1, /*val=*/0.5),
      kMonoTestsample_rate};
  AMatrix<double> deg_mat(8, 1);
  for (size_t i = 0; i < 8; ++i) {
    deg_mat(i, 0) = (i % 2 == 0) ? 1.0e-200 : 0.0;
  }
  const AudioSignal degraded{std::move(deg_mat), kMonoTestsample_rate};

  const AudioSignal scaled =
      MiscAudio::ScaleToMatchSoundPressureLevel(reference, degraded);
  for (auto it = scaled.data_matrix.cbegin(); it != scaled.data_matrix.cend();
       ++it) {
    EXPECT_TRUE(std::isfinite(*it));
  }
}

std::string MakePcm16Wav(uint16_t num_channels, uint32_t sample_rate,
                         uint32_t declared_data_size,
                         const std::string& payload) {
  std::string wav;
  auto append_u16 = [&](uint16_t v) {
    char buf[2];
    std::memcpy(buf, &v, sizeof(v));
    wav.append(buf, sizeof(v));
  };
  auto append_u32 = [&](uint32_t v) {
    char buf[4];
    std::memcpy(buf, &v, sizeof(v));
    wav.append(buf, sizeof(v));
  };

  const uint16_t bits_per_sample = 16;
  const uint16_t block_align = num_channels * (bits_per_sample / 8);
  const uint32_t byte_rate = sample_rate * block_align;
  const uint32_t riff_size = 36 + static_cast<uint32_t>(payload.size());

  wav.append("RIFF", 4);
  append_u32(riff_size);
  wav.append("WAVE", 4);
  wav.append("fmt ", 4);
  append_u32(16);  // PCM fmt chunk size
  append_u16(1);   // PCM format tag
  append_u16(num_channels);
  append_u32(sample_rate);
  append_u32(byte_rate);
  append_u16(block_align);
  append_u16(bits_per_sample);
  wav.append("data", 4);
  append_u32(declared_data_size);
  wav.append(payload);
  return wav;
}

TEST(LoadAsMono, ClampsOversizedDataChunkSize) {
  int16_t sample = 16384;
  std::string payload(reinterpret_cast<const char*>(&sample), sizeof(sample));
  std::stringstream stream(
      MakePcm16Wav(/*num_channels=*/1, /*sample_rate=*/48000,
                   /*declared_data_size=*/0xFFFFFFFE, payload));

  const AudioSignal signal = MiscAudio::LoadAsMono(&stream);
  EXPECT_EQ(signal.sample_rate, 48000);
  EXPECT_EQ(signal.data_matrix.NumRows(), 1);
  EXPECT_EQ(signal.data_matrix.NumCols(), 1);
}

TEST(LoadAsMono, ClampsTruncatedStereoToCompleteFrames) {
  // 6 bytes = 3 int16 samples = 1.5 stereo frames; should clamp to 1 frame.
  const int16_t samples[3] = {1000, 3000, 5000};
  std::string payload(reinterpret_cast<const char*>(samples), sizeof(samples));
  std::stringstream stream(MakePcm16Wav(/*num_channels=*/2,
                                        /*sample_rate=*/48000,
                                        /*declared_data_size=*/1000, payload));

  const AudioSignal signal = MiscAudio::LoadAsMono(&stream);
  EXPECT_EQ(signal.sample_rate, 48000);
  EXPECT_EQ(signal.data_matrix.NumRows(), 1);
  EXPECT_EQ(signal.data_matrix.NumCols(), 1);
}

TEST(LoadAsMono, OversizedDataChunkWithNoDataReturnsEmpty) {
  std::stringstream stream(
      MakePcm16Wav(/*num_channels=*/1, /*sample_rate=*/48000,
                   /*declared_data_size=*/0xFFFFFFFE, /*payload=*/""));

  const AudioSignal signal = MiscAudio::LoadAsMono(&stream);
  EXPECT_EQ(signal.sample_rate, 0);
  EXPECT_EQ(signal.data_matrix.NumElements(), 0);
}

TEST(LoadAsMono, RejectsUnalignedMultiChannelDataChunkSize) {
  // 6 bytes = 3 int16 samples (1.5 stereo frames) with declared size == 6.
  const int16_t samples[3] = {1000, 3000, 5000};
  std::string payload(reinterpret_cast<const char*>(samples), sizeof(samples));
  std::stringstream stream(
      MakePcm16Wav(/*num_channels=*/2, /*sample_rate=*/48000,
                   /*declared_data_size=*/sizeof(samples), payload));

  const AudioSignal signal = MiscAudio::LoadAsMono(&stream);
  EXPECT_EQ(signal.sample_rate, 0);
  EXPECT_EQ(signal.data_matrix.NumElements(), 0);
}

}  // namespace
}  // namespace Visqol
