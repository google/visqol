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

#include "vad_patch_creator.h"

#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

#include "absl/status/status.h"
#include "amatrix.h"
#include "analysis_window.h"
#include "audio_signal.h"
#include "errors.h"
#include "file_path.h"
#include "gammatone_filterbank.h"
#include "gammatone_spectrogram_builder.h"
#include "gtest/gtest.h"
#include "misc_audio.h"
#include "spectrogram_builder.h"

namespace Visqol {

const std::vector<size_t> kCA01_01Patches{9, 29, 49, 69, 89};
const double kMinimumFreq = 50;
const size_t kPatchSize = 20;
const size_t kNumBands = 21;
const size_t kStartSample = 14;
const size_t kTotalSample = 115200;
const size_t kFrameLen = 480;
const size_t kCA01_01VadResCount = 240;

/**
 * Test that the correct count of VAD results are returned for the CA01_01.wav
 * file.
 */
TEST(VadPatchCreatorTest, CleanSpeechVAD) {
  // Test that the VAD accepts clean speech.
  // File containing speech ("The birch canoe slid on the smooth planks")
  const char* ref_file = "testdata/clean_speech/CA01_01.wav";

  AudioSignal ref_signal = MiscAudio::LoadAsMono(FilePath(ref_file));
  VadPatchCreator vad(kPatchSize);
  ASSERT_EQ(kCA01_01VadResCount, vad.GetVoiceActivity(ref_signal, kStartSample,
                                                      kTotalSample, kFrameLen)
                                     .size());
}

/**
 * Test that the VAD Patch Creator will return the correct patch indices.
 */
TEST(VadPatchCreatorTest, PatchIndices) {
  // Load the signal.
  const char* ref_file = "testdata/clean_speech/CA01_01.wav";
  AudioSignal ref_signal = MiscAudio::LoadAsMono(FilePath(ref_file));

  // Create the analysis window.
  const AnalysisWindow window{ref_signal.sample_rate, .25, .08};

  // Create the spectrogram.
  std::unique_ptr<SpectrogramBuilder> spectro_builder =
      std::make_unique<GammatoneSpectrogramBuilder>(
          GammatoneFilterBank{kNumBands, kMinimumFreq}, true);
  const auto spectro_result = spectro_builder->Build(ref_signal, window);
  ASSERT_TRUE(spectro_result.ok());
  const auto spectro = spectro_result.value();

  // Create the reference signal patch indices.
  VadPatchCreator vad(kPatchSize);
  const auto patches_result =
      vad.CreateRefPatchIndices(spectro.Data(), ref_signal, window);
  ASSERT_TRUE(patches_result.ok());
  const auto patches = patches_result.value();
  ASSERT_TRUE(kCA01_01Patches == patches);
}

TEST(VadPatchCreatorTest, ShortSpectrogramReturnsTooShort) {
  const AudioSignal ref_signal{AMatrix<double>::Filled(10240, 1, 0.5), 16000};
  const AnalysisWindow window{16000, 0.25, 0.08};
  VadPatchCreator vad(kPatchSize);

  // Covers empty (0), below first_patch_idx=9 (3), and patch_count==0 (9, 28).
  for (size_t num_cols : {size_t{0}, size_t{3}, size_t{9}, size_t{28}}) {
    SCOPED_TRACE(num_cols);
    const AMatrix<double> spectro =
        AMatrix<double>::Filled(kNumBands, num_cols, 1.0);
    auto patches_result =
        vad.CreateRefPatchIndices(spectro, ref_signal, window);
    ASSERT_FALSE(patches_result.ok());
    EXPECT_EQ(patches_result.status().code(),
              absl::StatusCode::kInvalidArgument);
    EXPECT_TRUE(IsInputAudioTooShort(patches_result.status()));
  }
}

TEST(VadPatchCreatorTest, MinimumValidSpectrogramLengthSucceeds) {
  // 29 cols == first_patch_idx (9) + patch_size (20).
  const AMatrix<double> spectro = AMatrix<double>::Filled(kNumBands, 29, 1.0);
  const AudioSignal ref_signal{AMatrix<double>::Filled(10240, 1, 0.5), 16000};
  const AnalysisWindow window{16000, 0.25, 0.08};
  VadPatchCreator vad(kPatchSize);
  auto patches_result = vad.CreateRefPatchIndices(spectro, ref_signal, window);
  ASSERT_TRUE(patches_result.ok()) << patches_result.status();
  EXPECT_EQ(patches_result.value(), std::vector<size_t>({9}));
}

TEST(VadPatchCreatorTest, InvalidPatchSizeReturnsInvalidArgument) {
  const AMatrix<double> spectro = AMatrix<double>::Filled(kNumBands, 29, 1.0);
  const AudioSignal ref_signal{AMatrix<double>::Filled(10240, 1, 0.5), 16000};
  const AnalysisWindow window{16000, 0.25, 0.08};
  for (size_t bad_patch_size : {size_t{0}, size_t{1}}) {
    VadPatchCreator vad(bad_patch_size);
    auto patches_result =
        vad.CreateRefPatchIndices(spectro, ref_signal, window);
    ASSERT_FALSE(patches_result.ok());
    EXPECT_EQ(patches_result.status().code(),
              absl::StatusCode::kInvalidArgument);
  }
}

TEST(VadPatchCreatorTest, HugePatchSizeDoesNotOverflowMinimumCheck) {
  const AMatrix<double> spectro = AMatrix<double>::Filled(kNumBands, 29, 1.0);
  const AudioSignal ref_signal{AMatrix<double>::Filled(10240, 1, 0.5), 16000};
  const AnalysisWindow window{16000, 0.25, 0.08};
  VadPatchCreator vad(std::numeric_limits<size_t>::max());
  auto patches_result = vad.CreateRefPatchIndices(spectro, ref_signal, window);
  ASSERT_FALSE(patches_result.ok());
  EXPECT_TRUE(IsInputAudioTooShort(patches_result.status()));
}

TEST(VadPatchCreatorTest, EmptyOrShortRefSignalReturnsTooShort) {
  const AMatrix<double> spectro = AMatrix<double>::Filled(kNumBands, 29, 1.0);
  const AnalysisWindow window{16000, 0.25, 0.08};
  VadPatchCreator vad(kPatchSize);

  const AudioSignal empty_signal{AMatrix<double>(), 16000};
  auto empty_result = vad.CreateRefPatchIndices(spectro, empty_signal, window);
  ASSERT_FALSE(empty_result.ok());
  EXPECT_TRUE(IsInputAudioTooShort(empty_result.status()));

  // Requires 9 + 20 * 320 = 6409 samples, so 100 samples is too short.
  const AudioSignal short_signal{AMatrix<double>::Filled(100, 1, 0.5), 16000};
  auto short_result = vad.CreateRefPatchIndices(spectro, short_signal, window);
  ASSERT_FALSE(short_result.ok());
  EXPECT_TRUE(IsInputAudioTooShort(short_result.status()));
}

TEST(VadPatchCreatorTest, InvalidFrameSizeReturnsInvalidArgument) {
  const AMatrix<double> spectro = AMatrix<double>::Filled(kNumBands, 29, 1.0);
  const AudioSignal ref_signal{AMatrix<double>::Filled(10240, 1, 0.5), 16000};
  const AnalysisWindow zero_overlap_window{16000, 0.0, 0.08};
  VadPatchCreator vad(kPatchSize);
  auto patches_result =
      vad.CreateRefPatchIndices(spectro, ref_signal, zero_overlap_window);
  ASSERT_FALSE(patches_result.ok());
  EXPECT_EQ(patches_result.status().code(), absl::StatusCode::kInvalidArgument);
}

}  // namespace Visqol
