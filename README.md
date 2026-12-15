# ViSQOL Modified

This is a ViSQOL modified version that returns Audio Delay and its Sample Adjustments (In Seconds). To get a better understanding, ViSQOL algorithm aligns the two samples (reference and degraded) so they can be compared. First, it does a global alignment (Considered as the Audio Delay) which uses cross-correlation to find the best match, and then it does `Voice Activity Detection` to later do `Patch Alignment` (Considered as Audio Delay Sample Adjustment). For further explanation of the ViSQOL tool check [this arxiv paper](https://arxiv.org/pdf/2004.09584.pdf). The sample adjustement or patch alginment is important to understand how the audio behaves, not just the quality, but if there are speed up/slow down regions, this will translate into higher Sample Adjustments, and so the audio "experience" will be worse if these numbers are too high (This depends on the lenght of your audio file and the aims of the application to test - 7 second -> >~ 0.05)

The original ViSQOL code is in [here](https://github.com/google/visqol)

# ViSQOL

ViSQOL (Virtual Speech Quality Objective Listener) is an objective, full-reference metric for perceived audio quality. It uses a spectro-temporal measure of similarity between a reference and a test speech signal to produce a MOS-LQO (Mean Opinion Score - Listening Quality Objective) score. MOS-LQO scores range from 1 (the worst) to 5 (the best).

> [!TIP]
> For Python, GPU, or TPU support without Bazel, TensorFlow, or a C++ compiler,
> install the pure-JAX port (`visqol-jax`) via
> `pip install "git+https://github.com/google/visqol.git#subdirectory=jax"`.
> It matches C++ ViSQOL v3.3.3 within 0.01 MOS-LQO, running about 5x faster on a
> single CPU core and over 200x faster when batched on TPU v4. See
> [Python API Usage](#python-api-usage) and
> [jax/README.md](jax/README.md#performance).

## Table of Contents
- [Features](#features)
- [Build](#build)
- [Command Line Usage](#command-line-usage)
- [API Usage](#api-usage)
- [Dependencies](#dependencies)
- [License](#license)
- [Papers](#papers)
- [FAQ](#faq)
- [Acknowledgement](#acknowledgement)

## Guidelines
ViSQOL can be run from the command line, or integrated into a project and used through its C++ or Python APIs. Whether being used from the command line, or used through the API, ViSQOL is capable of running in two modes:
1. #### Audio Mode:
- When running in audio mode, input signals must have a 48kHz sample rate.  Input should be resampled to 48kHz.
- Input signals can be multi-channel, but they will be down-mixed to mono for performing the comparison.
- Audio mode uses support vector regression, with the maximum range at ~4.75.
2. #### Speech Mode:
- When running in speech mode, ViSQOL uses a wideband model. It therefore expects input sample rates of 16kHz.  Input should be resampled to 16kHz.
- As part of the speech mode processing, a root mean square implementation for voice activity detection is performed on the reference signal to determine what parts of the signal have voice activity and should therefore be included in the comparison. The signal is normalized before performing the voice activity detection.
- Input signals can be multi-channel, but they will be down-mixed to mono for performing the comparison.
- Speech mode is scaled to have a maximum MOS of 5.0 to match previous version behavior.

#### General guidelines for input
ViSQOL was trained with data from subjective tests that roughly follow industry standards, such as ITU-T Rec. P.863.  As a result certain assumptions are made, and your input to ViSQOL should probably have these properties:
- The input audio files should be approximately 8-10 seconds, with not too much silence inside of them and around 0.5s of silence around the audible part.
- When comparing audio from different sources, be aware of sample rate on the files. If you compare the result from a 16kHz file and a 48kHz file with very similar content, the scores can be quite different.
- The reference audio is clean and equal or higher quality than the degraded audio.
- [ITU-T P.800](https://www.itu.int/rec/T-REC-P.800-199608-I) has describes a standard listening test to measure MOS.  It has various recommendations about the audio and environment that may be useful as a reference.


#### General guidelines for interpreting the output
- Single scores are not very meaningful.  Rather, treatments should be aggregated over several samples that have the same treatment.
- The choice of audio mode vs speech mode can have large effects on the output.

## Build

#### Linux/Mac Build Instructions
1. ##### Install Bazel
- Bazel can be installed following the instructions for [Linux](https://bazel.build/install/ubuntu) or [Mac](https://bazel.build/install/os-x).
- Tested with Bazel version `5.1.0`.
2. ##### Install Numpy
- Can be installed with `pip install numpy`
2. ##### Build ViSQOL
- Change directory to the root of the ViSQOL project (i.e. where the WORKSPACE file is) and run the following command: `bazel build :visqol -c opt`

#### Windows Build Instructions (Experimental, last tested on Windows 10 x64, 2020 August)

1. ##### Install Bazel
- Bazel can be installed for Windows from [here](https://bazel.build/install/windows).
- Tested with Bazel version `5.1.0`.

2. ##### Install git
- `git` for Windows can be obtained from the [official git website](https://git-scm.com/downloads).
- When installing, select the option that allows `git` to be accessed from the system shells.

3. ##### Install Tensorflow dependencies
- Follow the instructions detailed [here](https://www.tensorflow.org/install/source_windows) to install `tensorflow` build dependencies for windows.

4. ##### Build ViSQOL:
- Change directory to the root of the ViSQOL project (i.e. where the WORKSPACE file is) and run the following command: `bazel build :visqol -c opt`

## Command Line Usage
#### Note Regarding Usage
- When run from the command line, input signals must be in WAV format.


#### Flags

`--reference_file`

- The 48k sample rate WAV file used as the reference audio.

`--degraded_file`

- The 48k sample rate WAV file that will be compared to the reference audio.

`--batch_input_csv`

- Used to specify a path to a CSV file with the format:

  reference,degraded
  ref1.wav,deg1.wav
  ref2.wav,deg2.wav

- If the `batch_input_csv` flag is used, the `reference_file` and `degraded_file` flags will be ignored.

`--results_csv`

- Used to specify a path that the similarity score results will be output to. This will be a CSV file with the format:

  reference,degraded,moslqo
  ref1.wav,deg1.wav,3.4
  ref2.wav,deg2.wav,4.1

`--verbose`

- The reference file path, degraded file path and the MOS-LQO values will be output to the console after the MOS-LQO has been calculated, along with similarity scores on a per-patch and per-frequency band basis.

`--output_debug`

- Used to specify a file path where output debug information will be written to. This debug info contains the full details of the comparison between the reference and degraded audio signals and is in JSON format. The file does not need to previously exist. Contents will be appended to the file if it does already exist or if ViSQOL is run in batch mode.

`--similarity_to_quality_model`

- The lattice or libsvm model to use during comparison. Use this only if you want to explicitly specify the model file location, otherwise the default model will be used.

`--use_speech_mode`

- Use a wideband model (sensitive up to 8kHz) with voice activity detection that normalizes the polynomial NSIM->MOS mapping so that a perfect NSIM score of 1.0 translates to 5.0.

`--use_unscaled_speech_mos_mapping`

- When used in conjunction with --use_speech_mode, this flag will prevent a perfect NSIM score of 1.0 being translated to a MOS score of 5.0. Perfect NSIM scores will instead result in MOS scores of ~4.x.

`--use_lattice_model`

- (default: true) Use a deep lattice network model to map similarity to quality. This produces more accurate results for speech (audio mode is not yet supported).

#### Example Command Line Usage

  To compare two files and output their similarity to the console:

##### Linux/Mac:
- `./bazel-bin/visqol --reference_file ref1.wav --degraded_file deg1.wav --verbose`

##### Windows:
- `bazel-bin\visqol.exe --reference_file "ref1.wav" --degraded_file "deg1.wav" --verbose`

---

To compare all reference-degraded file pairs in a CSV file, outputting the
results to another file and also outputting additional "debug" information:

##### Linux/Mac:
- `./bazel-bin/visqol --batch_input_csv input.csv --results_csv results.csv
    --output_debug debug.json`

##### Windows:
- `bazel-bin\visqol.exe --batch_input_csv "input.csv" --results_csv "results.csv" --output_debug "debug.json"`

---

To compare two files using scaled speech mode and output their similarity to the console:
##### Linux/Mac:
- `./bazel-bin/visqol --reference_file ref1.wav --degraded_file deg1.wav --use_speech_mode --verbose`

##### Windows:
- `bazel-bin\visqol.exe --reference_file "ref1.wav" --degraded_file "deg1.wav" --use_speech_mode --verbose`

---

To compare two files using unscaled speech mode and output their similarity to the console:
##### Linux/Mac:
- `./bazel-bin/visqol --reference_file ref1.wav --degraded_file deg1.wav --use_speech_mode --use_unscaled_speech_mos_mapping --verbose`

##### Windows:
- `bazel-bin\visqol.exe --reference_file "ref1.wav" --degraded_file "deg1.wav" --use_speech_mode --use_unscaled_speech_mos_mapping --verbose`

## C++ API Usage
#### ViSQOL Integration
To integrate ViSQOL with your Bazel project:
1. Add ViSQOL to your WORKSPACE file as a local_repository:
    ```
    local_repository (
        name = "visqol",
        path = "/path/to/visqol",
    )
    ```
2. Then in your project's BUILD file, add the ViSQOL library as a dependency to your binary/library dependency list:
    ```
    deps = ["@visqol//:visqol_lib"],
    ```
3. Note that Bazel does not currently resolve transitive dependencies (see [issue #2391](https://github.com/bazelbuild/bazel/issues/2391)). As a workaround, it is required that you copy the contents of the ViSQOL WORKSPACE file to your own project's WORKSPACE file until this is resolved.

#### Sample Program
```cpp
int main(int argc, char **argv) {

  // Create an instance of the ViSQOL API configuration class.
  Visqol::VisqolConfig config;

  // Set the sample rate of the signals that are to be compared.
  // Both signals must have the same sample rate.
  config.mutable_audio()->set_sample_rate(48000);

  // When running in audio mode, sample rates of 48k is recommended for the input signals.
  // Using non-48k input will very likely negatively affect the comparison result.
  // If, however, API users wish to run with non-48k input, set this to true.
  config.mutable_options()->set_allow_unsupported_sample_rates(false);

  // Optionally, set the location of the model file to use.
  // If not set, the default model file will be used.
  config.mutable_options()->set_model_path("visqol/model/libsvm_nu_svr_model.txt");

  // ViSQOL will run in audio mode comparison by default.
  // If speech mode comparison is desired, set to true.
  config.mutable_options()->set_use_speech_scoring(false);

  // Speech mode will scale the MOS mapping by default. This means that a
  // perfect NSIM score of 1.0 will be mapped to a perfect MOS-LQO of 5.0.
  // Set to true to use unscaled speech mode. This means that a perfect
  // NSIM score will instead be mapped to a MOS-LQO of ~4.x.
  config.mutable_options()->set_use_unscaled_speech_mos_mapping(false);

  // Create an instance of the ViSQOL API.
  Visqol::VisqolApi visqol;
  absl::Status status = visqol.Create(config);

  // Ensure that the creation succeeded.
  if (!status.ok()) {
    std::cout<<status.ToString()<<std::endl;
    return -1;
  }

  // Perform the comparison.
  absl::StatusOr<Visqol::SimilarityResultMsg> comparison_status_or =
          visqol.Measure(reference_signal, degraded_signal);

  // Ensure that the comparison succeeded.
  if (!comparison_status_or.ok()) {
    std::cout<<comparison_status_or.status().ToString()<<std::endl;
    return -1;
  }

  // Extract the comparison result from the StatusOr.
  Visqol::SimilarityResultMsg similarity_result = comparison_status_or.value();

  // Get the "Mean Opinion Score - Listening Quality Objective" for the degraded
  // signal, following the comparison to the reference signal.
  double moslqo = similarity_result.moslqo();

  // Get the similarity results for each frequency band.
  google::protobuf::RepeatedField<double> fvnsim = similarity_result.fvnsim();

  // Get the center frequency bands that the above FVNSIM results correspond to.
  google::protobuf::RepeatedField<double> cfb = similarity_result.center_freq_bands();

  // Get the mean of the FVNSIM values (the VNSIM).
  double vnsim = similarity_result.vnsim();

  // Get the comparison results for each patch that was compared.
  google::protobuf::RepeatedPtrField<Visqol::SimilarityResultMsg_PatchSimilarityMsg> patch_sims =
          similarity_result.patch_sims();

  for (Visqol::SimilarityResultMsg_PatchSimilarityMsg each_patch : patch_sims) {
    // Get the similarity score for this patch.
    double patch_similarity = each_patch.similarity();

    // Get the similarity results for each frequency band for this patch.
    // The center frequencies that these values correspond to are the
    // same as those that are returned in the parent center_freq_bands().
    google::protobuf::RepeatedField<double> patch_fvnsim = each_patch.freq_band_means();

    // Get the time (in sec) where this patch starts in the reference signal.
    double ref_patch_start_time = each_patch.ref_patch_start_time();

    // Get the time (in sec) where this patch ends in the reference signal.
    double ref_patch_end_time = each_patch.ref_patch_end_time();

    // Get the time (in sec) where this patch starts in the degraded signal.
    double deg_patch_start_time = each_patch.deg_patch_start_time();

    // Get the time (in sec) where this patch ends in the degraded signal.
    double deg_patch_end_time = each_patch.deg_patch_end_time();
  }

  return 0;
}
```
## Python API Usage
### Pure-Python / JAX (`visqol-jax`)
`visqol-jax` provides ViSQOL v3.3.3 (speech and audio modes, WAV I/O, and the
`visqol-jax` CLI) in pure Python and JAX (`Python >=3.12`,
`dependencies = ["jax>=0.5", "numpy>=1.26"]`, without TensorFlow, Bazel, or a
C++ compiler). It runs in default `float32` JAX (within 0.01 MOS-LQO of C++) and
bundles `_model_data/{svr_model.txt.gz,speech_lattice.npz}`.
See [jax/README.md](jax/README.md) for benchmarks, `jax.jit` and `jax.vmap`
batching, numerical parity details, and CLI flags.

Install with `pip`:
```sh
pip install "git+https://github.com/google/visqol.git#subdirectory=jax"
```
Or add with [uv](https://docs.astral.sh/uv/):
```sh
uv add "visqol-jax @ git+https://github.com/google/visqol.git#subdirectory=jax"
```
#### Sample `visqol-jax` Program and CLI
```python
import visqol_jax

speech = visqol_jax.visqol_speech(reference_16k, degraded_16k, sample_rate=16000)
audio = visqol_jax.visqol_audio(reference_48k, degraded_48k, sample_rate=48000)
print(speech.moslqo, audio.moslqo)
```
```sh
visqol-jax --reference_file ref.wav --degraded_file deg.wav --use_speech_mode --verbose
```

### C++ Python Bindings (`visqol`)
#### ViSQOL Installation
Requires [Bazelisk](https://github.com/bazelbuild/bazelisk) installed as
`bazel` on `PATH` and a C++17 compiler (no `python3-dev` or preinstalled
`numpy` is required).

Add ViSQOL as a dependency with [uv](https://docs.astral.sh/uv/):
```sh
uv add "visqol @ git+https://github.com/google/visqol"
```
Or build and install from a local checkout with pip:
```sh
pip install .
```
#### Sample Program
```python
import os

from visqol import visqol_lib_py
from visqol.pb2 import visqol_config_pb2
from visqol.pb2 import similarity_result_pb2

config = visqol_config_pb2.VisqolConfig()

mode = "audio"
if mode == "audio":
    config.audio.sample_rate = 48000
    config.options.use_speech_scoring = False
    svr_model_path = "libsvm_nu_svr_model.txt"
elif mode == "speech":
    config.audio.sample_rate = 16000
    config.options.use_speech_scoring = True
    svr_model_path = "lattice_tcditugenmeetpackhref_ls2_nl60_lr12_bs2048_learn.005_ep2400_train1_7_raw.tflite"
else:
    raise ValueError(f"Unrecognized mode: {mode}")

config.options.svr_model_path = os.path.join(
    os.path.dirname(visqol_lib_py.__file__), "model", svr_model_path)

api = visqol_lib_py.VisqolApi()

api.Create(config)

similarity_result = api.Measure(reference, degraded)

print(similarity_result.moslqo)
```

## Dependencies

Armadillo - http://arma.sourceforge.net/

Libsvm - http://www.csie.ntu.edu.tw/~cjlin/libsvm/

PFFFT - https://github.com/marton78/pffft

Boost - https://www.boost.org/

## Support Vector Regression Model Training

Using the libsvm codebase, you can train a model specific to your data.
The procedure is as follows:
1. Gather audio file pairs in 48kHz (for audio mode) with subjective test scores.
2. Create 2 CSV files, one that lists the file pairs to be compared according to --batch_input_csv, and one that has the MOS-LQS (mean subjective scores) that correspond to the same rows in the batch csv file under a 'moslqs' column.
3. Modify src/include/sim_results_writer.h to output_fvnsim=true and output_moslqo=false
4. Run ViSQOLAudio in batch mode, using --batch_input_csv and --output_csv
5. Run scripts:make_svm_train_file on myvisqoloutput.csv
6. Run a grid search to find the SVM parameters.  See the docs in scripts/make_svm_train_file.py for help with that.
7. This model can be passed into ViSQOL in audio mode using --similarity_to_quality_model

Currently, SVR is only supported for audio mode.

## License

Use of this source code is governed by a Apache v2.0 license that can be found in the LICENSE file.

## Papers

There have been several papers that describe the design of the ViSQOL algorithm and compare it to other metrics.
These three should serve as an overview:

[ViSQOL v3: An Open Source Production Ready Objective Speech and Audio Metric](https://arxiv.org/abs/2004.09584) (2020 Twelfth International Conference on Quality of Multimedia Experience (QoMEX))

[ViSQOL: an objective speech quality model](https://asmp-eurasipjournals.springeropen.com/track/pdf/10.1186/s13636-015-0054-9) (2015 EURASIP Journal on Audio, Speech, and Music Processing)

[Objective Assessment of Perceptual Audio Quality Using ViSQOLAudio](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=7940042) (The 2017 IEEE Transactions on Broadcasting)

## FAQ

### Why do I get compile error about undeclared inclusion(s) in rule '//:visqol_lib'?
This may have to do with bazel being out of sync.  You may need to run `bazel clean --expunge` and rebuild.

### Why are the MOS predictions on my files so bad?
There are a number of possible explanations, here are the most common ones:
- In audio mode, ViSQOL was trained with a clean reference and degraded files full-band (audio containing frequencies up to 24 kHz) with bit rates as low as 24 kbps.  If the degraded audio is lower than this it may behave poorly.  If you have subjective scores, you might consider training your own model, as can be seen in scripts/make_svm_train_file.py.
- Another explanation is that too much silence is being analyzed.  We recommend 3 to 10 seconds of audio (typically 5 seconds) that has significant activity in the reference audio.
- ViSQOL is designed as a proxy for evaluating codecs and VoIP network degradations with a subjective test similar to ITU-T P.800.  In practice, users try it for other use cases, such as denoising, regression testing on preprocessing, and deep learning-based generative models.  ViSQOL performs reasonably for some of these, and poorly for others.

## Acknowledgement

In addition to the contributions visible on the repository history, Colm Sloan and Feargus O'Gorman have significantly contributed to the codebase in the collaboration between Andrew Hines and Google.
