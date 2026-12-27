# pulp-ppg-bp-edge-kit

A standard-library-only TinyML proof of concept for wearable PPG signal-quality
assessment (SQA), mixed-precision blood-pressure (BP) regression, and
patient-specific calibration. The implementation targets the design themes in:

Francesco Carlucci, Giovanni Pollo, Xiaying Wang, Massimo Poncino, Enrico
Macii, Luca Benini, Sara Vinco, Alessio Burrello, and Daniele Jahier Pagliari,
“End-to-end Automated Deep Neural Network Optimization for PPG-based Blood
Pressure Estimation on Wearables,” *ACM Transactions on Computing for
Healthcare*, 7(3), Article 50, 2026. DOI: [10.1145/3809503](https://doi.org/10.1145/3809503).

> **Bibliographic and scientific scope.** This repository is an independent
> engineering PoC, not the paper's source code or a reproduction of its
> experiments. The requested paper-specific section numbering and future-work
> statements are treated as design motivation supplied in the project brief;
> verify the final publication text and page/section references before citing
> them academically. No clinical validation, regulatory status, or accuracy
> claim is implied.

## Files

- `ppg_bp_edge_kit.py` — deterministic Python 3.8+ simulator, integer SQA
  descriptors, mixed-precision quantization simulator, fixed-point RLS, and
  C99 header exporter.
- `test_ppg_bp_edge.py` — standard-library `unittest` checks.
- `ppg_bp_pulp.h` — generated C99 header for GAP8/Cortex-M-style toolchains.

## Implemented pipeline

1. **Pre-inference SQA gate.** A 625-sample (5 s × 125 Hz) unsigned 12-bit
   PPG window is assessed using pulse count, systolic/diastolic slope ratio,
   a dicrotic-rebound consistency proxy, and a first-difference burst-kurtosis
   descriptor. The gate decides whether the expensive BP core is woken.
   Feature output consists of a handful of scalar integers; the Python
   simulator does allocate temporary lists for clarity. The C header exposes
   a threshold predicate, while the acquisition firmware must implement the
   descriptor extraction in its own bounded scratch buffer.
2. **Mixed-precision depthwise-separable BP core.** Depthwise and pointwise
   weights independently support signed int2/int4/int8 simulation, with
   signed int8 activation quantization between stages. A compact deterministic
   1-D depthwise convolution, pointwise pooled head, and adaptive
   median-guided smoother provide SBP/DBP-like estimates. This is a
   quantization-behavior demonstrator, not a trained BP model.
3. **Patient-specific calibration.** A two-parameter affine recursive least
   squares (RLS) head updates Q15 coefficients and covariance using integer
   arithmetic. `calibration_demo()` uses 15 synthetic cuff-reference pairs
   to verify the adaptation mechanism. The 15 points are a PoC fixture, not
   evidence that a particular clinical protocol or population split has been
   reproduced.

## Quick start

```sh
python ppg_bp_edge_kit.py
```

The canonical module filename is `ppg_bp_edge_kit.py`; run the self-checks with:

```sh
python test_ppg_bp_edge.py
```

Expected final line:

```text
PASS: pulp-ppg-bp-edge-kit PoC verified
```

Generate the C header explicitly:

```sh
python ppg_bp_edge_kit.py --header ppg_bp_pulp.h
```

Optional simulation input is a JSON file containing exactly 625 integer
samples in the range 0–4095:

```sh
python ppg_bp_edge_kit.py --demo-json window.json
```

## Embedded integration notes

- Compile the generated header as C99: `cc -std=c99 -Wall -Wextra -Werror
  -c your_firmware.c`.
- The header provides Q15 RLS state initialization, prediction, and update,
  plus a threshold SQA predicate. It does **not** contain a complete acquisition driver,
  fixed-point morphology extractor, or full neural-network inference kernel.
  Port those kernels and validate their cycle count, stack use, and saturation
  behavior on the target MCU.
- The Python SQA function is an executable reference. Its convenience lists
  and Python integer objects are not a proof of a sub-0.5 KB target RAM
  footprint. A production C implementation should use streaming accumulators
  and a fixed-size peak tracker; measure linker map, stack high-water mark,
  and worst-case execution time on hardware.
- The model uses synthetic deterministic coefficients, not trained parameters.
  Replace them with calibrated/trained weights and a documented preprocessing
  contract before evaluating accuracy.
- BP estimation from PPG is sensitive to sensor placement, contact pressure,
  perfusion, temperature, motion, demographics, and calibration drift. Do not
  use these outputs for diagnosis, treatment, or clinical decisions.

## Test coverage

The unit tests check motion-burst rejection, inference stability across
int2/int4/int8 weight modes, more than 50% reduction in synthetic calibration
fixture MAE after 15 RLS updates, and C99 header content/export.

## License

MIT. Copyright (c) 2026 Bhawna Ahirwar.
