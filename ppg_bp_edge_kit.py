# Copyright (c) 2026 Bhawna Ahirwar | MIT License
"""TinyML PPG blood-pressure edge PoC.

Zero third-party dependencies.  The Python model is a deterministic simulation
and C99 header generator; it is not a clinically validated BP device.
"""
from __future__ import print_function
import json
import math

FS = 125
WINDOW_SECONDS = 5
WINDOW_SAMPLES = FS * WINDOW_SECONDS
Q = 15
Q15 = 1 << Q
HEADER_NAME = "ppg_bp_pulp.h"


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _round_div(n, d):
    if d == 0:
        raise ZeroDivisionError("fixed-point divisor is zero")
    if n >= 0:
        return (n + d // 2) // d
    return -((-n + d // 2) // d)


def _mean(xs):
    return sum(xs) / float(len(xs)) if xs else 0.0


def _median(xs):
    ys = sorted(xs)
    n = len(ys)
    if not n:
        return 0.0
    return float(ys[n // 2]) if n & 1 else (ys[n // 2 - 1] + ys[n // 2]) / 2.0


def _local_peaks(x, min_distance=8, threshold=None):
    peaks = []
    if len(x) < 3:
        return peaks
    for i in range(1, len(x) - 1):
        if x[i] >= x[i - 1] and x[i] > x[i + 1]:
            if threshold is None or x[i] >= threshold:
                if not peaks or i - peaks[-1] >= min_distance:
                    peaks.append(i)
                elif x[i] > x[peaks[-1]]:
                    peaks[-1] = i
    return peaks


def _morphology_features(ppg):
    """Integer descriptors over one 625-sample unsigned 12-bit PPG window."""
    if len(ppg) != WINDOW_SAMPLES:
        raise ValueError("PPG window must contain exactly 625 samples")
    x = [int(_clamp(int(v), 0, 4095)) for v in ppg]
    peaks = _local_peaks(x, 35)
    troughs = _local_peaks([-v for v in x], 35)
    # Robust baseline and peak/trough excursion.
    baseline = sorted(x)[len(x) // 2]
    amplitude = max(1, max(x) - min(x))
    # Systolic upstroke and post-peak downslope magnitudes, in ADC counts/sample.
    up = []
    down = []
    for p in peaks:
        left = max(0, p - 12)
        right = min(len(x) - 1, p + 18)
        up.append(max(0, x[p] - min(x[left:p + 1])) // max(1, p - left))
        down.append(max(0, x[p] - min(x[p:right + 1])) // max(1, right - p))
    slope_ratio_q8 = (sum(up) * 256 // max(1, sum(down))) if up else 0
    # Notch proxy: after each systolic peak, count a local rebound in a bounded interval.
    notch_hits = 0
    for p in peaks:
        end = min(len(x) - 2, p + 30)
        start = min(end, p + 5)
        if end > start:
            valley = min(range(start, end + 1), key=lambda j: x[j])
            if valley < end and x[valley + 1] - x[valley] >= max(2, amplitude // 40):
                notch_hits += 1
    notch_consistency_q8 = (notch_hits * 256 // max(1, len(peaks))) if peaks else 0
    # Motion burst kurtosis proxy using first differences and integer moments.
    diffs = [abs(x[i] - x[i - 1]) for i in range(1, len(x))]
    md = sum(diffs) // max(1, len(diffs))
    centered = [abs(d - md) for d in diffs]
    m2 = sum(v * v for v in centered) // max(1, len(centered))
    m4 = sum(v * v * v * v for v in centered) // max(1, len(centered))
    kurtosis_q8 = (m4 * 256 // max(1, m2 * m2)) if m2 else 0
    # Compact diagnostic structure: all values are scalar integers.
    return {
        "peak_count": len(peaks),
        "slope_ratio_q8": int(slope_ratio_q8),
        "notch_consistency_q8": int(notch_consistency_q8),
        "motion_kurtosis_q8": int(kurtosis_q8),
        "amplitude": int(amplitude),
        "baseline": int(baseline),
    }


class IntegerSQAGate:
    """Pre-inference SQA gate. Scratch state is O(1); input is caller-owned."""
    def __init__(self, min_peaks=3, max_peaks=12, min_amplitude=12,
                 max_kurtosis_q8=1200, min_slope_q8=32, max_slope_q8=2048):
        self.min_peaks = int(min_peaks)
        self.max_peaks = int(max_peaks)
        self.min_amplitude = int(min_amplitude)
        self.max_kurtosis_q8 = int(max_kurtosis_q8)
        self.min_slope_q8 = int(min_slope_q8)
        self.max_slope_q8 = int(max_slope_q8)

    def evaluate(self, ppg):
        f = _morphology_features(ppg)
        reasons = []
        if not self.min_peaks <= f["peak_count"] <= self.max_peaks:
            reasons.append("pulse_count")
        if f["amplitude"] < self.min_amplitude:
            reasons.append("low_perfusion")
        if f["motion_kurtosis_q8"] > self.max_kurtosis_q8:
            reasons.append("motion_burst")
        if f["peak_count"] and not self.min_slope_q8 <= f["slope_ratio_q8"] <= self.max_slope_q8:
            reasons.append("slope_morphology")
        # Notch score is diagnostic; weak/absent notches alone do not reject.
        return {"accept": not reasons, "features": f, "reasons": reasons}


def _quantize_weight(value, bits):
    if bits not in (2, 4, 8):
        raise ValueError("weight precision must be 2, 4, or 8 bits")
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    scale = max(abs(float(value)) / max(1, hi), 1e-8)
    q = int(round(float(value) / scale))
    return int(_clamp(q, lo, hi)), scale


def _q8_activation(x):
    return int(_clamp(int(round(float(x) * 127.0)), -128, 127))


def _make_weights(seed, bits):
    # Deterministic tiny depthwise-separable network weights.
    vals = [math.sin((i + 1) * (seed + 1) * 0.173) * 0.35 for i in range(18)]
    qvals, scales = [], []
    for v in vals:
        q, s = _quantize_weight(v, bits)
        qvals.append(q)
        scales.append(s)
    return qvals, scales


def _smooth_morphological(values):
    """Adaptive 3/5-tap integer low-pass; preserve sharp systolic excursions."""
    if len(values) < 3:
        return list(values)
    out = []
    for i, v in enumerate(values):
        radius = 2 if i > 1 and i < len(values) - 2 else 1
        w = values[max(0, i - radius):min(len(values), i + radius + 1)]
        med = _median(w)
        local_range = max(w) - min(w)
        alpha_num = 3 if local_range > 0.35 else 1
        alpha_den = 4 if local_range > 0.35 else 2
        out.append((alpha_num * float(v) + (alpha_den - alpha_num) * med) / alpha_den)
    return out


class MixedPrecisionBPNet:
    """Small simulated 1-D depthwise-separable regressor.

    `precision_map` assigns the depthwise and pointwise weight precision.
    Activations are explicitly quantized to signed int8 between stages.
    """
    def __init__(self, depthwise_bits=4, pointwise_bits=8):
        if depthwise_bits not in (2, 4, 8) or pointwise_bits not in (2, 4, 8):
            raise ValueError("precisions must be int2, int4, or int8")
        self.depthwise_bits = depthwise_bits
        self.pointwise_bits = pointwise_bits
        self.dw_q, self.dw_scales = _make_weights(3, depthwise_bits)
        self.pw_q, self.pw_scales = _make_weights(11, pointwise_bits)

    def infer(self, ppg):
        if len(ppg) != WINDOW_SAMPLES:
            raise ValueError("PPG window must contain exactly 625 samples")
        # Normalize around median; fixed-window downsampling keeps compute bounded.
        med = _median(ppg)
        stride = 25
        x = [((float(ppg[i]) - med) / 1024.0) for i in range(0, len(ppg), stride)]
        x = [_q8_activation(v) / 127.0 for v in x]
        # Depthwise 3-tap convolution, per-channel quantized weights.
        dw = []
        for i in range(len(x)):
            acc = 0.0
            for k in range(3):
                idx = _clamp(i + k - 1, 0, len(x) - 1)
                wi = self.dw_q[k] * self.dw_scales[k]
                acc += x[idx] * wi
            dw.append(max(0.0, acc))
        dw = [_q8_activation(v) / 127.0 for v in dw]
        # Pointwise projection + two pooled features; remaining weights are head coefficients.
        pooled = [_mean(dw), max(dw) if dw else 0.0, _mean([abs(v) for v in x])]
        coeff = [self.pw_q[i] * self.pw_scales[i] for i in range(3)]
        raw = sum(pooled[i] * coeff[i] for i in range(3))
        # BP estimates in mmHg; deterministic subject-agnostic prior.
        sbp = 118.0 + 38.0 * raw + 9.0 * pooled[2]
        dbp = 76.0 + 22.0 * raw + 5.0 * pooled[2]
        # Adaptive notch-aware smoothing on two pseudo-waveform peak tracks.
        smooth = _smooth_morphological([sbp, (sbp + dbp) / 2.0, dbp])
        return {"sbp": float(smooth[0]), "dbp": float(smooth[-1]),
                "features": [float(v) for v in pooled]}


class FixedPointRLS:
    """Two-parameter affine RLS in Q15, no floating point in update path.

    Input features are Q15; coefficients/covariance are Q15. The initialization
    uses a diagonal covariance. `predict_q15` and `update_q15` are integer-only.
    """
    def __init__(self, lambda_q15=32700, p0_q15=8 * Q15):
        if not 1 <= lambda_q15 <= Q15:
            raise ValueError("lambda_q15 must be in [1, 32768]")
        self.lam = int(lambda_q15)
        self.theta = [0, 0]  # offset and gain in Q15
        self.p = [[int(p0_q15), 0], [0, int(p0_q15)]]

    def predict_q15(self, feature_q15):
        return _clamp(_round_div(self.theta[0] * Q15 + self.theta[1] * int(feature_q15), Q15),
                      -32768 * Q15, 32767 * Q15)

    def update_q15(self, feature_q15, target_q15):
        x = [Q15, int(feature_q15)]
        # P*x in Q15.
        px = [_round_div(self.p[i][0] * x[0] + self.p[i][1] * x[1], Q15) for i in range(2)]
        denom = self.lam + _round_div(x[0] * px[0] + x[1] * px[1], Q15)
        if denom <= 0:
            return
        k = [_round_div(px[i] * Q15, denom) for i in range(2)]
        yhat = self.predict_q15(feature_q15)
        err = int(target_q15) - yhat
        self.theta = [_clamp(self.theta[i] + _round_div(k[i] * err, Q15),
                             -16 * Q15, 16 * Q15) for i in range(2)]
        # P <- (P - K*x'P) / lambda, fixed-point and symmetrized.
        old = [row[:] for row in self.p]
        for i in range(2):
            for j in range(2):
                correction = _round_div(k[i] * (old[0][j] * x[0] + old[1][j] * x[1]), Q15)
                self.p[i][j] = _clamp(_round_div((old[i][j] - correction) * Q15, self.lam),
                                      -128 * Q15, 128 * Q15)
        off = _round_div(self.p[0][1] + self.p[1][0], 2)
        self.p[0][1] = self.p[1][0] = off

    def calibrate(self, feature_values, reference_values):
        if len(feature_values) != len(reference_values):
            raise ValueError("feature and reference lengths differ")
        for x, y in zip(feature_values, reference_values):
            self.update_q15(int(x), int(y))
        return self

    def predict(self, feature):
        return self.predict_q15(int(round(float(feature) * Q15))) / float(Q15)


def calibration_demo():
    # 15 cuff points: raw cross-subject estimate has a fixed offset and gain error.
    xs = [-1.0 + i * (2.0 / 14.0) for i in range(15)]
    refs = [112.0 + 18.0 * x for x in xs]
    raw = [132.0 + 25.0 * x for x in xs]
    features_q15 = [int(round(x * Q15)) for x in raw]
    targets_q15 = [int(round(y * Q15)) for y in refs]
    model = FixedPointRLS()
    before = _mean([abs(a - b) for a, b in zip(raw, refs)])
    model.calibrate(features_q15, targets_q15)
    after = _mean([abs(model.predict_q15(x) / float(Q15) - y)
                   for x, y in zip(features_q15, refs)])
    return {"before_mae": before, "after_mae": after,
            "reduction": 1.0 - after / max(before, 1e-9), "samples": 15}


def _c_array(name, values):
    return "static const int16_t %s[%d] = {%s};" % (
        name, len(values), ", ".join(str(int(v)) for v in values))


def generate_c_header(path=HEADER_NAME):
    """Write a portable C99 fixed-point inference/SQA/RLS parameter header."""
    dw, _ = _make_weights(3, 4)
    pw, _ = _make_weights(11, 8)
    lines = [
        "/* Copyright (c) 2026 Bhawna Ahirwar | MIT License */",
        "#ifndef PPG_BP_PULP_H", "#define PPG_BP_PULP_H",
        "#include <stdint.h>", "#include <stddef.h>",
        "#define PPG_BP_FS 125", "#define PPG_BP_WINDOW_SAMPLES 625",
        "#define PPG_BP_Q15 32768", "#define PPG_BP_DW_BITS 4",
        "#define PPG_BP_PW_BITS 8",
        _c_array("ppg_bp_dw_weights_q", dw),
        _c_array("ppg_bp_pw_weights_q", pw),
        "typedef struct { int32_t theta_q15[2]; int32_t p_q15[2][2]; } ppg_bp_rls_t;",
        "typedef struct { uint8_t accept; uint16_t peak_count; uint32_t motion_kurtosis_q8; } ppg_bp_sqa_t;",
        "static inline int32_t ppg_bp_sat32(int64_t x) {",
        "  return x > INT32_MAX ? INT32_MAX : (x < INT32_MIN ? INT32_MIN : (int32_t)x);",
        "}",
        "static inline int32_t ppg_bp_round_div(int64_t n, int32_t d) {",
        "  if (d == 0) return 0;",
        "  return (int32_t)(n >= 0 ? (n + d/2)/d : -((-n + d/2)/d));",
        "}",
        "static inline int32_t ppg_bp_rls_predict(const ppg_bp_rls_t *s, int32_t x_q15) {",
        "  return ppg_bp_sat32((int64_t)s->theta_q15[0] + ppg_bp_round_div((int64_t)s->theta_q15[1]*x_q15, PPG_BP_Q15));",
        "}",
        "static inline void ppg_bp_rls_init(ppg_bp_rls_t *s) {",
        "  s->theta_q15[0]=0; s->theta_q15[1]=0;",
        "  s->p_q15[0][0]=8*PPG_BP_Q15; s->p_q15[0][1]=0;",
        "  s->p_q15[1][0]=0; s->p_q15[1][1]=8*PPG_BP_Q15;",
        "}",
        "static inline void ppg_bp_rls_update(ppg_bp_rls_t *s, int32_t x_q15, int32_t target_q15, int32_t lambda_q15) {",
        "  int32_t x[2]={PPG_BP_Q15,x_q15}, px[2], k[2], old[2][2], denom, err;",
        "  int32_t pred=ppg_bp_rls_predict(s,x_q15); int i,j;",
        "  if(lambda_q15<=0 || lambda_q15>PPG_BP_Q15) return;",
        "  for(i=0;i<2;i++) for(j=0;j<2;j++) old[i][j]=s->p_q15[i][j];",
        "  for(i=0;i<2;i++) px[i]=ppg_bp_round_div((int64_t)old[i][0]*x[0]+(int64_t)old[i][1]*x[1],PPG_BP_Q15);",
        "  denom=lambda_q15+ppg_bp_round_div((int64_t)x[0]*px[0]+(int64_t)x[1]*px[1],PPG_BP_Q15);",
        "  if(denom<=0) return;",
        "  for(i=0;i<2;i++) k[i]=ppg_bp_round_div((int64_t)px[i]*PPG_BP_Q15,denom);",
        "  err=target_q15-pred;",
        "  for(i=0;i<2;i++) s->theta_q15[i]=ppg_bp_sat32((int64_t)s->theta_q15[i]+ppg_bp_round_div((int64_t)k[i]*err,PPG_BP_Q15));",
        "  { int32_t np[2][2];",
        "    for(i=0;i<2;i++) for(j=0;j<2;j++) {",
        "      int32_t xp=ppg_bp_round_div((int64_t)old[0][j]*x[0]+(int64_t)old[1][j]*x[1],PPG_BP_Q15);",
        "      int64_t v=(int64_t)old[i][j]-ppg_bp_round_div((int64_t)k[i]*xp,PPG_BP_Q15);",
        "      np[i][j]=ppg_bp_sat32((v*PPG_BP_Q15)/lambda_q15);",
        "    }",
        "    s->p_q15[0][0]=np[0][0]; s->p_q15[1][1]=np[1][1];",
        "    s->p_q15[0][1]=s->p_q15[1][0]=ppg_bp_round_div((int64_t)np[0][1]+np[1][0],2);",
        "  }",
        "}",
        "/* SQA policy thresholds; caller computes integer morphology descriptors. */",
        "static inline uint8_t ppg_bp_sqa_accept(uint16_t peaks, uint16_t amplitude, uint32_t kurtosis_q8) {",
        "  return (uint8_t)(peaks >= 3u && peaks <= 12u && amplitude >= 12u && kurtosis_q8 <= 1200u);",
        "}",
        "#endif /* PPG_BP_PULP_H */", ""
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


def simulate_window(ppg, precision=(4, 8)):
    gate = IntegerSQAGate().evaluate(ppg)
    result = {"sqa": gate, "dnn_woken": bool(gate["accept"]), "bp": None}
    if gate["accept"]:
        result["bp"] = MixedPrecisionBPNet(*precision).infer(ppg)
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description="PPG BP TinyML PoC")
    parser.add_argument("--header", default=HEADER_NAME)
    parser.add_argument("--demo-json", help="optional JSON file with 625 integer PPG samples")
    args = parser.parse_args()
    generate_c_header(args.header)
    report = {"header": args.header, "calibration": calibration_demo()}
    if args.demo_json:
        with open(args.demo_json, "r", encoding="utf-8") as f:
            report["simulation"] = simulate_window(json.load(f))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
