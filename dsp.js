/* dsp.js — STFT/iSTFT + UVR MDX-Net host (client-side vocal separation).
 *
 * Implements the exact UVR MDX inference algorithm (Anjok07/ultimatevocalremovergui,
 * lib_v5/tfc_tdf_v3.py STFT + separate.py demix), for the model:
 *   UVR-MDX-NET-Voc_FT.onnx  (aaatmy/uvr-mdx-net-onnx, byte-for-byte UVR release)
 *   n_fft 7680, hop 1024, dim_f 3072, 256 frames/chunk, compensate 1.021, 44.1 kHz stereo.
 *
 * No ONNX dependency here: the model runner is injected (browser: onnxruntime-web,
 * Node test: onnxruntime-node), so this file is testable in plain Node.
 * UMD: `VocalDSP` in the browser, `module.exports` in Node.
 */
(function (root, factory) {
    if (typeof module !== 'undefined' && module.exports) {
        module.exports = factory();
    } else {
        root.VocalDSP = factory();
    }
})(typeof self !== 'undefined' ? self : this, function () {
    'use strict';

    var SR = 44100;
    var N_FFT = 7680;
    var HOP = 1024;
    var DIM_F = 3072;
    var DIM_T = 256;
    var COMPENSATE = 1.021;
    var OVERLAP = 0.25; // same as UVR's default MDX overlap
    var CHUNK_SIZE = HOP * (DIM_T - 1); // 261120 samples
    var TRIM = N_FFT >> 1; // 3840
    var N_BINS = N_FFT / 2 + 1; // 3841

    // ---- windows -------------------------------------------------------
    function hannPeriodic(n) {
        var w = new Float64Array(n);
        for (var i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n);
        return w;
    }
    function hannSymmetric(n) {
        // np.hanning: 0.5 - 0.5*cos(2*pi*n/(M-1)), endpoints 0
        var w = new Float64Array(n);
        if (n === 1) { w[0] = 1; return w; }
        for (var i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1));
        return w;
    }
    var WIN = hannPeriodic(N_FFT);

    // ---- FFT: recursive mixed-radix Cooley-Tukey (factors of 7680: 2^9 * 3 * 5).
    // All work happens in a preallocated scratch pool (bump allocator, stack
    // discipline) so the hot path allocates nothing. Twiddle tables cached.
    var twiddleCache = {};
    function twiddles(n) {
        var t = twiddleCache[n];
        if (t) return t;
        var re = new Float64Array(n), im = new Float64Array(n);
        for (var k = 0; k < n; k++) {
            var a = -2 * Math.PI * k / n;
            re[k] = Math.cos(a); im[k] = Math.sin(a);
        }
        t = { re: re, im: im };
        twiddleCache[n] = t;
        return t;
    }
    var SCRATCH_LEN = 8 * N_FFT;
    var scratchRe = new Float64Array(SCRATCH_LEN);
    var scratchIm = new Float64Array(SCRATCH_LEN);
    var scratchTop = 0;
    function bump(n) {
        var off = scratchTop;
        scratchTop += n;
        if (scratchTop > SCRATCH_LEN) throw new Error('FFT scratch overflow');
        return off;
    }
    // Direct DFT for tiny prime sizes (3, 5) on scratch at (offRe, offIm).
    function fftTiny(offRe, offIm, n) {
        var W = twiddles(n);
        var aRe = new Float64Array(n), aIm = new Float64Array(n);
        for (var i = 0; i < n; i++) { aRe[i] = scratchRe[offRe + i]; aIm[i] = scratchIm[offIm + i]; }
        for (var k = 0; k < n; k++) {
            var sr = 0, si = 0;
            for (var m = 0; m < n; m++) {
                var wr = W.re[(k * m) % n], wi = W.im[(k * m) % n];
                sr += aRe[m] * wr - aIm[m] * wi;
                si += aRe[m] * wi + aIm[m] * wr;
            }
            scratchRe[offRe + k] = sr; scratchIm[offIm + k] = si;
        }
    }
    // Recursive FFT on scratch regions (offRe, offIm), length n.
    function fftScratch(offRe, offIm, n) {
        if (n === 1) return;
        if (n === 3 || n === 5) { fftTiny(offRe, offIm, n); return; }
        var p = 2;
        while (n % p !== 0) p++;
        var m = n / p;
        var W = twiddles(n);
        var base = scratchTop;
        var aOff = bump(n), aOffIm = bump(n);
        var sOff = bump(m), sOffIm = bump(m);
        for (var j = 0; j < p; j++) {
            for (var i = 0; i < m; i++) {
                scratchRe[sOff + i] = scratchRe[offRe + j + i * p];
                scratchIm[sOffIm + i] = scratchIm[offIm + j + i * p];
            }
            fftScratch(sOff, sOffIm, m);
            for (var k2 = 0; k2 < m; k2++) {
                var wr = W.re[(j * k2) % n], wi = W.im[(j * k2) % n];
                var ar = scratchRe[sOff + k2], ai = scratchIm[sOffIm + k2];
                scratchRe[aOff + j * m + k2] = ar * wr - ai * wi;
                scratchIm[aOffIm + j * m + k2] = ar * wi + ai * wr;
            }
        }
        var Wp = twiddles(p);
        for (var k1 = 0; k1 < p; k1++) {
            for (var k2b = 0; k2b < m; k2b++) {
                var sr = 0, si = 0;
                for (var j2 = 0; j2 < p; j2++) {
                    var wr2 = Wp.re[(j2 * k1) % p], wi2 = Wp.im[(j2 * k1) % p];
                    var br = scratchRe[aOff + j2 * m + k2b], bi = scratchIm[aOffIm + j2 * m + k2b];
                    sr += br * wr2 - bi * wi2;
                    si += br * wi2 + bi * wr2;
                }
                scratchRe[offRe + k2b + m * k1] = sr;
                scratchIm[offIm + k2b + m * k1] = si;
            }
        }
        scratchTop = base;
    }
    // Public FFT: in-place on re/im Float64Arrays (same length).
    function fft(re, im, inverse) {
        var n = re.length;
        if (n === 1) return;
        if (n === N_FFT && !inverse) { fft7680(re, im); return; }
        if (inverse) {
            for (var i = 0; i < n; i++) im[i] = -im[i];
            fft(re, im, false);
            for (var j = 0; j < n; j++) { re[j] /= n; im[j] = -im[j] / n; }
            return;
        }
        scratchTop = 0;
        var wOff = bump(n), wOffIm = bump(n);
        scratchRe.set(re, wOff);
        scratchIm.set(im, wOffIm);
        fftScratch(wOff, wOffIm, n);
        re.set(scratchRe.subarray(wOff, wOff + n));
        im.set(scratchIm.subarray(wOffIm, wOffIm + n));
        scratchTop = 0;
    }
    // ---- Fast path: four-step FFT for N = 512 x 15 = 7680 ----
    // X[k2 + 15*k1] = sum_n1 D[n1][k2] * W512^(n1*k1), with
    // D[n1][k2] = W_N^(n1*k2) * sum_n2 x[n1 + 512*n2] * W15^(n2*k2).
    // Step 1: 512 direct 15-point DFTs (strided columns), step 2: twiddle
    // multiply fused into the step-1 write, step 3: 15 iterative radix-2
    // 512-point DFTs. Allocation-free; ~5x faster than the recursive path.
    var W15re = new Float64Array(225), W15im = new Float64Array(225);
    for (var a15 = 0; a15 < 15; a15++) for (var b15 = 0; b15 < 15; b15++) {
        var ang15 = -2 * Math.PI * a15 * b15 / 15;
        W15re[a15 * 15 + b15] = Math.cos(ang15); W15im[a15 * 15 + b15] = Math.sin(ang15);
    }
    var WNr = new Float64Array(N_FFT), WNi = new Float64Array(N_FFT);
    for (var tn1 = 0; tn1 < 512; tn1++) for (var tk2 = 0; tk2 < 15; tk2++) {
        var angN = -2 * Math.PI * tn1 * tk2 / N_FFT;
        WNr[tn1 * 15 + tk2] = Math.cos(angN); WNi[tn1 * 15 + tk2] = Math.sin(angN);
    }
    var REV512 = new Uint16Array(512);
    for (var ri = 0; ri < 512; ri++) {
        var rv = 0, rx = ri;
        for (var rb = 0; rb < 9; rb++) { rv = (rv << 1) | (rx & 1); rx >>= 1; }
        REV512[ri] = rv;
    }
    var STAGE_TW = [];
    for (var ss = 1; ss <= 9; ss++) {
        var slen = 1 << ss, shalf = slen >> 1;
        var str = new Float64Array(shalf), sti = new Float64Array(shalf);
        for (var sk = 0; sk < shalf; sk++) {
            var sang = -2 * Math.PI * sk / slen;
            str[sk] = Math.cos(sang); sti[sk] = Math.sin(sang);
        }
        STAGE_TW.push({ re: str, im: sti });
    }
    var colRe = new Float64Array(512), colIm = new Float64Array(512);
    var workRe = new Float64Array(N_FFT), workIm = new Float64Array(N_FFT);
    var gRe = new Float64Array(15), gIm = new Float64Array(15);
    function dft512(re, im) { // in-place iterative radix-2, length 512
        for (var i = 0; i < 512; i++) {
            var j = REV512[i];
            if (j > i) {
                var tr = re[i]; re[i] = re[j]; re[j] = tr;
                var ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }
        for (var s = 0; s < 9; s++) {
            var len = 1 << (s + 1), half = len >> 1;
            var tw = STAGE_TW[s];
            for (var base = 0; base < 512; base += len) {
                for (var k = 0; k < half; k++) {
                    var wr = tw.re[k], wi = tw.im[k];
                    var u = base + k, v = u + half;
                    var vr = re[v] * wr - im[v] * wi;
                    var vi = re[v] * wi + im[v] * wr;
                    re[v] = re[u] - vr; im[v] = im[u] - vi;
                    re[u] += vr; im[u] += vi;
                }
            }
        }
    }
    function fft7680(re, im) {
        var n1, n2, k2, k1;
        // Steps 1+2: DFT15 over x[n1 + 512*n2], twiddle, store work[n1*15 + k2].
        for (n1 = 0; n1 < 512; n1++) {
            for (n2 = 0; n2 < 15; n2++) {
                gRe[n2] = re[n1 + 512 * n2];
                gIm[n2] = im[n1 + 512 * n2];
            }
            var wBase = n1 * 15;
            for (k2 = 0; k2 < 15; k2++) {
                var sr = 0, si = 0;
                var row = k2 * 15;
                for (n2 = 0; n2 < 15; n2++) {
                    var wr = W15re[row + n2], wi = W15im[row + n2];
                    sr += gRe[n2] * wr - gIm[n2] * wi;
                    si += gRe[n2] * wi + gIm[n2] * wr;
                }
                var tr = WNr[wBase + k2], ti = WNi[wBase + k2];
                workRe[wBase + k2] = sr * tr - si * ti;
                workIm[wBase + k2] = sr * ti + si * tr;
            }
        }
        // Step 3: 15 x DFT512 over work[n1*15 + k2] -> out[k2 + 15*k1].
        for (k2 = 0; k2 < 15; k2++) {
            for (n1 = 0; n1 < 512; n1++) {
                colRe[n1] = workRe[n1 * 15 + k2];
                colIm[n1] = workIm[n1 * 15 + k2];
            }
            dft512(colRe, colIm);
            for (k1 = 0; k1 < 512; k1++) {
                re[k2 + 15 * k1] = colRe[k1];
                im[k2 + 15 * k1] = colIm[k1];
            }
        }
    }
    // Reusable frame buffers for rfft/irfft (no allocation in the STFT loop).
    var frameRe = new Float64Array(N_FFT);
    var frameIm = new Float64Array(N_FFT);
    // Real FFT: frame (Float64Array length N_FFT) -> first N_BINS bins, written
    // into outRe/outIm (Float64Array length N_BINS).
    function rfftInto(frame, outRe, outIm) {
        frameRe.set(frame);
        frameIm.fill(0);
        fft(frameRe, frameIm, false);
        outRe.set(frameRe.subarray(0, N_BINS));
        outIm.set(frameIm.subarray(0, N_BINS));
    }
    // Inverse real FFT: bins (length N_BINS) -> full frame, written into out.
    function irfftInto(binRe, binIm, out) {
        for (var k = 0; k < N_BINS; k++) { frameRe[k] = binRe[k]; frameIm[k] = binIm[k]; }
        for (var k2 = N_BINS; k2 < N_FFT; k2++) {
            var kc = N_FFT - k2;
            frameRe[k2] = binRe[kc]; frameIm[k2] = -binIm[kc];
        }
        fft(frameRe, frameIm, true);
        out.set(frameRe);
    }

    // ---- STFT / iSTFT (torch.stft/istft conventions: center=True reflect pad,
    // periodic Hann, hop 1024). One channel at a time.
    // stft returns { re, im } Float64Arrays of shape [frames * N_BINS] (frame-major).
    function stftChannel(x) {
        var L = x.length;
        var frames = Math.floor(L / HOP) + 1;
        var paddedLen = L + N_FFT; // L + 2*TRIM
        var xp = new Float64Array(paddedLen);
        for (var i = 0; i < L; i++) xp[i + TRIM] = x[i];
        for (var k = 0; k < TRIM; k++) { // reflect
            xp[TRIM - 1 - k] = x[k + 1];
            xp[TRIM + L + k] = x[L - 2 - k];
        }
        var re = new Float64Array(frames * N_BINS);
        var im = new Float64Array(frames * N_BINS);
        var frame = new Float64Array(N_FFT);
        var binRe = new Float64Array(N_BINS), binIm = new Float64Array(N_BINS);
        for (var f = 0; f < frames; f++) {
            var start = f * HOP;
            for (var n = 0; n < N_FFT; n++) frame[n] = xp[start + n] * WIN[n];
            rfftInto(frame, binRe, binIm);
            re.set(binRe, f * N_BINS);
            im.set(binIm, f * N_BINS);
        }
        return { re: re, im: im, frames: frames };
    }
    // istft: spec { re, im } frame-major [frames * N_BINS]; returns Float64Array
    // of length (frames-1)*HOP (center-trimmed, like torch.istft center=True).
    function istftChannel(spec) {
        var frames = spec.frames;
        var outLen = (frames - 1) * HOP + N_FFT;
        var y = new Float64Array(outLen);
        var env = new Float64Array(outLen);
        var binRe = new Float64Array(N_BINS), binIm = new Float64Array(N_BINS);
        var frame = new Float64Array(N_FFT);
        for (var f = 0; f < frames; f++) {
            binRe.set(spec.re.subarray(f * N_BINS, (f + 1) * N_BINS));
            binIm.set(spec.im.subarray(f * N_BINS, (f + 1) * N_BINS));
            irfftInto(binRe, binIm, frame);
            var start = f * HOP;
            for (var n = 0; n < N_FFT; n++) {
                y[start + n] += frame[n] * WIN[n];
                env[start + n] += WIN[n] * WIN[n];
            }
        }
        for (var i = 0; i < outLen; i++) y[i] = env[i] > 1e-10 ? y[i] / env[i] : 0;
        return y.subarray(TRIM, outLen - TRIM);
    }

    // ---- MDX host ------------------------------------------------------
    // mix: [Float64Array L, Float64Array R] at 44.1 kHz.
    // runModel: async (inputFloat32Array [1*4*3072*256]) => Float32Array output same size.
    // onProgress(doneChunks, totalChunks) optional.
    // Returns { vocals: [Float32Array, Float32Array], instrumental: [Float32Array, Float32Array] }.
    async function separateMix(mix, runModel, onProgress) {
        var L = mix[0].length;
        var genSize = CHUNK_SIZE - 2 * TRIM;
        var pad = genSize + TRIM - (L % genSize);
        var mixLen = TRIM + L + pad;
        var mixture = [new Float64Array(mixLen), new Float64Array(mixLen)];
        for (var ch = 0; ch < 2; ch++) mixture[ch].set(mix[ch], TRIM);
        var step = Math.floor((1 - OVERLAP) * CHUNK_SIZE);
        var totalChunks = Math.ceil(mixLen / step);
        var result = [new Float64Array(mixLen), new Float64Array(mixLen)];
        var divider = [new Float64Array(mixLen), new Float64Array(mixLen)];
        var chunkIdx = 0;
        for (var start = 0; start < mixLen; start += step, chunkIdx++) {
            var end = Math.min(start + CHUNK_SIZE, mixLen);
            var actual = end - start;
            var win = hannSymmetric(actual);
            // STFT per channel of this chunk (zero-padded to CHUNK_SIZE)
            var specs = [];
            for (var c = 0; c < 2; c++) {
                var part = new Float64Array(CHUNK_SIZE);
                part.set(mixture[c].subarray(start, end));
                specs.push(stftChannel(part)); // 256 frames
            }
            // Build model input [1,4,3072,256]: planes Lre, Lim, Rre, Rim; zero bins 0..2.
            var input = new Float32Array(4 * DIM_F * DIM_T);
            for (var f = 0; f < DIM_T; f++) {
                for (var b = 0; b < DIM_F; b++) {
                    var v;
                    v = b < 3 ? 0 : specs[0].re[f * N_BINS + b];
                    input[(0 * DIM_F + b) * DIM_T + f] = v;
                    v = b < 3 ? 0 : specs[0].im[f * N_BINS + b];
                    input[(1 * DIM_F + b) * DIM_T + f] = v;
                    v = b < 3 ? 0 : specs[1].re[f * N_BINS + b];
                    input[(2 * DIM_F + b) * DIM_T + f] = v;
                    v = b < 3 ? 0 : specs[1].im[f * N_BINS + b];
                    input[(3 * DIM_F + b) * DIM_T + f] = v;
                }
            }
            var output = await runModel(input);
            // Output -> per-channel complex spec, zero-padded bins 3072..3840 -> iSTFT.
            var outSpecs = [];
            for (var c2 = 0; c2 < 2; c2++) {
                var ore = new Float64Array(DIM_T * N_BINS);
                var oim = new Float64Array(DIM_T * N_BINS);
                for (var f2 = 0; f2 < DIM_T; f2++) {
                    for (var b2 = 0; b2 < DIM_F; b2++) {
                        ore[f2 * N_BINS + b2] = output[((c2 * 2 + 0) * DIM_F + b2) * DIM_T + f2];
                        oim[f2 * N_BINS + b2] = output[((c2 * 2 + 1) * DIM_F + b2) * DIM_T + f2];
                    }
                }
                outSpecs.push(istftChannel({ re: ore, im: oim, frames: DIM_T }));
            }
            for (var c3 = 0; c3 < 2; c3++) {
                var wave = outSpecs[c3]; // length CHUNK_SIZE
                for (var n = 0; n < actual; n++) {
                    result[c3][start + n] += wave[n] * win[n];
                    divider[c3][start + n] += win[n];
                }
            }
            if (onProgress) onProgress(chunkIdx + 1, totalChunks);
            // Let the UI breathe between chunks.
            await new Promise(function (res) { setTimeout(res, 0); });
        }
        var vocals = [new Float32Array(L), new Float32Array(L)];
        var instrumental = [new Float32Array(L), new Float32Array(L)];
        for (var c4 = 0; c4 < 2; c4++) {
            for (var i = 0; i < L; i++) {
                var d = divider[c4][TRIM + i];
                var v = d > 1e-8 ? result[c4][TRIM + i] / d : 0;
                v *= COMPENSATE;
                vocals[c4][i] = v;
                instrumental[c4][i] = mix[c4][i] - v;
            }
        }
        return { vocals: vocals, instrumental: instrumental };
    }

    // Peak-normalize a stereo pair in place to |peak| <= target (prevents clipping in WAV export).
    function peakNormalize(pair, target) {
        var peak = 0;
        for (var c = 0; c < 2; c++) {
            var a = pair[c];
            for (var i = 0; i < a.length; i++) {
                var v = Math.abs(a[i]);
                if (v > peak) peak = v;
            }
        }
        if (peak > target && peak > 0) {
            var g = target / peak;
            for (var c2 = 0; c2 < 2; c2++) {
                var a2 = pair[c2];
                for (var j = 0; j < a2.length; j++) a2[j] *= g;
            }
            return g;
        }
        return 1;
    }

    return {
        SR: SR, N_FFT: N_FFT, HOP: HOP, DIM_F: DIM_F, DIM_T: DIM_T,
        COMPENSATE: COMPENSATE, OVERLAP: OVERLAP, CHUNK_SIZE: CHUNK_SIZE,
        fft: fft, rfftInto: rfftInto, irfftInto: irfftInto,
        hannPeriodic: hannPeriodic, hannSymmetric: hannSymmetric,
        stftChannel: stftChannel, istftChannel: istftChannel,
        separateMix: separateMix, peakNormalize: peakNormalize
    };
});
