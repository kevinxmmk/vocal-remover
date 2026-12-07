/* Vocal Remover — browser app.
 * Client-side stem separation: UVR-MDX-NET-Voc_FT ONNX model via onnxruntime-web,
 * host DSP (STFT/chunking/overlap-add) from dsp.js. No server, no upload, no key.
 */
(function () {
    'use strict';

    var MODEL_URL = 'https://huggingface.co/aaatmy/uvr-mdx-net-onnx/resolve/main/UVR-MDX-NET-Voc_FT.onnx';
    var MODEL_SHA256 = '534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111';
    var MODEL_BYTES = 66762490;
    var CACHE_NAME = 'vocal-remover-v1';
    var ORT_VERSION = '1.18.0';
    var SR = 44100;

    var $ = function (id) { return document.getElementById(id); };
    var fileInput = $('fileInput'), fileInfo = $('fileInfo');
    var modelStatus = $('modelStatus'), modelBtn = $('modelBtn');
    var modelProgress = $('modelProgress'), modelBar = $('modelBar'), modelPct = $('modelPct');
    var goBtn = $('goBtn'), sepProgress = $('sepProgress'), sepBar = $('sepBar'), sepStatus = $('sepStatus');
    var results = $('results');
    var vocalAudio = $('vocalAudio'), instrAudio = $('instrAudio');
    var vocalDl = $('vocalDl'), instrDl = $('instrDl');

    var audioFile = null;      // File chosen by the user
    var audioData = null;      // { L: Float64Array, R: Float64Array } at 44.1 kHz
    var session = null;        // ort InferenceSession
    var modelBuf = null;       // ArrayBuffer of the verified model
    var running = false;

    function fmtMB(n) { return (n / 1048576).toFixed(1) + ' MB'; }
    function fmtTime(sec) {
        sec = Math.max(0, Math.round(sec));
        var m = Math.floor(sec / 60), s = sec % 60;
        return m > 0 ? m + ' mnt ' + s + ' dtk' : s + ' dtk';
    }
    function setStatus(msg, isError) {
        sepStatus.textContent = msg;
        sepStatus.className = 'status' + (isError ? ' error' : '');
    }
    function hex(buf) {
        var b = new Uint8Array(buf), s = '';
        for (var i = 0; i < b.length; i++) s += ('0' + b[i].toString(16)).slice(-2);
        return s;
    }
    async function sha256(buf) {
        return hex(await crypto.subtle.digest('SHA-256', buf));
    }

    // ---------- model ----------
    async function fetchWithProgress(url, onProgress) {
        var res = await fetch(url);
        if (!res.ok) throw new Error('Unduh model gagal (HTTP ' + res.status + ')');
        var total = parseInt(res.headers.get('Content-Length') || MODEL_BYTES, 10);
        if (!res.body || !res.body.getReader) return { buf: await res.arrayBuffer(), total: total };
        var reader = res.body.getReader();
        var chunks = [], received = 0;
        for (;;) {
            var r = await reader.read();
            if (r.done) break;
            chunks.push(r.value);
            received += r.value.length;
            onProgress(received, total);
        }
        var buf = new Uint8Array(received), off = 0;
        for (var i = 0; i < chunks.length; i++) { buf.set(chunks[i], off); off += chunks[i].length; }
        return { buf: buf.buffer, total: total };
    }
    async function loadModelFromCache() {
        try {
            var cache = await caches.open(CACHE_NAME);
            var res = await cache.match(MODEL_URL);
            if (!res) return null;
            var buf = await res.arrayBuffer();
            if (buf.byteLength !== MODEL_BYTES) return null;
            if ((await sha256(buf)) !== MODEL_SHA256) return null;
            return buf;
        } catch (e) { return null; }
    }
    async function ensureModel() {
        if (session) return true;
        modelBtn.disabled = true;
        try {
            modelStatus.textContent = 'Mengecek model tersimpan…';
            var buf = await loadModelFromCache();
            if (!buf) {
                modelStatus.textContent = 'Mengunduh model (67 MB)…';
                modelProgress.hidden = false;
                var dl = await fetchWithProgress(MODEL_URL, function (got, total) {
                    var pct = total ? Math.round(100 * got / total) : 0;
                    modelBar.style.width = pct + '%';
                    modelPct.textContent = fmtMB(got) + ' / ' + fmtMB(total) + ' (' + pct + '%)';
                });
                buf = dl.buf;
                if (buf.byteLength !== MODEL_BYTES) throw new Error('Ukuran model tidak cocok (' + buf.byteLength + ' byte). Coba lagi.');
                modelStatus.textContent = 'Memeriksa keaslian model (SHA-256)…';
                if ((await sha256(buf)) !== MODEL_SHA256) throw new Error('SHA-256 model tidak cocok — unduhan rusak. Coba lagi.');
                try {
                    var cache = await caches.open(CACHE_NAME);
                    await cache.put(MODEL_URL, new Response(buf.slice(0)));
                } catch (e) { /* cache gagal: tetap lanjut, model tetap bisa dipakai sesi ini */ }
                modelBar.style.width = '100%';
                modelPct.textContent = fmtMB(buf.byteLength) + ' — tersimpan di HP.';
            } else {
                modelPct.textContent = 'Model sudah tersimpan (' + fmtMB(buf.byteLength) + '), SHA-256 cocok.';
            }
            modelBuf = buf;
            modelStatus.textContent = 'Menyiapkan model…';
            ort.env.wasm.numThreads = 1; // 1.18.0 non-threaded SIMD build; tanpa COOP/COEP
            ort.env.wasm.simd = true;
            ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@' + ORT_VERSION + '/dist/';
            session = await ort.InferenceSession.create(new Uint8Array(buf), {
                executionProviders: ['wasm'],
            });
            modelStatus.textContent = 'Model siap ✓ (tersimpan di HP, tidak perlu unduh lagi)';
            modelBtn.textContent = 'Model siap ✓';
            updateGo();
            return true;
        } catch (e) {
            modelStatus.textContent = 'Model belum siap: ' + e.message;
            modelBtn.disabled = false;
            modelBtn.textContent = 'Coba unduh lagi';
            return false;
        }
    }
    modelBtn.addEventListener('click', ensureModel);

    // ---------- audio input ----------
    fileInput.addEventListener('change', async function () {
        var f = fileInput.files && fileInput.files[0];
        if (!f) return;
        audioFile = f;
        audioData = null;
        results.hidden = true;
        setStatus('');
        fileInfo.textContent = 'Membaca ' + f.name + ' (' + fmtMB(f.size) + ')…';
        try {
            var ab = await f.arrayBuffer();
            var ctx = new (window.AudioContext || window.webkitAudioContext)();
            var decoded = await ctx.decodeAudioData(ab);
            await ctx.close();
            // Resample ke 44,1 kHz stereo (yang diminta model).
            var dur = decoded.duration;
            var off = new OfflineAudioContext(2, Math.ceil(dur * SR), SR);
            var src = off.createBufferSource();
            src.buffer = decoded;
            src.connect(off.destination);
            src.start(0);
            var rendered = await off.startRendering();
            audioData = {
                L: Float64Array.from(rendered.getChannelData(0)),
                R: Float64Array.from(rendered.getChannelData(1)),
            };
            fileInfo.textContent = f.name + ' — ' + fmtTime(dur) + ', ' +
                (audioData.L.length / SR).toFixed(1) + ' detik @ 44,1 kHz stereo.';
            updateGo();
        } catch (e) {
            fileInfo.textContent = 'File tidak bisa dibaca: ' + e.message +
                ' — coba format lain (MP3/WAV/M4A).';
            audioFile = null;
            updateGo();
        }
    });

    function updateGo() {
        goBtn.disabled = !(audioData && session && !running);
    }

    // ---------- WAV export ----------
    function encodeWav(stereo) {
        var n = stereo[0].length;
        var buf = new ArrayBuffer(44 + n * 4);
        var v = new DataView(buf);
        function wstr(off, s) { for (var i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); }
        wstr(0, 'RIFF'); v.setUint32(4, 36 + n * 4, true); wstr(8, 'WAVE');
        wstr(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
        v.setUint16(22, 2, true); v.setUint32(24, SR, true);
        v.setUint32(28, SR * 4, true); v.setUint16(32, 4, true); v.setUint16(34, 16, true);
        wstr(36, 'data'); v.setUint32(40, n * 4, true);
        for (var i = 0; i < n; i++) {
            var l = Math.max(-1, Math.min(1, stereo[0][i]));
            var r = Math.max(-1, Math.min(1, stereo[1][i]));
            v.setInt16(44 + i * 4, Math.round(l * 32767), true);
            v.setInt16(44 + i * 4 + 2, Math.round(r * 32767), true);
        }
        return new Blob([buf], { type: 'audio/wav' });
    }

    // ---------- separate ----------
    goBtn.addEventListener('click', async function () {
        if (!audioData || !session || running) return;
        running = true;
        updateGo();
        results.hidden = true;
        sepProgress.hidden = false;
        sepBar.style.width = '0%';
        var totalChunks = Math.ceil((audioData.L.length + 2 * 3840) / Math.floor(0.75 * 261120)) + 1;
        var t0 = Date.now();
        try {
            var runModel = async function (input) {
                var tensor = new ort.Tensor('float32', input, [1, 4, 3072, 256]);
                var out = await session.run({ input: tensor });
                return out.output.data;
            };
            var res = await VocalDSP.separateMix([audioData.L, audioData.R], runModel,
                function (done, total) {
                    var pct = Math.round(100 * done / total);
                    sepBar.style.width = pct + '%';
                    var elapsed = (Date.now() - t0) / 1000;
                    var eta = done > 0 ? elapsed / done * (total - done) : 0;
                    setStatus('Memisah… chunk ' + done + '/' + total +
                        ' — ' + fmtTime(elapsed) + ' jalan, kira-kira ' + fmtTime(eta) + ' lagi.');
                });
            VocalDSP.peakNormalize(res.vocals, 0.95);
            VocalDSP.peakNormalize(res.instrumental, 0.95);
            var base = (audioFile.name || 'lagu').replace(/\.[^.]+$/, '');
            var vBlob = encodeWav(res.vocals);
            var iBlob = encodeWav(res.instrumental);
            vocalAudio.src = URL.createObjectURL(vBlob);
            instrAudio.src = URL.createObjectURL(iBlob);
            vocalDl.href = vocalAudio.src;
            instrDl.href = instrAudio.src;
            vocalDl.download = base + '-vokal.wav';
            instrDl.download = base + '-musik.wav';
            results.hidden = false;
            sepBar.style.width = '100%';
            setStatus('Selesai dalam ' + fmtTime((Date.now() - t0) / 1000) +
                ' — dengarkan dulu, lalu unduh yang kamu mau.');
            results.scrollIntoView({ behavior: 'smooth', block: 'start' });
        } catch (e) {
            setStatus('Gagal: ' + e.message, true);
        } finally {
            running = false;
            updateGo();
        }
    });

    $('againBtn').addEventListener('click', function () {
        results.hidden = true;
        fileInput.value = '';
        audioFile = null;
        audioData = null;
        fileInfo.textContent = 'Belum ada file dipilih. MP3, WAV, M4A, OGG, FLAC.';
        setStatus('');
        sepBar.style.width = '0%';
        updateGo();
    });

    // Coba kenali model yang sudah tersimpan tanpa mengunduh.
    loadModelFromCache().then(function (buf) {
        if (buf) {
            modelStatus.textContent = 'Model sudah tersimpan di HP (' + fmtMB(buf.byteLength) + '). Tekan tombol untuk menyiapkan.';
            modelBtn.textContent = 'Siapkan model';
        }
    });
})();
