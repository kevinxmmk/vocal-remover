# Vocal Remover (browser)

Pisah **vokal** dan **musik** dari lagu, langsung dari browser HP — gratis, tanpa
akun, tanpa API key, dan lagumu **tidak di-upload ke mana pun**. Semua proses jalan
di perangkat (WebAssembly).

Buka: `https://kevinxmmk.github.io/vocal-remover/` (GitHub Pages, setelah diaktifkan)
atau buka `index.html` dari repo ini di browser.

## Cara pakai (dari HP)

1. **Pilih lagu** — MP3, WAV, M4A, OGG, FLAC.
2. **Unduh model** — 67 MB, sekali saja; tersimpan di HP (Cache Storage) dan dicek
   SHA-256 setiap kali dipakai. Buka berikutnya tidak unduh lagi.
3. **Pisah** — tunggu sampai selesai, dengarkan preview vokal & musik, lalu unduh
   keduanya sebagai `.wav`.

## Jujur soal kecepatan

Prosesnya jalan di prosesor HP (WASM, 1 inti) — **tidak cepat**. Yang diukur di VM
pengujian (CPU dibatasi, 1 inti): satu forward pass model ≈ 24 detik per ~6 detik
audio, plus STFT ≈ 0,3 detik per ~6 detik audio. HP kelas menengah (mis. Snapdragon
860) kemungkinan lebih cepat dari VM itu, tapi tetap hitungannya **menit, bukan
detik, untuk satu lagu penuh**. Saran: coba dulu dengan klip 30 detik. Layar boleh
tetap menyala dan jangan pindah aplikasi saat proses jalan.

## Cara kerja

- **Model:** `UVR-MDX-NET-Voc_FT.onnx` (67 MB) dari
  [`aaatmy/uvr-mdx-net-onnx`](https://huggingface.co/aaatmy/uvr-mdx-net-onnx) —
  mirror byte-for-byte dari rilis resmi Ultimate Vocal Remover (lisensi MIT).
  SHA-256: `534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111`.
  Model 2-stem (vokal vs sisanya), 44,1 kHz stereo, n_fft 7680, hop 1024.
- **Mesin:** onnxruntime-web **1.18.0** (pin — versi ini masih menyediakan build
  WASM SIMD non-threaded; 1.19+ hanya menyediakan build threaded yang butuh
  SharedArrayBuffer + header COOP/COEP, yang tidak dikirim GitHub Pages).
- **DSP host** (`dsp.js`): STFT/iSTFT (konvensi torch, center=True, Hann periodik),
  chunking + overlap-add 0,25 dan kompensasi 1,021 — mengikuti algoritma UVR MDX
  persis. FFT mixed-radix 7680 = 2^9 × 3 × 5 (four-step: 512× DFT15 + 15× DFT512),
  tanpa alokasi di jalur panas.
- **Output:** vokal = hasil model × 1,021; musik = mix − vokal; keduanya
  peak-normalize ke 0,95 lalu diekspor WAV 16-bit stereo 44,1 kHz.

## Kenapa bukan Hugging Face Inference API?

Dicek dulu: tidak ada endpoint serverless gratis untuk pemisahan stem di HF
Inference API — semua model `audio-to-audio` yang relevan berstatus
`inference: n/a`, dan opsi server Demucs yang ada adalah Inference Endpoints
berbayar / API berbayar. Jadi jalur client-side di atas adalah jalur utama, bukan
fallback. Tidak ada token yang dibutuhkan sama sekali.

## Kenapa bukan Demucs ONNX?

Demucs ONNX terlalu besar untuk browser HP (`htdemucs` ~114–180 MB) — model
UVR-MDX-NET-Voc_FT 67 MB jauh lebih ringan dengan kualitas pemisahan vokal yang
setara untuk keperluan ini.

## Privasi

Tidak ada server. File audio, model, dan hasil tidak pernah keluar dari perangkat.
Tidak ada pelacakan, tidak ada akun.

## File

| File | Isi |
|---|---|
| `index.html` | UI (Bahasa Indonesia, mobile-first) |
| `app.js` | Logika browser: unduh model + cache + SHA-256, decode/resample audio, panggil model, ekspor WAV |
| `dsp.js` | FFT/STFT/iSTFT + host pemisahan UVR MDX (tanpa dependensi ONNX, bisa dites di Node) |
| `style.css` | Tampilan (warna lembut) |
| `test/` | Tes Node (tidak ikut ter-commit ke repo) |

## Tes (lokal, Node)

```sh
cd test
node dsp.test.js    # FFT/STFT vs referensi numpy, round-trip iSTFT
node model.test.js  # forward pass model asli + pipeline penuh klip sintetis 5,9 detik
```

Hasil yang terverifikasi: FFT cocok dengan numpy sampai 1e-12; STFT/iSTFT round-trip
sampai 1e-14; pipeline penuh pada sinyal mirip-vokal (harmonik + vibrato) —
stem vokal menyimpan 73% energi pita vokal dengan kebocoran musik <2%, stem
instrumental menyimpan 102% energi pita musik, rekonstruksi vokal+musik ≈ mix
(4e-8). Catatan: nada sinus murni yang stasioner TIDAK dikenali model sebagai
vokal (keluaran ~hening) — itu perilaku model, bukan bug.

Yang **belum** terverifikasi: uji pisah lagu sungguhan di HP (hanya bisa dites di
perangkat pengguna) dan kecepatan sebenarnya di HP.

## Kredit

- Model & algoritma: Ultimate Vocal Remover (Anjok07 & kontributor), lisensi MIT.
- ONNX Runtime Web: Microsoft, lisensi MIT.
