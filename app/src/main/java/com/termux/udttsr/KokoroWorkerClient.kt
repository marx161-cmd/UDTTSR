package com.termux.udttsr

import android.content.Context
import android.util.Log
import com.termux.udttsr.npud.NpudClient
import java.io.BufferedReader
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStreamReader
import java.io.PrintWriter
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit

class KokoroWorkerClient(private val context: Context) {
    private var process: Process? = null
    private var writer: PrintWriter? = null
    private var stdoutQueue = LinkedBlockingQueue<String>()
    private val phonemizer by lazy { EspeakPhonemizer(context) }
    private val frontend by lazy { KokoroOnnxFrontend(context) }

    @Volatile
    var isReady = false
        private set

    /**
     * Kept for API compatibility with existing callers. npud owns the worker
     * lifecycle now, so this only checks the daemon is reachable rather than
     * spawning a second kokoro worker that would compete with it for the NPU.
     */
    @Synchronized
    fun start() {
        isReady = NpudClient.isAvailable()
        if (!isReady) {
            Log.w(TAG, "npud not reachable at ${NpudClient.SOCKET_PATH}; TTS will fail")
        }
    }

    @Synchronized
    fun synthesize(text: String, voice: String): ByteArray {
        val out = ByteArrayOutputStream()
        synthesizeInto(text, voice, out)
        return out.toByteArray()
    }

    private fun synthesizeInto(text: String, voice: String, out: ByteArrayOutputStream) {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return
        try {
            out.write(synthesizePart(trimmed, voice))
        } catch (e: BucketOverflowException) {
            val halves = splitInHalf(trimmed) ?: throw e
            Log.i(TAG, "utterance too long for one bucket, splitting: \"$trimmed\"")
            synthesizeInto(halves.first, voice, out)
            out.write(silencePcm(SPLIT_GAP_MS))
            synthesizeInto(halves.second, voice, out)
        }
    }

    private fun splitInHalf(text: String): Pair<String, String>? {
        val mid = text.length / 2
        val cut = text.lastIndexOf(' ', mid).takeIf { it > 0 }
            ?: text.indexOf(' ', mid).takeIf { it > 0 }
            ?: return null
        return text.substring(0, cut).trim() to text.substring(cut).trim()
    }

    private fun synthesizePart(text: String, voice: String): ByteArray {
        val phonemes = phonemizer.phonemize(text, voice)
        val request = frontend.prepare(phonemes, voice)
        return try {
            val output = File(context.cacheDir, "kokoro-out-${System.nanoTime()}.pcm")
            runChain(request.bucket, request.inputDir, output)
        } finally {
            request.inputDir.deleteRecursively()
        }
    }

    /**
     * Run one synthesis chain through npud rather than a worker this app owns.
     *
     * npud keeps the kokoro worker warm across calls and across apps, so the
     * per-utterance model load disappears and TTS, ASR and the LLM stop each
     * holding their own copy of a worker. The request line is unchanged — npud
     * passes payloads to the worker verbatim — and the worker still writes PCM
     * to [output] directly, which works because every com.termux.* app shares
     * Termux's UID.
     *
     * No fallback to a locally spawned worker on purpose: that would quietly
     * mask a broken npud path instead of surfacing it.
     */
    fun runChain(frames: Int, inputDir: File, output: File): ByteArray {
        try {
            NpudClient.generate(
                NpudClient.KIND_TTS,
                NPUD_MODEL,
                "chain $frames ${inputDir.absolutePath} ${output.absolutePath}",
            )
            val pcm = output.readBytes()
            if (pcm.isEmpty()) error("worker produced empty PCM")
            return pcm
        } finally {
            output.delete()
        }
    }

    /** No-op beyond clearing local state: the worker outlives this app by design. */
    fun stop() {
        isReady = false
    }

    private fun readStatusLine(): String {
        val deadline = System.currentTimeMillis() + RUN_TIMEOUT_MS
        while (System.currentTimeMillis() < deadline) {
            val remaining = deadline - System.currentTimeMillis()
            val line = stdoutQueue.poll(remaining.coerceAtLeast(1L), TimeUnit.MILLISECONDS)
                ?: error("worker request timed out")
            if (line.startsWith("KOKORO_G5_OK") || line.startsWith("KOKORO_G5_ERROR")) {
                Log.i(TAG, line)
                return line
            }
            Log.d(TAG, "worker: $line")
        }
        error("worker request timed out")
    }

    companion object {
        /** Model name as npud exposes it: the directory under <model-dir>/tts/.
         *  It holds the bucketed models (f60/f100/...); the bucket is chosen
         *  per request in the chain line, not at load time. */
        const val NPUD_MODEL = "kokoro"

        private const val TAG = "KokoroWorkerClient"
        private const val TAG_ERR = "KokoroWorkerClient-err"
        private const val MODEL_DIR = "/data/local/tmp/udttsr/kokoro_models"
        private const val START_TIMEOUT_MS = 15_000L
        private const val RUN_TIMEOUT_MS = 60_000L
        private const val SPLIT_GAP_MS = 70

        fun silencePcm(durationMs: Int): ByteArray {
            val frames = SAMPLE_RATE * durationMs / 1000
            return ByteArray(frames * BYTES_PER_MONO_FRAME)
        }

        private const val SAMPLE_RATE = 24_000
        private const val BYTES_PER_MONO_FRAME = 2
    }
}
