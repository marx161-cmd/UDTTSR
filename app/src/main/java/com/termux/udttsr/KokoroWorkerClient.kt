package com.termux.udttsr

import android.content.Context
import android.util.Log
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

    @Synchronized
    fun start() {
        if (isReady && process?.isAlive == true) return

        stop()
        val nativeLibDir = context.applicationInfo.nativeLibraryDir
        val binary = File(nativeLibDir, "libkokoro_g5_worker.so")
        if (!binary.canExecute()) {
            error("worker missing or not executable: ${binary.absolutePath}")
        }

        val workDir = File(context.filesDir, "kokoro").also { it.mkdirs() }
        val pb = ProcessBuilder(
            binary.absolutePath,
            "--model_dir=$MODEL_DIR",
            "--dispatch_lib_dir=$nativeLibDir",
        )
        pb.environment()["LD_LIBRARY_PATH"] = "$nativeLibDir:/vendor/lib64"
        pb.redirectErrorStream(false)
        process = pb.start()
        val current = process ?: error("worker process was not created")

        Thread {
            BufferedReader(InputStreamReader(current.errorStream)).forEachLine { line ->
                Log.v(TAG_ERR, line)
            }
        }.also {
            it.isDaemon = true
            it.name = "KokoroG5Worker-err"
            it.start()
        }

        writer = PrintWriter(current.outputStream.bufferedWriter())
        stdoutQueue = LinkedBlockingQueue()
        Thread {
            BufferedReader(InputStreamReader(current.inputStream)).forEachLine { line ->
                stdoutQueue.offer(line)
            }
        }.also {
            it.isDaemon = true
            it.name = "KokoroG5Worker-out"
            it.start()
        }

        while (true) {
            val line = stdoutQueue.poll(START_TIMEOUT_MS, TimeUnit.MILLISECONDS)
                ?: error("worker did not become ready")
            Log.d(TAG, "startup: $line")
            if (line.contains("KOKORO_G5_READY")) {
                isReady = true
                return
            }
            if (line.contains("KOKORO_G5_ERROR")) error(line)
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
        val request = frontend.prepare(phonemes)
        return try {
            val output = File(context.cacheDir, "kokoro-out-${System.nanoTime()}.pcm")
            runChain(request.bucket, request.inputDir, output)
        } finally {
            request.inputDir.deleteRecursively()
        }
    }

    fun runChain(frames: Int, inputDir: File, output: File): ByteArray {
        if (!isReady || process?.isAlive != true) start()

        try {
            val w = writer ?: error("worker stdin is closed")
            w.println("chain $frames ${inputDir.absolutePath} ${output.absolutePath}")
            w.flush()

            val status = readStatusLine()
            if (!status.startsWith("KOKORO_G5_OK")) error(status)
            val pcm = output.readBytes()
            if (pcm.isEmpty()) error("worker produced empty PCM")
            return pcm
        } finally {
            output.delete()
        }
    }

    fun stop() {
        isReady = false
        runCatching {
            writer?.println("QUIT")
            writer?.flush()
        }
        runCatching { writer?.close() }
        process?.let { proc ->
            runCatching {
                if (!proc.waitFor(250, TimeUnit.MILLISECONDS)) proc.destroyForcibly()
            }
        }
        process = null
        writer = null
        stdoutQueue.clear()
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
        private const val TAG = "KokoroWorkerClient"
        private const val TAG_ERR = "KokoroWorkerClient-err"
        private const val MODEL_DIR = "/data/local/tmp/udttsr/kokoro_models"
        private const val START_TIMEOUT_MS = 15_000L
        private const val RUN_TIMEOUT_MS = 60_000L
    }
}
